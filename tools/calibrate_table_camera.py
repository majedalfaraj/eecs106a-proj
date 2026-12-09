#!/usr/bin/env python3
"""Calibrate a stationary table camera from a stationary double-sided ArUco board.

Each tag frame is centered on its outer black square. Looking at the printed
face, +x points right, +y points up, and +z points out of the paper. Supply the
center of tag 7 in tag 6 coordinates and the rotation that maps tag 7 axes
into tag 6 axes. The ROS optical frames use +x right, +y down, +z forward.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time


BASE_FRAME = "base_link"
WRIST_ID, TABLE_ID = 6, 7
WRIST_COLOR = "/camera/camera/color"
TABLE_COLOR = "/tripod/tripod/color"
TF_WAIT_S = 0.5
SAMPLE_TABLE_FRAME = "synthetic_table_color_optical_frame"
CALIBRATED_TABLE_PREVIEW_FRAME = "table_camera_calibrated_preview"


# Defaults for our board: DICT_5X5_250, 150 mm black squares, ID 6 faces the wrist camera and
# ID 7 the table camera, glued back-to-back, centred, printed tops on the same board edge,
# about 8 mm between the printed faces. Press Enter at a prompt to use them.
DEFAULT_MARKER_SIZE_M = 0.150
DEFAULT_TAG6_FROM_TAG7_XYZ_M = (0.0, 0.0, -0.008)
DEFAULT_TAG6_FROM_TAG7_XYZW = (0.0, 1.0, 0.0, 0.0)


def ask(question, default):
    """Prompt for numbers; an empty answer returns the default."""
    shown = " ".join(f"{v:g}" for v in default)
    answer = input(f"{question} [{shown}]: ").strip()
    return list(map(float, answer.split())) if answer else list(default)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Result YAML path for two-camera calibration.")
    mode.add_argument("--wrist-only-test", action="store_true",
                      help="Use live ID 6 and a synthetic table-camera pose. Print matrices only.")
    parser.add_argument("--marker-size-m", type=float, nargs="+",
                        help="Measured outer black side length in m. Give one shared size "
                        "or two sizes in ID 6, ID 7 order. Default: 0.150.")
    parser.add_argument("--tag6-from-tag7-xyz-m", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Position of the ID 7 center in the ID 6 frame, in meters. Default: 0 0 -0.008.")
    parser.add_argument("--tag6-from-tag7-xyzw", type=float, nargs=4,
                        metavar=("QX", "QY", "QZ", "QW"), help="Rotation from ID 7 into ID 6. Default: 0 1 0 0.")
    for camera, prefix in (("wrist", WRIST_COLOR), ("table", TABLE_COLOR)):
        parser.add_argument(f"--{camera}-image-topic", default=f"{prefix}/image_raw")
        parser.add_argument(f"--{camera}-info-topic", default=f"{prefix}/camera_info")
    parser.add_argument("--samples", type=int,
                        help="Number of estimates. Default: 20 for calibration, 1 for wrist-only test.")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--max-skew-ms", type=float, default=50.0,
                        help="Maximum difference between paired exposure timestamps.")
    args = parser.parse_args()
    if args.wrist_only_test:
        if args.tag6_from_tag7_xyz_m is None:
            args.tag6_from_tag7_xyz_m = list(DEFAULT_TAG6_FROM_TAG7_XYZ_M)
        if args.tag6_from_tag7_xyzw is None:
            args.tag6_from_tag7_xyzw = list(DEFAULT_TAG6_FROM_TAG7_XYZW)
    try:
        missing_geometry = (args.tag6_from_tag7_xyz_m is None or args.tag6_from_tag7_xyzw is None)
        if missing_geometry and sys.stdin.isatty():
            # Press Enter at any prompt to use the default in brackets (our board).
            if args.marker_size_m is None:
                args.marker_size_m = ask("Measured tag size(s) in meters, IDs 6 then 7",
                                         [DEFAULT_MARKER_SIZE_M])
            if args.tag6_from_tag7_xyz_m is None:
                args.tag6_from_tag7_xyz_m = ask("ID 7 center in the ID 6 frame, X Y Z (meters)",
                                                DEFAULT_TAG6_FROM_TAG7_XYZ_M)
            if args.tag6_from_tag7_xyzw is None:
                args.tag6_from_tag7_xyzw = ask("ID 7 axes mapped into ID 6, QX QY QZ QW",
                                               DEFAULT_TAG6_FROM_TAG7_XYZW)
    except (EOFError, ValueError) as exc:
        parser.error(f"unable to read board measurements: {exc}")
    if args.tag6_from_tag7_xyz_m is None:                 # not a terminal: use the defaults too
        args.tag6_from_tag7_xyz_m = list(DEFAULT_TAG6_FROM_TAG7_XYZ_M)
    if args.tag6_from_tag7_xyzw is None:
        args.tag6_from_tag7_xyzw = list(DEFAULT_TAG6_FROM_TAG7_XYZW)

    if args.tag6_from_tag7_xyz_m is None or args.tag6_from_tag7_xyzw is None:
        parser.error("supply the measured --tag6-from-tag7-xyz-m and --tag6-from-tag7-xyzw")
    if len(args.tag6_from_tag7_xyz_m) != 3 or not all(map(math.isfinite, args.tag6_from_tag7_xyz_m)):
        parser.error("face translation must contain three finite values")
    if (len(args.tag6_from_tag7_xyzw) != 4
            or not math.isclose(math.hypot(*args.tag6_from_tag7_xyzw), 1.0, rel_tol=1e-3)):
        parser.error("face rotation must be a unit quaternion in XYZW order")
    sizes = args.marker_size_m or [DEFAULT_MARKER_SIZE_M]
    if len(sizes) not in (1, 2) or not all(math.isfinite(size) and size > 0 for size in sizes):
        parser.error("give one or two positive, finite marker sizes in meters")
    args.marker_sizes = (sizes[0], sizes[-1])
    minimum_samples = 1 if args.wrist_only_test else 2
    if args.samples is None:
        args.samples = 1 if args.wrist_only_test else 20
    if args.samples < minimum_samples:
        parser.error(f"--samples must be at least {minimum_samples} in this mode")
    if not all(math.isfinite(value) and value > 0 for value in (args.timeout_s, args.max_skew_ms)):
        parser.error("--timeout-s and --max-skew-ms must be positive and finite")
    if not args.wrist_only_test and (args.wrist_image_topic == args.table_image_topic
                                   or args.wrist_info_topic == args.table_info_topic):
        parser.error("the two cameras must use distinct image and CameraInfo topics")
    return args


def transform(rotation, translation):
    import numpy as np

    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def table_in_base(base_from_wrist, wrist_from_tag6, tag6_from_tag7, table_from_tag7):
    import numpy as np

    return base_from_wrist @ wrist_from_tag6 @ tag6_from_tag7 @ np.linalg.inv(table_from_tag7)


def marker_detector(cv2):
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_250)
    if hasattr(aruco, "ArucoDetector"):
        parameters = aruco.DetectorParameters()
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        return aruco.ArucoDetector(dictionary, parameters).detectMarkers
    parameters = aruco.DetectorParameters_create()  # OpenCV used by Lab 7
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return lambda image: aruco.detectMarkers(image, dictionary, parameters=parameters)


def marker_pose(cv2, object_points, corners, intrinsics, distortion):
    """Estimate camera-from-tag using the ArUco corner order (TL, TR, BR, BL)."""
    import numpy as np

    ok, rvec, tvec = cv2.solvePnP(object_points, corners, intrinsics, distortion,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        raise ValueError("pose estimation failed")
    rotation = cv2.Rodrigues(rvec)[0]
    translation = tvec.ravel()
    depths = object_points @ rotation[2] + translation[2]
    if np.any(depths <= 0) or rotation[:, 2] @ translation >= 0:
        raise ValueError("estimated tag is behind the camera or faces away")
    return transform(rotation, translation)


@dataclass
class Observation:
    stamp: object
    nanoseconds: int
    frame: str
    camera_from_tag: object


class CameraStream:
    def __init__(self, image_topic, info_topic, marker_id, size, cv2, bridge, detect):
        import numpy as np

        self.image_topic, self.info_topic = image_topic, info_topic
        self.marker_id = marker_id
        self.cv2, self.bridge, self.detect = cv2, bridge, detect
        half = size / 2
        self.object_points = np.array([[-half, half, 0], [half, half, 0],
                                       [half, -half, 0], [-half, -half, 0]])
        self.info = None
        self.observations = deque(maxlen=60)
        self.last_stamp = 0
        self.status = f"waiting for images on {image_topic}"

    def on_info(self, msg):
        self.info = msg

    def on_image(self, msg):
        import numpy as np
        from cv_bridge import CvBridgeError

        info = self.info
        frame = msg.header.frame_id
        stamp = msg.header.stamp
        nanoseconds = stamp.sec * 1_000_000_000 + stamp.nanosec
        if info is None:
            self.status = f"waiting for CameraInfo on {self.info_topic}"
            return
        if not frame or frame != info.header.frame_id:
            self.status = f"image frame {frame!r} and CameraInfo frame {info.header.frame_id!r} must match"
            return
        if (msg.width, msg.height) != (info.width, info.height):
            self.status = "image and CameraInfo dimensions differ"
            return
        if not nanoseconds:
            self.status = "image timestamp is zero"
            return
        if nanoseconds <= self.last_stamp:
            return
        self.last_stamp = nanoseconds
        k = np.asarray(info.k, dtype=float).reshape(3, 3)
        d = np.asarray(info.d, dtype=float)
        if not np.isfinite(k).all() or not np.isfinite(d).all() or min(k[0, 0], k[1, 1]) <= 0:
            self.status = "CameraInfo intrinsics are invalid or uncalibrated"
            return
        if info.distortion_model not in ("plumb_bob", "rational_polynomial") and d.size:
            self.status = f"unsupported CameraInfo distortion model {info.distortion_model!r}"
            return
        try:
            gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
            corners, ids, _ = self.detect(gray)
            matches = np.flatnonzero(ids.ravel() == self.marker_id) if ids is not None else []
            if len(matches) != 1:
                self.status = (f"ID {self.marker_id} not detected" if not len(matches)
                               else f"multiple copies of ID {self.marker_id} detected")
                return
            pose = marker_pose(self.cv2, self.object_points, corners[matches[0]].reshape(4, 2),
                               k, d if d.size else None)
        except (self.cv2.error, CvBridgeError, ValueError) as exc:
            self.status = f"could not estimate ID {self.marker_id}: {exc}"
            return
        self.observations.append(Observation(stamp, nanoseconds, frame, pose))
        self.status = f"detected ID {self.marker_id} in {frame}"


def pair_observations(wrist, table, max_skew_ns):
    """Use each exposure once, dropping the older one if the queues cannot match."""
    while wrist and table:
        skew = wrist[0].nanoseconds - table[0].nanoseconds
        if abs(skew) <= max_skew_ns:
            yield wrist.popleft(), table.popleft()
        elif skew < 0:
            wrist.popleft()
        else:
            table.popleft()


def collect(args, tag6_from_tag7, sample_table_from_tag7=None):
    import cv2
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformException, TransformListener

    detect = marker_detector(cv2)
    bridge = CvBridge()
    wrist = CameraStream(args.wrist_image_topic, args.wrist_info_topic, WRIST_ID,
                         args.marker_sizes[0], cv2, bridge, detect)
    table = None
    if sample_table_from_tag7 is None:
        table = CameraStream(args.table_image_topic, args.table_info_topic, TABLE_ID,
                             args.marker_sizes[1], cv2, bridge, detect)
    samples, frames = [], None
    first_wrist_observation = None
    pending = deque()
    pair_count = 0
    tf_error = None
    rclpy.init(args=[])
    node = None
    try:
        node = Node("calibrate_table_camera", enable_rosout=False, start_parameter_services=False)
        buffer = Buffer()
        listener = TransformListener(buffer, node)
        for stream in ((wrist, table) if table is not None else (wrist,)):
            node.create_subscription(CameraInfo, stream.info_topic, stream.on_info, qos_profile_sensor_data)
            node.create_subscription(Image, stream.image_topic, stream.on_image, qos_profile_sensor_data)

        expected = f"ID {WRIST_ID}" if table is None else f"IDs {WRIST_ID} and {TABLE_ID}"
        print(f"Waiting for {expected}. Hold the tag and arm still.",
              file=sys.stderr, flush=True)
        deadline = time.monotonic() + args.timeout_s
        while rclpy.ok() and len(samples) < args.samples:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(0.05, remaining))
            now = time.monotonic()
            if table is None:
                while wrist.observations:
                    w = wrist.observations.popleft()
                    t = Observation(w.stamp, w.nanoseconds, SAMPLE_TABLE_FRAME, sample_table_from_tag7)
                    pending.append((w, t, now + TF_WAIT_S))
            else:
                for w, t in pair_observations(wrist.observations, table.observations,
                                              args.max_skew_ms * 1_000_000):
                    pending.append((w, t, now + TF_WAIT_S))
                    pair_count += 1
            # TF may arrive after the image. Let the executor receive it between lookups.
            for _ in range(len(pending)):
                w, t, expires = pending.popleft()
                pair_frames = (w.frame, t.frame)
                if w.frame == t.frame or (frames is not None and pair_frames != frames):
                    raise RuntimeError(f"expected two distinct, stable optical frames, got {pair_frames!r}")
                try:
                    tf = buffer.lookup_transform(BASE_FRAME, w.frame, Time.from_msg(w.stamp)).transform
                except TransformException as exc:
                    tf_error = f"missing {BASE_FRAME} <- {w.frame} TF at the wrist image timestamp: {exc}"
                    if now < expires:
                        pending.append((w, t, expires))
                    continue
                q, p = tf.rotation, tf.translation
                base_from_wrist = transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                                            [p.x, p.y, p.z])
                samples.append(table_in_base(base_from_wrist, w.camera_from_tag,
                                             tag6_from_tag7, t.camera_from_tag))
                if first_wrist_observation is None:
                    first_wrist_observation = w
                frames = pair_frames
                if len(samples) == args.samples:
                    break
        if len(samples) < args.samples:
            details = [f"{len(samples)}/{args.samples} valid samples", f"wrist: {wrist.status}"]
            if table is not None:
                details.append(f"table: {table.status}")
                if not pair_count and wrist.last_stamp and table.last_stamp:
                    details.append(f"no valid tag observations paired within {args.max_skew_ms:g} ms")
            if tf_error:
                details.append(tf_error)
            raise RuntimeError(". ".join(details))
        return frames[1], samples, first_wrist_observation
    except ExternalShutdownException as exc:
        raise RuntimeError("ROS shut down before calibration completed") from exc
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def summarize(child_frame, samples):
    import numpy as np
    from scipy.spatial.transform import Rotation

    translations = np.stack([sample[:3, 3] for sample in samples])
    rotations = Rotation.from_matrix(np.stack([sample[:3, :3] for sample in samples]))
    mean_translation = translations.mean(axis=0)
    mean_rotation = rotations.mean()
    translation_errors = np.linalg.norm(translations - mean_translation, axis=1)
    rotation_errors_deg = np.rad2deg((mean_rotation.inv() * rotations).magnitude())
    return {
        "parent_frame": BASE_FRAME,
        "child_frame": child_frame,
        "translation_xyz_m": mean_translation.tolist(),
        "rotation_xyzw": mean_rotation.as_quat().tolist(),
        "matrix_4x4": transform(mean_rotation.as_matrix(), mean_translation).tolist(),
        "sample_count": len(samples),
        "translation_spread_m": {"rms": float(np.sqrt(np.mean(translation_errors ** 2))),
                                 "max": float(translation_errors.max())},
        "rotation_spread_deg": {"rms": float(np.sqrt(np.mean(rotation_errors_deg ** 2))),
                                "max": float(rotation_errors_deg.max())},
    }


def write_result(output, result):
    import yaml

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            yaml.safe_dump(result, handle, sort_keys=False, default_flow_style=None)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def static_preview_command(parent, child, translation, quaternion):
    command = ["ros2", "run", "tf2_ros", "static_transform_publisher",
               "--frame-id", parent, "--child-frame-id", child]
    for flag, value in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), (*translation, *quaternion)):
        command.extend((f"--{flag}", f"{value:.12g}"))
    command.extend(("--ros-args", "-r", f"__node:=publish_{child}"))
    return shlex.join(command)


def main():
    try:
        args = arguments()
        import numpy as np
        from scipy.spatial.transform import Rotation

        tag6_from_tag7 = transform(Rotation.from_quat(args.tag6_from_tag7_xyzw).as_matrix(),
                                   args.tag6_from_tag7_xyz_m)
        sample_table_from_tag7 = None
        if args.wrist_only_test:
            # A tag facing the synthetic table camera, centered 0.65 m ahead of it.
            sample_table_from_tag7 = transform([[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0, 0, 0.65])
        child_frame, samples, wrist_observation = collect(args, tag6_from_tag7, sample_table_from_tag7)
        result = summarize(child_frame, samples)
        if args.wrist_only_test:
            print(f"Wrist-only test with ID {WRIST_ID} and synthetic table geometry.")
            for label, matrix in (
                (f"Measured {wrist_observation.frame} <- tag_{WRIST_ID} (first sample)",
                 wrist_observation.camera_from_tag),
                (f"Board geometry tag_{WRIST_ID} <- tag_{TABLE_ID}", tag6_from_tag7),
                (f"Sample observation {child_frame} <- tag_{TABLE_ID}", sample_table_from_tag7),
                (f"Computed {BASE_FRAME} <- {child_frame}", result["matrix_4x4"]),
            ):
                print(f"{label}\n{np.array2string(np.asarray(matrix), precision=6, suppress_small=True)}")
            print("Simulated table-camera position in base_link (m): "
                  f"{np.array2string(np.asarray(result['translation_xyz_m']), precision=6)}")
            print(f"Samples: {len(samples)}. Translations are in meters.")
            wrist_pose = wrist_observation.camera_from_tag
            print("RViz snapshot command for measured ID 6:")
            print(static_preview_command(wrist_observation.frame, "wrist_tag_6_preview",
                                         wrist_pose[:3, 3],
                                         Rotation.from_matrix(wrist_pose[:3, :3]).as_quat()))
            print("RViz snapshot command for simulated table camera:")
            print(static_preview_command(BASE_FRAME, child_frame, result["translation_xyz_m"],
                                         result["rotation_xyzw"]))
            return 0
        output = args.output.expanduser()
        write_result(output, result)
    except (ImportError, AttributeError) as exc:
        print(f"Calibration failed: use the sourced lab ROS 2 environment with OpenCV ArUco "
              f"and the lab Python dependencies available ({exc}).", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f"Calibration failed: {exc or 'interrupted'}", file=sys.stderr)
        return 1
    print(f"Detected IDs {WRIST_ID} and {TABLE_ID}. Wrote {len(samples)} samples to {output}.")
    print(f"Measured table-camera pose ({BASE_FRAME} <- {child_frame})")
    print(f"Translation XYZ (m): {np.array2string(np.asarray(result['translation_xyz_m']), precision=6)}")
    print(f"Rotation quaternion XYZW: {np.array2string(np.asarray(result['rotation_xyzw']), precision=6)}")
    print(f"4x4 transform (translations in meters):\n"
          f"{np.array2string(np.asarray(result['matrix_4x4']), precision=6, suppress_small=True)}")
    print(f"RMS spread: {result['translation_spread_m']['rms']:.4f} m, "
          f"{result['rotation_spread_deg']['rms']:.3f} deg.")
    print("RViz command for the calibrated table camera:")
    print(static_preview_command(BASE_FRAME, CALIBRATED_TABLE_PREVIEW_FRAME,
                                 result["translation_xyz_m"], result["rotation_xyzw"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
