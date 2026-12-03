"""rocket_detector: color + aligned depth -> catcher_interfaces/RocketMeasurement (in base_link).

Thin ROS wrapper around hsv_core (2D segmentation) and detector_core (3D deprojection + PCA);
the math is documented there.

  subscribes  topics.COLOR_IMAGE + topics.ALIGNED_DEPTH (ApproximateTimeSynchronizer, sync_slop)
              topics.COLOR_INFO (intrinsics K, cached)
              topics.MODE (CatcherMode, MODE_QOS; only if use_mode) -> core.set_mode, which gates the
              size-depth fallback (size_depth_modes)
  TF          g_base_cam = base_frame <- camera_frame at the IMAGE stamp (latest TF as a fallback)
  publishes   topics.MEASUREMENT for EVERY synchronized frame (detected=false when no rocket,
              so the estimator can compute a detection rate); header.stamp = image stamp
              DEBUG_IMAGE (bgr8 overlay) when publish_debug is true

HSV profile: param rocket_profile is looked up as <profile_dir>/<name>.yaml, then in the package
share config/rockets/<name>.yaml. A profile FILE wins at startup over the h_min..min_area_px
params; after startup `ros2 param set /rocket_detector h_min 3` (etc.) updates live.
Run with: ros2 run rocket_catcher rocket_detector --ros-args --params-file config/rocket_detector.yaml
"""
import dataclasses
import os

import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from catcher_interfaces.msg import CatcherMode, RocketMeasurement
from rocket_catcher import topics
from rocket_catcher.detector_core import DetectorParams, RocketDetectorCore, depth_scale_for_encoding
from rocket_catcher.hsv_core import (PROFILE_INT_FIELDS, HSVProfile, blob_stats, draw_blob,
                                     find_profile_path, load_profile, package_rocket_dir)
from rocket_catcher.ros_utils import MODE_QOS, lookup_g, np_to_point, np_to_vec3, stamp_to_sec

DEBUG_IMAGE = '/catcher/detector/debug'   # sensor_msgs/Image, bgr8 overlay (only if publish_debug)


class RocketDetector(Node):
    def __init__(self):
        super().__init__('rocket_detector')
        # ---- shared params (robot.yaml)
        self.base_frame = self.declare_parameter('base_frame', topics.BASE_FRAME).value
        self.camera_frame = self.declare_parameter('camera_frame', topics.CAMERA_FRAME).value
        # ---- detector params (defaults = DetectorParams = config yaml)
        d = DetectorParams()
        for f in dataclasses.fields(DetectorParams):
            v = getattr(d, f.name)
            self.declare_parameter(f.name, list(v) if isinstance(v, tuple) else v)   # tuple -> string array
        # camera_min_depth 0.20, camera_max_depth 1.50, rocket_radius 0.015, rocket_length 0.15 (robot.yaml);
        # max_points 2000, mad_k 3.0, mad_min_band 0.01, min_depth_points 50, pushback_scale 1.0,
        # fallback_max_age 2.0, fallback_min_elongation_2d 2.0, blob_merge_fraction 0.1,
        # blob_merge_max_gap_px 150.0, size_depth_fallback True, size_depth_min_slices 5,
        # size_depth_min_z 0.03, size_depth_modes ['SEARCH', 'TRACK', 'RETREAT'] (all starting values)
        self.use_mode = bool(self.declare_parameter('use_mode', True).value)
        self.depth_scale = float(self.declare_parameter('depth_scale', 0.001).value)  # m per 16UC1 unit
        sync_slop = float(self.declare_parameter('sync_slop', 0.02).value)            # starting value, s
        sync_queue = int(self.declare_parameter('sync_queue', 10).value)              # starting value
        self.tf_timeout = float(self.declare_parameter('tf_timeout', 0.02).value)     # starting value, s
        self.publish_debug = bool(self.declare_parameter('publish_debug', False).value)
        # ---- HSV profile
        self.profile_name = self.declare_parameter('rocket_profile', 'orange').value
        self.profile_dir = self.declare_parameter('profile_dir', '~/rocket_profiles').value
        p0 = HSVProfile(name=self.profile_name)
        for f in PROFILE_INT_FIELDS:
            self.declare_parameter(f, getattr(p0, f))   # starting values (placeholder orange)

        self.profile = HSVProfile.from_dict(
            {f: self.get_parameter(f).value for f in PROFILE_INT_FIELDS}, name=self.profile_name)
        self.core = RocketDetectorCore(DetectorParams(
            **{f.name: f.type(self.get_parameter(f.name).value) for f in dataclasses.fields(DetectorParams)}))
        if self.use_mode:   # supervisor mode gates the size-depth fallback (optional: no mode = old fallback)
            self.create_subscription(CatcherMode, topics.MODE, self._on_mode, MODE_QOS)
        self.add_on_set_parameters_callback(self._on_set_parameters)
        self._load_profile_file()

        # ---- I/O
        self.bridge = CvBridge()
        self.K = None
        self.tf_buffer = Buffer()
        # own spin thread: the stamped lookup below waits up to tf_timeout inside our callback
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.create_subscription(CameraInfo, topics.COLOR_INFO, self._on_info, qos_profile_sensor_data)
        self.color_sub = message_filters.Subscriber(self, Image, topics.COLOR_IMAGE,
                                                    qos_profile=qos_profile_sensor_data)
        self.depth_sub = message_filters.Subscriber(self, Image, topics.ALIGNED_DEPTH,
                                                    qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub], queue_size=sync_queue, slop=sync_slop)
        self.sync.registerCallback(self._on_frames)
        self.meas_pub = self.create_publisher(RocketMeasurement, topics.MEASUREMENT, 10)
        self.debug_pub = self.create_publisher(Image, DEBUG_IMAGE, 1)
        self._status = None    # last logged status, so we log on changes only
        self.get_logger().info(f'rocket_detector up: profile {self.profile}, '
                               f'{topics.COLOR_IMAGE} + {topics.ALIGNED_DEPTH} -> {topics.MEASUREMENT}')

    # ------------------------------------------------------------------ parameters
    def _load_profile_file(self):
        """Find <profile_dir>/<name>.yaml or share/config/rockets/<name>.yaml and push it into the params."""
        dirs = [os.path.expanduser(self.profile_dir), package_rocket_dir()]
        path = find_profile_path(self.profile_name, dirs)
        if path is None:
            self.get_logger().warn(f'no profile file {self.profile_name}.yaml in {dirs}; '
                                   'using the h_min..min_area_px parameters')
            return
        prof = load_profile(path)
        # atomically, so the callback validates the whole profile at once (s_min <= s_max etc.)
        res = self.set_parameters_atomically([Parameter(f, Parameter.Type.INTEGER, int(getattr(prof, f)))
                                              for f in PROFILE_INT_FIELDS])
        if res.successful:
            self.get_logger().info(f'loaded HSV profile {path}: {self.profile}')
        else:
            self.get_logger().error(f'profile {path} rejected ({res.reason}); keeping {self.profile}')

    def _on_set_parameters(self, params):
        """Validate and apply live updates of the HSV profile and the detector tunables."""
        prof = dataclasses.asdict(self.profile)
        det = dataclasses.asdict(self.core.params)
        det_types = {f.name: f.type for f in dataclasses.fields(DetectorParams)}
        depth_scale, publish_debug = self.depth_scale, self.publish_debug
        for prm in params:
            if prm.name in PROFILE_INT_FIELDS:
                prof[prm.name] = int(prm.value)
            elif prm.name in det_types:
                det[prm.name] = det_types[prm.name](prm.value)
            elif prm.name == 'depth_scale':
                depth_scale = float(prm.value)
            elif prm.name == 'publish_debug':
                publish_debug = bool(prm.value)
        for f in ('h_min', 'h_max'):
            if not 0 <= prof[f] <= 179:
                return SetParametersResult(successful=False, reason=f'{f} must be in 0..179')
        for f in ('s_min', 's_max', 'v_min', 'v_max'):
            if not 0 <= prof[f] <= 255:
                return SetParametersResult(successful=False, reason=f'{f} must be in 0..255')
        if prof['s_min'] > prof['s_max'] or prof['v_min'] > prof['v_max']:
            return SetParametersResult(successful=False, reason='s_min/v_min must be <= s_max/v_max '
                                       '(only hue may wrap: h_min > h_max is allowed)')
        if prof['morph_kernel'] < 0 or prof['min_area_px'] < 0:
            return SetParametersResult(successful=False, reason='morph_kernel and min_area_px must be >= 0')
        if det['camera_min_depth'] >= det['camera_max_depth'] or depth_scale <= 0:
            return SetParametersResult(successful=False,
                                       reason='need camera_min_depth < camera_max_depth and depth_scale > 0')
        if det['max_points'] < 3 or det['min_depth_points'] < 3:
            return SetParametersResult(successful=False, reason='max_points and min_depth_points must be >= 3')
        self.profile = HSVProfile(**prof)
        det['size_depth_modes'] = tuple(str(m) for m in det['size_depth_modes'])
        if det['blob_merge_fraction'] < 0 or det['blob_merge_max_gap_px'] < 0:
            return SetParametersResult(successful=False, reason='blob_merge_* must be >= 0')
        self.core.params = DetectorParams(**det)
        self.depth_scale, self.publish_debug = depth_scale, publish_debug
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------ callbacks
    def _on_mode(self, msg):
        if msg.state != self.core.mode:
            self.core.set_mode(msg.state)

    def _on_info(self, msg):
        K = np.array(msg.k, dtype=float).reshape(3, 3)
        if K[0, 0] > 0 and K[1, 1] > 0:
            if self.K is None:
                self.get_logger().info(f'camera intrinsics: fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} '
                                       f'cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}')
            self.K = K

    def _lookup_g_base_cam(self, stamp):
        g = lookup_g(self.tf_buffer, self.base_frame, self.camera_frame,
                     time=Time.from_msg(stamp), timeout_sec=self.tf_timeout)
        if g is not None:
            return g
        g = lookup_g(self.tf_buffer, self.base_frame, self.camera_frame)
        if g is not None:
            self.get_logger().warn('no TF at the image stamp, using the latest TF (position lags while the arm moves)',
                                   throttle_duration_sec=2.0)
        return g

    def _on_frames(self, color_msg, depth_msg):
        stamp = color_msg.header.stamp
        if self.K is None:
            self.get_logger().warn(f'waiting for {topics.COLOR_INFO}', throttle_duration_sec=2.0)
            self._publish(stamp, None)
            return
        g = self._lookup_g_base_cam(stamp)
        if g is None:
            self.get_logger().warn(f'no TF {self.base_frame} <- {self.camera_frame}', throttle_duration_sec=2.0)
            self._publish(stamp, None)
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            scale = depth_scale_for_encoding(depth_msg.encoding, self.depth_scale)
            meas, blob_mask, _ = self.core.process(bgr, depth, self.profile, self.K, g, scale,
                                                   stamp_to_sec(stamp))
        except (CvBridgeError, ValueError) as e:
            self.get_logger().warn(f'frame skipped: {e}', throttle_duration_sec=2.0)
            self._publish(stamp, None)
            return
        self._publish(stamp, meas)
        if meas.status != self._status:
            self.get_logger().info(f'detector status: {self._status} -> {meas.status}')
            self._status = meas.status
        if self.publish_debug:
            self._publish_debug(color_msg, bgr, blob_mask, meas)

    # ------------------------------------------------------------------ output
    def _publish(self, stamp, meas):
        msg = RocketMeasurement()
        msg.header.stamp = stamp
        msg.header.frame_id = self.base_frame
        if meas is not None:
            msg.detected = bool(meas.detected)
            msg.position = np_to_point(meas.position)
            msg.axis = np_to_vec3(meas.axis)
            msg.depth_valid = bool(meas.depth_valid)
            msg.pixel_u = float(meas.pixel_u)
            msg.pixel_v = float(meas.pixel_v)
            msg.blob_area_px = float(meas.blob_area_px)
            msg.valid_depth_fraction = float(meas.valid_depth_fraction)
            elong = float(meas.elongation)
            msg.elongation = elong if np.isfinite(elong) else 1e6
        self.meas_pub.publish(msg)

    def _publish_debug(self, color_msg, bgr, blob_mask, meas):
        if meas.detected:
            label = (f'{meas.status} z={meas.depth_m:.2f}m n={meas.n_points} '
                     f'depth {100 * meas.valid_depth_fraction:.0f}% elong {meas.elongation:.1f}')
        else:
            label = meas.status
        color = (0, 255, 0) if meas.depth_valid else (0, 165, 255)
        img = draw_blob(bgr, blob_stats(blob_mask), color=color, label=label, blob_mask=blob_mask)
        out = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
        out.header = color_msg.header
        self.debug_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = RocketDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
