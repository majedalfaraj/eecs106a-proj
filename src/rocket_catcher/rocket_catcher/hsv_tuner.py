"""Interactive HSV profile tuner for the rocket (extends Lab 5's perception/hsv_tuner.py).

    ros2 run rocket_catcher hsv_tuner --ros-args --params-file config/hsv_tuner.yaml
    ros2 run rocket_catcher hsv_tuner --ros-args -p profile_name:=red

Window: left = color image with the detected blob outline and its fitted 2D principal axis,
right = the PROCESSED mask (threshold + open/close + largest blob only, i.e. exactly what the
rocket_detector will use). Sliders: H/S/V min and max, morphology kernel, min blob area.
  click the rocket (left half)  seed the H/S/V ranges from a small patch around the click
                                (hue +- seed_h_margin, wraps through 0 for red; S, V +- margins)
  s   save the profile to <profile_dir>/<profile_name>.yaml (the detector finds it there first)
  p   print the `ros2 param set /rocket_detector ...` commands for a running detector
  q   quit
Sliders start from an existing profile (profile_dir first, then the package's config/rockets/).
Tip: H min > H max is allowed and means the hue range wraps through 0 (red rockets).
"""
import os

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from rocket_catcher import topics
from rocket_catcher.hsv_core import (HSVProfile, blob_stats, draw_blob, find_profile_path, largest_blob,
                                     load_profile, make_mask, package_rocket_dir, patch_hsv,
                                     profile_to_param_commands, save_profile, seed_from_pixel)

WINDOW = 'rocket_hsv_tuner'
# (trackbar name, profile field, max value)
SLIDERS = [('H min', 'h_min', 179), ('H max', 'h_max', 179),
           ('S min', 's_min', 255), ('S max', 's_max', 255),
           ('V min', 'v_min', 255), ('V max', 'v_max', 255),
           ('Kernel', 'morph_kernel', 21), ('Min area', 'min_area_px', 5000)]


class HSVTuner(Node):
    def __init__(self):
        super().__init__('hsv_tuner')
        topic = self.declare_parameter('image_topic', topics.COLOR_IMAGE).value
        self.profile_dir = os.path.expanduser(self.declare_parameter('profile_dir', '~/rocket_profiles').value)
        self.profile_name = self.declare_parameter('profile_name', 'orange').value
        self.detector_node = self.declare_parameter('detector_node', '/rocket_detector').value
        self.margins = (int(self.declare_parameter('seed_h_margin', 10).value),    # starting value
                        int(self.declare_parameter('seed_s_margin', 60).value),    # starting value
                        int(self.declare_parameter('seed_v_margin', 60).value))    # starting value
        self.seed_radius = int(self.declare_parameter('seed_patch_radius', 3).value)  # starting value, px

        self.bridge = CvBridge()
        self.image = None
        self.click = None     # (u, v) of a pending click-to-seed
        self.profile = self._initial_profile()
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'listening on {topic}; starting from {self.profile}')

    def _initial_profile(self):
        dirs = [self.profile_dir, package_rocket_dir()]
        path = find_profile_path(self.profile_name, dirs)
        if path is None:
            self.get_logger().info(f'no {self.profile_name}.yaml in {dirs}, starting from defaults')
            return HSVProfile(name=self.profile_name)
        self.get_logger().info(f'starting sliders from {path}')
        prof = load_profile(path)
        prof.name = self.profile_name
        return prof

    def on_image(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.image is not None and x < self.image.shape[1]:
            self.click = (x, y)

    # ------------------------------------------------------------------ one GUI step
    def read_sliders(self):
        vals = {field: cv2.getTrackbarPos(name, WINDOW) for name, field, _ in SLIDERS}
        self.profile = HSVProfile(name=self.profile_name, **vals)

    def write_sliders(self, prof):
        for name, field, top in SLIDERS:
            cv2.setTrackbarPos(name, WINDOW, int(min(getattr(prof, field), top)))

    def step(self):
        """Apply a pending click, then redraw the preview."""
        if self.image is None:
            return
        if self.click is not None:
            hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
            pix = patch_hsv(hsv, self.click[0], self.click[1], self.seed_radius)
            seeded = seed_from_pixel(pix, self.margins, base=self.profile)
            self.write_sliders(seeded)
            self.get_logger().info(f'seeded from pixel {self.click} HSV={pix.tolist()}: {seeded}')
            self.click = None
        self.read_sliders()
        mask = make_mask(self.image, self.profile)
        blob_mask = largest_blob(mask, self.profile.min_area_px)
        blob = blob_stats(blob_mask)
        p = self.profile
        label = f'H {p.h_min}-{p.h_max}{" (wrap)" if p.wraps else ""}'
        if blob is not None:
            label += f'  area {blob.area_px:.0f}px  elong {blob.elongation:.1f}'
        else:
            label += '  no blob'
        overlay = draw_blob(self.image, blob, label=label, blob_mask=blob_mask)
        shown = blob_mask if blob_mask is not None else np.zeros(mask.shape, np.uint8)
        cv2.imshow(WINDOW, np.hstack([overlay, cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)]))

    def save(self):
        path = save_profile(self.profile, os.path.join(self.profile_dir, self.profile_name + '.yaml'))
        self.get_logger().info(f'saved {path}')

    def print_params(self):
        print('\n' + '\n'.join(profile_to_param_commands(self.profile, self.detector_node)), flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = HSVTuner()
    cv2.namedWindow(WINDOW)
    for name, field, top in SLIDERS:
        cv2.createTrackbar(name, WINDOW, int(min(getattr(node.profile, field), top)), top, lambda _: None)
    cv2.setMouseCallback(WINDOW, node.on_mouse)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            node.step()
            key = cv2.waitKey(10) & 0xFF
            if key == ord('s'):
                node.save()
            elif key == ord('p'):
                node.print_params()
            elif key == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
