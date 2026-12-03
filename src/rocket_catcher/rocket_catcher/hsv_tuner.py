# Adapted from lab5/src/perception/perception/hsv_tuner.py (same window, sliders, image topic and
# `ros2 param set` printout). Changes: the parameter names are process_pointcloud's rocket_* names,
# the hue range may wrap (H min > H max = [H min, 179] or [0, H max], for red), the default sliders
# come from a rocket profile, and key s saves a config/rockets/<color>.yaml style file.
#
# Tool for finding the HSV range of the rocket:
#   ros2 run rocket_catcher hsv_tuner --ros-args -p color:=orange
# Drag the sliders until only the rocket is white in the mask. Press p to print the
# ros2 param set commands for process_pointcloud, s to save <save_dir>/<color>.yaml, and q to quit.
import os

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from rocket_catcher import perception_core as pcore

WINDOW = 'hsv_tuner'
# (slider name, process_pointcloud parameter, default, max). Defaults = placeholder orange.
SLIDERS = [('H min', 'rocket_h_min', 5, 179), ('H max', 'rocket_h_max', 22, 179),
           ('S min', 'rocket_s_min', 120, 255), ('V min', 'rocket_v_min', 80, 255)]


class HSVTuner(Node):
    def __init__(self):
        super().__init__('hsv_tuner')
        topic = self.declare_parameter('image_topic', '/camera/camera/color/image_raw').value
        self.color = self.declare_parameter('color', 'orange').value
        self.save_dir = os.path.expanduser(self.declare_parameter('save_dir', '~/rocket_profiles').value)
        # start the sliders from an existing profile (save_dir first, then the package's config/rockets)
        self.start = {param: value for _, param, value, _ in SLIDERS}
        path = self.find_profile()
        if path is not None:
            self.start.update({k: int(v) for k, v in pcore.load_rocket_params(path).items() if k in self.start})
            self.get_logger().info(f'starting from {path}')
        self.bridge = CvBridge()
        self.image = None
        self.create_subscription(Image, topic, self.on_image, 1)
        self.get_logger().info(f'listening on {topic}')

    def find_profile(self):
        dirs = [self.save_dir]
        try:
            from ament_index_python.packages import get_package_share_directory
            dirs.append(os.path.join(get_package_share_directory('rocket_catcher'), 'config', 'rockets'))
        except Exception:
            pass
        for d in dirs:
            p = os.path.join(d, f'{self.color}.yaml')
            if os.path.isfile(p):
                return p
        return None

    def on_image(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def save(self, values):
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, f'{self.color}.yaml')
        with open(path, 'w') as f:
            f.write(pcore.rocket_params_yaml(color=self.color, **{k.replace('rocket_', ''): v
                                                                  for k, v in values.items()}))
        return path


def main(args=None):
    rclpy.init(args=args)
    node = HSVTuner()
    cv2.namedWindow(WINDOW)
    for name, param, _, top in SLIDERS:
        cv2.createTrackbar(name, WINDOW, node.start[param], top, lambda _: None)

    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        values = {param: cv2.getTrackbarPos(name, WINDOW) for name, param, _, _ in SLIDERS}
        if node.image is not None:
            small = cv2.resize(node.image, (640, 360))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            mask = pcore.hsv_mask(hsv, values['rocket_h_min'], values['rocket_h_max'],
                                  values['rocket_s_min'], values['rocket_v_min'])
            mask = mask.astype(np.uint8) * 255
            view = np.hstack([small, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
            if pcore.hue_wraps(values['rocket_h_min'], values['rocket_h_max']):
                cv2.putText(view, 'hue wraps through 0', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(WINDOW, view)
        key = cv2.waitKey(10) & 0xFF
        if key == ord('p'):
            print()
            for line in pcore.param_set_commands(values):
                print(line, flush=True)
        elif key == ord('s'):
            print(f'\nsaved {node.save(values)}', flush=True)
        elif key == ord('q'):
            break

    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
