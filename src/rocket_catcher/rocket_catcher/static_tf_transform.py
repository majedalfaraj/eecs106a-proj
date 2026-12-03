#!/usr/bin/env python3
# Adapted from lab7/src/visual_servoing/visual_servoing/static_tf_transform.py (same node, same
# broadcast pattern, same measured camera transform G1). Changes:
#   * the AR-tag frames goal_pose / center_pose are gone (no AR tags in this project);
#   * G1 is also published to camera_depth_optical_frame, the child frame lab 5's
#     planning/static_tf_transform.py used (same matrix). The RealSense point cloud is stamped
#     in camera_depth_optical_frame, and the lab 5 TF dumps (lab5/frames_*.gv) show exactly this
#     edge wrist_3_link -> camera_depth_optical_frame working with the cloud;
#   * new frame grasp_tcp = fingertip center, GRIPPER_LENGTH = 0.14 m along wrist_3_link z
#     (lab5/src/planning/planning/main.py: "How far below wrist_3_link the fingertips are").
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from scipy.spatial.transform import Rotation as R
import numpy as np

# From lab5/src/planning/planning/main.py. Measure this on your gripper!
GRIPPER_LENGTH = 0.14


def make_transform(G, parent, child):
    """TransformStamped for the homogeneous transform G (parent -> child), lab 7 style."""
    t = TransformStamped()
    q = R.from_matrix(G[:3, :3]).as_quat()
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x = float(G[0, 3])
    t.transform.translation.y = float(G[1, 3])
    t.transform.translation.z = float(G[2, 3])
    t.transform.rotation.x = float(q[0])
    t.transform.rotation.y = float(q[1])
    t.transform.rotation.z = float(q[2])
    t.transform.rotation.w = float(q[3])
    return t


class StaticTransformPublisher(Node):
    def __init__(self):
        super().__init__('tf_node')
        self.br = StaticTransformBroadcaster(self)

        # Homogeneous transform G wrist_3_link -> camera_color_optical_frame (lab 7 G1, measured by
        # course staff; the same matrix is in lab 5 for camera_depth_optical_frame)
        G1 = np.array([[1, 0, 0, -0.025],
                      [0, 1, 0, 0.13],
                      [0, 0, 1, 0.0],
                      [0, 0, 0, 1.0]
        ])

        # Homogeneous transform G wrist_3_link -> grasp_tcp (fingertip center, lab 5 GRIPPER_LENGTH)
        G_tcp = np.array([[1, 0, 0, 0.0],
                          [0, 1, 0, 0.0],
                          [0, 0, 1, GRIPPER_LENGTH],
                          [0, 0, 0, 1.0]
        ])

        self.transforms = [
            make_transform(G1, 'wrist_3_link', 'camera_color_optical_frame'),   # lab 7 name
            make_transform(G1, 'wrist_3_link', 'camera_depth_optical_frame'),   # lab 5 name (point cloud frame)
            make_transform(G_tcp, 'wrist_3_link', 'grasp_tcp'),
        ]

        self.get_logger().info(f"Broadcasting camera mount transform:\n{G1}")
        self.get_logger().info(f"Broadcasting grasp_tcp transform:\n{G_tcp}")

        self.timer = self.create_timer(0.05, self.broadcast_tf)

    def broadcast_tf(self):
        stamp = self.get_clock().now().to_msg()
        for t in self.transforms:
            t.header.stamp = stamp
        self.br.sendTransform(self.transforms)


def main():
    rclpy.init()
    node = StaticTransformPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
