"""Publishes the two static frames the catcher needs, from config/robot.yaml:
  wrist_3_link -> grasp_tcp                    (fingertip center; tcp_xyz / tcp_rpy)
  wrist_3_link -> camera_color_optical_frame   (wrist camera; camera_xyz / camera_rpy)
Same idea as Lab 5/7 static_tf_transform.py, but values come from parameters.

Note (from Lab 7): rs_launch.py also publishes camera_link -> camera_*_optical_frame.
If TF complains that the optical frame has two parents, launch the RealSense with
publish_tf:=false or set camera_child_frame to 'camera_link' and measure that instead.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster

from catcher_kinematics import exp_so3, rot_to_quat
from rocket_catcher import topics


def rpy_to_rot(r, p, y):
    return exp_so3([0, 0, y]) @ exp_so3([0, p, 0]) @ exp_so3([r, 0, 0])


class StaticFrames(Node):
    def __init__(self):
        super().__init__('static_frames')
        self.declare_parameter('wrist_frame', topics.WRIST_FRAME)
        self.declare_parameter('tcp_frame', topics.TCP_FRAME)
        self.declare_parameter('camera_frame', topics.CAMERA_FRAME)
        self.declare_parameter('tcp_xyz', [0.0, 0.0, 0.14])
        self.declare_parameter('tcp_rpy', [0.0, 0.0, 0.0])
        self.declare_parameter('camera_xyz', [-0.025, 0.13, 0.0])
        self.declare_parameter('camera_rpy', [0.6, 0.0, 0.0])
        self.declare_parameter('publish_camera_tf', True)

        wrist = self.get_parameter('wrist_frame').value
        msgs = [self._make(wrist, self.get_parameter('tcp_frame').value,
                           self.get_parameter('tcp_xyz').value, self.get_parameter('tcp_rpy').value)]
        if self.get_parameter('publish_camera_tf').value:
            msgs.append(self._make(wrist, self.get_parameter('camera_frame').value,
                                   self.get_parameter('camera_xyz').value,
                                   self.get_parameter('camera_rpy').value))
        self.br = StaticTransformBroadcaster(self)
        self.br.sendTransform(msgs)
        for m in msgs:
            self.get_logger().info(f'static TF {m.header.frame_id} -> {m.child_frame_id}')

    def _make(self, parent, child, xyz, rpy):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        q = rot_to_quat(rpy_to_rot(*rpy))
        t.transform.rotation.x, t.transform.rotation.y = float(q[0]), float(q[1])
        t.transform.rotation.z, t.transform.rotation.w = float(q[2]), float(q[3])
        return t


def main(args=None):
    rclpy.init(args=args)
    node = StaticFrames()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
