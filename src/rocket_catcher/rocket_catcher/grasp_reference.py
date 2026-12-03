"""grasp_reference node (module 4): rocket state + supervisor mode -> GripperReference at 100 Hz.

Thin ROS wrapper around grasp_reference_core.GraspReference (all math lives there).
  subscribes  topics.ROCKET_STATE (RocketState), topics.MODE (CatcherMode, MODE_QOS)
  TF          base_link <- grasp_tcp, captured once at startup as the SEARCH pose
              (free-drive the arm to a good viewing pose before starting this node),
              unless search_xyz / search_quat are given.
  publishes   topics.REFERENCE (GripperReference), TF base_link -> grasp_target (for RViz)
"""
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from catcher_interfaces.msg import CatcherMode, GripperReference, RocketState
from catcher_kinematics import quat_to_rot, rot_to_quat
from rocket_catcher import topics
from rocket_catcher.grasp_reference_core import GraspReference
from rocket_catcher.ros_utils import (MODE_QOS, g_to_pose, lookup_g, np_to_twist, point_to_np,
                                      vec3_to_np)


class GraspReferenceNode(Node):
    def __init__(self):
        super().__init__('grasp_reference')

        # Shared parameters (robot.yaml); defaults identical to robot.yaml.
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('tcp_frame', topics.TCP_FRAME)
        self.declare_parameter('approach_axis', 'z')
        self.declare_parameter('closing_axis', 'y')
        self.declare_parameter('grasp_offset', -0.03)
        self.declare_parameter('rocket_mass', 0.010)
        self.declare_parameter('workspace_min', [-0.70, -0.70, 0.10])
        self.declare_parameter('workspace_max', [0.70, 0.70, 0.90])
        self.declare_parameter('workspace_min_radius', 0.25)

        # This node's parameters (config/grasp_reference.yaml).
        self.declare_parameter('rate_hz', 100.0)
        self.declare_parameter('standoff_d0', 0.10)          # starting value (m) tracking standoff
        self.declare_parameter('approach_time', 1.0)         # starting value (s) d0 -> 0 min-jerk
        self.declare_parameter('retreat_time', 0.8)          # starting value (s) 0 -> d0 min-jerk
        self.declare_parameter('n_filter_tau', 0.2)          # starting value (s) approach-direction low-pass
        self.declare_parameter('use_omega_ff', 0.0)          # starting value (Lab 7 used w = 0); try 1.0 later
        self.declare_parameter('brake_decel', 0.5)           # starting value (m/s^2)
        self.declare_parameter('min_horizontal_dist', 0.05)  # starting value (m) below: n degenerate
        self.declare_parameter('min_axis_z', 0.3)            # starting value: |a_z| below this = rocket ~horizontal
        self.declare_parameter('blend_time', 0.5)            # starting value (s) min-jerk blend after a pose jump
        self.declare_parameter('blend_min_jump', 0.01)       # starting value (m) smaller jumps are not blended
        self.declare_parameter('blend_min_angle', 0.05)      # starting value (rad) same, for orientation
        self.declare_parameter('state_timeout', 0.2)         # starting value (s) older rocket state = invalid
        self.declare_parameter('target_frame', 'grasp_target')
        # Optional search pose override; empty list = use the pose captured from TF at startup.
        # dynamic_typing lets a yaml / command line list of doubles replace the empty default.
        any_type = ParameterDescriptor(dynamic_typing=True)
        self.declare_parameter('search_xyz', [], any_type)
        self.declare_parameter('search_quat', [], any_type)   # [x, y, z, w]

        gp = self.get_parameter
        self.base_frame = gp('base_frame').value
        self.tcp_frame = gp('tcp_frame').value
        self.target_frame = gp('target_frame').value
        self.state_timeout = float(gp('state_timeout').value)
        self.core = GraspReference(
            grasp_offset=gp('grasp_offset').value,
            approach_axis=gp('approach_axis').value,
            closing_axis=gp('closing_axis').value,
            workspace_min=list(gp('workspace_min').value),
            workspace_max=list(gp('workspace_max').value),
            workspace_min_radius=gp('workspace_min_radius').value,
            standoff_d0=gp('standoff_d0').value,
            approach_time=gp('approach_time').value,
            retreat_time=gp('retreat_time').value,
            n_filter_tau=gp('n_filter_tau').value,
            use_omega_ff=gp('use_omega_ff').value,
            brake_decel=gp('brake_decel').value,
            min_horizontal_dist=gp('min_horizontal_dist').value,
            min_axis_z=gp('min_axis_z').value,
            blend_time=gp('blend_time').value,
            blend_min_jump=gp('blend_min_jump').value,
            blend_min_angle=gp('blend_min_angle').value,
        )
        self.get_logger().info(
            f'brake_decel {self.core.brake_decel:.2f} m/s^2 -> peak brake force on the rocket '
            f'= rocket_mass * brake_decel = {gp("rocket_mass").value * self.core.brake_decel * 1000:.1f} mN')

        # Search pose: params override, else TF capture in the timer.
        xyz = list(gp('search_xyz').value or [])
        quat = list(gp('search_quat').value or [])
        self.search_from_params = len(xyz) == 3
        if self.search_from_params:
            g = np.eye(4)
            g[:3, 3] = np.array(xyz, dtype=float)
            if len(quat) == 4:
                g[:3, :3] = quat_to_rot(*[float(q) for q in quat])
            self.core.set_search_pose(g)
            self.get_logger().info(f'search pose from params: xyz={xyz}, quat={quat or "identity"}')
        elif xyz or quat:
            self.get_logger().warn('search_xyz needs 3 values; ignoring the override, capturing from TF')

        self.mode = 'INIT'           # until the supervisor says otherwise
        self.rocket = None           # latest RocketState as a dict
        self.rocket_rx_time = None   # receipt time (s) of that state

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.create_subscription(RocketState, topics.ROCKET_STATE, self.on_rocket_state, 10)
        self.create_subscription(CatcherMode, topics.MODE, self.on_mode, MODE_QOS)
        self.pub = self.create_publisher(GripperReference, topics.REFERENCE, 10)
        self.timer = self.create_timer(1.0 / float(gp('rate_hz').value), self.on_timer)
        self._warned_no_search = False

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_rocket_state(self, msg):
        self.rocket = dict(
            valid=bool(msg.valid),
            position=point_to_np(msg.position),
            velocity=vec3_to_np(msg.velocity),
            axis=vec3_to_np(msg.axis),
            angular_velocity=vec3_to_np(msg.angular_velocity),
        )
        self.rocket_rx_time = self.now_sec()

    def on_mode(self, msg):
        if msg.state != self.mode:
            self.get_logger().info(f'mode {self.mode} -> {msg.state}')
        self.mode = msg.state

    def try_capture_search_pose(self):
        if self.search_from_params or self.core.search_pose is not None:
            return
        g = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
        if g is not None:
            self.core.set_search_pose(g)
            self.get_logger().info(f'search pose captured from TF: xyz={np.round(g[:3, 3], 3).tolist()}')
        elif not self._warned_no_search:
            self.get_logger().warn(f'waiting for TF {self.base_frame} <- {self.tcp_frame} to capture the search pose')
            self._warned_no_search = True

    def on_timer(self):
        self.try_capture_search_pose()
        now = self.now_sec()
        rocket = self.rocket
        if rocket is not None and (now - self.rocket_rx_time) > self.state_timeout:
            rocket = None   # estimator stopped publishing: treat as invalid
        # Current tcp pose: where a blend starts when no reference was active just before (e.g. after SAFE_STOP).
        tcp_pose = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
        out = self.core.update(now, self.mode, rocket, tcp_pose=tcp_pose)

        stamp = self.get_clock().now().to_msg()
        msg = GripperReference()
        msg.header.stamp = stamp
        msg.header.frame_id = self.base_frame
        msg.mode = self.mode
        msg.active = bool(out['active'])
        msg.pose = g_to_pose(out['pose'])
        msg.twist_ff = np_to_twist(out['twist'])
        msg.standoff = float(out['standoff'])
        msg.reachable = bool(out['reachable'])
        self.pub.publish(msg)

        if out['active']:
            g = out['pose']
            q = rot_to_quat(g[:3, :3])
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = self.base_frame
            tf.child_frame_id = self.target_frame
            tf.transform.translation.x = float(g[0, 3])
            tf.transform.translation.y = float(g[1, 3])
            tf.transform.translation.z = float(g[2, 3])
            tf.transform.rotation.x, tf.transform.rotation.y = float(q[0]), float(q[1])
            tf.transform.rotation.z, tf.transform.rotation.w = float(q[2]), float(q[3])
            self.tf_broadcaster.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = GraspReferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
