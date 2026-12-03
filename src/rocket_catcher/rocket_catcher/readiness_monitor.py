"""readiness_monitor node (module 5): publishes catcher_interfaces/Readiness at 100 Hz.

Thin ROS wrapper around readiness_core.ReadinessMonitor (all the math lives there).
  subscribes  topics.REFERENCE     (GripperReference)  desired grasp_tcp pose + feedforward twist
              topics.ROCKET_STATE  (RocketState)       estimator quality numbers + rocket velocity
              topics.MODE          (CatcherMode, MODE_QOS / transient local)
              topics.JOINT_STATES  (sensor_msgs/JointState) for pdot_tcp = J_s(q) qdot -> point velocity
  TF          base_link <- grasp_tcp (latest) every tick
  publishes   topics.READINESS     (Readiness)
Logs only when ready or abort flips.
"""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

from catcher_interfaces.msg import CatcherMode, GripperReference, Readiness, RocketState
from catcher_kinematics import order_joint_state
from rocket_catcher import topics
from rocket_catcher.readiness_core import ReadinessMonitor, tcp_point_velocity
from rocket_catcher.ros_utils import MODE_QOS, lookup_g, pose_to_g, twist_to_np, vec3_to_np


class ReadinessMonitorNode(Node):
    def __init__(self):
        super().__init__('readiness_monitor')
        # Shared (robot.yaml)
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('tcp_frame', topics.TCP_FRAME)
        self.declare_parameter('approach_axis', 'z')                # PLACEHOLDER in robot.yaml
        self.declare_parameter('closing_axis', 'y')                 # PLACEHOLDER in robot.yaml
        self.declare_parameter('blind_standoff', 0.04)              # starting value (m), robot.yaml (shared with the supervisor)
        # Own (config/readiness_monitor.yaml)
        self.declare_parameter('rate_hz', 100.0)
        self.declare_parameter('position_error_max', 0.02)          # starting value (m)
        self.declare_parameter('orientation_error_max_deg', 10.0)   # starting value (deg)
        self.declare_parameter('relative_speed_max', 0.10)          # starting value (m/s)
        self.declare_parameter('measurement_age_max', 0.15)         # starting value (s)
        self.declare_parameter('measurement_age_relaxed', 0.40)     # starting value (s)
        self.declare_parameter('detection_rate_min', 0.90)          # starting value
        self.declare_parameter('fit_residual_max', 0.01)            # starting value (m)
        self.declare_parameter('rocket_speed_max', 0.5)             # starting value (m/s)
        self.declare_parameter('hold_time', 0.5)                    # starting value (s)
        self.declare_parameter('abort_factor', 1.5)                 # starting value
        self.declare_parameter('stale_timeout', 0.2)                # starting value (s)
        self.declare_parameter('blind_commit', True)                # starting value
        self.declare_parameter('blind_abort_checks',
                               ['position_error', 'orientation_error', 'reachable'])  # starting value
        self.declare_parameter('blind_position_error_abort', 0.05)  # starting value (m)
        self.declare_parameter('per_axis_position_error', False)    # starting value
        self.declare_parameter('position_error_max_approach', 0.02)  # starting value (m)
        self.declare_parameter('position_error_max_closing', 0.025)  # starting value (m)
        self.declare_parameter('position_error_max_along', 0.03)     # starting value (m)

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.base_frame = p('base_frame')
        self.tcp_frame = p('tcp_frame')
        self.monitor = ReadinessMonitor(
            position_error_max=p('position_error_max'),
            orientation_error_max=math.radians(p('orientation_error_max_deg')),
            relative_speed_max=p('relative_speed_max'),
            measurement_age_max=p('measurement_age_max'),
            measurement_age_relaxed=p('measurement_age_relaxed'),
            detection_rate_min=p('detection_rate_min'),
            fit_residual_max=p('fit_residual_max'),
            rocket_speed_max=p('rocket_speed_max'),
            hold_time=p('hold_time'),
            abort_factor=p('abort_factor'),
            blind_standoff=p('blind_standoff'),
            stale_timeout=p('stale_timeout'),
            blind_commit=p('blind_commit'),
            blind_abort_checks=[str(c) for c in p('blind_abort_checks')],
            blind_position_error_abort=p('blind_position_error_abort'),
            per_axis_position_error=p('per_axis_position_error'),
            position_error_max_approach=p('position_error_max_approach'),
            position_error_max_closing=p('position_error_max_closing'),
            position_error_max_along=p('position_error_max_along'),
            approach_axis=p('approach_axis'),
            closing_axis=p('closing_axis'),
        )

        # Latest inputs (receipt times on the node clock, used for the stale check)
        self.ref = None
        self.rocket = None
        self.mode = None
        self.q = None
        self.qdot = None
        self.joint_time = None
        self.last_ready = None
        self.last_abort = None
        self.last_committed = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(GripperReference, topics.REFERENCE, self.on_reference, 10)
        self.create_subscription(RocketState, topics.ROCKET_STATE, self.on_rocket_state, 10)
        self.create_subscription(CatcherMode, topics.MODE, self.on_mode, MODE_QOS)
        self.create_subscription(JointState, topics.JOINT_STATES, self.on_joint_states, 10)
        self.pub = self.create_publisher(Readiness, topics.READINESS, 10)
        self.timer = self.create_timer(1.0 / float(p('rate_hz')), self.on_timer)
        self.get_logger().info('readiness_monitor up')

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------------------------------------------------------- callbacks
    def on_reference(self, msg):
        self.ref = {
            'time': self.now_sec(),
            'active': bool(msg.active),
            'g_d': pose_to_g(msg.pose),
            'twist_ff': twist_to_np(msg.twist_ff),
            'standoff': float(msg.standoff),
            'reachable': bool(msg.reachable),
        }

    def on_rocket_state(self, msg):
        self.rocket = {
            'time': self.now_sec(),
            'valid': bool(msg.valid),
            'velocity': vec3_to_np(msg.velocity),
            'measurement_age': float(msg.measurement_age),
            'detection_rate': float(msg.detection_rate),
            'fit_residual': float(msg.fit_residual),
        }

    def on_mode(self, msg):
        self.mode = msg.state

    def on_joint_states(self, msg):
        try:
            self.q, self.qdot = order_joint_state(msg.name, msg.position, msg.velocity)
        except ValueError:
            return  # a JointState without the arm joints (e.g. gripper only): ignore it
        self.joint_time = self.now_sec()

    def on_timer(self):
        t = self.now_sec()
        g_tcp = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
        pdot_tcp = None
        if g_tcp is not None and self.q is not None:
            pdot_tcp = tcp_point_velocity(self.q, self.qdot, g_tcp[:3, 3])

        r = self.monitor.update(t, self.mode, self.ref, self.rocket, g_tcp, pdot_tcp,
                                joint_time=self.joint_time)

        msg = Readiness()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        for name in ('position_error', 'orientation_error', 'relative_speed', 'measurement_age',
                     'detection_rate', 'fit_residual', 'rocket_speed', 'score', 'held_time'):
            setattr(msg, name, float(r[name]))
        msg.reachable = bool(r['reachable'])
        msg.check_names = list(r['check_names'])
        msg.check_passed = [bool(b) for b in r['check_passed']]
        msg.ready = bool(r['ready'])
        msg.abort = bool(r['abort'])
        self.pub.publish(msg)

        if r['committed'] != self.last_committed:
            if r['committed']:
                self.get_logger().info(f"[{self.mode}] standoff below blind_standoff: committed to the grasp")
            self.last_committed = r['committed']

        # Log only on flips of ready / abort
        if r['ready'] != self.last_ready or r['abort'] != self.last_abort:
            if self.last_ready is not None:
                why = ', '.join(r['failed']) if r['failed'] else 'all checks pass'
                self.get_logger().info(
                    f"[{self.mode}] ready={r['ready']} abort={r['abort']} "
                    f"score={r['score']:.2f} held={r['held_time']:.2f}s ({why})")
            self.last_ready, self.last_abort = r['ready'], r['abort']


def main(args=None):
    rclpy.init(args=args)
    node = ReadinessMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
