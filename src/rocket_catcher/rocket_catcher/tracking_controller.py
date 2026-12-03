"""tracking_controller: follows whatever GripperReference it receives (Lab 7 workspace PID + FF).

All the math lives in controller_core.WorkspacePID (see its docstring):
    eta  = vee(log(g_d g^-1))                       spatial error twist, g = TF base_link <- grasp_tcp
    V_s  = V_ff + Kp eta + Kd d(eta)/dt + Ki nu      lin/ang gains, filtered D, clamped I
    qdot = J_s^T (J_s J_s^T + lambda^2 I)^-1 V_s     damped least squares
This node only gathers inputs, decides whether it is safe to run, and publishes.

Differences from Lab 7's VisualServo node:
  * a 100 Hz timer callback (rate_hz) instead of a blocking `while rclpy.ok()` loop, so the
    node keeps receiving references, joint states and modes while it controls;
  * it does not switch ros2_control controllers and does not clamp speeds: it publishes on
    /catcher/joint_vel_cmd and the safety_filter node clamps and forwards to
    /forward_velocity_controller/commands;
  * the integrator is reset and the derivative re-initialised on every supervisor mode
    change, whenever the reference's `mode` field changes, and whenever control (re)starts
    after a period of publishing zeros (e.g. the reference became active again);
  * it publishes ZERO joint velocities when any input is missing:
      - reference inactive (GripperReference.active == false),
      - reference stale   (no reference for > ref_timeout),
      - joint states stale (no /joint_states for > joint_state_timeout),
      - TF base_link <- grasp_tcp unavailable.

Staleness uses the time a message ARRIVED (node clock), not its header stamp: the question
is "has the publisher stopped?", and reference / state stamps may be shifted on purpose
(e.g. latency-compensated prediction times).

Subscribes: topics.REFERENCE (GripperReference), topics.JOINT_STATES (JointState),
            topics.MODE (CatcherMode, MODE_QOS)
Publishes:  topics.JOINT_VEL_CMD (Float64MultiArray, 6 joint velocities, UR7E_JOINT_NAMES order)
            ERROR_TOPIC (Float64MultiArray [eta(6), |eta_lin|, |eta_ang|]) for rqt_plot
"""
import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformListener

from catcher_interfaces.msg import CatcherMode, GripperReference
from catcher_kinematics import order_joint_state
from rocket_catcher import topics
from rocket_catcher.controller_core import DEFAULT_GAINS, WorkspacePID
from rocket_catcher.ros_utils import MODE_QOS, lookup_g, pose_to_g, twist_to_np

# Debug output for rqt_plot: /catcher/controller/error/data[0] ... data[7]
ERROR_TOPIC = '/catcher/controller/error'

# If two ticks are further apart than this many nominal periods (executor stalled, sim paused),
# the stored eta_prev / integral are too old to trust: reset instead of differentiating across
# the gap. A guard, not a tuning knob.
MAX_TICK_GAP_PERIODS = 5.0


class TrackingController(Node):
    def __init__(self):
        super().__init__('tracking_controller')

        # --- shared params (robot.yaml) ---
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('tcp_frame', topics.TCP_FRAME)

        # --- own params (config/tracking_controller.yaml) ---
        self.declare_parameter('rate_hz', 100.0)              # starting value
        self.declare_parameter('Kp_lin', 3.0)                 # 1/s, starting value
        self.declare_parameter('Kp_ang', 2.0)                 # 1/s, starting value
        self.declare_parameter('Ki_lin', 0.3)                 # 1/s^2, starting value
        self.declare_parameter('Ki_ang', 0.2)                 # 1/s^2, starting value
        self.declare_parameter('Kd_lin', 0.05)                # s, starting value
        self.declare_parameter('Kd_ang', 0.02)                # s, starting value
        self.declare_parameter('alpha', 0.98)                 # per-tick integral leak, starting value
        self.declare_parameter('dls_lambda', 0.02)            # starting value
        self.declare_parameter('d_filter_tau', 0.03)          # s, starting value
        self.declare_parameter('i_limit_lin', 0.05)           # m/s, starting value
        self.declare_parameter('i_limit_ang', 0.1)            # rad/s, starting value
        self.declare_parameter('ref_timeout', 0.1)            # s, starting value
        self.declare_parameter('joint_state_timeout', 0.1)    # s, starting value
        self.declare_parameter('use_feedforward', True)       # False reproduces Lab 7 section 3.4.2

        self.base_frame = self.get_parameter('base_frame').value
        self.tcp_frame = self.get_parameter('tcp_frame').value
        self.rate_hz = float(self.get_parameter('rate_hz').value)
        self.ref_timeout = float(self.get_parameter('ref_timeout').value)
        self.js_timeout = float(self.get_parameter('joint_state_timeout').value)
        self.use_ff = bool(self.get_parameter('use_feedforward').value)

        self.core = WorkspacePID(**{k: self.get_parameter(k).value for k in DEFAULT_GAINS})
        # Gains, timeouts and use_feedforward can be changed live (`ros2 param set` / rqt).
        self.add_on_set_parameters_callback(self._on_params)

        # --- inputs (latest value + arrival time on the node clock) ---
        self.ref = None
        self.ref_rx = None
        self.q = None
        self.q_rx = None
        self.mode = None
        self.ref_mode = None

        # --- run state ---
        self.running = False          # True while we are actually controlling (not sending zeros)
        self.zero_reason = None       # why we are sending zeros (logged on change only)
        self.last_tick = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(GripperReference, topics.REFERENCE, self._on_reference, 10)
        self.create_subscription(JointState, topics.JOINT_STATES, self._on_joint_state, 10)
        self.create_subscription(CatcherMode, topics.MODE, self._on_mode, MODE_QOS)
        self.cmd_pub = self.create_publisher(Float64MultiArray, topics.JOINT_VEL_CMD, 10)
        self.err_pub = self.create_publisher(Float64MultiArray, ERROR_TOPIC, 10)

        self.timer = self.create_timer(1.0 / self.rate_hz, self._tick)
        self.get_logger().info(
            f'tracking_controller at {self.rate_hz:.0f} Hz, controlling {self.base_frame} <- '
            f'{self.tcp_frame}, feedforward {"on" if self.use_ff else "OFF"}')

    # ------------------------------------------------------------------ parameters
    def _on_params(self, params):
        gains = {}
        for p in params:
            if p.name in DEFAULT_GAINS:
                if p.value is None or float(p.value) < 0.0:
                    return SetParametersResult(successful=False, reason=f'{p.name} must be >= 0')
                gains[p.name] = float(p.value)
            elif p.name == 'ref_timeout':
                self.ref_timeout = float(p.value)
            elif p.name == 'joint_state_timeout':
                self.js_timeout = float(p.value)
            elif p.name == 'use_feedforward':
                self.use_ff = bool(p.value)
                self.get_logger().info(f'feedforward {"on" if self.use_ff else "OFF"}')
        if gains:
            self.core.set_gains(**gains)
            self.get_logger().info(f'gains updated: {gains}')
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------ callbacks
    def _on_reference(self, msg):
        if msg.mode != self.ref_mode:
            # The reference was made for a new supervisor state: g_d may jump, so start fresh.
            self.ref_mode = msg.mode
            self.core.reset()
        self.ref = msg
        self.ref_rx = self.get_clock().now()

    def _on_joint_state(self, msg):
        try:
            q, _ = order_joint_state(msg.name, msg.position)
        except ValueError:
            return  # a JointState without the arm joints (e.g. gripper only): ignore
        self.q = q
        self.q_rx = self.get_clock().now()

    def _on_mode(self, msg):
        if msg.state != self.mode:
            self.get_logger().info(f'mode {self.mode} -> {msg.state}: controller reset')
            self.mode = msg.state
            self.core.reset()

    # ------------------------------------------------------------------ control tick
    @staticmethod
    def _age(now, t):
        return float('inf') if t is None else (now - t).nanoseconds * 1e-9

    def _why_not_run(self, now):
        """None if every input is fresh and the reference is active, otherwise a reason string."""
        if self.ref is None:
            return 'no reference yet'
        if self._age(now, self.ref_rx) > self.ref_timeout:
            return 'reference stale'
        if not self.ref.active:
            return 'reference inactive'
        if self.q is None:
            return 'no joint states yet'
        if self._age(now, self.q_rx) > self.js_timeout:
            return 'joint states stale'
        return None

    def _tick(self):
        now = self.get_clock().now()
        dt = self._age(now, self.last_tick)
        self.last_tick = now
        nominal = 1.0 / self.rate_hz

        reason = self._why_not_run(now)
        g = None
        if reason is None:
            g = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
            if g is None:
                reason = f'TF {self.base_frame} <- {self.tcp_frame} unavailable'

        if reason is not None:
            self._send(np.zeros(6))
            if reason != self.zero_reason:
                self.get_logger().warn(f'sending zero velocity: {reason}')
            self.zero_reason = reason
            self.running = False
            return

        if not self.running or dt > MAX_TICK_GAP_PERIODS * nominal:
            # (Re)starting control: forget the integral and the previous error so the first
            # tick has no derivative kick and no stale integral.
            self.core.reset()
            dt = nominal
            self.get_logger().info(f'tracking reference (mode {self.ref.mode})')
        self.running = True
        self.zero_reason = None

        g_d = pose_to_g(self.ref.pose)
        V_ff = twist_to_np(self.ref.twist_ff) if self.use_ff else np.zeros(6)
        qdot, info = self.core.step(g_d, V_ff, g, self.q, dt)
        if not np.all(np.isfinite(qdot)):
            # NaN/inf would be dropped by the safety_filter (-> watchdog stop) AND would stay in the
            # integral / derivative state forever: send zeros and restart the PID next tick.
            self.core.reset()
            self.running = False
            self._send(np.zeros(6))
            self.get_logger().error('non-finite joint velocity (bad reference / TF?): zeros, PID reset',
                                    throttle_duration_sec=1.0)
            return

        self._send(qdot)
        err = Float64MultiArray()
        err.data = [float(x) for x in info['eta']] + [info['eta_lin_norm'], info['eta_ang_norm']]
        self.err_pub.publish(err)
        # Unclamped speed (the safety_filter clamps it). Debug level so it never spams.
        self.get_logger().debug(
            f'|qdot| = {info["qdot_norm"]:.3f}, max |qdot_i| = {info["qdot_max_abs"]:.3f} rad/s',
            throttle_duration_sec=1.0)

    def _send(self, qdot):
        msg = Float64MultiArray()
        msg.data = [float(x) for x in qdot]
        self.cmd_pub.publish(msg)

    def stop(self):
        """Publish a few zero commands (like Lab 7's shutdown) so the safety_filter sees zeros."""
        for _ in range(3):
            self._send(np.zeros(6))


def main(args=None):
    rclpy.init(args=args)
    node = TrackingController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop()
        except Exception:  # context may already be shut down
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
