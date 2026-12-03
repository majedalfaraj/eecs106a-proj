"""safety_filter node (module 7): the ONLY publisher to /forward_velocity_controller/commands.

    tracking controller --/catcher/joint_vel_cmd--> safety_filter --/forward_velocity_controller/commands--> arm

Thin ROS wrapper around safety_core.SafetyFilter (all the math lives there):
  * subscribes  topics.JOINT_VEL_CMD   std_msgs/Float64MultiArray (UR7E_JOINT_NAMES order)
                topics.JOINT_STATES    sensor_msgs/JointState (reordered with order_joint_state)
                topics.STOP            std_msgs/Empty -> latch zeros
  * service     topics.STOP_RESET      std_srvs/Trigger -> unlatch
  * TF          base_link <- grasp_tcp (latest) for the tool position p_tcp
  * publishes   topics.ARM_VELOCITY_CMD std_msgs/Float64MultiArray at rate_hz, ALWAYS (zeros when idle)
                topics.SAFETY_STATUS   std_msgs/String on change and at status_rate_hz
  * startup:    activates forward_velocity_controller / deactivates scaled_joint_trajectory_controller
                through /controller_manager/switch_controller (STRICT), like Lab 7's switch_controllers().
  * shutdown:   publishes zeros 5 times 20 ms apart, then switches back (service, CLI fallback).
"""
import subprocess
import time

import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from controller_manager_msgs.srv import SwitchController
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from catcher_kinematics import UR7E_JOINT_NAMES, order_joint_state
from rocket_catcher import topics
from rocket_catcher.ros_utils import lookup_g
from rocket_catcher.safety_core import UR7E_JOINT_MAX, UR7E_JOINT_MIN, SafetyFilter


class SafetyFilterNode(Node):
    def __init__(self):
        super().__init__('safety_filter')

        # Own parameters (defaults = config/safety_filter.yaml).
        self.declare_parameter('rate_hz', 125.0)                 # starting value
        self.declare_parameter('status_rate_hz', 2.0)            # starting value
        self.declare_parameter('max_joint_speed', 1.0)           # starting value, rad/s
        self.declare_parameter('max_joint_accel', 4.0)           # starting value, rad/s^2
        self.declare_parameter('stop_decel', 8.0)                # starting value, rad/s^2
        self.declare_parameter('watchdog_timeout', 0.05)         # starting value, s
        self.declare_parameter('joint_state_timeout', 0.1)       # starting value, s
        self.declare_parameter('workspace_enabled', True)
        self.declare_parameter('lookahead', 0.1)                 # starting value, s
        self.declare_parameter('workspace_damping', 0.001)       # starting value
        self.declare_parameter('joint_limits_enabled', True)
        self.declare_parameter('joint_min', [float(x) for x in UR7E_JOINT_MIN])  # starting value, rad
        self.declare_parameter('joint_max', [float(x) for x in UR7E_JOINT_MAX])  # starting value, rad
        self.declare_parameter('switch_controllers', True)
        self.declare_parameter('velocity_controller', 'forward_velocity_controller')
        self.declare_parameter('trajectory_controller', 'scaled_joint_trajectory_controller')
        self.declare_parameter('switch_service', '/controller_manager/switch_controller')
        self.declare_parameter('switch_timeout', 2.0)            # starting value, s
        # Shared parameters (defaults = config/robot.yaml).
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('tcp_frame', topics.TCP_FRAME)
        self.declare_parameter('workspace_min', [-0.70, -0.70, 0.10])
        self.declare_parameter('workspace_max', [0.90, 0.70, 0.90])
        self.declare_parameter('workspace_min_radius', 0.25)

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self.rate_hz = float(gp('rate_hz'))
        self.joint_state_timeout = float(gp('joint_state_timeout'))
        self.base_frame = gp('base_frame')
        self.tcp_frame = gp('tcp_frame')
        self.do_switch = bool(gp('switch_controllers'))
        self.velocity_controller = gp('velocity_controller')
        self.trajectory_controller = gp('trajectory_controller')
        self.switch_timeout = float(gp('switch_timeout'))

        self.core = SafetyFilter(
            max_joint_speed=gp('max_joint_speed'), max_joint_accel=gp('max_joint_accel'),
            stop_decel=gp('stop_decel'), watchdog_timeout=gp('watchdog_timeout'),
            lookahead=gp('lookahead'),
            workspace_min=list(gp('workspace_min')), workspace_max=list(gp('workspace_max')),
            workspace_min_radius=gp('workspace_min_radius'),
            workspace_enabled=gp('workspace_enabled'), workspace_damping=gp('workspace_damping'),
            joint_limits_enabled=gp('joint_limits_enabled'),
            joint_min=list(gp('joint_min')), joint_max=list(gp('joint_max')),
            max_dt=max(0.1, 2.0 / self.rate_hz))

        # State shared between callbacks (single-threaded executor -> no locking needed).
        self.q = None
        self.q_time = None
        self.last_tick = None
        self.status = None
        self.joint_limit_active = False
        self.tf_ok = True
        self._shutdown_done = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.cmd_pub = self.create_publisher(Float64MultiArray, topics.ARM_VELOCITY_CMD, 10)
        self.status_pub = self.create_publisher(String, topics.SAFETY_STATUS, 10)
        self.create_subscription(Float64MultiArray, topics.JOINT_VEL_CMD, self._on_cmd, 10)
        self.create_subscription(JointState, topics.JOINT_STATES, self._on_joint_state, 10)
        self.create_subscription(Empty, topics.STOP, self._on_stop, 10)
        self.create_service(Trigger, topics.STOP_RESET, self._on_reset)

        self.create_timer(1.0 / self.rate_hz, self._tick)
        self.create_timer(1.0 / float(gp('status_rate_hz')), self._publish_status)

        self.switch_client = None
        self.switch_timer = None
        self._switch_future = None
        self._waiting_logged = False
        if self.do_switch:
            self.switch_client = self.create_client(SwitchController, gp('switch_service'))
            # Try once a second until the controller_manager service is up (non-blocking).
            self.switch_timer = self.create_timer(1.0, self._try_switch_on)
        self.get_logger().info(
            f'safety_filter up: {self.rate_hz:.0f} Hz, max speed {gp("max_joint_speed")} rad/s, '
            f'accel {gp("max_joint_accel")} / stop {gp("stop_decel")} rad/s^2')

    # ------------------------------------------------------------------ inputs
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd(self, msg):
        if not self.core.set_command(self._now(), list(msg.data)):
            self.get_logger().warn(
                f'ignored bad joint_vel_cmd (need {len(UR7E_JOINT_NAMES)} finite values, got {len(msg.data)})',
                throttle_duration_sec=1.0)

    def _on_joint_state(self, msg):
        try:
            q, _ = order_joint_state(msg.name, msg.position)
        except (ValueError, IndexError):
            return   # e.g. a JointState from another source (gripper) without the arm joints
        self.q = q
        self.q_time = self._now()

    def _on_stop(self, _msg):
        if not self.core.latched:
            self.get_logger().warn('STOP received: decelerating to zero and latching')
        self.core.latch()

    def _on_reset(self, _request, response):
        was = self.core.latched
        self.core.reset()
        response.success = True
        response.message = 'unlatched' if was else 'was not latched'
        if was:
            self.get_logger().info('stop latch reset')
        return response

    # ------------------------------------------------------------------ main loop
    def _tick(self):
        now = self._now()
        dt = 1.0 / self.rate_hz if self.last_tick is None else now - self.last_tick
        self.last_tick = now

        fresh = self.q is not None and (now - self.q_time) <= self.joint_state_timeout
        q = self.q if fresh else None

        g = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
        p_tcp = None if g is None else g[:3, 3]
        if (g is not None) != self.tf_ok:
            self.tf_ok = g is not None
            if self.tf_ok:
                self.get_logger().info(f'TF {self.base_frame} <- {self.tcp_frame} available')
            else:
                self.get_logger().warn(f'no TF {self.base_frame} <- {self.tcp_frame}: workspace stop')

        qdot, status = self.core.step(now, q, p_tcp, dt)
        self.cmd_pub.publish(Float64MultiArray(data=[float(x) for x in qdot]))

        if status != self.status:
            log = self.get_logger().info if status == 'ok' else self.get_logger().warn
            log(f'safety status: {self.status} -> {status}')
            self.status = status
            self._publish_status()
        if self.core.joint_limit_active != self.joint_limit_active:
            self.joint_limit_active = self.core.joint_limit_active
            if self.joint_limit_active:
                self.get_logger().warn('joint limit reached: blocking motion past it')

    def _publish_status(self):
        if self.status is not None:
            self.status_pub.publish(String(data=self.status))

    # ------------------------------------------------------------------ controller switching
    def _switch_request(self, activate, deactivate):
        req = SwitchController.Request()
        req.activate_controllers = [activate]
        req.deactivate_controllers = [deactivate]
        req.strictness = SwitchController.Request.STRICT
        req.timeout = DurationMsg(sec=int(self.switch_timeout),
                                  nanosec=int((self.switch_timeout % 1.0) * 1e9))
        return req

    def _try_switch_on(self):
        if self._switch_future is not None:
            return
        if not self.switch_client.service_is_ready():
            if not self._waiting_logged:
                self.get_logger().info('waiting for controller_manager switch_controller service...')
                self._waiting_logged = True
            return
        self.switch_timer.cancel()
        self.get_logger().info(
            f'switching controllers: activate {self.velocity_controller}, '
            f'deactivate {self.trajectory_controller}')
        self._switch_future = self.switch_client.call_async(
            self._switch_request(self.velocity_controller, self.trajectory_controller))
        self._switch_future.add_done_callback(self._on_switch_done)

    def _on_switch_done(self, future):
        try:
            result = future.result()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'controller switch call failed: {e}')
            return
        if result is not None and result.ok:
            self.get_logger().info(f'controller switch ok: {self.velocity_controller} active')
        else:
            self.get_logger().error(
                'controller switch FAILED (STRICT). Is forward_velocity_controller loaded / already '
                'active? Check `ros2 control list_controllers`.')

    def _switch_back(self):
        """Best effort: service call (spinning ourselves, since the executor has stopped),
        then Lab 7's CLI command as a fallback."""
        if self.switch_client is not None and rclpy.ok():
            try:
                if self.switch_client.wait_for_service(timeout_sec=0.5):
                    future = self.switch_client.call_async(
                        self._switch_request(self.trajectory_controller, self.velocity_controller))
                    rclpy.spin_until_future_complete(self, future, timeout_sec=self.switch_timeout)
                    if future.done() and future.result() is not None and future.result().ok:
                        self.get_logger().info(f'switched back to {self.trajectory_controller}')
                        return
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'switch-back service call failed: {e}')
        cmd = ['ros2', 'control', 'switch_controllers',
               '--deactivate', self.velocity_controller,
               '--activate', self.trajectory_controller]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                self.get_logger().info('switched back via CLI')
            else:
                self.get_logger().warn(f'CLI controller switch warning: {result.stderr}')
        except Exception as e:  # noqa: BLE001  (TimeoutExpired, FileNotFoundError, ...)
            self.get_logger().error(f'CLI controller switch failed: {e}')

    # ------------------------------------------------------------------ shutdown
    def safe_shutdown(self):
        """Zeros 5x (in case one is dropped, as in Lab 7), then hand the arm back. Runs once."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self.get_logger().info('stopping arm and switching back to the trajectory controller')
        zero = Float64MultiArray(data=[0.0] * len(UR7E_JOINT_NAMES))
        for _ in range(5):
            try:
                self.cmd_pub.publish(zero)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'failed to send zero velocity: {e}')
                break
            time.sleep(0.02)
        if self.do_switch:
            self._switch_back()

    def destroy_node(self):
        self.safe_shutdown()
        return super().destroy_node()


def main(args=None):
    # Like Lab 7: no rclpy signal handler, so Ctrl-C raises KeyboardInterrupt but leaves the
    # context alive and we can still publish zeros and call the switch service on the way out.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = SafetyFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()   # runs safe_shutdown() first
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
