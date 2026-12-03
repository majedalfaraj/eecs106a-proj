"""gripper_manager (module 8): open / close services on top of the course /toggle_gripper,
plus grasp verification and slip watch. All logic lives in gripper_core.py.

Services (std_srvs/Trigger):
  topics.GRIPPER_OPEN, topics.GRIPPER_CLOSE   no-op success if already there, else ask for a toggle
                                              and answer at once: success=true, 'toggle requested'.
Client:   topics.TOGGLE_GRIPPER (course gripper node; flips the jaws, no state feedback).
Publishes topics.GRIPPER_STATE (std_msgs/String) on change and at state_pub_rate.
Subscribes: topics.MODE (supervisor), topics.ROCKET_STATE, topics.MEASUREMENT, topics.COLOR_INFO; TF.

Never blocking in a callback: the toggle is sent with call_async() and its answer handled in a
done-callback ("fire and forget"). Everything runs in ONE single-threaded executor, so callbacks
never run at the same time and the state machine needs no locks. A toggle with no answer after
toggle_timeout is treated as failed.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from catcher_interfaces.msg import CatcherMode, RocketMeasurement, RocketState
from rocket_catcher import topics
from rocket_catcher.gripper_core import (
    GraspChecker, GripperStateMachine, SlipWatch, held_axis_tcp, to_tcp)
from rocket_catcher.ros_utils import MODE_QOS, lookup_g, point_to_np, vec3_to_np


class GripperManager(Node):
    def __init__(self):
        super().__init__('gripper_manager')
        # --- shared params (robot.yaml) ---
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('tcp_frame', topics.TCP_FRAME)
        self.declare_parameter('camera_frame', topics.CAMERA_FRAME)
        self.declare_parameter('approach_axis', 'z')
        self.declare_parameter('closing_axis', 'y')
        self.declare_parameter('grasp_offset', -0.03)
        self.declare_parameter('rocket_length', 0.15)
        # --- own params (gripper_manager.yaml) ---
        self.declare_parameter('initial_state', 'open')          # 'open' | 'closed' | 'unknown'
        self.declare_parameter('close_time', 0.6)                # starting value (s): measure!
        self.declare_parameter('open_time', 0.6)                 # starting value (s): measure!
        self.declare_parameter('toggle_timeout', 2.0)            # starting value (s)
        self.declare_parameter('verify_window', 0.3)             # starting value (s)
        self.declare_parameter('hold_tol', 0.025)                # starting value (m)
        self.declare_parameter('hold_spread_tol', 0.01)          # starting value (m)
        self.declare_parameter('pixel_tol', 40.0)                # starting value (px, off the projected jaw axis)
        self.declare_parameter('jaw_max_tilt_deg', 20.0)         # starting value (deg)
        self.declare_parameter('verify_pixel_spread_tol', 15.0)  # starting value (px)
        self.declare_parameter('min_hold_area_px', 1500.0)       # starting value (px)
        self.declare_parameter('min_samples', 3)                 # starting value
        self.declare_parameter('min_good_fraction', 0.8)         # starting value
        self.declare_parameter('depth_valid_min_fraction', 0.5)  # starting value
        self.declare_parameter('slip_tol', 0.05)                 # starting value (m)
        self.declare_parameter('slip_time', 0.2)                 # starting value (s)
        self.declare_parameter('lost_time', 0.5)                 # starting value (s)
        self.declare_parameter('slip_pixel_tol', 60.0)           # starting value (px, off the projected jaw axis)
        self.declare_parameter('slip_area_frac', 0.4)            # starting value
        self.declare_parameter('tick_rate', 50.0)                # Hz
        self.declare_parameter('state_pub_rate', 2.0)            # Hz

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base_frame, self.tcp_frame, self.camera_frame = gp('base_frame'), gp('tcp_frame'), gp('camera_frame')
        self.approach_axis, self.closing_axis = gp('approach_axis'), gp('closing_axis')
        self.grasp_offset = float(gp('grasp_offset'))
        held_axis_tcp(self.approach_axis, self.closing_axis)  # validate the axes early
        self.toggle_timeout = float(gp('toggle_timeout'))

        self.sm = GripperStateMachine(gp('initial_state'), gp('close_time'), gp('open_time'))
        self.checker = GraspChecker(gp('verify_window'), gp('hold_tol'), gp('hold_spread_tol'),
                                    gp('pixel_tol'), gp('min_hold_area_px'), gp('min_samples'),
                                    gp('min_good_fraction'), gp('depth_valid_min_fraction'),
                                    max_tilt_deg=gp('jaw_max_tilt_deg'),
                                    pixel_spread_tol=gp('verify_pixel_spread_tol'),
                                    rocket_length=gp('rocket_length'))
        self.slip = SlipWatch(gp('slip_tol'), gp('slip_time'), gp('lost_time'),
                              gp('slip_pixel_tol'), gp('slip_area_frac'))

        self.mode = 'INIT'
        self.K = None
        self._inflight = {}            # toggle id -> (future, time sent)
        self._last_published = None
        self._slip_active = False
        self._depth_valid = False      # depth_valid of the latest measurement (gates the 3D slip check)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.state_pub = self.create_publisher(String, topics.GRIPPER_STATE, 10)
        self.toggle_cli = self.create_client(Trigger, topics.TOGGLE_GRIPPER)
        self.create_service(Trigger, topics.GRIPPER_OPEN, lambda req, res: self._on_request('open', res))
        self.create_service(Trigger, topics.GRIPPER_CLOSE, lambda req, res: self._on_request('close', res))
        self.create_subscription(CatcherMode, topics.MODE, self._on_mode, MODE_QOS)
        self.create_subscription(RocketState, topics.ROCKET_STATE, self._on_rocket_state, 10)
        self.create_subscription(RocketMeasurement, topics.MEASUREMENT, self._on_measurement, 10)
        self.create_subscription(CameraInfo, topics.COLOR_INFO, self._on_camera_info, 1)
        self.create_timer(1.0 / float(gp('tick_rate')), self._tick)
        self.create_timer(1.0 / float(gp('state_pub_rate')), lambda: self._publish(force=True))

        if self.sm.state == 'unknown':
            self.get_logger().warn('initial_state is unknown: the first open request toggles and ASSUMES open')
        self.get_logger().info(f'gripper_manager up, state={self.sm.state}')
        self._publish(force=True)

    # ------------------------------------------------------------------ helpers
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish(self, force=False):
        if force or self.sm.state != self._last_published:
            if self.sm.state != self._last_published:
                self.get_logger().info(f'gripper: {self._last_published} -> {self.sm.state}')
            self._last_published = self.sm.state
            self.state_pub.publish(String(data=self.sm.state))

    # ------------------------------------------------------------------ services
    def _on_request(self, kind, response):
        t = self._now()
        was_unknown = self.sm.state == 'unknown'
        needs_toggle, ok, msg = self.sm.handle_request(kind, t)
        if needs_toggle:
            if was_unknown:
                self.get_logger().warn('gripper state unknown: toggling and assuming it ends OPEN')
            if not self._send_toggle(self.sm.last_toggle_id, t):
                ok, msg = False, f'{topics.TOGGLE_GRIPPER} not available'
        elif not ok:
            self.get_logger().warn(f'{kind} refused: {msg}')
        response.success, response.message = ok, msg
        self._publish()
        return response

    def _send_toggle(self, toggle_id, t):
        """Fire-and-forget toggle. Returns False (after rolling back) if the service is not up."""
        if not self.toggle_cli.service_is_ready():
            self.get_logger().error(f'{topics.TOGGLE_GRIPPER} service not available, gripper not toggled')
            self.sm.on_toggle_result(False, t, toggle_id)
            return False
        future = self.toggle_cli.call_async(Trigger.Request())
        self._inflight[toggle_id] = (future, t)
        future.add_done_callback(lambda f, tid=toggle_id: self._on_toggle_done(tid, f))
        return True

    def _on_toggle_done(self, toggle_id, future):
        if self._inflight.pop(toggle_id, None) is None:
            return                                   # already timed out
        try:
            res = future.result()
        except Exception as e:  # noqa: BLE001  (any failure of the call counts as a failed toggle)
            res, err = None, str(e)
        else:
            err = 'no response' if res is None else res.message
        ok = res is not None and res.success
        if not ok:
            self.get_logger().error(f'toggle_gripper failed ({err}): rolling back the gripper state')
        if self.sm.on_toggle_result(ok, self._now(), toggle_id):
            self._publish()

    # ------------------------------------------------------------------ subscriptions
    def _on_mode(self, msg):
        if msg.state == self.mode:
            return
        self.mode = msg.state
        if self.mode != 'VERIFY' and self.checker.running:
            self.checker.cancel()
            self.get_logger().info('grasp check cancelled (left VERIFY)')

    def _on_camera_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def _on_rocket_state(self, msg):
        if not (self.checker.running or self._slip_active):
            return
        t = self._now()
        p_tcp = None
        if msg.valid:
            g_base_tcp = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
            if g_base_tcp is not None:
                # The estimator predicts prediction_horizon ahead (latency compensation); TF is "now",
                # so step the rocket back to now before comparing: p_now ~ p - v * tau.
                p_now = point_to_np(msg.position) - vec3_to_np(msg.velocity) * msg.prediction_horizon
                p_tcp = to_tcp(g_base_tcp, p_now)        # p_tcp = g_base_tcp^-1 p_base
        self.checker.add_state(t, p_tcp)
        if self._slip_active and p_tcp is not None:
            # 3D drift only counts while the detector has real depth; otherwise the position is a guess
            self.slip.update_position(t, p_tcp, depth_valid=self._depth_valid)

    def _on_measurement(self, msg):
        t = self._now()
        # With the rocket in the jaws it is closer than camera_min_depth. Once the detector's last good
        # depth is older than fallback_max_age it publishes the blob as detected=false (status 'no_depth')
        # but still fills pixel_u/v and blob_area_px. For the 2D grasp check and the slip watch the blob
        # is what matters, so count it as seen; otherwise HOLD always ends in a false 'slipped'.
        seen = bool(msg.detected) or msg.blob_area_px > 0.0
        self.checker.add_measurement(t, seen, msg.detected and msg.depth_valid,
                                     msg.pixel_u, msg.pixel_v, msg.blob_area_px)
        self._depth_valid = bool(msg.detected and msg.depth_valid)
        if self._slip_active and seen:
            if msg.blob_area_px > 0.0:
                # image-plane slip check (in charge when depth is not valid)
                self.slip.update_pixel(t, msg.pixel_u, msg.pixel_v, msg.blob_area_px, self._depth_valid)
            else:
                self.slip.update_seen(t)

    # ------------------------------------------------------------------ periodic
    def _tick(self):
        t = self._now()
        # 1) toggles that never answered count as failed
        for tid, (future, t_sent) in list(self._inflight.items()):
            if t - t_sent > self.toggle_timeout:
                del self._inflight[tid]
                future.cancel()
                self.get_logger().error(f'toggle_gripper: no answer in {self.toggle_timeout} s, '
                                        'rolling back (the jaws may have moved anyway)')
                self.sm.on_toggle_result(False, t, tid)

        # 2) timed motion: closing -> closed, opening -> open
        self.sm.tick(t)

        # 3) grasp check: starts automatically in VERIFY once the jaws are closed
        if self.mode == 'VERIFY' and self.sm.state == 'closed' and not self.checker.running:
            self._start_check(t)
        result = self.checker.update(t)
        if result is not None and self.sm.state == 'closed':
            self.sm.set_grasp_result(result.result)
            log = self.get_logger().info if result.result == 'holding' else self.get_logger().warn
            log(f'grasp check ({result.method}, {result.samples} samples): {result.result} '
                f'error={result.error:.3f} spread={result.spread:.3f} {result.reason}')
            if result.result == 'holding':
                # the slip watch keeps checking against the same jaw region (+ the grasp-time blob area)
                self.slip.start(t, result.held_p_tcp, result.held_uv, result.held_area, result.region)

        # 4) slip / yank watch while braking or holding
        active = self.mode in ('BRAKE', 'HOLD') and self.sm.state == 'holding'
        if active and not self._slip_active:
            self.slip.resume(t)
        self._slip_active = active
        if active and self.slip.check(t):
            self.sm.set_grasp_result('slipped')
            self._slip_active = False
            self.get_logger().warn(f'rocket slipped: {self.slip.reason}')

        self._publish()

    def _start_check(self, t):
        g_base_tcp = lookup_g(self.tf_buffer, self.base_frame, self.tcp_frame)
        if g_base_tcp is None:
            return                                   # try again next tick
        # held rocket axis n in the tcp frame (nose up in base_link) and the planned centroid c = -grasp_offset n
        n_tcp = held_axis_tcp(self.approach_axis, self.closing_axis, g_base_tcp[:3, :3])
        c_tcp = -self.grasp_offset * n_tcp
        g_cam_tcp = lookup_g(self.tf_buffer, self.camera_frame, self.tcp_frame)
        if g_cam_tcp is None or self.K is None:
            self.get_logger().warn('no camera_info / camera TF: the 2D fallback check is unavailable')
        self.checker.start(t, c_tcp, g_cam_tcp, self.K, axis_tcp=n_tcp)
        self.get_logger().info('grasp check started')


def main(args=None):
    rclpy.init(args=args)
    node = GripperManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
