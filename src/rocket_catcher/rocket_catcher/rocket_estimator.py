"""rocket_estimator node (module 3): RocketMeasurement -> latency-compensated RocketState.

Thin ROS wrapper around estimator_core.RocketEstimator (all the math and its explanation live there):
  * sub  topics.MEASUREMENT   (catcher_interfaces/RocketMeasurement): fed to the core with the IMAGE
         time (header.stamp), so camera/processing delay does not distort velocities.
  * pub  topics.ROCKET_STATE  (catcher_interfaces/RocketState) at rate_hz (100 Hz). header.stamp =
         now + prediction_horizon, i.e. the time the predicted state is FOR; frame_id = base_link.
  * sub  topics.MODE          (catcher_interfaces/CatcherMode, MODE_QOS; only if use_mode): passed to
         the core, which fits constant velocity only in constant_velocity_modes (default CLAMP).
  * pub  topics.DEBUG_MARKERS (visualization_msgs/MarkerArray, namespace 'estimator') at
         marker_rate_hz (10 Hz): measured point (red), predicted point (green, orange if invalid),
         velocity arrow (blue, displacement over VEL_ARROW_SEC), rocket axis arrow (yellow).
"""
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from catcher_interfaces.msg import CatcherMode, RocketMeasurement, RocketState
from rocket_catcher import topics
from rocket_catcher.estimator_core import EstimatorParams, RocketEstimator
from rocket_catcher.ros_utils import (MODE_QOS, np_to_point, np_to_vec3, point_to_np, sec_to_stamp,
                                      stamp_to_sec, vec3_to_np)

VEL_ARROW_SEC = 0.25   # the velocity arrow shows where the rocket goes in this long (drawing only)


class RocketEstimatorNode(Node):
    def __init__(self):
        super().__init__('rocket_estimator')

        # --- node params (config/rocket_estimator.yaml)
        self.declare_parameter('rate_hz', 100.0)          # starting value
        self.declare_parameter('publish_markers', True)
        self.declare_parameter('marker_rate_hz', 10.0)    # starting value
        # --- core params; defaults = EstimatorParams defaults = rocket_estimator.yaml
        d = EstimatorParams()
        self.declare_parameter('window_sec', d.window_sec)                  # starting value
        self.declare_parameter('min_points', d.min_points)                  # starting value
        self.declare_parameter('accel_min_points', d.accel_min_points)      # starting value
        self.declare_parameter('accel_min_span', d.accel_min_span)          # starting value
        self.declare_parameter('vel_min_span', d.vel_min_span)              # starting value
        self.declare_parameter('max_condition', d.max_condition)            # starting value
        self.declare_parameter('accel_min_t', d.accel_min_t)                # starting value
        self.declare_parameter('no_depth_weight', d.no_depth_weight)        # starting value
        self.declare_parameter('max_accel', d.max_accel)                    # starting value
        self.declare_parameter('gate_min', d.gate_min)                      # starting value
        self.declare_parameter('gate_k', d.gate_k)                          # starting value
        self.declare_parameter('gate_max_rejections', d.gate_max_rejections)  # starting value
        self.declare_parameter('detection_window', d.detection_window)      # starting value
        self.declare_parameter('max_extrapolation', d.max_extrapolation)    # starting value
        self.declare_parameter('lost_timeout', d.lost_timeout)              # starting value
        self.declare_parameter('reset_after', d.reset_after)                # starting value
        self.declare_parameter('constant_velocity_modes', list(d.constant_velocity_modes))  # starting value
        self.declare_parameter('use_mode', True)          # subscribe to /catcher/mode (optional)
        # --- shared params (robot.yaml), same defaults
        self.declare_parameter('latency_tau', 0.08)       # starting value (PLACEHOLDER in robot.yaml)
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('rocket_length', 0.15)     # only for drawing the axis arrow

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        params = EstimatorParams(
            window_sec=float(gp('window_sec')),
            min_points=int(gp('min_points')),
            accel_min_points=int(gp('accel_min_points')),
            accel_min_span=float(gp('accel_min_span')),
            vel_min_span=float(gp('vel_min_span')),
            max_condition=float(gp('max_condition')),
            accel_min_t=float(gp('accel_min_t')),
            no_depth_weight=float(gp('no_depth_weight')),
            max_accel=float(gp('max_accel')),
            gate_min=float(gp('gate_min')),
            gate_k=float(gp('gate_k')),
            gate_max_rejections=int(gp('gate_max_rejections')),
            detection_window=float(gp('detection_window')),
            latency_tau=float(gp('latency_tau')),
            max_extrapolation=float(gp('max_extrapolation')),
            lost_timeout=float(gp('lost_timeout')),
            reset_after=float(gp('reset_after')),
            constant_velocity_modes=tuple(str(m) for m in gp('constant_velocity_modes')),
        )
        self.core = RocketEstimator(params)
        self.base_frame = gp('base_frame')
        self.rocket_length = float(gp('rocket_length'))
        self._was_valid = None
        self._last_state = None

        self.sub = self.create_subscription(RocketMeasurement, topics.MEASUREMENT, self.on_measurement, 10)
        if gp('use_mode'):
            self.mode_sub = self.create_subscription(CatcherMode, topics.MODE, self.on_mode, MODE_QOS)
        self.pub = self.create_publisher(RocketState, topics.ROCKET_STATE, 10)
        self.timer = self.create_timer(1.0 / float(gp('rate_hz')), self.on_timer)
        self.marker_pub = None
        if gp('publish_markers'):
            self.marker_pub = self.create_publisher(MarkerArray, topics.DEBUG_MARKERS, 10)
            self.marker_timer = self.create_timer(1.0 / float(gp('marker_rate_hz')), self.on_marker_timer)
        self.get_logger().info(f'rocket_estimator up: window {params.window_sec} s, tau {params.latency_tau} s')

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_mode(self, msg):
        self.core.set_mode(msg.state)

    def on_measurement(self, msg):
        self.core.add_measurement(stamp_to_sec(msg.header.stamp), bool(msg.detected),
                                  point_to_np(msg.position), vec3_to_np(msg.axis), bool(msg.depth_valid))

    def on_timer(self):
        s = self.core.state(self.now_sec())
        self._last_state = s
        out = RocketState()
        out.header.stamp = sec_to_stamp(s.stamp)          # = now + prediction_horizon
        out.header.frame_id = self.base_frame
        out.valid = bool(s.valid)
        out.position = np_to_point(s.position)
        out.velocity = np_to_vec3(s.velocity)
        out.acceleration = np_to_vec3(s.acceleration)
        out.axis = np_to_vec3(s.axis)
        out.angular_velocity = np_to_vec3(s.angular_velocity)
        out.fit_residual = float(s.fit_residual)
        out.measurement_age = float(s.measurement_age)
        out.detection_rate = float(s.detection_rate)
        out.prediction_horizon = float(s.prediction_horizon)
        self.pub.publish(out)

        if s.valid != self._was_valid:                     # log state changes only
            if s.valid:
                self.get_logger().info(f'rocket tracked ({s.n_points} pts, residual {s.fit_residual * 1000:.1f} mm)')
            else:
                self.get_logger().warn(f'rocket not tracked (age {s.measurement_age:.2f} s, {s.n_points} pts)')
            self._was_valid = s.valid

    # ------------------------------------------------------------------ debug markers
    def _marker(self, mid, mtype, color, stamp):
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = self.base_frame
        m.ns = 'estimator'
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=1.0)
        m.lifetime = Duration(sec=0, nanosec=500_000_000)  # vanish if we stop publishing
        return m

    def _arrow(self, mid, start, end, color, stamp):
        m = self._marker(mid, Marker.ARROW, color, stamp)
        m.points = [np_to_point(start), np_to_point(end)]
        m.scale.x, m.scale.y, m.scale.z = 0.008, 0.016, 0.02   # shaft dia, head dia, head length
        return m

    def on_marker_timer(self):
        s = self._last_state
        if s is None or s.n_points == 0:
            return
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        if s.measured_position is not None:
            m = self._marker(0, Marker.SPHERE, (1.0, 0.1, 0.1), stamp)
            m.pose.position = np_to_point(s.measured_position)
            m.scale.x = m.scale.y = m.scale.z = 0.03
            arr.markers.append(m)
        m = self._marker(1, Marker.SPHERE, (0.1, 0.9, 0.1) if s.valid else (1.0, 0.6, 0.0), stamp)
        m.pose.position = np_to_point(s.position)
        m.scale.x = m.scale.y = m.scale.z = 0.03
        arr.markers.append(m)
        arr.markers.append(self._arrow(2, s.position, s.position + VEL_ARROW_SEC * s.velocity,
                                       (0.2, 0.4, 1.0), stamp))
        half = 0.5 * self.rocket_length * s.axis
        arr.markers.append(self._arrow(3, s.position - half, s.position + half, (1.0, 0.9, 0.1), stamp))
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = RocketEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
