"""fake_rocket node (test tool): publishes a synthetic rocket so the pipeline runs without a camera.

  output = 'state'        RocketState on topics.ROCKET_STATE at rate_hz with the true velocity / acceleration /
                          axis / tilt rate, valid = true  (replaces detector + estimator: tests grasp_reference,
                          readiness and the controller).
  output = 'measurement'  RocketMeasurement on topics.MEASUREMENT at camera_fps with Gaussian noise, axis noise,
                          random dropouts and an image-time latency (replaces the detector: tests the estimator).
All logic is in fake_rocket_core.FakeRocket; see its docstring for the patterns.
"""
import numpy as np
import rclpy
from rclpy.node import Node

from catcher_interfaces.msg import RocketMeasurement, RocketState
from rocket_catcher import topics
from rocket_catcher.fake_rocket_core import FakeRocket, noisy_measurement
from rocket_catcher.ros_utils import np_to_point, np_to_vec3, sec_to_stamp


class FakeRocketNode(Node):
    def __init__(self):
        super().__init__('fake_rocket')
        # Shared (robot.yaml)
        self.declare_parameter('base_frame', topics.BASE_FRAME)
        self.declare_parameter('camera_fps', 30)
        # Own (config/fake_rocket.yaml)
        self.declare_parameter('pattern', 'static')            # static | line | circle | pendulum | jerky
        self.declare_parameter('center', [0.0, 0.55, 0.45])    # starting value (m), placeholder: in front of the arm
        self.declare_parameter('amplitude', 0.10)              # starting value (m)
        self.declare_parameter('period', 4.0)                  # starting value (s)
        self.declare_parameter('seed', 0)
        self.declare_parameter('output', 'state')              # state | measurement
        self.declare_parameter('rate_hz', 100.0)               # RocketState rate
        self.declare_parameter('line_direction', [1.0, 0.0, 0.0])
        self.declare_parameter('pendulum_length', 0.6)         # starting value (m)
        self.declare_parameter('precession_period', 20.0)      # starting value (s)
        self.declare_parameter('jerk_interval', 3.0)           # starting value (s) mean time between quick moves
        self.declare_parameter('jerk_duration', 0.25)          # starting value (s) each way
        self.declare_parameter('jerk_hold', 0.3)               # starting value (s)
        self.declare_parameter('tilt_amplitude', 0.10)         # starting value (rad) axis wobble in 'jerky'
        self.declare_parameter('noise_std', 0.003)             # starting value (m) measurement position noise
        self.declare_parameter('axis_noise_std', 0.02)         # starting value (rad-ish) measurement axis noise
        self.declare_parameter('dropout_prob', 0.05)           # starting value, share of frames with no detection
        self.declare_parameter('measurement_latency', 0.03)    # starting value (s) image stamp = now - latency

        gp = self.get_parameter
        self.base_frame = gp('base_frame').value
        self.output = gp('output').value
        self.noise_std = float(gp('noise_std').value)
        self.axis_noise_std = float(gp('axis_noise_std').value)
        self.dropout_prob = float(gp('dropout_prob').value)
        self.latency = float(gp('measurement_latency').value)
        seed = int(gp('seed').value)
        self.rng = np.random.default_rng(seed + 1)
        self.rocket = FakeRocket(
            pattern=gp('pattern').value, center=list(gp('center').value),
            amplitude=float(gp('amplitude').value), period=float(gp('period').value), seed=seed,
            line_direction=list(gp('line_direction').value), pendulum_length=float(gp('pendulum_length').value),
            precession_period=float(gp('precession_period').value),
            jerk_interval=float(gp('jerk_interval').value), jerk_duration=float(gp('jerk_duration').value),
            jerk_hold=float(gp('jerk_hold').value), tilt_amplitude=float(gp('tilt_amplitude').value))
        self.t0 = self.now_sec()

        if self.output == 'state':
            self.pub = self.create_publisher(RocketState, topics.ROCKET_STATE, 10)
            self.timer = self.create_timer(1.0 / float(gp('rate_hz').value), self.publish_state)
            topic = topics.ROCKET_STATE
        elif self.output == 'measurement':
            self.pub = self.create_publisher(RocketMeasurement, topics.MEASUREMENT, 10)
            self.timer = self.create_timer(1.0 / float(gp('camera_fps').value), self.publish_measurement)
            topic = topics.MEASUREMENT
        else:
            raise ValueError(f"output must be 'state' or 'measurement' (got {self.output!r})")
        self.get_logger().info(f"fake rocket '{self.rocket.pattern}' -> {topic}")

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_state(self):
        now = self.now_sec()
        s = self.rocket.state(now - self.t0)
        msg = RocketState()
        msg.header.stamp = sec_to_stamp(now)
        msg.header.frame_id = self.base_frame
        msg.valid = True
        msg.position = np_to_point(s['position'])
        msg.velocity = np_to_vec3(s['velocity'])
        msg.acceleration = np_to_vec3(s['acceleration'])
        msg.axis = np_to_vec3(s['axis'])
        msg.angular_velocity = np_to_vec3(s['angular_velocity'])
        msg.fit_residual = 0.0
        msg.measurement_age = 0.0
        msg.detection_rate = 1.0
        msg.prediction_horizon = 0.0
        self.pub.publish(msg)

    def publish_measurement(self):
        t_image = self.now_sec() - self.latency
        s = self.rocket.state(t_image - self.t0)
        m = noisy_measurement(s, self.rng, self.noise_std, self.axis_noise_std, self.dropout_prob)
        msg = RocketMeasurement()
        msg.header.stamp = sec_to_stamp(t_image)
        msg.header.frame_id = self.base_frame
        msg.detected = bool(m['detected'])
        msg.position = np_to_point(m['position'])
        msg.axis = np_to_vec3(m['axis'])
        msg.depth_valid = bool(m['depth_valid'])
        if m['detected']:
            msg.blob_area_px = 1500.0      # plausible values; no image behind them
            msg.valid_depth_fraction = 1.0
            msg.elongation = 5.0
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeRocketNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
