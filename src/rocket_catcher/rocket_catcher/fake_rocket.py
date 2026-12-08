# New for v4 (no lab equivalent). Publishes a synthetic rocket on the same topics as
# process_pointcloud.py, for arm tests without a camera:
#   ros2 launch rocket_catcher bringup.launch.py use_fake_rocket:=true
#   ros2 run rocket_catcher fake_rocket --ros-args -p pattern:=sway
# Patterns (perception_core.fake_rocket_position): still, sway, circle. The positions are the rocket
# centroid in base_link; /rocket_top is centroid + rocket_length / 2 straight up; the axis is straight up.
# The center is a PLACEHOLDER: pick a point in front of the arm inside main.py's workspace box.
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, Vector3Stamped
from rcl_interfaces.msg import SetParametersResult

from rocket_catcher import perception_core as pcore


class FakeRocket(Node):
    def __init__(self):
        super().__init__('fake_rocket')
        self.pattern = self.declare_parameter('pattern', 'still').value
        self.center = list(self.declare_parameter('center', [0.0, 0.55, 0.40]).value)   # PLACEHOLDER, base_link
        self.amplitude = float(self.declare_parameter('amplitude', 0.08).value)        # m
        self.period = float(self.declare_parameter('period', 6.0).value)               # s
        self.rate = float(self.declare_parameter('rate', 15.0).value)                  # Hz, ~ the real cloud rate
        self.noise = float(self.declare_parameter('noise', 0.002).value)               # m, per axis
        self.rocket_length = float(self.declare_parameter('rocket_length', 0.165).value)
        self.publish_axis = bool(self.declare_parameter('publish_axis', True).value)
        if self.pattern not in pcore.FAKE_PATTERNS:
            raise ValueError(f'pattern must be one of {pcore.FAKE_PATTERNS}')
        self.add_on_set_parameters_callback(self._on_parameter_update)

        self.pose_pub = self.create_publisher(PointStamped, '/rocket_pose', 1)
        self.top_pub = self.create_publisher(PointStamped, '/rocket_top', 1)
        self.axis_pub = self.create_publisher(Vector3Stamped, '/rocket_axis', 1)
        self.rng = np.random.default_rng(0)
        self.t0 = self.get_clock().now()
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f'fake rocket: {self.pattern} around {self.center}')

    def tick(self):
        now = self.get_clock().now()
        t = (now - self.t0).nanoseconds * 1e-9
        c = pcore.fake_rocket_position(self.pattern, t, self.center, self.amplitude, self.period)
        c = c + self.rng.normal(0.0, self.noise, 3)
        stamp = now.to_msg()
        if self.publish_axis:
            axis = Vector3Stamped()
            axis.header.stamp = stamp
            axis.header.frame_id = 'base_link'
            axis.vector.z = 1.0
            self.axis_pub.publish(axis)
        for pub, p in ((self.top_pub, c + np.array([0.0, 0.0, self.rocket_length / 2])), (self.pose_pub, c)):
            msg = PointStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = 'base_link'
            msg.point.x, msg.point.y, msg.point.z = (float(v) for v in p)
            pub.publish(msg)

    def _on_parameter_update(self, params):
        for p in params:
            if p.name == 'pattern':
                if p.value not in pcore.FAKE_PATTERNS:
                    return SetParametersResult(successful=False, reason=f'pattern must be one of {pcore.FAKE_PATTERNS}')
                self.pattern = p.value
            elif p.name == 'center':
                self.center = list(p.value)
            elif p.name in ('amplitude', 'period', 'noise'):
                setattr(self, p.name, float(p.value))
        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = FakeRocket()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
