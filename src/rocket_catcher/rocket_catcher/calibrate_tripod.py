"""calibrate_tripod: finds where the tripod camera is, by itself, every session (started by bringup
with tripod:=true). No tape measure, no poses to type in.

How: the wrist camera already gives the rocket in base_link (/rocket_pose, through forward kinematics and
the lab 7 camera mount). The tripod's own perception node gives the same rocket in the tripod camera frame
(/tripod/rocket_pose). While both see it, each tripod point is paired with the wrist track at the same
stamp, and tripod.robust_fit finds the tripod pose. So: start bringup and `main` as usual and move the
rocket around for a few seconds (left-right AND up-down) where both cameras see it. The log prints
"TRIPOD CALIBRATED" with the error.

Once calibrated:
  * /tripod/rocket_pose_base = the tripod's rocket point in base_link (what main.py uses), only while the
    calibration is good;
  * a static TF base_link -> tripod_link (or -> the tripod's cloud frame if tripod_link is not in TF), for RViz;
  * ~/rocket_profiles/tripod_extrinsics.yaml, a record of the fit.
It keeps checking new pairs: if the median error goes over check_max (the tripod was bumped), it stops
publishing tripod points and calibrates again from fresh pairs.
"""
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PointStamped, TransformStamped
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from rocket_catcher.kinematics import quat_to_rot
from rocket_catcher import tripod as tp


class TripodCalibrator(Node):
    def __init__(self):
        super().__init__('calibrate_tripod')
        self.wrist_topic = self.declare_parameter('wrist_topic', '/rocket_pose').value
        self.tripod_topic = self.declare_parameter('tripod_topic', '/tripod/rocket_pose').value
        self.out_topic = self.declare_parameter('output_topic', '/tripod/rocket_pose_base').value
        self.tripod_frame = self.declare_parameter('tripod_frame', 'tripod_link').value
        self.save_file = os.path.expanduser(self.declare_parameter(
            'save_file', '~/rocket_profiles/tripod_extrinsics.yaml').value)
        self.params = tp.CalibParams(
            min_pairs=int(self.declare_parameter('min_pairs', 60).value),
            min_spread=float(self.declare_parameter('min_spread', 0.05).value),
            rms_max=float(self.declare_parameter('rms_max', 0.02).value),
            check_max=float(self.declare_parameter('check_max', 0.03).value))
        self.max_pairs = int(self.declare_parameter('max_pairs', 400).value)

        self.wrist_t, self.wrist_p = [], []       # recent wrist track (base_link)
        self.pairs_t, self.pairs_b = [], []       # tripod frame point, wrist point at the same stamp
        self.pending = []                         # tripod (t, p) waiting for the wrist track to pass t
        self.calib = None                         # accepted tp.CalibResult
        self.last_result = None
        self.cloud_frame = ''
        self.last_try = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = StaticTransformBroadcaster(self)
        self.create_subscription(PointStamped, self.wrist_topic, self.wrist_callback, 10)
        self.create_subscription(PointStamped, self.tripod_topic, self.tripod_callback, 10)
        self.out_pub = self.create_publisher(PointStamped, self.out_topic, 10)
        self.create_timer(2.0, self.report)
        self.get_logger().info('Tripod calibration: move the rocket around (left-right AND up-down) where both '
                               'cameras see it, until "TRIPOD CALIBRATED" shows up')

    @staticmethod
    def stamp(msg):
        return Time.from_msg(msg.header.stamp).nanoseconds * 1e-9

    def wrist_callback(self, msg):
        if msg.header.frame_id not in ('base_link', ''):
            return
        t = self.stamp(msg)
        if self.wrist_t and t <= self.wrist_t[-1]:
            return
        self.wrist_t.append(t)
        self.wrist_p.append(np.array([msg.point.x, msg.point.y, msg.point.z]))
        while self.wrist_t and self.wrist_t[0] < t - 2.0:
            self.wrist_t.pop(0)
            self.wrist_p.pop(0)
        self.pair_pending()

    def tripod_callback(self, msg):
        t = self.stamp(msg)
        p_t = np.array([msg.point.x, msg.point.y, msg.point.z])
        self.cloud_frame = msg.header.frame_id
        if self.calib is not None:
            out = PointStamped()
            out.header.stamp = msg.header.stamp
            out.header.frame_id = 'base_link'
            out.point.x, out.point.y, out.point.z = (float(v) for v in self.calib.R @ p_t + self.calib.t)
            self.out_pub.publish(out)

        self.pending.append((t, p_t))
        self.pair_pending()

    def pair_pending(self):
        """Pair each tripod point with the wrist track at its stamp, once the wrist track has reached it
        (the two cameras' messages arrive in any order)."""
        if not self.wrist_t:
            del self.pending[:-30]
            return
        t_last = self.wrist_t[-1]
        waiting = []
        for t, p_t in self.pending:
            if t > t_last:
                if t - t_last < 0.5:
                    waiting.append((t, p_t))
                continue
            p_b = tp.interpolate_track(self.wrist_t, self.wrist_p, t)
            if p_b is not None:
                self.add_pair(p_t, p_b)
        self.pending = waiting

    def add_pair(self, p_t, p_b):
        self.pairs_t.append(p_t)
        self.pairs_b.append(p_b)
        del self.pairs_t[:-self.max_pairs]
        del self.pairs_b[:-self.max_pairs]

        if self.calib is not None:
            ok, err = tp.still_valid(self.calib.R, self.calib.t, np.array(self.pairs_t), np.array(self.pairs_b),
                                     self.params)
            if not ok:
                self.get_logger().error(f'Tripod calibration lost: the last points are {100 * err:.1f} cm off '
                                        '(tripod moved?). Tripod off until it re-calibrates: move the rocket around')
                self.calib = None
                keep = self.params.check_window                 # the new pairs are from the new tripod pose
                self.pairs_t, self.pairs_b = self.pairs_t[-keep:], self.pairs_b[-keep:]
            return
        now = time.monotonic()
        if now - self.last_try > 0.5:                          # a fit every 0.5 s at most
            self.last_try = now
            self.try_fit()

    def try_fit(self):
        res = tp.robust_fit(np.array(self.pairs_t), np.array(self.pairs_b), self.params)
        self.last_result = res
        if not res.ok:
            return
        self.calib = res
        self.get_logger().info(f'TRIPOD CALIBRATED: {res.reason}, tripod camera at '
                               f'({res.t[0]:.2f}, {res.t[1]:.2f}, {res.t[2]:.2f}) m in base_link')
        self.publish_tf(res)
        self.save(res)

    def publish_tf(self, res):
        """base_link -> tripod_link, so RViz shows the tripod camera's frames under the robot."""
        g_b_cloud = np.eye(4)
        g_b_cloud[:3, :3], g_b_cloud[:3, 3] = res.R, res.t
        child, g = self.cloud_frame, g_b_cloud
        try:
            tf = self.tf_buffer.lookup_transform(self.tripod_frame, self.cloud_frame, Time())
            r, q = tf.transform.translation, tf.transform.rotation
            g_link_cloud = np.eye(4)
            g_link_cloud[:3, :3] = quat_to_rot(q.x, q.y, q.z, q.w)
            g_link_cloud[:3, 3] = [r.x, r.y, r.z]
            child, g = self.tripod_frame, g_b_cloud @ np.linalg.inv(g_link_cloud)
        except TransformException:
            self.get_logger().warn(f'{self.tripod_frame} -> {self.cloud_frame} not in TF: publishing base_link -> '
                                   f'{self.cloud_frame} instead (only RViz uses it)')
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.child_frame_id = child
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (
            float(v) for v in g[:3, 3])
        (msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z,
         msg.transform.rotation.w) = (float(v) for v in tp.rot_to_quat_xyzw(g[:3, :3]))
        self.tf_broadcaster.sendTransform(msg)

    def save(self, res):
        try:
            os.makedirs(os.path.dirname(self.save_file), exist_ok=True)
            with open(self.save_file, 'w') as f:
                f.write(f'# calibrate_tripod {time.strftime("%Y-%m-%d %H:%M:%S")}: p_base = R p_{self.cloud_frame} + t\n')
                f.write(f'rms_m: {res.rms:.4f}\nn_pairs: {res.n_used}\n')
                f.write(f't: [{", ".join(f"{v:.4f}" for v in res.t)}]\n')
                f.write('R:\n' + ''.join(f'  - [{", ".join(f"{v:.5f}" for v in row)}]\n' for row in res.R))
        except OSError as e:
            self.get_logger().warn(f'Could not save {self.save_file}: {e}')

    def report(self):
        if self.calib is not None:
            return
        res = self.last_result
        if res is None:
            self.get_logger().info(f'Tripod not calibrated yet: {len(self.pairs_t)} pairs (needs both cameras to '
                                   'see the rocket at the same time)')
        else:
            self.get_logger().info(f'Tripod not calibrated yet: {res.reason}')


def main(args=None):
    rclpy.init(args=args)
    node = TripodCalibrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
