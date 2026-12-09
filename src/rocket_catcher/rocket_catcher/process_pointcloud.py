# Adapted from lab5/src/perception/perception/process_pointcloud.py (RealSensePCSubscriber).
# Kept from the lab: the subscription to /camera/camera/depth/color/points, the TF lookup from
# msg.header.frame_id to base_link, the per-point HSV read from the cloud's packed 'rgb' field
# (point_colors_hsv), the PointStamped publisher stamped with the cloud header, the filter-plane
# markers, and the live parameter updates (_on_parameter_update).
# Changed for the rocket (the math lives in perception_core.py, tested without ROS):
#   * cube / tape detection -> rocket: HSV range with hue wrap-around (rocket_h_min > rocket_h_max
#     wraps through 0 for red), a full workspace box, a minimum point count, a robust cluster,
#     centroid + optional PCA axis, and a push-back of the visible surface onto the body axis;
#   * only the color inliers are transformed to base_link (numpy R p + t with the same TF) instead of
#     do_transform_cloud on the whole cloud (~400k points per frame), for speed;
#   * the TF is looked up at the cloud stamp (tf_at_stamp), because the camera moves with the arm while it
#     tracks. The TF listener runs on its own thread (as in main): on the node's executor it waited behind
#     this ~50 ms callback, the lookup at the stamp failed and the old fallback to the latest TF put the
#     rocket where the camera was at another time, so a still rocket seemed to move with the arm and the arm
#     chased its own motion (lab Dec 8, 10:50 PM). Now a frame whose TF at the stamp is missing is dropped
#     (set tf_at_stamp false to get exactly the lab's Time() lookup);
#   * outputs: /rocket_pose (centroid), /rocket_top (top end), /rocket_axis (PCA axis, only when the
#     cloud is elongated), /rocket_points (inliers) and /rocket_markers + /filter_planes;
#   * tripod camera (bringup tripod:=true runs a second copy): cloud_topic picks the camera, topic_prefix
#     puts the outputs under /tripod/..., and target_frame:='' keeps everything in the camera's own frame
#     (no TF needed; calibrate_tripod moves it to base_link). In that frame the box min_*/max_* is in the
#     camera's optical axes (x right, y down, z forward) and /rocket_top and /rocket_axis are not meaningful
#     ("up" is base_link z): only the centroid /tripod/rocket_pose is used;
#   * debug_image:=true (on for the tripod) publishes <prefix>/detection_image, the camera picture with
#     every pixel in the HSV range tinted blue, the 3D points it picked as the rocket in green and the
#     rocket centre as a red circle with its distance, or "NO ROCKET: <reason>". Shows at a glance when it
#     takes a shirt or a hand for the rocket (view it in RViz with an Image display).
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.duration import Duration
from sensor_msgs.msg import PointCloud2, Image, CameraInfo
from geometry_msgs.msg import Point, PointStamped, Vector3Stamped
from std_msgs.msg import Header
import numpy as np
import sensor_msgs_py.point_cloud2 as pc2
from tf2_ros import Buffer, TransformListener, TransformException
from rclpy.time import Time
from rcl_interfaces.msg import SetParametersResult
from visualization_msgs.msg import Marker, MarkerArray

from rocket_catcher.kinematics import quat_to_rot
from rocket_catcher import perception_core as pcore

# Parameters that can be changed live with `ros2 param set /process_pointcloud <name> <value>`.
INT_PARAMS = ('rocket_h_min', 'rocket_h_max', 'rocket_s_min', 'rocket_v_min', 'rocket_min_points')
FLOAT_PARAMS = ('min_x', 'max_x', 'min_y', 'max_y', 'min_z', 'max_z', 'cluster_radius', 'pushback',
                'min_elongation')
BOOL_PARAMS = ('tf_at_stamp',)


class RealSensePCSubscriber(Node):
    def __init__(self):
        super().__init__('realsense_pc_subscriber')
        self.target_frame = self.declare_parameter('target_frame', 'base_link').value   # '' = the cloud's frame
        cloud_topic = self.declare_parameter('cloud_topic', '/camera/camera/depth/color/points').value
        prefix = self.declare_parameter('topic_prefix', '').value.rstrip('/')    # '/tripod' for the tripod camera

        # Workspace box in base_link where the rocket can be (lab 5 had max_y / min_z / max_z).
        # PLACEHOLDER values: set them from the real table layout, watch /filter_planes in RViz.
        self.min_x = float(self.declare_parameter('min_x', -0.80).value)
        self.max_x = float(self.declare_parameter('max_x', 0.80).value)
        self.min_y = float(self.declare_parameter('min_y', 0.10).value)
        self.max_y = float(self.declare_parameter('max_y', 1.00).value)
        self.min_z = float(self.declare_parameter('min_z', -0.15).value)
        self.max_z = float(self.declare_parameter('max_z', 1.00).value)

        # HSV range of the rocket (OpenCV: hue 0..179). Use `ros2 run rocket_catcher hsv_tuner`.
        # Defaults = placeholder orange; a config/rockets/<color>.yaml passed by the launch file overrides them.
        self.rocket_h_min = int(self.declare_parameter('rocket_h_min', 5).value)
        self.rocket_h_max = int(self.declare_parameter('rocket_h_max', 22).value)
        self.rocket_s_min = int(self.declare_parameter('rocket_s_min', 120).value)
        self.rocket_v_min = int(self.declare_parameter('rocket_v_min', 80).value)
        self.rocket_min_points = int(self.declare_parameter('rocket_min_points', 30).value)  # lab 5 tape_min_points

        # starting values (assumptions): rocket ~15 cm long, radius ~1.5 cm
        self.cluster_radius = float(self.declare_parameter('cluster_radius', 0.12).value)
        self.pushback = float(self.declare_parameter('pushback', 0.015).value)
        self.min_elongation = float(self.declare_parameter('min_elongation', 2.0).value)
        self.tf_at_stamp = bool(self.declare_parameter('tf_at_stamp', True).value)
        self.add_on_set_parameters_callback(self._on_parameter_update)

        self.debug_image = bool(self.declare_parameter('debug_image', False).value)
        image_topic = self.declare_parameter('image_topic', '/camera/camera/color/image_raw').value
        info_topic = self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info').value
        self.last_image = None          # latest color Image (debug_image)
        self.K = None                   # its 3x3 intrinsics
        self.last_debug = 0.0
        if self.debug_image:
            from cv_bridge import CvBridge
            self.bridge = CvBridge()
            self.create_subscription(Image, image_topic, self._on_image, 1)
            self.create_subscription(CameraInfo, info_topic, self._on_info, 1)
            self.debug_pub = self.create_publisher(Image, prefix + '/detection_image', 1)

        self.bounds_pub = self.create_publisher(MarkerArray, prefix + '/filter_planes', 1)

        self.tf_buffer = Buffer()
        # node None: tf2 makes its own node + thread (passing self would move this node to that thread)
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)
        self._tf_dropped = 0

        # Subscribers
        self.pc_sub = self.create_subscription(
            PointCloud2,
            cloud_topic,
            self.pointcloud_callback,
            1       # lab 5 had 10: slower than the camera, a queue of 10 adds up to 10 frames of lag
        )

        # Publishers
        self.rocket_pose_pub = self.create_publisher(PointStamped, prefix + '/rocket_pose', 1)
        self.rocket_top_pub = self.create_publisher(PointStamped, prefix + '/rocket_top', 1)
        self.rocket_axis_pub = self.create_publisher(Vector3Stamped, prefix + '/rocket_axis', 1)
        self.rocket_points_pub = self.create_publisher(PointCloud2, prefix + '/rocket_points', 1)
        self.marker_pub = self.create_publisher(MarkerArray, prefix + '/rocket_markers', 1)

        self.get_logger().info("Subscribed to PointCloud2 topic and marker publisher ready")

    def lookup(self, source_frame, stamp):
        """TF target <- source at the cloud stamp (short wait; raises if missing), or the latest one when
        tf_at_stamp is false (lab 5: Time())."""
        if self.tf_at_stamp:
            try:
                return self.tf_buffer.lookup_transform(self.target_frame, source_frame, Time.from_msg(stamp),
                                                       timeout=Duration(seconds=0.05))
            except TransformException:
                try:     # the newest TF is fine if it is within 40 ms of the stamp (< 1 cm at 0.25 m/s)
                    tf = self.tf_buffer.lookup_transform(self.target_frame, source_frame, Time())
                    dt = abs((Time.from_msg(tf.header.stamp) - Time.from_msg(stamp)).nanoseconds) * 1e-9
                    if dt <= 0.04:
                        return tf
                except TransformException:
                    pass
                self._tf_dropped += 1
                self.get_logger().warn(f'No TF at the cloud stamp: frame dropped ({self._tf_dropped} so far). '
                                       'Many of these: is the camera clock (stamp) far from the ROS clock?',
                                       throttle_duration_sec=2.0)
                raise
        return self.tf_buffer.lookup_transform(self.target_frame, source_frame, Time())

    def pointcloud_callback(self, msg: PointCloud2):
        source_frame = msg.header.frame_id
        g_base_cam = np.eye(4)
        if self.target_frame:
            try:
                tf = self.lookup(source_frame, msg.header.stamp)
            except TransformException as ex:
                self.get_logger().warn(f'Could not transform {source_frame} to {self.target_frame}: {ex}',
                                       throttle_duration_sec=2.0)
                return
            tr, rot = tf.transform.translation, tf.transform.rotation
            g_base_cam[:3, :3] = quat_to_rot(rot.x, rot.y, rot.z, rot.w)
            g_base_cam[:3, 3] = [tr.x, tr.y, tr.z]

        # everything we publish is in target_frame (base_link), or in the cloud's frame when target_frame is ''
        header = Header(stamp=msg.header.stamp, frame_id=self.target_frame or source_frame)
        self.publish_filter_planes(header)

        points_cam, hsv = self.points_and_colors(msg)
        if points_cam is None:
            self.get_logger().warn("The cloud has no 'rgb' field: is pointcloud.enable true and the color "
                                   "stream on?", throttle_duration_sec=5.0)
            return

        det = pcore.detect_rocket(
            points_cam, hsv, g_base_cam,
            (self.rocket_h_min, self.rocket_h_max, self.rocket_s_min, self.rocket_v_min),
            (self.min_x, self.min_y, self.min_z), (self.max_x, self.max_y, self.max_z),
            min_points=self.rocket_min_points, cluster_radius=self.cluster_radius,
            pushback=self.pushback, min_elongation=self.min_elongation)

        if self.debug_image:
            self.publish_debug_image(source_frame, det, g_base_cam)

        if not det.found:
            self.get_logger().info(f'No rocket: {det.reason}', throttle_duration_sec=2.0)
            self.rocket_points_pub.publish(pc2.create_cloud_xyz32(header, []))
            return

        self.rocket_points_pub.publish(pc2.create_cloud_xyz32(header, det.inliers.astype(np.float32).tolist()))

        # Axis first, then the poses: main.py pairs the axis with the pose that has the same stamp.
        if det.axis is not None:
            axis = Vector3Stamped()
            axis.header = header
            axis.vector.x, axis.vector.y, axis.vector.z = (float(v) for v in det.axis)
            self.rocket_axis_pub.publish(axis)

        for pub, p in ((self.rocket_top_pub, det.top), (self.rocket_pose_pub, det.centroid)):
            pose = PointStamped()
            pose.header = header
            pose.point.x, pose.point.y, pose.point.z = (float(v) for v in p)
            pub.publish(pose)

        self.publish_rocket_markers(header, det)

    def _on_image(self, msg):
        self.last_image = msg

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def publish_debug_image(self, cloud_frame, det, g_base_cam):
        """<prefix>/detection_image at most 10 times a second (see the header comment)."""
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_image is None or self.K is None or now - self.last_debug < 0.1:
            return
        self.last_debug = now
        import cv2
        img = self.bridge.imgmsg_to_cv2(self.last_image, 'bgr8').copy()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = pcore.hsv_mask(hsv, self.rocket_h_min, self.rocket_h_max, self.rocket_s_min, self.rocket_v_min)
        img[mask] = (0.4 * img[mask] + 0.6 * np.array([255, 80, 0])).astype(np.uint8)    # in the colour range: blue
        h, w = img.shape[:2]
        if det.found:
            # detection (target frame) -> cloud frame -> colour camera frame (depth and colour lenses are ~1.5 cm
            # apart; use the camera's own TF when it is there) -> pixels
            g_cloud = np.linalg.inv(g_base_cam)
            g_color_cloud = np.eye(4)
            try:
                tf = self.tf_buffer.lookup_transform(self.last_image.header.frame_id, cloud_frame, Time())
                tr, rot = tf.transform.translation, tf.transform.rotation
                g_color_cloud[:3, :3] = quat_to_rot(rot.x, rot.y, rot.z, rot.w)
                g_color_cloud[:3, 3] = [tr.x, tr.y, tr.z]
            except TransformException:
                pass
            g = g_color_cloud @ g_cloud
            uv, front = pcore.project_points(pcore.transform_points(det.inliers, g), self.K)
            for u, v in uv[front][::max(1, int(front.sum()) // 400)].astype(int):
                if 0 <= u < w and 0 <= v < h:
                    cv2.circle(img, (int(u), int(v)), 2, (0, 255, 0), -1)
            c = pcore.transform_points(np.asarray(det.centroid).reshape(1, 3), g)[0]
            cuv, cfront = pcore.project_points(c.reshape(1, 3), self.K)
            if cfront[0]:
                cu, cv_ = (int(x) for x in cuv[0])
                cv2.circle(img, (cu, cv_), 14, (0, 0, 255), 3)
            text = f'ROCKET {np.linalg.norm(c):.2f} m away, {det.n_inliers} points (blue = in colour range)'
            color = (0, 255, 0)
        else:
            text, color = f'NO ROCKET: {det.reason}', (0, 0, 255)
        cv2.putText(img, text[:90], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, text[:90], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        out = self.bridge.cv2_to_imgmsg(img, 'bgr8')
        out.header = self.last_image.header
        self.debug_pub.publish(out)

    def points_and_colors(self, msg):
        """(N, 3) finite xyz in the cloud frame and the matching (N, 3) HSV (lab 5 point_colors_hsv:
        the RealSense packs each point's color into one float field 'rgb')."""
        if 'rgb' not in [f.name for f in msg.fields]:
            return None, None
        pts = pc2.read_points(msg, field_names=('x', 'y', 'z', 'rgb'), skip_nans=False)
        valid = ~(np.isnan(pts['x']) | np.isnan(pts['y']) | np.isnan(pts['z']))
        xyz = np.column_stack((pts['x'][valid], pts['y'][valid], pts['z'][valid])).astype(np.float64)
        rgb = pcore.unpack_rgb(pts['rgb'][valid])
        return xyz, pcore.rgb_to_hsv(rgb)

    def publish_rocket_markers(self, header, det):
        markers = MarkerArray()
        for i, (p, rgb) in enumerate(((det.centroid, (1.0, 0.5, 0.0)), (det.top, (1.0, 1.0, 0.0)))):
            m = Marker()
            m.header = header
            m.ns = 'rocket'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.03
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = 0.9
            markers.markers.append(m)
        m = Marker()
        m.header = header
        m.ns = 'rocket'
        m.id = 2
        m.type = Marker.ARROW
        m.action = Marker.ADD if det.axis is not None else Marker.DELETE
        if det.axis is not None:
            a = Point(x=float(det.centroid[0]), y=float(det.centroid[1]), z=float(det.centroid[2]))
            b = Point(x=float(det.centroid[0] + 0.1 * det.axis[0]), y=float(det.centroid[1] + 0.1 * det.axis[1]),
                      z=float(det.centroid[2] + 0.1 * det.axis[2]))
            m.points = [a, b]
            m.scale.x, m.scale.y, m.scale.z = 0.008, 0.016, 0.02
            m.color.g = 1.0
            m.color.a = 0.9
        markers.markers.append(m)
        self.marker_pub.publish(markers)

    def publish_filter_planes(self, header):
        marker_array = MarkerArray()

        def create_plane(marker_id, x, y, z, scale_x, scale_y, scale_z, r, g, b):
            m = Marker()
            m.header = header
            m.ns = "filter_bounds"
            m.id = marker_id
            m.type = Marker.CUBE
            m.action = Marker.ADD

            m.pose.position.x = float(x)
            m.pose.position.y = float(y)
            m.pose.position.z = float(z)
            m.pose.orientation.w = 1.0

            m.scale.x = float(scale_x)
            m.scale.y = float(scale_y)
            m.scale.z = float(scale_z)

            m.color.r = float(r)
            m.color.g = float(g)
            m.color.b = float(b)
            m.color.a = 0.4

            return m

        thickness = 0.002
        cx, cy, cz = (self.min_x + self.max_x) / 2, (self.min_y + self.max_y) / 2, (self.min_z + self.max_z) / 2
        sx, sy, sz = self.max_x - self.min_x, self.max_y - self.min_y, self.max_z - self.min_z

        # minz / maxz (red / green, as in the lab)
        marker_array.markers.append(create_plane(0, cx, cy, self.min_z, sx, sy, thickness, 1.0, 0.0, 0.0))
        marker_array.markers.append(create_plane(1, cx, cy, self.max_z, sx, sy, thickness, 0.0, 1.0, 0.0))
        # miny / maxy (blue)
        marker_array.markers.append(create_plane(2, cx, self.min_y, cz, sx, thickness, sz, 0.0, 0.0, 1.0))
        marker_array.markers.append(create_plane(3, cx, self.max_y, cz, sx, thickness, sz, 0.0, 0.0, 1.0))
        # minx / maxx (gray)
        marker_array.markers.append(create_plane(4, self.min_x, cy, cz, thickness, sy, sz, 0.5, 0.5, 0.5))
        marker_array.markers.append(create_plane(5, self.max_x, cy, cz, thickness, sy, sz, 0.5, 0.5, 0.5))

        self.bounds_pub.publish(marker_array)

    def _on_parameter_update(self, params):
        new = {}
        for param in params:
            if param.name in FLOAT_PARAMS and param.type_ in (Parameter.Type.DOUBLE, Parameter.Type.INTEGER):
                new[param.name] = float(param.value)
            elif param.name in INT_PARAMS and param.type_ == Parameter.Type.INTEGER:
                new[param.name] = int(param.value)
            elif param.name in BOOL_PARAMS and param.type_ == Parameter.Type.BOOL:
                new[param.name] = bool(param.value)

        for lo, hi in (('min_x', 'max_x'), ('min_y', 'max_y'), ('min_z', 'max_z')):
            if new.get(lo, getattr(self, lo)) > new.get(hi, getattr(self, hi)):
                return SetParametersResult(successful=False, reason=f'{lo} must be <= {hi}')
        for name in ('rocket_h_min', 'rocket_h_max'):
            if not 0 <= new.get(name, getattr(self, name)) <= pcore.HUE_MAX:
                return SetParametersResult(successful=False, reason=f'{name} must be in 0..{pcore.HUE_MAX}')

        for name, value in new.items():
            setattr(self, name, value)
        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = RealSensePCSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
