"""Small ROS <-> numpy helpers shared by every node. Imports ROS message types,
so do NOT import this from *_core.py files (those must stay ROS-free for tests)."""
import numpy as np
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point, Pose, Quaternion, Twist, Vector3
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, HistoryPolicy

from catcher_kinematics import quat_to_rot, rot_to_quat


# QoS for /catcher/mode: late joiners get the current mode.
MODE_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                      reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)


def stamp_to_sec(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def sec_to_stamp(t):
    # Round to whole nanoseconds first, then split: rounding the fraction alone could give
    # 1e9 ns, which the old '% 1e9' turned into a stamp one full second early.
    sec, nanosec = divmod(int(round(float(t) * 1e9)), 1_000_000_000)
    msg = TimeMsg()
    msg.sec = int(sec)
    msg.nanosec = int(nanosec)
    return msg


def point_to_np(p):
    return np.array([p.x, p.y, p.z], dtype=float)


def vec3_to_np(v):
    return np.array([v.x, v.y, v.z], dtype=float)


def np_to_point(a):
    return Point(x=float(a[0]), y=float(a[1]), z=float(a[2]))


def np_to_vec3(a):
    return Vector3(x=float(a[0]), y=float(a[1]), z=float(a[2]))


def pose_to_g(pose):
    g = np.eye(4)
    q = pose.orientation
    g[:3, :3] = quat_to_rot(q.x, q.y, q.z, q.w)
    g[:3, 3] = point_to_np(pose.position)
    return g


def g_to_pose(g):
    q = rot_to_quat(g[:3, :3])
    return Pose(position=np_to_point(g[:3, 3]),
                orientation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3])))


def transform_to_g(tf):
    """geometry_msgs/Transform (e.g. TransformStamped.transform) -> 4x4."""
    g = np.eye(4)
    r = tf.rotation
    g[:3, :3] = quat_to_rot(r.x, r.y, r.z, r.w)
    g[:3, 3] = vec3_to_np(tf.translation)
    return g


def twist_to_np(tw):
    """geometry_msgs/Twist -> [v; w]."""
    return np.concatenate([vec3_to_np(tw.linear), vec3_to_np(tw.angular)])


def np_to_twist(xi):
    return Twist(linear=np_to_vec3(xi[:3]), angular=np_to_vec3(xi[3:]))


def lookup_g(tf_buffer, target, source, time=None, timeout_sec=0.0):
    """g_{target,source} as a 4x4, or None if TF can't answer.
    time=None -> latest available. Pass an rclpy.time.Time for a stamped lookup."""
    import rclpy
    from rclpy.duration import Duration
    from tf2_ros import TransformException
    try:
        t = time if time is not None else rclpy.time.Time()
        tfs = tf_buffer.lookup_transform(target, source, t, timeout=Duration(seconds=timeout_sec))
        return transform_to_g(tfs.transform)
    except TransformException:
        return None
