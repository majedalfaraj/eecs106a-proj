"""Rocket perception math (pure Python + numpy + cv2, no ROS).

Used by process_pointcloud.py (the lab 5 point-cloud node, adapted), hsv_tuner.py and fake_rocket.py.

Source: new for v4, built from lab5/src/perception/process_pointcloud.py (HSV of every cloud point,
box filter in base_link, centroid of the color inliers) plus the parts of v3 worth keeping:
the hue wrap-around of v3 hsv_core.threshold_hsv, the PCA axis of v3 detector_core.pca_axis and
the surface push-back of v3 detector_core. v3's image-plane machinery (blob search, morphology,
size-depth and stale-depth fallbacks) is gone: the RealSense cloud already gives every colored
pixel a 3D point, and with no depth there is no point.

Pipeline for one cloud (detect_rocket):
  1. HSV of every point (lab 5 point_colors_hsv: unpack the packed 'rgb' float, cv2 RGB -> HSV).
  2. Color mask with hue wrap-around: OpenCV hue is 0..179 and red sits at both ends, so
     h_min > h_max means hue in [h_min, 179] OR [0, h_max].
  3. Transform only the color inliers to base_link: p_base = R p_cam + t (same TF the lab used with
     do_transform_cloud, applied to a few hundred points instead of the whole cloud).
  4. Workspace box filter in base_link (lab 5 used min_z / max_z / max_y; here a full box).
  5. Robust cluster: keep points within cluster_radius of the median (drops a far-away blob of the
     same color, e.g. a shirt or the operator's hand).
  6. Require min_points inliers (lab 5 tape_min_points).
  7. Centroid = mean of the inliers. PCA: the eigenvector of the largest covariance eigenvalue is the
     best-fit line = rocket axis, flipped to point up (the rocket hangs nose-up); only reported when
     the cloud is elongated enough (sqrt(l1 / l2) >= min_elongation).
  8. The camera sees only the front of the cylinder, so the surface centroid sits ~ (pi/4) r in front of
     the body axis. Push it back along the horizontal viewing direction by `pushback` (default = rocket
     radius, an assumption from v3).
  9. "Top" point: the 95th percentile of the inliers along the axis (or base z), pushed back the same way.
     With the lab camera mount the camera sits 13 cm off the jaw axis, so near the grasp only part of the
     rocket is in view and the centroid of the VISIBLE points moves along the body; the top (nose) end
     is the steadier feature there. main.py --track_point picks which one is tracked.
"""
import os

import numpy as np

HUE_MAX = 179   # OpenCV 8-bit HSV hue range is 0..179

# Parameter names of the HSV range in process_pointcloud (lab 5 style: tape_h_min -> rocket_h_min).
HSV_PARAMS = ('rocket_h_min', 'rocket_h_max', 'rocket_s_min', 'rocket_v_min')


# ----------------------------------------------------------------------------- color
def unpack_rgb(packed_rgb_float):
    """The RealSense packs each point's color into one float32 field 'rgb' (lab 5 point_colors_hsv).
    Returns an (N, 3) uint8 array in R, G, B order."""
    packed = np.ascontiguousarray(packed_rgb_float, dtype=np.float32).view(np.uint32)
    return np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=1).astype(np.uint8)


def rgb_to_hsv(rgb):
    """(N, 3) uint8 RGB -> (N, 3) uint8 OpenCV HSV (lab 5: cvtColor on an (N, 1, 3) 'image')."""
    import cv2
    rgb = np.asarray(rgb, dtype=np.uint8)
    if len(rgb) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    return cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)


def hue_wraps(h_min, h_max):
    """True when the hue interval goes through 179 -> 0 (red)."""
    return int(h_min) > int(h_max)


def hsv_mask(hsv, h_min, h_max, s_min, v_min, s_max=255, v_max=255):
    """Boolean mask of HSV values inside the range, with hue wrap-around (v3 hsv_core.threshold_hsv).

    hsv: (..., 3) array, e.g. (N, 3) cloud colors or an (H, W, 3) image. h_min > h_max means
    hue in [h_min, 179] or [0, h_max]."""
    hsv = np.asarray(hsv)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if hue_wraps(h_min, h_max):
        hue_ok = (h >= int(h_min)) | (h <= int(h_max))
    else:
        hue_ok = (h >= int(h_min)) & (h <= int(h_max))
    return hue_ok & (s >= int(s_min)) & (s <= int(s_max)) & (v >= int(v_min)) & (v <= int(v_max))


# ----------------------------------------------------------------------------- geometry
def project_points(points, K):
    """Pinhole projection (lab camera model): (N, 3) points in a camera's optical frame (x right, y down,
    z forward) -> (N, 2) pixels (u, v) with the 3x3 intrinsics K, and a mask of the points in front of it."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    front = p[:, 2] > 1e-6
    uv = np.full((len(p), 2), np.nan)
    uv[front, 0] = K[0][0] * p[front, 0] / p[front, 2] + K[0][2]
    uv[front, 1] = K[1][1] * p[front, 1] / p[front, 2] + K[1][2]
    return uv, front


def transform_points(points, g):
    """(N, 3) points mapped by the 4x4 transform g: p' = R p + t."""
    g = np.asarray(g, dtype=float)
    return np.asarray(points, dtype=float) @ g[:3, :3].T + g[:3, 3]


def box_mask(points, lo, hi):
    """Points inside the axis-aligned box [lo, hi] (inclusive)."""
    p = np.asarray(points, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    return np.all((p >= lo) & (p <= hi), axis=1)


def robust_cluster(points, radius, iterations=2):
    """Mask of the points within `radius` of the (re-computed) median. radius <= 0 keeps everything."""
    p = np.asarray(points, dtype=float)
    keep = np.ones(len(p), dtype=bool)
    if radius <= 0 or len(p) == 0:
        return keep
    for _ in range(iterations):
        if not np.any(keep):
            break
        center = np.median(p[keep], axis=0)
        keep = np.linalg.norm(p - center, axis=1) <= radius
    return keep


def orient_axis_up(axis):
    """Unit axis flipped so its base_link z component is >= 0 (nose up)."""
    a = np.asarray(axis, dtype=float)
    a = a / max(np.linalg.norm(a), 1e-12)
    return -a if a[2] < 0 else a


def pca_axis(points):
    """Centroid, unit principal axis (largest variance) and eigenvalues (descending) of (N, 3) points."""
    p = np.asarray(points, dtype=float)
    c = p.mean(axis=0)
    d = p - c
    cov = d.T @ d / p.shape[0]
    evals, evecs = np.linalg.eigh(cov)          # ascending
    return c, evecs[:, 2], evals[::-1].clip(min=0.0)


def push_back(point, camera_origin, distance):
    """Move `point` away from the camera by `distance` along the HORIZONTAL viewing direction
    (the rocket hangs vertically, so its body axis is behind the visible surface horizontally)."""
    p = np.asarray(point, dtype=float).copy()
    if distance == 0.0 or camera_origin is None:
        return p
    ray = p - np.asarray(camera_origin, dtype=float)
    ray[2] = 0.0
    n = np.linalg.norm(ray)
    if n < 1e-9:
        return p
    return p + distance * ray / n


class Detection:
    """Result of detect_rocket (plain attributes, no ROS types)."""

    def __init__(self, found=False, reason='', centroid=None, top=None, axis=None, elongation=0.0,
                 n_color=0, n_inliers=0, inliers=None):
        self.found = found
        self.reason = reason
        self.centroid = centroid        # base_link, pushed back (None if not found)
        self.top = top                  # base_link, pushed back (None if not found)
        self.axis = axis                # unit, up; None if the cloud is not elongated enough
        self.elongation = elongation
        self.n_color = n_color          # points passing the color mask
        self.n_inliers = n_inliers      # points after box + cluster
        self.inliers = inliers if inliers is not None else np.zeros((0, 3))


def detect_rocket(points_cam, hsv, g_base_cam, hsv_range, box_lo, box_hi, min_points=30,
                  cluster_radius=0.12, pushback=0.0125, min_elongation=2.0, top_percentile=95.0):
    """Find the rocket in one colored cloud. See the module docstring for the steps.

    points_cam: (N, 3) finite points in the cloud's frame; hsv: (N, 3) uint8 matching rows;
    g_base_cam: 4x4 base_link <- cloud frame; hsv_range: (h_min, h_max, s_min, v_min)."""
    points_cam = np.asarray(points_cam, dtype=float).reshape(-1, 3)
    color = hsv_mask(hsv, *hsv_range) if len(points_cam) else np.zeros(0, dtype=bool)
    n_color = int(np.count_nonzero(color))
    if n_color < min_points:
        return Detection(reason=f'{n_color} points with the rocket color (need {min_points})', n_color=n_color)
    pts = transform_points(points_cam[color], g_base_cam)
    pts = pts[box_mask(pts, box_lo, box_hi)]
    if len(pts) < min_points:
        return Detection(reason=f'{len(pts)} color points inside the box (need {min_points})', n_color=n_color)
    pts = pts[robust_cluster(pts, cluster_radius)]
    if len(pts) < min_points:
        return Detection(reason=f'{len(pts)} points in the main cluster (need {min_points})', n_color=n_color)

    c, axis, ev = pca_axis(pts)
    elong = float(np.sqrt(ev[0] / ev[1])) if ev[1] > 1e-12 else float('inf')
    axis_up = orient_axis_up(axis) if elong >= min_elongation else None
    along = axis_up if axis_up is not None else np.array([0.0, 0.0, 1.0])
    s = (pts - c) @ along
    top = c + float(np.percentile(s, top_percentile)) * along

    cam_origin = np.asarray(g_base_cam, dtype=float)[:3, 3]
    return Detection(found=True, centroid=push_back(c, cam_origin, pushback),
                     top=push_back(top, cam_origin, pushback), axis=axis_up, elongation=elong,
                     n_color=n_color, n_inliers=len(pts), inliers=pts)


# ----------------------------------------------------------------------------- rocket profiles (YAML)
def rocket_params_yaml(h_min, h_max, s_min, v_min, color='', extra=None):
    """Text of a config/rockets/<color>.yaml file: a ROS 2 parameter file for process_pointcloud.

    The '/**' key matches any node name, so the same file works with launch `parameters=[...]`
    and is easy to read back in Python (load_rocket_params)."""
    lines = [
        f'# Rocket HSV profile{(" for " + color) if color else ""}, written by `ros2 run rocket_catcher hsv_tuner`.',
        '# OpenCV HSV: hue 0..179, sat/val 0..255. rocket_h_min > rocket_h_max = the hue range wraps through 0 (red).',
        '/**:',
        '  ros__parameters:',
        f'    rocket_h_min: {int(h_min)}',
        f'    rocket_h_max: {int(h_max)}',
        f'    rocket_s_min: {int(s_min)}',
        f'    rocket_v_min: {int(v_min)}',
    ]
    for k, v in (extra or {}).items():
        lines.append(f'    {k}: {v}')
    return '\n'.join(lines) + '\n'


def load_rocket_params(path):
    """Read the ros__parameters dict of a config/rockets/<color>.yaml file (any single node key)."""
    import yaml
    with open(os.path.expanduser(path), 'r') as f:
        data = yaml.safe_load(f) or {}
    for key in ('/**', 'process_pointcloud', '/process_pointcloud'):
        if key in data and 'ros__parameters' in data[key]:
            return dict(data[key]['ros__parameters'])
    for v in data.values():
        if isinstance(v, dict) and 'ros__parameters' in v:
            return dict(v['ros__parameters'])
    return {}


def param_set_commands(params, node='/process_pointcloud'):
    """The `ros2 param set` lines lab 5's hsv_tuner prints, for every HSV parameter present."""
    return [f'ros2 param set {node} {k} {int(params[k])}' for k in HSV_PARAMS if k in params]


# ----------------------------------------------------------------------------- fake rocket
FAKE_PATTERNS = ('still', 'sway', 'circle')


def fake_rocket_position(pattern, t, center, amplitude=0.08, period=4.0, sway_direction=(1.0, 0.0, 0.0)):
    """Position (base_link) of a synthetic rocket at time t (s). Axis is always straight up.

    still:  center.
    sway:   back and forth along sway_direction: c + A sin(2 pi t / T) u (a slow hand / pendulum sway).
    circle: horizontal circle of radius A, one lap per period (lab 7 CircularTrajectory shape, looping).
    """
    c = np.asarray(center, dtype=float)
    w = 2.0 * np.pi / float(period)
    if pattern == 'still':
        return c.copy()
    if pattern == 'sway':
        u = np.asarray(sway_direction, dtype=float)
        u = u / np.linalg.norm(u)
        return c + amplitude * np.sin(w * t) * u
    if pattern == 'circle':
        return c + amplitude * np.array([np.cos(w * t), np.sin(w * t), 0.0])
    raise ValueError(f'pattern must be one of {FAKE_PATTERNS} (got {pattern!r})')
