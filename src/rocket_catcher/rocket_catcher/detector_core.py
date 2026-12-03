"""Rocket 3D measurement from one color + aligned depth frame (pure Python + numpy, no ROS).

Inputs: the rocket blob mask (from hsv_core), the depth image ALIGNED to the color image
(so pixel (u, v) in both images is the same ray), the color intrinsics K, and
g_base_cam = g_{base_link, camera_color_optical_frame} (4x4 from TF at the image stamp).

Math, step by step:
  1. Deprojection (pinhole model, inverse of the projection u = fx X/Z + cx, v = fy Y/Z + cy):
         p_cam = Z * K^{-1} [u, v, 1]^T = [ (u - cx) Z / fx,  (v - cy) Z / fy,  Z ]
     for every blob pixel whose depth Z is inside [camera_min_depth, camera_max_depth].
     At most max_points pixels are used (evenly strided subsample) to bound the cost.
  2. Outlier rejection with the median absolute deviation (MAD), a robust spread estimate:
         sigma ~= 1.4826 * median(|Z - median(Z)|);  keep |Z - median(Z)| <= max(mad_k sigma, mad_min_band)
     Flying pixels at the blob edge (depth of the wall behind) and glints get dropped here.
  3. PCA: centroid c = mean of the points, covariance S = (1/n) sum (p - c)(p - c)^T.
     The eigenvector of the LARGEST eigenvalue l1 is the least-squares best-fit line direction:
     the rocket axis. elongation = sqrt(l1 / l2) (a stick >> 1, a ball ~ 1).
  4. The camera only sees the FRONT surface of the cylinder, so the surface centroid sits in
     front of the body axis. Push it back by pushback_scale * rocket_radius along the viewing ray
     c / |c| (the theoretical surface bias for pixel-uniform sampling is (pi/4) r, so pushing by r
     overshoots by ~0.2 r = 3 mm for a 15 mm radius; edge pixels with bad depth roughly cancel that).
  5. Rigid-body transform to base_link with g_base_cam (SE(3) action):
         p_base = R p_cam + t,   axis_base = R axis_cam   (a direction only rotates)
     and flip the axis so axis_base.z >= 0: the rocket hangs nose-up from the fishing line.

Close-range fallback (the D435 loses depth below ~0.2 m, exactly when the gripper is about to
clamp): when fewer than min_depth_points good depths remain, keep the 2D centroid and place it
at the depth of the LAST GOOD rocket position p_last (stored in base_link by this stateful class)
as seen from the CURRENT camera pose:
    Z_now = [g_base_cam^{-1} p_last]_z   (p_last expressed in today's camera frame)
    p_cam = Z_now * K^{-1} [u, v, 1]^T,   p_base = g_base_cam p_cam,   depth_valid = False.
Storing p_last in base_link matters: the camera drives TOWARD the rocket during the approach, so
an old camera-frame depth would make the estimate run away with the camera. The rocket moves
little during the short blind phase, the camera's own motion is known exactly from TF.
The axis then comes from the 2D principal axis lifted to 3D at Z_now (assumes the rocket is
parallel to the image plane) if the blob is elongated enough, else the last good 3D axis.
The fallback expires after fallback_max_age seconds without a good depth (detected = False).

Size-depth fallback (size_depth_fallback, preferred when it works): the stale depth above is only
right if the rocket did not move along the viewing ray. A swinging rocket that comes inside
camera_min_depth DID move, so the estimate sits behind it, the reference pulls the camera even
closer and the loop stays blind. The blob's apparent size gives a fresh depth instead (pinhole:
an object of size s at depth Z is f s / Z pixels):
    width  (across the 2D axis, median over 2 px slices along it; slices touching the image
            border are left out because they are cut):    Z_w = f * 2 rocket_radius / width_px
    length (extent along the 2D axis): occlusion (a finger, the image border) and foreshortening
            only make the visible length SHORTER, so      Z <= Z_L = f * rocket_length / length_px + r
            is a safe upper bound (+ r: the outline of the end caps is at the near surface, Z - r).
    Z = min(Z_w, Z_L), f = sqrt(fx fy). The silhouette width belongs to the body axis, so no
pushback is applied. The result is placed on the centroid ray like the stale-depth fallback
(depth_valid = False, status 'size'). It needs at least size_depth_min_slices clean slices and a
plausible Z (size_depth_min_z .. camera_max_depth); otherwise the stale-depth fallback is used.
In the last cm of APPROACH and in CLAMP the fingers / gripper housing cover the rocket and the
width means nothing (while the stale depth is fine: the rocket is not running away), so the size
fallback is only used in size_depth_modes. The node passes the supervisor mode with set_mode();
while no mode is known (no supervisor running, e.g. perception_only.launch.py) the plain
stale-depth fallback is used.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from rocket_catcher.hsv_core import blob_stats, find_rocket_blob

MAD_TO_SIGMA = 1.4826   # sigma = 1.4826 * MAD for Gaussian data


@dataclass
class DetectorParams:
    """Every tunable of the 3D step. Defaults equal config/rocket_detector.yaml (and robot.yaml)."""
    camera_min_depth: float = 0.20          # m (robot.yaml), depths below are invalid
    camera_max_depth: float = 1.50          # m (robot.yaml), depths above are invalid
    rocket_radius: float = 0.015            # m (robot.yaml)
    max_points: int = 2000                  # starting value, max deprojected pixels per frame
    mad_k: float = 3.0                      # starting value, keep |Z - median| <= mad_k * sigma
    mad_min_band: float = 0.01              # starting value, m, never reject within this band of the median
    min_depth_points: int = 50              # starting value, fewer good depth points -> fallback
    pushback_scale: float = 1.0             # starting value, push back = pushback_scale * rocket_radius
    fallback_max_age: float = 2.0           # starting value, s, how long the last good depth may be reused
    fallback_min_elongation_2d: float = 2.0  # starting value, use the 2D axis in fallback only if this elongated
    rocket_length: float = 0.15             # m (robot.yaml), upper bound for the size-depth fallback
    # Fragment merge of hsv_core.largest_blob (the gripper finger splits the rocket blob near the grasp)
    blob_merge_fraction: float = 0.1        # starting value, merge pieces >= this share of the largest (0 = off)
    blob_merge_max_gap_px: float = 150.0    # starting value, px, only pieces this close to the largest (0 = any)
    # Close-range fallback from the apparent size (see the module docstring)
    size_depth_fallback: bool = True        # starting value, False = always reuse the last good depth
    size_depth_min_slices: int = 5          # starting value, clean width slices needed
    size_depth_min_z: float = 0.03          # starting value, m, smaller size depths are rejected
    size_depth_modes: tuple = ('SEARCH', 'TRACK', 'RETREAT')  # starting value, supervisor modes that may use it


@dataclass
class RocketMeasurementData:
    """Plain mirror of catcher_interfaces/RocketMeasurement (all vectors in base_link)."""
    detected: bool = False
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    depth_valid: bool = False
    pixel_u: float = 0.0
    pixel_v: float = 0.0
    blob_area_px: float = 0.0
    valid_depth_fraction: float = 0.0
    elongation: float = 0.0
    # Extra debug info (not in the message)
    n_points: int = 0          # 3D points used after subsampling + outlier rejection
    depth_m: float = float('nan')   # camera-frame Z of the body centroid used
    axis_source: str = ''      # 'pca' | '2d' | 'last' | 'default'
    status: str = 'none'       # 'none' (no blob) | 'depth' | 'size' | 'fallback' | 'no_depth' (blob, no usable depth)


# ----------------------------------------------------------------------------- small math helpers

def depth_scale_for_encoding(encoding, uint16_scale=0.001):
    """RealSense aligned depth is '16UC1' in millimetres (scale 0.001); '32FC1' is already metres."""
    enc = (encoding or '').upper()
    if enc in ('16UC1', 'MONO16'):
        return float(uint16_scale)
    if enc == '32FC1':
        return 1.0
    raise ValueError(f'unsupported depth encoding {encoding!r}')


def deproject(us, vs, z, K):
    """Pixels (u, v) with depth Z -> camera-frame points Z K^{-1} [u v 1]^T, shape (n, 3)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    z = np.asarray(z, float)
    return np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=-1)


def mad_inliers(z, mad_k, min_band):
    """Boolean mask of samples within max(mad_k * 1.4826 * MAD, min_band) of the median."""
    med = np.median(z)
    sigma = MAD_TO_SIGMA * np.median(np.abs(z - med))
    return np.abs(z - med) <= max(mad_k * sigma, min_band)


def pca_axis(points):
    """Centroid, unit principal axis and eigenvalues (descending) of an (n, 3) point set."""
    c = points.mean(axis=0)
    d = points - c
    cov = d.T @ d / points.shape[0]
    evals, evecs = np.linalg.eigh(cov)       # ascending order
    return c, evecs[:, 2], evals[::-1].clip(min=0.0)


def orient_axis_up(axis_base):
    """Unit axis flipped (if needed) so its base_link z component is >= 0 (nose up)."""
    a = np.asarray(axis_base, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    return -a if a[2] < 0 else a


def lift_2d_axis(u, v, axis_uv, z, K, step_px=10.0):
    """3D direction (camera frame) of an image-plane line through (u, v), placed at depth Z.
    Deprojects (u, v) +- step * axis_uv at the same Z and takes the difference, i.e. assumes
    the rocket is parallel to the image plane."""
    du, dv = axis_uv[0] * step_px, axis_uv[1] * step_px
    p = deproject([u - du, u + du], [v - dv, v + dv], [z, z], K)
    d = p[1] - p[0]
    return d / max(np.linalg.norm(d), 1e-12)


def size_depth(blob_mask, blob, K, rocket_radius, rocket_length, min_slices=5):
    """Camera-frame depth of the rocket body from its apparent size (see the module docstring).

    Width: pixels are projected on the 2D blob axis (s_al) and across it (s_cr), cut into 2 px
    slices along the axis; each slice's width is its s_cr extent. Slices with a pixel on the image
    border are dropped. Returns (Z or None, number of clean slices).
    """
    vs, us = np.nonzero(blob_mask)
    if us.size < 3:
        return None, 0
    h, w = blob_mask.shape[:2]
    a = np.asarray(blob.axis_uv, float)
    du, dv = us - blob.u, vs - blob.v
    s_al = du * a[0] + dv * a[1]
    s_cr = -du * a[1] + dv * a[0]
    edge = (us <= 1) | (vs <= 1) | (us >= w - 2) | (vs >= h - 2)
    bins = np.floor(s_al / 2.0).astype(int)
    order = np.argsort(bins, kind='stable')
    b, sc, ed = bins[order], s_cr[order], edge[order]
    cuts = np.flatnonzero(np.diff(b)) + 1
    widths = [x.max() - x.min() + 1.0 for x, e in zip(np.split(sc, cuts), np.split(ed, cuts))
              if x.size >= 3 and not e.any()]
    if len(widths) < max(int(min_slices), 1):
        return None, len(widths)
    f = math.sqrt(float(K[0, 0]) * float(K[1, 1]))
    z = f * 2.0 * float(rocket_radius) / max(float(np.median(widths)), 1.0)
    length_px = float(s_al.max() - s_al.min() + 1.0)
    if rocket_length > 0.0:
        z = min(z, f * float(rocket_length) / max(length_px, 1.0) + float(rocket_radius))
    return z, len(widths)


# ----------------------------------------------------------------------------- stateful core

class RocketDetectorCore:
    """Turns (blob mask, aligned depth) into a RocketMeasurementData.
    Keeps the last good depth / axis / time for the close-range fallback."""

    def __init__(self, params=None):
        self.params = params if params is not None else DetectorParams()
        self.mode = None            # supervisor mode (CatcherMode.state), None = unknown
        self.reset()

    def set_mode(self, mode):
        """Latest supervisor mode (gates the size-depth fallback, see size_depth_modes)."""
        self.mode = None if mode is None else str(mode)

    def reset(self):
        self.last_position = None   # last good body centroid in base_link (m) -> fallback depth
        self.last_depth = None      # camera-frame Z of that centroid when it was measured (m, debug only)
        self.last_axis = None       # last good axis in base_link (unit, z >= 0)
        self.last_good_t = None     # image time of that measurement (s)

    def process(self, bgr, depth, profile, K, g_base_cam, depth_scale, t):
        """Color segmentation (hsv_core) + 3D measurement. Returns (measurement, blob_mask, mask)."""
        blob_mask, mask = self.find_blob(bgr, profile)
        return self.measure(blob_mask, depth, K, g_base_cam, depth_scale, t), blob_mask, mask

    def find_blob(self, bgr, profile):
        """hsv_core.find_rocket_blob with this detector's fragment-merge parameters."""
        return find_rocket_blob(bgr, profile, self.params.blob_merge_fraction, self.params.blob_merge_max_gap_px)

    def measure(self, blob_mask, depth, K, g_base_cam, depth_scale, t):
        """One frame. depth: HxW uint16 (raw units) or float; Z_m = depth * depth_scale.
        K: 3x3 color intrinsics. g_base_cam: 4x4. t: image time (s)."""
        p = self.params
        out = RocketMeasurementData()
        blob = blob_stats(blob_mask)
        if blob is None:
            return out
        if blob_mask.shape[:2] != depth.shape[:2]:
            raise ValueError(f'mask {blob_mask.shape[:2]} and depth {depth.shape[:2]} differ: '
                             'is the depth aligned to the color image?')
        K = np.asarray(K, float)
        g = np.asarray(g_base_cam, float)
        R, tr = g[:3, :3], g[:3, 3]
        out.pixel_u, out.pixel_v, out.blob_area_px = blob.u, blob.v, blob.area_px

        # 1. depth of every blob pixel, keep the ones inside the sensor's trusted range
        vs, us = np.nonzero(blob_mask)
        z = depth[vs, us].astype(float) * float(depth_scale)
        good = np.isfinite(z) & (z >= p.camera_min_depth) & (z <= p.camera_max_depth)
        out.valid_depth_fraction = float(good.sum()) / float(us.size)
        us, vs, z = us[good], vs[good], z[good]
        if z.size > p.max_points > 0:                    # evenly strided subsample
            idx = np.linspace(0, z.size - 1, int(p.max_points)).astype(int)
            us, vs, z = us[idx], vs[idx], z[idx]

        # 2. robust outlier rejection on depth
        if z.size >= max(p.min_depth_points, 3):
            keep = mad_inliers(z, p.mad_k, p.mad_min_band)
            us, vs, z = us[keep], vs[keep], z[keep]

        if z.size < max(p.min_depth_points, 3):
            return self._fallback(out, blob, K, R, tr, t, blob_mask)

        # 3. deproject + PCA
        pts = deproject(us, vs, z, K)
        c_cam, axis_cam, ev = pca_axis(pts)
        # 4. push the visible-surface centroid back onto the body axis, along the viewing ray
        ray = c_cam / max(np.linalg.norm(c_cam), 1e-12)
        c_cam = c_cam + p.pushback_scale * p.rocket_radius * ray
        # 5. to base_link (g_base_cam acting on a point / a direction), nose up
        out.position = R @ c_cam + tr
        out.axis = orient_axis_up(R @ axis_cam)
        out.elongation = math.sqrt(ev[0] / ev[1]) if ev[1] > 1e-12 else float('inf')
        out.detected, out.depth_valid = True, True
        out.n_points, out.depth_m = int(z.size), float(c_cam[2])
        out.axis_source, out.status = 'pca', 'depth'
        self.last_position = out.position.copy()
        self.last_depth, self.last_axis, self.last_good_t = float(c_cam[2]), out.axis.copy(), float(t)
        return out

    def _size_allowed(self):
        p = self.params
        return p.size_depth_fallback and self.mode is not None and self.mode in tuple(p.size_depth_modes)

    def _fallback(self, out, blob, K, R, tr, t, blob_mask=None):
        """No usable depth: 2D centroid placed at the size depth (if allowed and usable), else at the
        depth of the last good base_link position as seen from the current camera pose
        (depth_valid=False either way). pixel_u/v and blob_area_px stay filled even when
        detected=False, so consumers can still tell a blob was seen."""
        p = self.params
        out.elongation = blob.elongation if math.isfinite(blob.elongation) else 0.0
        z, status = None, 'fallback'
        if blob_mask is not None and self._size_allowed():
            zs, _ = size_depth(blob_mask, blob, K, p.rocket_radius, p.rocket_length, p.size_depth_min_slices)
            if zs is not None and p.size_depth_min_z <= zs <= p.camera_max_depth:
                z, status = zs, 'size'
        if z is None:
            if self.last_position is None or (t - self.last_good_t) > p.fallback_max_age:
                out.status = 'no_depth'         # blob seen, but nothing to place it at
                return out
            # p_last in the CURRENT camera frame: g_cam_base p = R^T (p - t)
            z = float((R.T @ (self.last_position - tr))[2])
            if z <= 1e-3:                       # last position is behind the camera now: can't place it
                out.status = 'no_depth'
                return out
        c_cam = deproject([blob.u], [blob.v], [z], K)[0]
        out.position = R @ c_cam + tr
        if blob.elongation >= p.fallback_min_elongation_2d:
            out.axis = orient_axis_up(R @ lift_2d_axis(blob.u, blob.v, blob.axis_uv, z, K))
            out.axis_source = '2d'
        elif self.last_axis is not None:
            out.axis, out.axis_source = self.last_axis.copy(), 'last'
        else:
            out.axis, out.axis_source = np.array([0.0, 0.0, 1.0]), 'default'
        out.detected, out.depth_valid = True, False
        out.depth_m, out.status = float(z), status
        return out
