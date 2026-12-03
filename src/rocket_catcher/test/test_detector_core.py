"""Synthetic tests for detector_core: a cylinder ray-cast into a pinhole depth camera.

Ground truth: cylinder (radius r, length L) with body centroid c and unit axis a in base_link,
seen by a camera at a known g_base_cam with intrinsics K. Every pixel's ray
    x(t) = o + t d,   d = R K^{-1} [u, v, 1]^T   (so t is exactly the camera Z depth)
is intersected with the side surface and both end caps; the nearest hit gives the depth.
"""
import math

import cv2
import numpy as np
import pytest

from catcher_kinematics import exp_so3, make_g
from rocket_catcher.detector_core import (
    DetectorParams, RocketDetectorCore, depth_scale_for_encoding, mad_inliers, orient_axis_up)
from rocket_catcher.hsv_core import HSVProfile

W, H = 640, 480
K = np.array([[600.0, 0.0, 322.0], [0.0, 600.0, 238.0], [0.0, 0.0, 1.0]])
RADIUS, LENGTH = 0.015, 0.15


def camera_pose(roll_about_optical=0.0):
    """Camera at (0, 0, 0.5) looking along base +x (optical z = +x, x = -y, y = -z), slightly pitched."""
    R0 = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    R = exp_so3([0.0, 0.05, 0.08]) @ R0 @ exp_so3([0.0, 0.0, roll_about_optical])
    return make_g(R, [0.0, 0.0, 0.5])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def render_cylinder(g_base_cam, c, a, r=RADIUS, L=LENGTH):
    """Depth image (m, 0 = no hit) and hit mask of a capped cylinder."""
    R, o = g_base_cam[:3, :3], g_base_cam[:3, 3]
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    d_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
    d = d_cam @ R.T                                   # ray directions in base, d_cam.z = 1
    w0 = o - c
    # side: |(x - c) - ((x - c).a) a| = r
    D = d - (d @ a)[..., None] * a
    W0 = w0 - (w0 @ a) * a
    A = (D * D).sum(-1)
    B = 2.0 * (D @ W0)
    C = W0 @ W0 - r * r
    disc = B * B - 4 * A * C
    t_side = np.where(disc >= 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A + 1e-300), np.inf)
    s = (w0 @ a) + t_side * (d @ a)
    t_side = np.where((np.abs(s) <= L / 2) & (t_side > 0), t_side, np.inf)
    t_best = t_side
    # caps: plane (x - c).a = +-L/2, inside the disc of radius r
    da = d @ a
    for sgn in (-1.0, 1.0):
        t_cap = (sgn * L / 2 - w0 @ a) / np.where(np.abs(da) > 1e-12, da, 1e-12)
        x = o + t_cap[..., None] * d - c
        rad = np.linalg.norm(x - (x @ a)[..., None] * a, axis=-1)
        t_cap = np.where((rad <= r) & (t_cap > 0), t_cap, np.inf)
        t_best = np.minimum(t_best, t_cap)
    hit = np.isfinite(t_best)
    return np.where(hit, t_best, 0.0), hit


def to_uint16_mm(depth_m):
    return np.round(depth_m * 1000.0).astype(np.uint16)


def angle_deg(a, b):
    return math.degrees(math.acos(np.clip(abs(float(unit(a) @ unit(b))), -1, 1)))


C_TRUE = np.array([0.6, 0.05, 0.52])
A_TRUE = unit([0.15, 0.25, 1.0])        # tilted ~16 deg from vertical, partly toward the camera


def mask_of(hit):
    return np.where(hit, 255, 0).astype(np.uint8)


@pytest.mark.parametrize('depth_kind', ['uint16_mm', 'float_m'])
def test_centroid_and_axis(depth_kind):
    g = camera_pose()
    depth, hit = render_cylinder(g, C_TRUE, A_TRUE)
    if depth_kind == 'uint16_mm':
        img, scale = to_uint16_mm(depth), depth_scale_for_encoding('16UC1')
    else:
        img, scale = depth.astype(np.float32), depth_scale_for_encoding('32FC1')
    core = RocketDetectorCore()
    m = core.measure(mask_of(hit), img, K, g, scale, t=0.0)
    assert m.detected and m.depth_valid and m.status == 'depth'
    assert np.linalg.norm(m.position - C_TRUE) < 0.01
    assert angle_deg(m.axis, A_TRUE) < 5.0
    assert m.axis[2] >= 0 and float(m.axis @ A_TRUE) > 0
    assert m.valid_depth_fraction == pytest.approx(1.0)
    assert m.n_points <= DetectorParams().max_points
    assert m.elongation > 3.0


def test_axis_points_up_even_with_upside_down_camera():
    for roll in (0.0, math.pi / 2, math.pi, -2.5):
        g = camera_pose(roll)
        depth, hit = render_cylinder(g, C_TRUE, A_TRUE)
        m = RocketDetectorCore().measure(mask_of(hit), to_uint16_mm(depth), K, g, 0.001, t=0.0)
        assert m.axis[2] >= 0
        assert float(m.axis @ A_TRUE) > math.cos(math.radians(5.0))
    np.testing.assert_allclose(orient_axis_up([0, 0.6, -0.8]), [0, -0.6, 0.8])


def test_depth_outliers_are_rejected():
    g = camera_pose()
    depth, hit = render_cylinder(g, C_TRUE, A_TRUE)
    rng = np.random.default_rng(1)
    vs, us = np.nonzero(hit)
    bad = rng.choice(us.size, size=us.size // 15, replace=False)    # ~7% flying pixels (the wall behind)
    depth[vs[bad], us[bad]] = 1.40
    img = to_uint16_mm(depth)
    m = RocketDetectorCore().measure(mask_of(hit), img, K, g, 0.001, t=0.0)
    assert np.linalg.norm(m.position - C_TRUE) < 0.01
    assert angle_deg(m.axis, A_TRUE) < 5.0
    # same frame with rejection disabled is clearly worse -> the MAD step is doing the work
    no_mad = RocketDetectorCore(DetectorParams(mad_k=1e9, mad_min_band=1e9))
    m2 = no_mad.measure(mask_of(hit), img, K, g, 0.001, t=0.0)
    assert np.linalg.norm(m2.position - C_TRUE) > 0.03
    z = np.array([0.5] * 20 + [0.508, 1.4])
    assert mad_inliers(z, 3.0, 0.01).tolist() == [True] * 21 + [False]


def test_too_few_or_out_of_range_depths_fall_back_to_last_good_depth():
    g = camera_pose()
    a_side = unit([0.0, 0.3, 1.0])     # tilt in the image plane, so the lifted 2D axis is exact
    depth, hit = render_cylinder(g, C_TRUE, a_side)
    core = RocketDetectorCore()
    good = core.measure(mask_of(hit), to_uint16_mm(depth), K, g, 0.001, t=1.0)
    assert good.depth_valid

    # 1) depth all zero (RealSense "no data") -> fallback at the stored depth
    m = core.measure(mask_of(hit), np.zeros((H, W), np.uint16), K, g, 0.001, t=1.5)
    assert m.detected and not m.depth_valid and m.status == 'fallback'
    assert m.valid_depth_fraction == 0.0
    assert np.linalg.norm(m.position - C_TRUE) < 0.01
    assert m.axis_source == '2d' and angle_deg(m.axis, a_side) < 5.0 and m.axis[2] >= 0

    # 2) readings closer than camera_min_depth (0.20 m) are invalid too
    m = core.measure(mask_of(hit), np.full((H, W), 150, np.uint16), K, g, 0.001, t=1.6)
    assert m.status == 'fallback' and not m.depth_valid

    # 3) a round blob (no reliable 2D direction) -> keep the last good 3D axis
    disc = np.zeros((H, W), np.uint8)
    cv2.circle(disc, (320, 240), 30, 255, -1)
    m = core.measure(disc, np.zeros((H, W), np.uint16), K, g, 0.001, t=1.7)
    assert m.axis_source == 'last'
    np.testing.assert_allclose(m.axis, good.axis)

    # 4) the stored depth expires after fallback_max_age
    m = core.measure(mask_of(hit), np.zeros((H, W), np.uint16), K, g, 0.001, t=1.0 + 2.5)
    assert not m.detected and m.status == 'no_depth'
    assert m.pixel_u > 0 and m.blob_area_px > 0


def test_no_history_no_blob():
    g = camera_pose()
    _, hit = render_cylinder(g, C_TRUE, A_TRUE)
    core = RocketDetectorCore()
    m = core.measure(mask_of(hit), np.zeros((H, W), np.uint16), K, g, 0.001, t=0.0)
    assert not m.detected and m.status == 'no_depth'
    m = core.measure(None, np.zeros((H, W), np.uint16), K, g, 0.001, t=0.0)
    assert not m.detected and m.status == 'none'
    with pytest.raises(ValueError):
        core.measure(mask_of(hit), np.zeros((240, 320), np.uint16), K, g, 0.001, t=0.0)


def test_full_pipeline_from_color_image():
    """hsv_core segmentation + 3D measurement on a rendered color image with a distractor."""
    g = camera_pose()
    depth, hit = render_cylinder(g, C_TRUE, A_TRUE)
    bgr = np.full((H, W, 3), (60, 110, 60), np.uint8)
    bgr[hit] = (20, 120, 240)                                  # orange rocket (BGR)
    cv2.circle(bgr, (60, 420), 10, (20, 120, 240), -1)         # small orange distractor
    depth[400:440, 40:80] = 0.9
    core = RocketDetectorCore()
    m, blob_mask, _ = core.process(bgr, to_uint16_mm(depth), HSVProfile(), K, g, 0.001, t=0.0)
    assert blob_mask[420, 60] == 0
    assert m.detected and m.depth_valid
    assert np.linalg.norm(m.position - C_TRUE) < 0.01
    assert angle_deg(m.axis, A_TRUE) < 5.0


def test_depth_scale_for_encoding():
    assert depth_scale_for_encoding('16UC1') == 0.001
    assert depth_scale_for_encoding('32FC1') == 1.0
    with pytest.raises(ValueError):
        depth_scale_for_encoding('rgb8')


def test_fallback_follows_camera_approach_to_static_rocket():
    """Camera drives along its optical axis toward a static rocket until it is closer than
    camera_min_depth. The fallback must use the last good BASE position re-expressed in the
    current camera frame, so the estimate stays put instead of running away with the camera."""
    L_short = 0.08                         # short rocket so the close-up still fits in the image
    a_side = unit([0.0, 0.3, 1.0])
    g0 = camera_pose()
    R = g0[:3, :3]
    # Start 0.6 m away with the rocket on the optical axis (the tracking controller keeps it
    # centered; a blob cut off by the image border would bias the 2D centroid).
    z0 = 0.60
    o0 = C_TRUE - R[:, 2] * z0
    core = RocketDetectorCore()
    statuses = []
    for i, z_target in enumerate([0.60, 0.40, 0.30, 0.25, 0.19, 0.17, 0.15]):
        g = g0.copy()
        g[:3, 3] = o0 + R[:, 2] * (z0 - z_target)     # slide along the optical (approach) axis
        depth, hit = render_cylinder(g, C_TRUE, a_side, L=L_short)
        m = core.measure(mask_of(hit), to_uint16_mm(depth), K, g, 0.001, t=0.1 * i)
        statuses.append(m.status)
        assert m.detected
        assert np.linalg.norm(m.position - C_TRUE) < 0.01, (z_target, m.status, m.position)
        assert angle_deg(m.axis, a_side) < 5.0
        if m.status == 'fallback':
            assert m.depth_m == pytest.approx(z_target, abs=0.01)   # current-camera depth, not the old one
    assert statuses[0] == 'depth' and statuses[-1] == 'fallback'
    assert statuses.count('fallback') >= 2   # 0.17 and 0.15 m are inside the min-depth range


def test_expired_fallback_still_reports_the_blob():
    """detected=False but pixel_u/v and blob_area_px filled (gripper manager counts it as seen)."""
    g = camera_pose()
    _, hit = render_cylinder(g, C_TRUE, A_TRUE)
    m = RocketDetectorCore().measure(mask_of(hit), np.zeros((H, W), np.uint16), K, g, 0.001, t=0.0)
    assert not m.detected and m.blob_area_px == hit.sum() and m.pixel_u > 0 and m.pixel_v > 0
