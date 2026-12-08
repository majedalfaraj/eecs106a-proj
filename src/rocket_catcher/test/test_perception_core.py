"""perception_core tests (no ROS). Hue wrap ported from v3 test_hsv_core.py; the cloud tests are new
(synthetic colored point clouds instead of v3's synthetic images).
"""
import numpy as np
import pytest

from rocket_catcher import perception_core as pc
from rocket_catcher.kinematics import exp_so3, make_g

ORANGE = (5, 22, 120, 80)
RED_WRAP = (170, 8, 120, 70)


def hsv_rows(h, s=200, v=200, n=1):
    return np.tile(np.array([h, s, v], dtype=np.uint8), (n, 1))


# ----------------------------------------------------------------------------- color
def test_unpack_rgb_and_hsv():
    rgb = np.array([[255, 128, 0], [10, 20, 30]], dtype=np.uint32)
    packed = ((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).astype(np.uint32).view(np.float32)
    assert np.array_equal(pc.unpack_rgb(packed), rgb.astype(np.uint8))
    hsv = pc.rgb_to_hsv(pc.unpack_rgb(packed))
    assert 10 <= hsv[0, 0] <= 20 and hsv[0, 1] == 255         # orange: hue ~15 (OpenCV 0..179)
    assert pc.rgb_to_hsv(np.zeros((0, 3), np.uint8)).shape == (0, 3)


def test_hsv_mask_plain_range():
    hsv = np.vstack([hsv_rows(4), hsv_rows(10), hsv_rows(23), hsv_rows(10, s=100), hsv_rows(10, v=50)])
    assert pc.hsv_mask(hsv, *ORANGE).tolist() == [False, True, False, False, False]


def test_red_hue_wrap_around():
    """v3 test_hsv_core: red sits at both ends of the hue circle; h_min > h_max wraps through 0."""
    hsv = np.vstack([hsv_rows(h) for h in (0, 5, 8, 9, 90, 169, 170, 179)])
    assert pc.hue_wraps(*RED_WRAP[:2])
    assert pc.hsv_mask(hsv, *RED_WRAP).tolist() == [True, True, True, False, False, False, True, True]
    # works on images too ((H, W, 3), as in the tuner)
    img = np.stack([hsv_rows(175, n=4), hsv_rows(90, n=4)])
    assert pc.hsv_mask(img, *RED_WRAP).tolist() == [[True] * 4, [False] * 4]


# ----------------------------------------------------------------------------- synthetic clouds
def cylinder_surface(center, axis, radius=0.0125, length=0.165, n=400, cam=None, rng=None):
    """Points on the camera-facing half of a cylinder (what the RealSense sees)."""
    rng = rng or np.random.default_rng(0)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(a, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    pts = []
    while len(pts) < n:
        s = rng.uniform(-length / 2, length / 2)
        th = rng.uniform(0, 2 * np.pi)
        p = center + s * a + radius * (np.cos(th) * u + np.sin(th) * w)
        normal = np.cos(th) * u + np.sin(th) * w
        if cam is None or normal @ (cam - p) > 0:
            pts.append(p)
    return np.array(pts)


def scene(g_base_cam, rocket_center, axis=(0, 0, 1.0), extra=None, rng=None):
    """Cloud in the CAMERA frame + HSV: an orange rocket, gray background, optional extra orange blob."""
    rng = rng or np.random.default_rng(1)
    cam = g_base_cam[:3, 3]
    rocket = cylinder_surface(np.asarray(rocket_center, float), axis, cam=cam, rng=rng)
    background = rng.uniform([-0.5, 0.9, -0.2], [0.5, 1.0, 0.8], size=(2000, 3))
    parts = [(rocket, hsv_rows(14, n=len(rocket))), (background, hsv_rows(100, s=30, v=120, n=len(background)))]
    if extra is not None:
        parts.append((extra, hsv_rows(14, n=len(extra))))
    P = np.vstack([p for p, _ in parts])
    H = np.vstack([h for _, h in parts])
    g_cam_base = np.linalg.inv(g_base_cam)
    return pc.transform_points(P, g_cam_base), H


def camera_looking_along_y(height=0.45):
    """Camera at (0, 0.2, height) looking along base +y (optical z = base y, optical y = base -z)."""
    R = np.column_stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    return make_g(R, [0.0, 0.2, height])


BOX = ((-0.8, 0.1, -0.15), (0.8, 0.85, 1.0))


def test_detect_rocket_centroid_axis_and_pushback():
    g = camera_looking_along_y()
    c_true = np.array([0.05, 0.55, 0.40])
    pts, hsv = scene(g, c_true)
    det = pc.detect_rocket(pts, hsv, g, ORANGE, *BOX, pushback=0.015)
    assert det.found, det.reason
    assert det.axis is not None and det.axis[2] > 0.99            # vertical, pointing up
    # surface centroid is ~(pi/4) r = 1.2 cm in front of the body axis; push-back by r leaves < 6 mm error
    assert np.linalg.norm(det.centroid - c_true) < 0.006
    no_push = pc.detect_rocket(pts, hsv, g, ORANGE, *BOX, pushback=0.0)
    assert no_push.centroid[1] < c_true[1] - 0.008                # without it the point sits toward the camera
    assert abs(det.top[2] - (c_true[2] + 0.075 * 0.9)) < 0.01     # 95th percentile of the body length
    assert det.n_inliers > 100 and det.n_color >= det.n_inliers


def test_detect_rejects_far_blob_and_box():
    g = camera_looking_along_y()
    c_true = np.array([0.0, 0.55, 0.40])
    shirt = np.random.default_rng(3).uniform([0.4, 0.6, 0.1], [0.5, 0.7, 0.3], size=(80, 3))   # same color, far
    pts, hsv = scene(g, c_true, extra=shirt)
    det = pc.detect_rocket(pts, hsv, g, ORANGE, *BOX)
    assert det.found and np.linalg.norm(det.centroid - c_true) < 0.008
    # a box that excludes the rocket: nothing found, and a reason is given
    det = pc.detect_rocket(pts, hsv, g, ORANGE, (-0.8, 0.1, 0.6), (0.8, 0.85, 1.0))
    assert not det.found and 'box' in det.reason


def test_min_points_and_wrong_color():
    g = camera_looking_along_y()
    pts, hsv = scene(g, [0.0, 0.55, 0.4])
    assert not pc.detect_rocket(pts, hsv, g, (60, 80, 120, 80), *BOX).found      # green range: nothing
    det = pc.detect_rocket(pts[:5], hsv[:5], g, ORANGE, *BOX, min_points=30)
    assert not det.found and 'color' in det.reason
    assert not pc.detect_rocket(np.zeros((0, 3)), np.zeros((0, 3), np.uint8), g, ORANGE, *BOX).found


def test_short_visible_part_gives_no_axis():
    """Only a short stub visible (camera too close / cut by the image): no PCA axis is reported."""
    g = camera_looking_along_y()
    rng = np.random.default_rng(2)
    stub = cylinder_surface(np.array([0.0, 0.55, 0.4]), [0, 0, 1], length=0.02, cam=g[:3, 3], rng=rng)
    det = pc.detect_rocket(pc.transform_points(stub, np.linalg.inv(g)), hsv_rows(14, n=len(stub)), g,
                           ORANGE, *BOX, min_points=30)
    assert det.found and det.axis is None


def test_tilted_rocket_axis():
    g = camera_looking_along_y()
    a = exp_so3([0.3, 0, 0]) @ np.array([0, 0, 1.0])
    pts, hsv = scene(g, [0.0, 0.55, 0.40], axis=-a)           # sign of the input axis does not matter
    det = pc.detect_rocket(pts, hsv, g, ORANGE, *BOX)
    assert det.axis is not None and det.axis @ a > 0.995


def test_robust_cluster_and_push_back():
    p = np.vstack([np.zeros((50, 3)), np.ones((5, 3))])
    assert pc.robust_cluster(p, 0.1).sum() == 50
    assert pc.robust_cluster(p, 0.0).all()
    q = pc.push_back([1.0, 1.0, 0.5], [0.0, 1.0, 2.0], 0.1)
    assert np.allclose(q, [1.1, 1.0, 0.5])                    # horizontal only


# ----------------------------------------------------------------------------- profiles
def test_profile_yaml_roundtrip_and_param_lines(tmp_path):
    path = tmp_path / 'red.yaml'
    path.write_text(pc.rocket_params_yaml(170, 8, 140, 70, color='red'))
    params = pc.load_rocket_params(str(path))
    assert params == {'rocket_h_min': 170, 'rocket_h_max': 8, 'rocket_s_min': 140, 'rocket_v_min': 70}
    assert pc.param_set_commands(params)[0] == 'ros2 param set /process_pointcloud rocket_h_min 170'


@pytest.mark.parametrize('color', ['orange', 'red'])
def test_shipped_profiles_load(color):
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    params = pc.load_rocket_params(os.path.join(here, '..', 'config', 'rockets', f'{color}.yaml'))
    assert set(pc.HSV_PARAMS) <= set(params)


# ----------------------------------------------------------------------------- fake rocket
def test_fake_patterns():
    c = np.array([0.0, 0.55, 0.4])
    assert np.allclose(pc.fake_rocket_position('still', 3.0, c), c)
    assert np.allclose(pc.fake_rocket_position('sway', 1.0, c, 0.08, 4.0), c + [0.08, 0, 0])
    for t in np.linspace(0, 8, 17):
        p = pc.fake_rocket_position('circle', t, c, 0.08, 4.0)
        assert np.isclose(np.linalg.norm(p - c), 0.08) and np.isclose(p[2], c[2])
    with pytest.raises(ValueError):
        pc.fake_rocket_position('jerky', 0.0, c)


def test_project_points_pinhole():
    K = [[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]]
    uv, front = pc.project_points([[0, 0, 1.0], [0.1, -0.05, 2.0], [0, 0, -1.0]], K)
    assert front.tolist() == [True, True, False]
    assert np.allclose(uv[0], [320, 240]) and np.allclose(uv[1], [350, 225])
