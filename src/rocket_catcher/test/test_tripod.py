"""tripod.py: self-calibration from the rocket seen by both cameras, and the approach fallback."""
import numpy as np
import pytest

from rocket_catcher import tripod as tp


def rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


R_TRUE = rot([0.3, -1.0, 0.4], 2.1)
T_TRUE = np.array([0.9, 1.3, 0.45])


def swing_points(n=200, noise=0.0, seed=0):
    """Rocket positions (base_link) of a hand-moved swing, and the same points in the tripod frame."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 6, n)
    p_b = np.column_stack((0.2 * np.sin(2.1 * s), 0.6 + 0.08 * np.cos(1.3 * s), 0.35 + 0.1 * np.sin(0.9 * s)))
    p_t = (p_b - T_TRUE) @ R_TRUE          # p_t = R^T (p_b - t)
    return p_t + rng.normal(0, noise, p_t.shape), p_b


def test_fit_rigid_recovers_the_tripod_pose():
    p_t, p_b = swing_points()
    R, t = tp.fit_rigid(p_t, p_b)
    assert np.allclose(R, R_TRUE, atol=1e-9) and np.allclose(t, T_TRUE, atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_robust_fit_accepts_noisy_pairs_and_ignores_wrong_ones():
    p_t, p_b = swing_points(noise=0.005)
    p_t[::10] += 0.3                               # 10% wrong detections (other pink things)
    res = tp.robust_fit(p_t, p_b)
    assert res.ok, res.reason
    assert res.rms < 0.01
    assert np.linalg.norm(res.t - T_TRUE) < 0.02
    assert np.degrees(np.arccos((np.trace(res.R.T @ R_TRUE) - 1) / 2)) < 2.0


def test_robust_fit_waits_for_enough_pairs_and_spread():
    p_t, p_b = swing_points(n=30)
    assert not tp.robust_fit(p_t, p_b).ok                    # too few
    line_b = np.column_stack((np.linspace(-0.2, 0.2, 200), np.full(200, 0.6), np.full(200, 0.3)))
    line_t = (line_b - T_TRUE) @ R_TRUE
    res = tp.robust_fit(line_t, line_b)                       # all on one line: rotation unknown
    assert not res.ok and 'spread' in res.reason


def test_robust_fit_ignores_another_pink_object_seen_by_the_tripod():
    p_t, p_b = swing_points(noise=0.005)
    p_t[::3] = [0.4, -0.2, 2.5]                    # a third of the tripod detections are a static pink thing
    res = tp.robust_fit(p_t, p_b)
    assert res.ok, res.reason
    assert np.linalg.norm(res.t - T_TRUE) < 0.02


def test_robust_fit_says_which_camera_is_wrong():
    p_t, p_b = swing_points(noise=0.005)
    rng = np.random.default_rng(3)
    p_t[: int(0.7 * len(p_t))] = rng.uniform(-1, 1, (int(0.7 * len(p_t)), 3)) + [0, 0, 2]   # tripod sees junk
    res = tp.robust_fit(p_t, p_b)
    assert not res.ok and 'TRIPOD' in res.reason


def test_robust_fit_refuses_a_bad_match():
    p_t, p_b = swing_points(noise=0.04)
    assert not tp.robust_fit(p_t, p_b).ok


def test_still_valid_notices_a_moved_tripod():
    p_t, p_b = swing_points()
    R, t = tp.fit_rigid(p_t, p_b)
    assert tp.still_valid(R, t, p_t, p_b)[0]
    moved_t = (p_b - (T_TRUE + [0.1, 0, 0])) @ R_TRUE
    ok, err = tp.still_valid(R, t, moved_t, p_b)
    assert not ok and err == pytest.approx(0.1, abs=1e-6)


def test_interpolate_track():
    times, pts = [0.0, 0.1, 0.4], [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert np.allclose(tp.interpolate_track(times, pts, 0.05), [0.5, 0, 0])
    assert tp.interpolate_track(times, pts, 0.2) is None          # gap 0.3 s: the rocket was lost
    assert tp.interpolate_track(times, pts, 0.5) is None          # after the track


def test_quaternion_matches_rotation():
    q = tp.rot_to_quat_xyzw(R_TRUE)
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(R, R_TRUE, atol=1e-9)


# ---------------------------------------------------------------------------- fallback
B = np.array([0.01, -0.02, 0.005])          # what is left of the calibration error


def hover(fb, t0=0.0, n=30):
    for i in range(n):
        t = t0 + i / 30
        p = np.array([0.1, 0.6, 0.3])
        fb.add_wrist(t, p)
        assert fb.add_tripod(t + 0.005, p - B, 'TRACK') is None     # TRACK never uses the tripod
    return t0 + n / 30


def test_fallback_only_when_the_wrist_lost_it_in_the_approach():
    fb = tp.TripodFallback()
    t = hover(fb)
    fb.set_mode('APPROACH', 'TRACK')
    assert np.allclose(fb.offset, B)
    fb.add_wrist(t, [0.1, 0.6, 0.3])
    assert fb.add_tripod(t + 0.03, [0, 0, 0], 'APPROACH') is None   # wrist fresh: wrist only
    out = fb.add_tripod(t + 0.2, [0.1, 0.6, 0.3] - B, 'CLAMP')     # wrist 0.2 s old: tripod + b
    assert np.allclose(out, [0.1, 0.6, 0.3]) and fb.used == 1
    fb.set_mode('VERIFY', 'CLAMP')
    assert fb.add_tripod(t + 0.5, [0.1, 0.6, 0.3], 'VERIFY') is None   # held rocket: never
    assert fb.offset is None


def test_fallback_skips_a_try_with_a_big_offset_or_no_pairs():
    fb = tp.TripodFallback()
    fb.set_mode('APPROACH', 'TRACK')                       # no TRACK pairs at all
    assert fb.add_tripod(1.0, [0, 0, 0], 'APPROACH') is None
    fb = tp.TripodFallback()
    for i in range(30):
        fb.add_wrist(i / 30, [0.1, 0.6, 0.3])
        fb.add_tripod(i / 30, [0.1, 0.6, 0.3 - 0.08], 'TRACK')   # 8 cm apart: bad calibration
    fb.set_mode('APPROACH', 'TRACK')
    assert fb.offset is None and fb.add_tripod(2.0, [0, 0, 0], 'APPROACH') is None


# ---------------------------------------------------------------------------- handover
def going_in(fb, t0=0.0):
    t = hover(fb, t0)
    fb.set_mode('APPROACH', 'TRACK')
    return t


def test_handover_far_out_behaves_like_fallback():
    fb = tp.TripodFallback()
    t = going_in(fb)
    fb.set_standoff(0.14)                                   # still above the 0.10 handover
    fb.add_wrist(t, [0.1, 0.6, 0.3])
    assert fb.add_tripod(t + 0.03, [0.1, 0.6, 0.3] - B, 'APPROACH') is None
    assert fb.wrist_allowed(t + 0.04, 'APPROACH')


def test_handover_tripod_steers_and_wrist_is_dropped_while_tripod_is_fresh():
    fb = tp.TripodFallback()
    t = going_in(fb)
    fb.set_standoff(0.08)
    fb.add_wrist(t, [0.1, 0.6, 0.3])                        # wrist still fresh, but too close to trust
    out = fb.add_tripod(t + 0.02, [0.1, 0.6, 0.3] - B, 'APPROACH')
    assert np.allclose(out, [0.1, 0.6, 0.3]) and fb.handover_standoff == pytest.approx(0.08)
    assert not fb.wrist_allowed(t + 0.05, 'APPROACH')
    assert fb.wrist_allowed(t + 0.2, 'APPROACH')            # tripod silent > 0.1 s: wrist again
    assert fb.source(t + 0.1) == 'tripod' and fb.source(t + 0.5) == 'wrist'
    out = fb.add_tripod(t + 0.3, [0.1, 0.6, 0.3] - B, 'CLAMP')
    assert out is not None                                  # CLAMP always tripod-steered
    fb.set_mode('VERIFY', 'CLAMP')
    assert fb.wrist_allowed(t + 0.31, 'VERIFY') and fb.add_tripod(t + 0.32, [0, 0, 0], 'VERIFY') is None


def test_handover_step_limit_pulls_a_bad_frame_in():
    fb = tp.TripodFallback()
    t = going_in(fb)
    fb.set_standoff(0.05)
    pred = np.array([0.1, 0.6, 0.3])
    out = fb.add_tripod(t + 0.02, pred + [0.2, 0, 0] - B, 'APPROACH', pred=pred)   # a hand 20 cm away
    assert np.allclose(out, pred + [0.03, 0, 0])


def test_modes_off_and_fallback():
    fb = tp.TripodFallback(tp.FallbackParams(mode='off'))
    t = going_in(fb)
    fb.set_standoff(0.05)
    assert fb.add_tripod(t + 0.5, [0.1, 0.6, 0.3], 'CLAMP') is None and fb.wrist_allowed(t + 0.5, 'CLAMP')
    fb = tp.TripodFallback(tp.FallbackParams(mode='fallback'))
    t = going_in(fb)
    fb.set_standoff(0.05)
    fb.add_wrist(t, [0.1, 0.6, 0.3])
    assert fb.add_tripod(t + 0.02, [0.1, 0.6, 0.3], 'APPROACH') is None             # wrist fresh: wrist only
    assert fb.wrist_allowed(t + 0.03, 'APPROACH')


# ---------------------------------------------------------------------------- board calibration file
def write_board_yaml(path, t=(0.4, 0.9, 0.05), q=(0.0, 0.0, 0.0, 1.0), parent='base_link'):
    path.write_text(f"""parent_frame: {parent}
child_frame: tripod_color_optical_frame
translation_xyz_m: [{t[0]}, {t[1]}, {t[2]}]
rotation_xyzw: [{q[0]}, {q[1]}, {q[2]}, {q[3]}]
matrix_4x4: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
sample_count: 20
translation_spread_m: {{rms: 0.002, max: 0.004}}
rotation_spread_deg: {{rms: 0.3, max: 0.6}}
""")


def test_load_board_calibration(tmp_path):
    f = tmp_path / 'table.yaml'
    q = tp.rot_to_quat_xyzw(R_TRUE)
    write_board_yaml(f, q=q)
    b = tp.load_board_calibration(f)
    assert b.frame == 'tripod_color_optical_frame' and '20 samples' in b.text
    assert np.allclose(b.g_base_cam[:3, :3], R_TRUE, atol=1e-9) and np.allclose(b.g_base_cam[:3, 3], [0.4, 0.9, 0.05])
    write_board_yaml(f, parent='world')
    with pytest.raises(ValueError):
        tp.load_board_calibration(f)


def test_board_health_trips_only_after_hold():
    g = np.eye(4)
    g[:3, :3], g[:3, 3] = R_TRUE, T_TRUE
    p_t, p_b = swing_points(n=60)
    h = tp.BoardHealth(limit=0.04, hold=5.0, window=40)
    assert h.update(0.0, g, list(p_t), list(p_b)) and h.error < 1e-6
    shifted = list(p_b + [0.06, 0, 0])                       # the table camera was bumped 6 cm
    assert h.update(1.0, g, list(p_t), shifted)              # bad, but not for 5 s yet
    assert not h.update(6.5, g, list(p_t), shifted)
    assert h.update(7.0, g, list(p_t), list(p_b))            # good again resets
