"""Tests for gripper_core (module 8). Run without ROS:
    cd src/rocket_catcher && python3 -m pytest -q test/test_gripper_manager.py
"""
import numpy as np
import pytest

from catcher_kinematics import exp_so3, inverse_se3, make_g
from rocket_catcher.gripper_core import (
    GraspChecker, GripperStateMachine, JawRegion, SlipWatch, axis_vector, expected_centroid_tcp,
    held_axis_tcp, project_point, to_tcp)


# ------------------------------------------------------------------ state machine
def test_closing_becomes_closed_after_close_time():
    sm = GripperStateMachine('open', close_time=0.6, open_time=0.5)
    assert sm.request_close(10.0) is True
    assert sm.state == 'closing'
    assert sm.tick(10.3) is False and sm.state == 'closing'
    assert sm.tick(10.59) is False and sm.state == 'closing'
    assert sm.tick(10.6) is True and sm.state == 'closed'
    assert sm.tick(11.0) is False
    # and back open with open_time
    assert sm.request_open(12.0) is True and sm.state == 'opening'
    assert not sm.tick(12.4)
    assert sm.tick(12.5) and sm.state == 'open'


def test_noop_when_already_there():
    sm = GripperStateMachine('closed')
    assert sm.request_close(0.0) is False
    assert sm.handle_request('close', 0.0) == (False, True, 'already closed')
    assert sm.toggles_in_flight == 0
    sm.set_grasp_result('holding')
    assert sm.request_close(0.1) is False        # holding counts as closed
    sm2 = GripperStateMachine('open')
    assert sm2.handle_request('open', 0.0) == (False, True, 'already open')
    assert sm2.handle_request('close', 0.0) == (True, True, 'toggle requested')
    assert sm2.request_close(0.1) is False       # already closing: no second toggle


def test_toggle_failure_rolls_back():
    sm = GripperStateMachine('open', close_time=0.6)
    assert sm.request_close(1.0)
    tid = sm.last_toggle_id
    assert sm.on_toggle_result(False, 1.05, tid) is True
    assert sm.state == 'open'
    assert not sm.tick(5.0) and sm.state == 'open'
    # success does not change anything, motion continues
    assert sm.request_close(6.0)
    assert sm.on_toggle_result(True, 6.05, sm.last_toggle_id) is False
    assert sm.tick(6.6) and sm.state == 'closed'


def test_failure_of_older_toggle_makes_state_unknown():
    sm = GripperStateMachine('open', close_time=0.6, open_time=0.6)
    sm.request_close(0.0)
    first = sm.last_toggle_id
    sm.request_open(0.1)                       # reverse mid-closing: second toggle in flight
    assert sm.state == 'opening'
    assert sm.on_toggle_result(False, 0.2, first)
    assert sm.state == 'unknown'
    assert sm.toggles_in_flight == 0
    assert sm.on_toggle_result(True, 0.3) is False   # late answer of the second toggle is ignored


def test_rollback_restores_motion_timer():
    sm = GripperStateMachine('open', close_time=0.6, open_time=0.6)
    sm.request_close(0.0)
    sm.on_toggle_result(True, 0.01)
    sm.request_open(0.2)
    sm.on_toggle_result(False, 0.25)            # the open toggle failed: still closing since t=0
    assert sm.state == 'closing'
    assert sm.tick(0.6) and sm.state == 'closed'


def test_unknown_initial_state():
    sm = GripperStateMachine('unknown', open_time=0.6)
    # closing blind is refused
    assert sm.handle_request('close', 0.0) == (False, False, 'gripper state unknown: call open first')
    assert sm.state == 'unknown'
    needs, ok, msg = sm.handle_request('open', 1.0)
    assert needs and ok and 'assuming' in msg
    assert sm.assumed_from_unknown
    assert sm.state == 'opening'
    assert sm.tick(1.6) and sm.state == 'open'
    # failed toggle from unknown goes back to unknown
    sm2 = GripperStateMachine('unknown')
    sm2.request_open(0.0)
    sm2.on_toggle_result(False, 0.1)
    assert sm2.state == 'unknown'
    with pytest.raises(ValueError):
        GripperStateMachine('holding')


def test_grasp_results_only_when_closed():
    sm = GripperStateMachine('open')
    assert sm.set_grasp_result('holding') is False and sm.state == 'open'
    sm = GripperStateMachine('closed')
    assert sm.set_grasp_result('missed') and sm.state == 'missed'
    assert sm.request_open(0.0) and sm.state == 'opening'


# ------------------------------------------------------------------ geometry
def test_expected_centroid_points_up():
    # tcp with approach z, closing y -> body along +-x of tcp. grasp_offset -0.03 -> centroid 3 cm toward the nose.
    c = expected_centroid_tcp('z', 'y', -0.03)
    assert np.allclose(c, [-0.03, 0, 0])        # z x y = -x
    # tcp rotated so that its +x points up in base: the sign flips to keep the nose up
    R = exp_so3([0, -np.pi / 2, 0])             # rotates x to +z
    assert np.allclose(R @ [1, 0, 0], [0, 0, 1])
    c_up = expected_centroid_tcp('z', 'y', -0.03, R)
    assert np.allclose(c_up, [0.03, 0, 0])
    assert (R @ c_up)[2] > 0
    assert np.allclose(axis_vector('-y'), [0, -1, 0])
    with pytest.raises(ValueError):
        expected_centroid_tcp('z', '-z', -0.03)


def _tcp_pose():
    R = exp_so3([0, -np.pi / 2, 0])             # tcp x axis = base up
    return make_g(R, np.array([0.4, 0.1, 0.5]))


# ------------------------------------------------------------------ grasp check 3D
def test_grasp_check_3d_holding_vs_missed():
    g = _tcp_pose()
    c_tcp = expected_centroid_tcp('z', 'y', -0.03, g[:3, :3])
    rng = np.random.default_rng(0)

    def run(offset_tcp, noise):
        chk = GraspChecker(verify_window=0.3, hold_tol=0.025, spread_tol=0.01)
        chk.start(0.0, c_tcp)
        t = 0.0
        while True:
            p_base = (g @ np.append(c_tcp + offset_tcp + rng.normal(0, noise, 3), 1.0))[:3]
            chk.add_state(t, to_tcp(g, p_base))
            chk.add_measurement(t, True, True, 320, 240, 3000)
            res = chk.update(t)
            if res is not None:
                return res
            t += 0.01

    res = run(np.array([0.0, 0.005, 0.0]), 0.002)
    assert res.result == 'holding' and res.method == '3d'
    assert res.error < 0.025 and res.held_p_tcp is not None
    res = run(np.array([0.0, 0.0, 0.06]), 0.002)     # rocket 6 cm beyond the fingertips
    assert res.result == 'missed' and res.method == '3d'
    res = run(np.zeros(3), 0.02)                      # mean ok-ish but scattered: not clamped
    assert res.result == 'missed'


def test_grasp_check_no_data_is_missed():
    chk = GraspChecker(verify_window=0.3)
    chk.start(0.0, np.zeros(3))
    assert chk.update(0.1) is None
    chk.add_state(0.1, None)
    chk.add_measurement(0.1, False, False, 0, 0, 0)
    res = chk.update(0.31)
    assert res.result == 'missed' and res.method == 'none'
    assert not chk.running


# ------------------------------------------------------------------ grasp check 2D fallback
def test_grasp_check_2d_fallback_with_projection():
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    # camera 13 cm beside the tcp axis, looking along tcp +z; rocket centroid 3 cm along tcp -x
    g_cam_tcp = make_g(np.eye(3), np.array([0.0, -0.13, 0.14]))
    c_tcp = np.array([-0.03, 0.0, 0.0])
    uv = project_point(K, (g_cam_tcp @ np.append(c_tcp, 1))[:3])
    assert np.allclose(uv, [320 + 600 * -0.03 / 0.14, 240 + 600 * -0.13 / 0.14])

    def run(du, area):
        chk = GraspChecker(verify_window=0.3, pixel_tol=40, min_hold_area_px=1500)
        chk.start(0.0, c_tcp, g_cam_tcp, K)
        for i in range(31):
            t = 0.01 * i
            chk.add_state(t, None)                                     # estimator lost it
            chk.add_measurement(t, True, False, uv[0] + du, uv[1], area)  # depth gone
        return chk.update(0.31)

    res = run(15.0, 4000)
    assert res.result == 'holding' and res.method == '2d'
    assert res.error == pytest.approx(15.0)
    assert run(80.0, 4000).result == 'missed'        # blob too far from where the rocket should be
    assert run(0.0, 800).result == 'missed'          # blob too small
    # without camera model the 2D check cannot pass
    chk = GraspChecker()
    chk.start(0.0, c_tcp)
    for i in range(10):
        chk.add_measurement(0.03 * i, True, False, uv[0], uv[1], 4000)
    assert chk.update(0.31).result == 'missed'


def test_mostly_invalid_depth_uses_2d_even_with_valid_states():
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    g_cam_tcp = make_g(np.eye(3), np.array([0.0, 0.0, 0.14]))
    c_tcp = np.zeros(3)
    chk = GraspChecker()
    chk.start(0.0, c_tcp, g_cam_tcp, K)
    for i in range(10):
        t = 0.03 * i
        chk.add_state(t, np.array([0.0, 0.0, 0.2]))        # wildly wrong guessed depth
        chk.add_measurement(t, True, i < 3, 322, 241, 5000)
    res = chk.update(0.31)
    assert res.method == '2d' and res.result == 'holding'


# ------------------------------------------------------------------ slip watch
def test_slip_detection_with_debounce():
    sw = SlipWatch(slip_tol=0.05, slip_time=0.2, lost_time=0.5)
    held = np.array([0.03, 0.0, 0.0])
    sw.start(0.0, held)
    t = 0.0
    # in tolerance
    for _ in range(10):
        t += 0.01
        sw.update_position(t, held + [0, 0.02, 0])
        assert not sw.check(t)
    # short glitch above slip_tol (0.1 s < slip_time) -> no slip
    for _ in range(10):
        t += 0.01
        sw.update_position(t, held + [0, 0.08, 0])
        assert not sw.check(t)
    t += 0.01
    sw.update_position(t, held)
    assert not sw.check(t)
    # sustained drift -> slip only after slip_time
    t_start = t + 0.01
    slipped_at = None
    for _ in range(40):
        t += 0.01
        sw.update_position(t, held + [0, 0, 0.1])
        if sw.check(t):
            slipped_at = t
            break
    assert slipped_at is not None
    assert 0.2 <= slipped_at - t_start <= 0.23
    assert 'drifted' in sw.reason


def test_slip_when_rocket_lost_and_reference_from_first_sample():
    sw = SlipWatch(slip_tol=0.05, slip_time=0.2, lost_time=0.5)
    sw.start(0.0, None)                       # 2D grasp check: no 3D reference yet
    sw.update_position(0.1, [0.1, 0.2, 0.3])  # becomes the reference
    sw.update_position(0.2, [0.1, 0.21, 0.3])
    assert not sw.check(0.2)
    sw.update_seen(0.5)                       # blob still seen
    assert not sw.check(0.9)
    assert sw.check(1.01) and 'no rocket data' in sw.reason
    sw.resume(2.0)
    assert not sw.check(2.1)


# ------------------------------------------------------------------ image-plane slip watch (no depth)
def _hold_frames(sw, t, n, u, v, area, depth_valid=False):
    for _ in range(n):
        t += 0.01
        sw.update_pixel(t, u, v, area, depth_valid)
        if sw.check(t):
            return t, True
    return t, False


def test_image_slip_on_pixel_drift_with_debounce():
    sw = SlipWatch(slip_time=0.2, lost_time=0.5, pixel_tol=60.0, area_frac=0.4)
    sw.start(0.0, None, uv_held=[300.0, 250.0], area_held=5000.0)
    t, slipped = _hold_frames(sw, 0.0, 20, 330, 260, 4800)         # within 60 px
    assert not slipped
    t, slipped = _hold_frames(sw, t, 10, 400, 250, 4800)           # 100 px glitch for 0.1 s
    assert not slipped
    t, slipped = _hold_frames(sw, t, 1, 300, 250, 5000)
    assert not slipped
    t0 = t + 0.01
    t, slipped = _hold_frames(sw, t, 40, 400, 250, 4800)           # sustained
    assert slipped and 0.2 <= t - t0 <= 0.23
    assert 'px' in sw.reason


def test_image_slip_on_area_drop():
    sw = SlipWatch(slip_time=0.2, pixel_tol=60.0, area_frac=0.4)
    sw.start(0.0, None, uv_held=[300.0, 250.0], area_held=5000.0)
    t, slipped = _hold_frames(sw, 0.0, 30, 300, 250, 2500)         # 50 %: still held
    assert not slipped
    t, slipped = _hold_frames(sw, t, 40, 300, 250, 1500)           # 30 % < 40 %: leaving the jaws
    assert slipped and 'area' in sw.reason


def test_depth_guesses_do_not_trigger_3d_slip():
    sw = SlipWatch(slip_tol=0.05, slip_time=0.2, pixel_tol=60.0)
    sw.start(0.0, np.zeros(3), uv_held=[300.0, 250.0], area_held=5000.0)
    t = 0.0
    for _ in range(50):          # estimator positions are wild depth guesses, but the blob stays put
        t += 0.01
        sw.update_position(t, [0.0, 0.0, 0.2], depth_valid=False)
        sw.update_pixel(t, 305, 252, 4900, depth_valid=False)
        assert not sw.check(t)
    for _ in range(50):          # with valid depth the 3D check is in charge (pixel check ignored)
        t += 0.01
        sw.update_position(t, [0.0, 0.0, 0.01], depth_valid=True)
        sw.update_pixel(t, 500, 252, 4900, depth_valid=True)
        assert not sw.check(t)


def test_grasp_result_carries_blob_reference():
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    g_cam_tcp = make_g(np.eye(3), np.array([0.0, 0.0, 0.14]))
    chk = GraspChecker()
    chk.start(0.0, np.zeros(3), g_cam_tcp, K)
    for i in range(10):
        chk.add_measurement(0.03 * i, True, False, 322 + (i % 2), 241, 5000 + 10 * i)
    res = chk.update(0.31)
    assert res.result == 'holding'
    assert np.allclose(res.held_uv, [322.5, 241]) and res.held_area == pytest.approx(5045)
    # slip watch without a given reference takes the first blob
    sw = SlipWatch()
    sw.start(0.0)
    sw.update_pixel(0.01, 100, 100, 3000)
    assert np.allclose(sw.uv_held, [100, 100]) and sw.area_held == 3000


# ------------------------------------------------------------------ jaw region (occlusion-proof grasp check)
# Wrist camera as in robot.yaml (camera_xyz [-0.025, 0.13, 0], camera_rpy [0.6, 0, 0], tcp_xyz [0, 0, 0.14]),
# 640x480 with a 69 deg horizontal FOV. In the tcp frame the held rocket axis is +x (approach z, closing y,
# tcp x up), which this camera sees as the image u direction through the grasp point at about (382, 170).
# The pixel numbers below are blob centroids the detector measured in the MuJoCo sim with this camera.
F_CAM = 320.0 / np.tan(np.radians(34.5))
K_CAM = np.array([[F_CAM, 0, 320.0], [0, F_CAM, 240.0], [0, 0, 1]])
G_CAM_TCP = inverse_se3(make_g(exp_so3([0.6, 0.0, 0.0]), np.array([-0.025, 0.13, 0.0]))) @ \
    make_g(np.eye(3), np.array([0.0, 0.0, 0.14]))
N_TCP = np.array([1.0, 0.0, 0.0])           # held rocket axis in the tcp frame (tail -> nose)
C_TCP = 0.03 * N_TCP                         # planned centroid for grasp_offset -0.03


def test_held_axis_matches_expected_centroid():
    R = exp_so3([0, -np.pi / 2, 0])             # tcp x axis = base up
    n = held_axis_tcp('z', 'y', R)
    assert np.allclose(n, [1, 0, 0]) and (R @ n)[2] > 0
    assert np.allclose(expected_centroid_tcp('z', 'y', -0.03, R), -(-0.03) * n)
    with pytest.raises(ValueError):
        held_axis_tcp('z', 'z')


def test_jaw_region_3d_cone():
    reg = JawRegion(C_TCP, N_TCP, rocket_length=0.15, max_tilt_deg=20.0)
    assert np.allclose(reg.apex, 0.0)                     # apex = grasp point = tcp origin
    assert reg.coords_3d([0.07, 0.01, 0.0]) == pytest.approx((0.07, 0.01))
    assert reg.inside_3d([0.07, 0.0, 0.01], 0.025)        # grasped 4 cm lower than planned: still held
    assert reg.inside_3d([0.10, 0.0, 0.05], 0.025)        # 10 cm along the body, pivoted 5 cm off: inside the cone
    assert not reg.inside_3d([0.0, 0.0, 0.06], 0.025)     # 6 cm beyond the fingertips
    assert not reg.inside_3d([0.03, 0.05, 0.0], 0.025)    # beside the jaws
    assert not reg.inside_3d([0.20, 0.0, 0.0], 0.025)     # farther than a rocket length along the axis
    # without an axis: the old ball around the expected centroid
    ball = JawRegion(C_TCP)
    assert ball.inside_3d([0.05, 0.0, 0.0], 0.025) and not ball.inside_3d([0.07, 0.0, 0.0], 0.025)


def test_jaw_region_projects_into_the_wrist_camera():
    reg = JawRegion(C_TCP, N_TCP, 0.15, 20.0, G_CAM_TCP, K_CAM)
    assert reg.has_image
    assert np.allclose(reg.a0, [382, 170], atol=2)
    assert abs(reg.e[1]) < 1e-6                          # the held axis is the image u direction here
    along, perp = reg.coords_px([455.0, 175.0])
    assert along == pytest.approx(455 - reg.a0[0], abs=0.5) and perp == pytest.approx(175 - reg.a0[1], abs=0.5)


def _verify_2d(blobs, axis=N_TCP, **kw):
    """Run a VERIFY window with no depth at all; blobs: list of (u, v, area), cycled over 10 frames."""
    chk = GraspChecker(**kw)
    chk.start(0.0, C_TCP, G_CAM_TCP, K_CAM, axis_tcp=axis)
    for i in range(10):
        u, v, a = blobs[i % len(blobs)]
        chk.add_state(0.03 * i, None)
        chk.add_measurement(0.03 * i, True, False, u, v, a)
    return chk.update(0.31)


@pytest.mark.parametrize('blob', [
    (450.0, 177.0, 14500.0),     # clean grasp, little occlusion (still)
    (490.0, 176.0, 12000.0),     # held, centroid 110 px along the body (yank retry catch)
    (288.0, 142.0, 7000.0),      # held, housing hides the upper half: centroid 95 px the other way
    (599.0, 133.0, 6500.0),      # held, only the nose part visible + pivoted (circle): 217 px along, 37 px off
])
def test_2d_occluded_hold_is_holding(blob):
    res = _verify_2d([blob])
    assert res.result == 'holding' and res.method == '2d', res.reason
    assert res.good_fraction == 1.0 and res.region is not None
    # the old fixed-point check (no axis -> disc of pixel_tol around the projected expected centroid)
    # calls all but the cleanest of these a miss: the bug seen in the sway / circle runs
    if abs(blob[0] - 455.0) > 40:
        assert _verify_2d([blob], axis=None).result == 'missed'


@pytest.mark.parametrize('blob', [
    (409.0, 313.0, 13000.0),     # rocket 3 cm beyond the fingertips, knocked away by the closing jaws
    (401.0, 245.0, 17000.0),     # 5 cm beyond the fingertips, hanging still
    (393.0, 273.0, 17000.0),     # 8 cm beyond
    (419.0, 327.0, 39000.0),     # 6 cm off to the camera side and beyond
    (285.0, 69.0, 2200.0),       # beside the far jaw (small blob, mostly hidden)
])
def test_2d_real_miss_is_missed(blob):
    res = _verify_2d([blob])
    assert res.result == 'missed' and 'jaw region' in res.reason


def test_2d_blob_sliding_through_the_jaws_is_missed():
    # sway run: the rocket was touching both pads but sliding out; its blob ran 90 px in 0.3 s
    blobs = [(469 + 9 * i, 215.0, 13000.0 - 300 * i) for i in range(10)]
    res = _verify_2d(blobs)
    assert res.good_fraction == 1.0                     # every frame is in the jaw region ...
    assert res.result == 'missed' and 'not still' in res.reason   # ... but it is not clamped
    # a slow settle (17 px over the window) is fine
    assert _verify_2d([(461 + 1.7 * i, 179.0, 14000.0) for i in range(10)]).result == 'holding'


def test_3d_check_uses_the_jaw_axis():
    chk = GraspChecker(hold_tol=0.025, spread_tol=0.01)
    for p, expected in (([0.075, 0.003, 0.0], 'holding'),    # grasped 4.5 cm off plan along the body
                        ([0.03, 0.0, 0.06], 'missed')):     # 6 cm beyond the fingertips
        chk.start(0.0, C_TCP, axis_tcp=N_TCP)
        for i in range(10):
            chk.add_state(0.03 * i, np.array(p))
            chk.add_measurement(0.03 * i, True, True, 0, 0, 0)
        res = chk.update(0.31)
        assert res.method == '3d' and res.result == expected, res.reason


# ------------------------------------------------------------------ slip watch with the jaw region
def _held_slip_watch(area=6500.0, **kw):
    reg = JawRegion(C_TCP, N_TCP, 0.15, 20.0, G_CAM_TCP, K_CAM)
    sw = SlipWatch(**kw)
    sw.start(0.0, None, uv_held=[599.0, 133.0], area_held=area, region=reg)
    return sw


def test_slip_region_ignores_occlusion_changes_while_held():
    # circle run, rocket held all along: it pivots in the jaws and another piece of it joins the blob,
    # so the centroid jumps 110 px along the body and the area doubles. The old check (60 px from the
    # grasp-time centroid) called this a slip.
    sw = _held_slip_watch(slip_time=0.2, lost_time=0.5, pixel_tol=60.0, area_frac=0.4)
    t = 0.0
    for u, v, a in [(599, 133, 6500)] * 20 + [(595, 152, 7600)] * 10 + [(488, 164, 13000)] * 30 + \
                   [(522, 180, 12700)] * 30:
        t += 0.01
        sw.update_pixel(t, u, v, a, depth_valid=False)
        sw.update_position(t, [-0.4, 0.0, -0.7], depth_valid=False)     # depth-less guesses are ignored
        assert not sw.check(t), sw.reason


def test_slip_region_blob_leaving_the_jaws():
    sw = _held_slip_watch(slip_time=0.2, pixel_tol=60.0, area_frac=0.4)
    t = 0.0
    for _ in range(10):
        t += 0.01
        sw.update_pixel(t, 450, 175, 6400)
        assert not sw.check(t)
    t0, slipped = t, False
    for _ in range(40):                # rocket swung out in front of the jaws (no depth yet)
        t += 0.01
        sw.update_pixel(t, 400, 330, 6000)
        if sw.check(t):
            slipped = True
            break
    assert slipped and 0.2 < t - t0 <= 0.23 and 'outside' in sw.reason


def test_slip_region_yank_with_valid_depth():
    # MuJoCo yank of a clamped rocket: it is pulled up through the jaws; once out it is far enough for
    # valid depth (the image-position check is then off), the blob shrinks to ~30 % and the 3D centroid
    # leaves the jaw region. Either the area or the 3D check must call it within ~0.5 s.
    sw = _held_slip_watch(area=15000.0, slip_tol=0.05, slip_time=0.2, pixel_tol=60.0, area_frac=0.4)
    frames = [  # (u, v, area, depth_valid, p_tcp)
        (477, 186, 13200, False, None), (541, 183, 10100, True, [-0.02, -0.008, 0.04]),
        (574, 185, 9000, False, None), (559, 185, 10800, False, None), (583, 175, 12300, True, [0.078, -0.014, 0.032]),
        (598, 161, 7600, True, [0.097, -0.027, 0.024]), (598, 161, 7600, True, [0.097, -0.027, 0.024]),
        (611, 133, 4500, True, [0.123, -0.048, 0.024]), (613, 114, 4000, True, [0.134, -0.069, 0.03]),
        (612, 96, 4300, True, [0.143, -0.09, 0.035]), (618, 69, 3500, True, [0.164, -0.127, 0.035]),
        (620, 64, 3100, True, [0.181, -0.151, 0.048]), (620, 69, 3000, True, [0.196, -0.166, 0.07]),
        (617, 74, 3500, True, [0.202, -0.174, 0.075]), (614, 84, 3900, True, [0.202, -0.171, 0.083]),
        (606, 103, 3500, True, [0.198, -0.16, 0.094]), (606, 103, 3500, True, [0.198, -0.16, 0.094]),
    ]
    t, slipped_at = 0.0, None
    for u, v, a, dv, p in frames:          # 30 Hz frames
        for _ in range(3):
            t += 0.01
            sw.update_pixel(t, u, v, a, dv)
            if p is not None:
                sw.update_position(t, p, dv)
            if slipped_at is None and sw.check(t):
                slipped_at = t
    assert slipped_at is not None and slipped_at <= 0.5, (slipped_at, sw.reason)


def test_slip_region_3d_ignores_bias_along_the_body():
    sw = _held_slip_watch(slip_tol=0.05, slip_time=0.2)
    t = 0.0
    for _ in range(50):        # partial depth puts the centroid 6 cm up the body: still between the jaws
        t += 0.01
        sw.update_position(t, [0.09, -0.005, 0.035], depth_valid=True)
        assert not sw.check(t)
    for _ in range(25):        # 11 cm beyond the fingertips: gone
        t += 0.01
        sw.update_position(t, [0.075, -0.03, 0.11], depth_valid=True)
    assert sw.check(t) and 'off the jaw axis' in sw.reason
