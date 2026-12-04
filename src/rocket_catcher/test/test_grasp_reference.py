"""grasp_reference tests (no ROS). Ported from v3 test/test_grasp_reference.py. Changes: v4 default roll is
closing_axis '-x' (tests that check v3's column layout pass 'y' explicitly); RETREAT goes to the recorded
search pose (no standoff ramp); STOP replaces INIT / SAFE_STOP; the search pose is never clamped."""
import numpy as np
import pytest

from rocket_catcher.grasp_reference import (GraspReference, axis_vector, build_grasp_rotation,
                                            clamp_to_workspace, in_workspace, standoff_profile)
from rocket_catcher.kinematics import exp_so3, rotation_error_angle, so3_to_R3

D0 = 0.15


def rocket(p, v=(0, 0, 0), a=(0, 0, 1), w=(0, 0, 0), valid=True):
    return dict(position=np.array(p, float), velocity=np.array(v, float), axis=np.array(a, float),
                angular_velocity=np.array(w, float), valid=valid)


def is_rotation(R):
    return np.allclose(R.T @ R, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1.0) < 1e-9


def tilted_axis():
    a = np.array([0.2, -0.1, 1.0])
    return a / np.linalg.norm(a)


def vee(W):
    return so3_to_R3(0.5 * (W - W.T))


def search_pose(p=(0.25, 0.35, 0.60)):
    g = np.eye(4)
    g[:3, :3] = exp_so3([np.pi, 0, 0])          # gripper pointing down, far from the TRACK orientation
    g[:3, 3] = p
    return g


# ---------------------------------------------------------------- rotation
def test_rotation_v3_config_columns():
    a = tilted_axis()
    n = np.array([0.0, 1.0, 0.0])
    n = n - n.dot(a) * a
    n /= np.linalg.norm(n)
    R = build_grasp_rotation(a, n, 'z', 'y')
    assert is_rotation(R)
    assert np.allclose(R, np.column_stack([a, np.cross(n, a), n]))


def test_default_roll_puts_camera_above_the_jaws():
    """v4 default (approach z, closing -x): wrist/tcp +y (where the lab camera is mounted) = +a."""
    a = tilted_axis()
    n = np.array([0.0, 1.0, 0.0])
    n = n - n.dot(a) * a
    n /= np.linalg.norm(n)
    R = build_grasp_rotation(a, n)
    assert is_rotation(R)
    assert np.allclose(R[:, 1], a) and np.allclose(R[:, 2], n) and np.allclose(R[:, 0], -np.cross(n, a))


@pytest.mark.parametrize('approach,closing', [('-y', 'x'), ('x', '-z'), ('-z', '-x'), ('y', 'z')])
def test_rotation_permuted_config(approach, closing):
    a = tilted_axis()
    n = np.array([1.0, 0.3, 0.0])
    n = n - n.dot(a) * a
    n /= np.linalg.norm(n)
    R = build_grasp_rotation(a, n, approach, closing)
    assert is_rotation(R)
    assert np.allclose(R @ axis_vector(approach), n)
    assert np.allclose(R @ axis_vector(closing), np.cross(n, a))
    long_axis = 3 - int(np.argmax(np.abs(axis_vector(approach)))) - int(np.argmax(np.abs(axis_vector(closing))))
    assert np.allclose(np.abs(R[:, long_axis] @ a), 1.0)


def test_same_axis_rejected():
    with pytest.raises(ValueError):
        GraspReference(approach_axis='z', closing_axis='-z')
    with pytest.raises(ValueError):
        axis_vector('w')


# ---------------------------------------------------------------- pose geometry
def test_track_pose_standoff_and_n():
    gr = GraspReference(n_filter_tau=0.0, closing_axis='y')
    a = tilted_axis()
    p_r = np.array([0.1, 0.55, 0.45])
    out = gr.update(0.0, 'TRACK', rocket(p_r, a=a))
    assert out['active'] and out['reachable']
    p_g = p_r + gr.grasp_offset * a
    n = out['n']
    assert abs(np.linalg.norm(n) - 1.0) < 1e-12
    assert abs(n @ a) < 1e-12                               # n perpendicular to a
    assert n @ np.array([p_g[0], p_g[1], 0.0]) > 0           # points away from the base
    g = out['pose']
    assert np.allclose(g[:3, 3], p_g - D0 * n)               # d0 back from the grasp point along -n
    assert np.isclose(out['standoff'], D0)
    assert np.allclose(g[:3, :3], np.column_stack([a, np.cross(n, a), n]))


def test_degenerate_horizontal_rocket_keeps_previous_n():
    gr = GraspReference(n_filter_tau=0.0)
    gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45]))
    n_prev = gr.n.copy()
    assert np.allclose(n_prev, [0, 1, 0])
    out = gr.update(0.01, 'TRACK', rocket([0.0, 0.55, 0.45], a=[1.0, 0.0, 0.0]))   # horizontal rocket
    assert np.allclose(out['n'], n_prev) and is_rotation(out['pose'][:3, :3])
    out = gr.update(0.02, 'TRACK', rocket([0.0, 0.01, 0.45]))                     # right above the base
    assert np.allclose(out['n'], n_prev)


def test_n_low_pass_limits_flip():
    gr = GraspReference(n_filter_tau=0.2)
    gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45]))
    out = gr.update(0.01, 'TRACK', rocket([0.55, 0.0, 0.45]))   # raw n jumps 90 degrees
    angle = np.arccos(np.clip(out['n'] @ np.array([0, 1.0, 0]), -1, 1))
    expected = np.arctan2(1 - np.exp(-0.01 / 0.2), np.exp(-0.01 / 0.2))
    assert angle < 0.1 and np.isclose(angle, expected, atol=1e-6)


# ---------------------------------------------------------------- standoff profile
def test_min_jerk_standoff_profile():
    T = 1.0
    d, ddot = standoff_profile('APPROACH', 0.0, D0, D0, T)
    assert np.isclose(d, D0) and np.isclose(ddot, 0.0)
    d, ddot = standoff_profile('APPROACH', T, D0, D0, T)
    assert np.isclose(d, 0.0) and np.isclose(ddot, 0.0)
    d, ddot = standoff_profile('APPROACH', 0.5 * T, D0, D0, T)
    assert np.isclose(d, D0 / 2) and ddot < 0
    h = 1e-6
    for t in (0.1, 0.3, 0.7):
        fd = (standoff_profile('APPROACH', t + h, D0, D0, T)[0] - standoff_profile('APPROACH', t - h, D0, D0, T)[0]) / (2 * h)
        assert np.isclose(standoff_profile('APPROACH', t, D0, D0, T)[1], fd, atol=1e-6)
    assert standoff_profile('CLAMP', 0.3, 0.0, D0, T) == (0.0, 0.0)
    assert standoff_profile('VERIFY', 0.3, 0.0, D0, T) == (0.0, 0.0)
    assert standoff_profile('TRACK', 0.3, 0.0, D0, T) == (D0, 0.0)


def test_approach_reaches_grasp_point_at_Ta():
    gr = GraspReference(n_filter_tau=0.0, approach_time=1.0)
    r = rocket([0.0, 0.55, 0.45])
    gr.update(0.0, 'TRACK', r)
    gr.update(0.5, 'APPROACH', r)
    out = gr.update(1.5, 'APPROACH', r)
    p_g = r['position'] + gr.grasp_offset * r['axis']
    assert np.isclose(out['standoff'], 0.0)
    assert np.allclose(out['pose'][:3, 3], p_g)
    assert np.allclose(out['twist'], 0.0)
    out = gr.update(1.6, 'CLAMP', rocket([0.05, 0.55, 0.45]))
    assert np.isclose(out['standoff'], 0.0)


# ---------------------------------------------------------------- feedforward
@pytest.mark.parametrize('mode', ['TRACK', 'APPROACH', 'CLAMP'])
def test_feedforward_matches_finite_difference_moving_rocket(mode):
    v = np.array([0.0, 0.15, 0.2])          # up and radially outward: n stays constant
    p0 = np.array([0.0, 0.5, 0.4])

    def rocket_at(t):
        return rocket(p0 + v * t, v=v)

    gr = GraspReference(n_filter_tau=0.2)
    gr.update(0.0, mode, rocket_at(0.0))
    h = 1e-4
    ts = np.arange(h, 0.4 + 2 * h, h)
    outs = [gr.update(tt, mode, rocket_at(tt)) for tt in ts]
    p_minus, mid, p_plus = outs[-3]['pose'][:3, 3], outs[-2], outs[-1]['pose'][:3, 3]
    V = mid['twist']
    pdot_ff = V[:3] + np.cross(V[3:], mid['pose'][:3, 3])
    assert np.allclose(pdot_ff, (p_plus - p_minus) / (2 * h), atol=1e-6)
    if mode == 'APPROACH':
        assert np.linalg.norm(pdot_ff - v) > 0.05            # the standoff rate really is in there


def test_feedforward_with_tilt_rate():
    wx = 0.8
    p_r = np.array([0.0, 0.55, 0.45])

    def rocket_at(t):
        return rocket(p_r, a=exp_so3([wx * t, 0, 0]) @ np.array([0, 0, 1.0]), w=[wx, 0, 0])

    gr = GraspReference(n_filter_tau=0.0, use_omega_ff=1.0)
    gr.update(0.0, 'CLAMP', rocket_at(0.0))
    h, t = 1e-5, 0.3
    gm, mid, gp_ = (gr.update(tt, 'CLAMP', rocket_at(tt)) for tt in (t - h, t, t + h))
    gm, gp_ = gm['pose'], gp_['pose']
    V, p = mid['twist'], mid['pose'][:3, 3]
    w_fd = vee((gp_[:3, :3] - gm[:3, :3]) / (2 * h) @ mid['pose'][:3, :3].T)
    assert np.allclose(V[3:], [wx, 0, 0])
    assert np.allclose(w_fd, V[3:], atol=1e-5)
    assert np.allclose(V[:3] + np.cross(V[3:], p), (gp_[:3, 3] - gm[:3, 3]) / (2 * h), atol=1e-6)


# ---------------------------------------------------------------- BRAKE / HOLD
def test_brake_decelerates_and_stops():
    v = np.array([0.3, 0.0, 0.1])
    p0 = np.array([0.0, 0.55, 0.45])
    gr = GraspReference(brake_decel=0.5)
    for k in range(10):
        t = 0.01 * k
        last = gr.update(t, 'CLAMP', rocket(p0 + v * t, v=v))
    pose0 = last['pose'].copy()
    t_b0, T_b = 0.1, np.linalg.norm(v) / 0.5
    speeds, positions = [], []
    ts = np.arange(0.0, T_b + 0.5, 0.01)
    for tau in ts:
        out = gr.update(t_b0 + tau, 'BRAKE', None)          # rocket state ignored
        speeds.append(np.linalg.norm(out['twist'][:3]))
        positions.append(out['pose'][:3, 3])
        assert np.allclose(out['pose'][:3, :3], pose0[:3, :3]) and np.allclose(out['twist'][3:], 0.0)
    speeds = np.array(speeds)
    assert np.isclose(speeds[0], np.linalg.norm(v))
    assert np.allclose(-np.diff(speeds[ts < T_b - 0.01]) / 0.01, 0.5, atol=1e-6)
    assert np.all(speeds[ts >= T_b] < 1e-12)
    assert np.allclose(positions[-1], pose0[:3, 3] + v * T_b / 2)
    out = gr.update(t_b0 + 5.0, 'HOLD', rocket([0.3, 0.3, 0.3]))
    assert np.allclose(out['pose'][:3, 3], positions[-1]) and np.allclose(out['twist'], 0.0) and out['active']


def test_brake_position_integrates_velocity():
    v = np.array([0.0, 0.2, 0.2])
    gr = GraspReference(brake_decel=0.5)
    gr.update(0.0, 'VERIFY', rocket([0.0, 0.55, 0.45], v=v))
    dt = 1e-3
    prev = gr.update(0.001, 'BRAKE', None)
    for k in range(2, 300):
        out = gr.update(0.001 + (k - 1) * dt, 'BRAKE', None)
        fd = (out['pose'][:3, 3] - prev['pose'][:3, 3]) / dt
        assert np.allclose(fd, 0.5 * (out['twist'][:3] + prev['twist'][:3]), atol=1e-9)
        prev = out


# ---------------------------------------------------------------- workspace, invalid state, other modes
def test_workspace_clamp_sets_unreachable():
    gr = GraspReference()
    out = gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 1.5], v=[0.0, 0.0, 0.3]))
    assert not out['reachable']
    assert np.isclose(out['pose'][2, 3], gr.wmax[2])
    assert out['twist'][2] <= 0.0                       # no push further up
    assert gr.update(0.01, 'TRACK', rocket([0.0, 0.55, 0.45]))['reachable']


def test_min_radius_clamp_and_in_workspace():
    p, pdot, clamped = clamp_to_workspace([0.0, 0.1, 0.4], [0.0, -0.2, 0.1], [-1, -1, 0], [1, 1, 1], 0.25)
    assert clamped and np.isclose(np.hypot(p[0], p[1]), 0.25)
    assert np.allclose(pdot, [0.0, 0.0, 0.1])
    assert in_workspace([0.0, 0.5, 0.4], [-1, -1, 0], [1, 1, 1], 0.25)
    assert not in_workspace([0.0, 0.1, 0.4], [-1, -1, 0], [1, 1, 1], 0.25)


def test_invalid_state_holds_last_reference():
    gr = GraspReference()
    good = gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45], v=[0.1, 0, 0]))
    out = gr.update(0.01, 'TRACK', rocket([0.3, 0.3, 0.3], valid=False))
    assert out['active'] and np.allclose(out['pose'], good['pose']) and np.allclose(out['twist'], 0.0)
    out = gr.update(0.02, 'APPROACH', None)
    assert out['active'] and np.allclose(out['pose'], good['pose'])


def test_search_retreat_and_stop():
    gr = GraspReference()
    assert not gr.update(0.0, 'SEARCH', None)['active']          # no search pose recorded yet
    g = search_pose()
    gr.set_search_pose(g)
    out = gr.update(0.01, 'SEARCH', rocket([0.0, 0.55, 0.45]))
    assert out['active'] and np.allclose(out['pose'], g) and np.allclose(out['twist'], 0.0)
    out = gr.update(0.02, 'STOP', rocket([0.0, 0.55, 0.45]))
    assert not out['active'] and np.allclose(out['twist'], 0.0)
    # RETREAT also goes to the search pose
    gr = GraspReference(blend_time=0.0)
    gr.set_search_pose(g)
    gr.update(0.0, 'CLAMP', rocket([0.0, 0.55, 0.45]))
    out = gr.update(0.1, 'RETREAT', rocket([0.0, 0.55, 0.45]))
    assert out['active'] and np.allclose(out['pose'], g)


def test_search_pose_is_not_clamped():
    """The start pose is where the operator left the arm; clamping it would move the arm at startup."""
    gr = GraspReference()
    g = search_pose((0.0, 0.05, 0.95))          # above wmax and inside rmin
    assert not in_workspace(g[:3, 3], gr.wmin, gr.wmax, gr.rmin)
    gr.set_search_pose(g)
    out = gr.update(0.0, 'SEARCH', None)
    assert np.allclose(out['pose'], g) and out['reachable']
    # blending into it (from a TRACK pose) is not clamped either, and ends exactly there
    gr = GraspReference(blend_time=0.5)
    gr.set_search_pose(g)
    gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45]))
    for t in np.arange(0.01, 0.7, 0.01):
        out = gr.update(t, 'RETREAT', None)
    assert np.allclose(out['pose'], g) and not out['blending']


# ---------------------------------------------------------------- pose blend
def test_blend_no_jump_at_mode_change_and_completes():
    v = np.array([0.0, 0.1, 0.05])
    p0 = np.array([0.0, 0.5, 0.45])

    def rocket_at(t):
        return rocket(p0 + v * t, v=v)

    dt = 0.01
    sched = [(k * dt, 'SEARCH') for k in range(20)] + [(k * dt, 'TRACK') for k in range(20, 120)]
    gr, ref = GraspReference(blend_time=0.5), GraspReference(blend_time=0.0)
    gr.set_search_pose(search_pose())
    ref.set_search_pose(search_pose())
    outs = [gr.update(t, m, rocket_at(t)) for t, m in sched]
    raw = [ref.update(t, m, rocket_at(t)) for t, m in sched]
    assert np.linalg.norm(raw[20]['pose'][:3, 3] - raw[19]['pose'][:3, 3]) > 0.1
    P = np.array([o['pose'][:3, 3] for o in outs])
    assert np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)) < 0.012
    for a, b in zip(outs[:-1], outs[1:]):
        # min-jerk peak rate 1.875 / T times a rotation of at most pi, per 10 ms tick
        assert rotation_error_angle(a['pose'][:3, :3], b['pose'][:3, :3]) < 1.875 * np.pi * dt / 0.5 + 1e-3
        assert is_rotation(b['pose'][:3, :3])
    assert np.allclose(outs[20]['pose'], outs[19]['pose'])
    assert outs[30]['blending'] and not outs[80]['blending']
    for k in range(70, 120):
        assert np.allclose(outs[k]['pose'], raw[k]['pose'], atol=1e-12)
        assert np.allclose(outs[k]['twist'], raw[k]['twist'], atol=1e-12)


@pytest.mark.parametrize('moving', [False, True])
def test_blend_feedforward_matches_finite_difference(moving):
    v = np.array([0.0, 0.12, 0.08]) if moving else np.zeros(3)
    p0 = np.array([0.0, 0.5, 0.45])

    def rocket_at(t):
        return rocket(p0 + v * t, v=v)

    gr = GraspReference(blend_time=0.5)
    gr.set_search_pose(search_pose())
    gr.update(0.0, 'SEARCH', None)
    h = 1e-4
    ts = np.arange(0.01, 0.3 + 2 * h, h)
    outs = [gr.update(t, 'TRACK', rocket_at(t)) for t in ts]
    for i in (500, 1500, len(outs) - 2):
        gm, mid, gp_ = outs[i - 1]['pose'], outs[i], outs[i + 1]['pose']
        V, p = mid['twist'], mid['pose'][:3, 3]
        w_fd = vee((gp_[:3, :3] - gm[:3, :3]) / (2 * h) @ mid['pose'][:3, :3].T)
        assert np.allclose(V[:3] + np.cross(V[3:], p), (gp_[:3, 3] - gm[:3, 3]) / (2 * h), atol=1e-5)
        assert np.allclose(V[3:], w_fd, atol=1e-5)
        assert np.linalg.norm(V[3:]) > 0.1


def test_no_blend_into_approach_or_brake_without_jump():
    r = rocket([0.0, 0.55, 0.45], v=[0.2, 0.0, 0.0])
    gr, ref = GraspReference(blend_time=0.5), GraspReference(blend_time=0.0)
    sched = [(0.0, 'TRACK'), (0.01, 'TRACK'), (0.02, 'APPROACH'), (0.5, 'APPROACH'), (1.03, 'APPROACH'),
             (1.04, 'CLAMP'), (1.05, 'VERIFY'), (1.06, 'BRAKE'), (1.07, 'BRAKE')]
    for (t, m) in sched:
        a, b = gr.update(t, m, r), ref.update(t, m, r)
        assert np.allclose(a['pose'], b['pose']) and np.allclose(a['twist'], b['twist']), m
    assert np.isclose(np.linalg.norm(a['twist'][:3]), 0.2 - 0.5 * 0.01)
    gr = GraspReference(blend_time=0.5)
    before = gr.update(0.0, 'TRACK', r)['pose']
    assert np.allclose(gr.update(0.01, 'CLAMP', r)['pose'], before)   # a real 15 cm jump IS blended


def test_blend_after_hold_and_from_tcp_pose():
    gr = GraspReference(blend_time=0.5)
    gr.set_search_pose(search_pose())
    gr.update(0.0, 'CLAMP', rocket([0.0, 0.55, 0.45]))
    held = gr.update(0.1, 'HOLD', None)['pose']
    assert np.allclose(gr.update(0.2, 'RETREAT', None)['pose'], held)    # blend starts at the hold pose
    # STOP -> SEARCH: no active reference before, so start at the measured tcp pose
    gr.update(0.3, 'STOP', None)
    tcp = np.eye(4)
    tcp[:3, 3] = [0.3, 0.3, 0.3]
    assert np.allclose(gr.update(0.4, 'SEARCH', None, tcp_pose=tcp)['pose'], tcp)
    assert np.allclose(gr.update(0.9, 'SEARCH', None, tcp_pose=tcp)['pose'], search_pose())


def test_blind_approach_finishes_toward_the_last_valid_rocket_state():
    """No rocket state at the end of APPROACH (camera too close): the standoff keeps closing on the last
    seen grasp point, with zero feedforward (it used to freeze, so APPROACH never ended)."""
    gr = GraspReference(n_filter_tau=0.0, approach_time=1.0, blend_time=0.0)
    r = rocket([0.0, 0.55, 0.45], v=[0.1, 0.0, 0.0])
    gr.update(0.0, 'TRACK', r)
    gr.update(0.01, 'APPROACH', r)
    gr.update(0.6, 'APPROACH', r)
    lost = rocket([0.3, 0.3, 0.3], valid=False)
    mid = gr.update(0.8, 'APPROACH', lost)
    assert 0.0 < mid['standoff'] < D0 and np.allclose(mid['twist'][3:], 0.0)
    assert np.allclose(mid['twist'][:3] + np.cross(mid['twist'][3:], mid['pose'][:3, 3]), -mid['n'] *
                       standoff_profile('APPROACH', 0.79, D0, D0, 1.0)[1])   # only the standoff rate
    out = gr.update(1.2, 'APPROACH', None)
    p_g = r['position'] + gr.grasp_offset * r['axis']
    assert np.isclose(out['standoff'], 0.0) and np.allclose(out['pose'][:3, 3], p_g)
    # TRACK and CLAMP still hold the last reference
    held = gr.update(1.3, 'CLAMP', lost)
    assert np.allclose(held['pose'], out['pose']) and np.allclose(held['twist'], 0.0)
    # a new follow phase (after SEARCH) forgets the old rocket
    gr.update(2.0, 'SEARCH', None)
    gr.update(2.1, 'TRACK', None)
    assert gr._last_rocket is None


# ---------------------------------------------------------------- paced approach
def _approach_setup():
    gr = GraspReference(n_filter_tau=0.0, approach_time=1.0, blend_time=0.0)
    r = rocket([0.0, 0.55, 0.45])
    start = gr.update(0.0, 'TRACK', r)['pose']
    gr.update(0.01, 'APPROACH', r, tcp_pose=start)
    return gr, r, start


def test_paced_approach_matches_the_timed_profile_when_the_arm_keeps_up():
    gr, r, _ = _approach_setup()
    for k in range(1, 50):
        t = 0.01 + 0.02 * k
        prev = gr._last_pose.copy()                       # the arm sits exactly on the last reference
        out = gr.update(t, 'APPROACH', r, tcp_pose=prev)
        d, ddot = standoff_profile('APPROACH', t - 0.01, D0, D0, 1.0)
        assert np.isclose(out['standoff'], d) and gr.pace == 1.0


def test_paced_approach_waits_for_a_stuck_arm():
    """Arm stuck at the TRACK pose: the standoff stops shrinking once the lag reaches approach_lag_stop,
    and the feedforward along n drops to zero, so the reference cannot run away (lab: aborts at 5.5 cm)."""
    gr, r, start = _approach_setup()
    for k in range(1, 200):
        out = gr.update(0.01 + 0.01 * k, 'APPROACH', r, tcp_pose=start)
        lag = np.linalg.norm(out['pose'][:3, 3] - start[:3, 3])
        assert lag <= gr.approach_lag_stop + 0.005
    assert out['standoff'] > D0 - gr.approach_lag_stop - 0.005 and gr.pace < 1e-3
    v = out['twist'][:3] + np.cross(out['twist'][3:], out['pose'][:3, 3])
    assert np.allclose(v, 0.0, atol=1e-4)
    # the arm catches up: the approach resumes and finishes
    for k in range(1, 300):
        out = gr.update(2.0 + 0.01 * k, 'APPROACH', r, tcp_pose=gr._last_pose.copy())
    assert np.isclose(out['standoff'], 0.0)


def test_pace_rate_is_linear_between_the_limits():
    gr, r, start = _approach_setup()
    g = gr._last_pose.copy()
    for lag, rate in ((0.0, 1.0), (0.02, 1.0), (0.03, 0.5), (0.04, 0.0), (0.1, 0.0)):
        tcp = g.copy()
        tcp[:3, 3] += [0.0, lag, 0.0]
        assert np.isclose(gr.pace_rate(tcp), rate)
    assert gr.pace_rate(None) == 1.0
    with pytest.raises(ValueError):
        GraspReference(approach_lag_ok=0.05, approach_lag_stop=0.04)


# ---------------------------------------------------------------- real-rocket smoothing and coasting
def test_target_smoothing_low_passes_a_jump():
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0, target_tau=0.1)
    r0 = rocket([0.0, 0.55, 0.45])
    p0 = gr.update(0.0, 'TRACK', r0)['pose'][:3, 3].copy()
    r1 = rocket([0.0, 0.55, 0.47])                       # 2 cm detection jump
    p1 = gr.update(0.01, 'TRACK', r1)['pose'][:3, 3]
    jump = p1[2] - p0[2]
    assert 0.0 < jump < 0.2 * 0.02                        # alpha = 1 - exp(-0.1) ~ 0.095
    for k in range(2, 200):
        out = gr.update(0.01 * k, 'TRACK', r1)
    assert np.isclose(out['pose'][2, 3] - p0[2], 0.02, atol=1e-4)
    # off by default: the jump goes straight through
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0)
    p0 = gr.update(0.0, 'TRACK', r0)['pose'][:3, 3].copy()
    assert np.isclose(gr.update(0.01, 'TRACK', r1)['pose'][2, 3] - p0[2], 0.02)


def test_track_coasts_on_recent_points_and_then_holds():
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0, coast_time=0.45)
    gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45]))
    moved = dict(rocket([0.05, 0.55, 0.45], v=[0.3, 0, 0], valid=False), n_points=2, measurement_age=0.1)
    out = gr.update(0.05, 'TRACK', moved)
    p_g = moved['position'] + gr.grasp_offset * moved['axis']
    assert np.allclose(out['pose'][:3, 3], p_g - D0 * out['n']) and np.allclose(out['twist'], 0.0)
    old = dict(moved, measurement_age=0.6, position=np.array([0.3, 0.3, 0.3]))
    held = gr.update(0.1, 'TRACK', old)                  # too old: hold the last reference
    assert np.allclose(held['pose'], out['pose'])
    empty = dict(moved, n_points=0, position=np.zeros(3))
    assert np.allclose(gr.update(0.15, 'TRACK', empty)['pose'], out['pose'])
    # coasting off by default
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0)
    first = gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45]))
    assert np.allclose(gr.update(0.05, 'TRACK', moved)['pose'], first['pose'])


def test_center_camera_puts_the_camera_axis_on_the_rocket_and_fades_out():
    cxy = np.array([-0.025, 0.13])
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0, center_camera=1.0, camera_xy=cxy, approach_time=1.0)
    r = rocket([0.0, 0.55, 0.45])
    out = gr.update(0.0, 'TRACK', r)
    g = out['pose']
    cam = g[:3, 3] + g[:3, :2] @ cxy                       # camera position minus its offset along n
    n = out['n']
    off_axis = (r['position'] - cam) - ((r['position'] - cam) @ n) * n
    assert np.linalg.norm(off_axis) < 1e-9                  # camera optical axis (along n) through the rocket
    gr.update(0.01, 'APPROACH', r)
    end = gr.update(1.2, 'APPROACH', r)
    p_g = r['position'] + gr.grasp_offset * r['axis']
    assert np.allclose(end['pose'][:3, 3], p_g)              # jaws on the grasp point at the end
    # feedforward matches the finite difference mid-approach
    a = gr.update(0.5, 'APPROACH', r)
    b = gr.update(0.501, 'APPROACH', r)
    v_fd = (b['pose'][:3, 3] - a['pose'][:3, 3]) / 0.001
    assert np.allclose(a['twist'][:3], v_fd, atol=2e-3)


def test_smoothing_has_no_lag_on_a_steady_motion():
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0, target_tau=0.1)
    v = np.array([0.2, 0.0, 0.0])
    for k in range(300):
        t = 0.01 * k
        out = gr.update(t, 'TRACK', rocket([0.0 + v[0] * t, 0.55, 0.45], v=v))
    raw = GraspReference(n_filter_tau=0.0, blend_time=0.0)
    raw.update(0.0, 'TRACK', rocket([0.0 + v[0] * (t - 0.01), 0.55, 0.45], v=v))   # same n history not needed:
    ref = raw.update(t, 'TRACK', rocket([v[0] * t, 0.55, 0.45], v=v))            # n_filter_tau = 0
    assert np.allclose(out['pose'][:3, 3], ref['pose'][:3, 3], atol=1e-3)


def test_blind_end_dead_reckons_along_the_rocket_velocity():
    gr = GraspReference(n_filter_tau=0.0, blend_time=0.0, approach_time=1.0, blind_extrapolation=0.3)
    v = np.array([0.2, 0.0, 0.0])
    r = rocket([0.0, 0.55, 0.45], v=v)
    gr.update(0.0, 'TRACK', r)
    gr.update(0.01, 'APPROACH', r)
    gr.update(0.6, 'APPROACH', r)
    lost = rocket([9.0, 9.0, 9.0], valid=False)
    mid = gr.update(0.7, 'APPROACH', lost)                   # 0.1 s after the last view: still heading along v
    assert np.allclose(mid['twist'][:3] + mid['n'] * standoff_profile('APPROACH', 0.69, D0, D0, 1.0)[1], v)
    out = gr.update(1.2, 'APPROACH', lost)                   # 0.6 s after the last view: capped at 0.3 s
    p_g = r['position'] + v * 0.3 + gr.grasp_offset * r['axis']
    assert np.isclose(out['standoff'], 0.0) and np.allclose(out['pose'][:3, 3], p_g)
    assert np.allclose(out['twist'], 0.0)                    # past the cap: no feedforward
    clamp = gr.update(1.3, 'CLAMP', lost)                    # CLAMP keeps heading too
    assert np.allclose(clamp['pose'][:3, 3], p_g)
