"""Tests for grasp_reference_core (run: python3 -m pytest -q test/test_grasp_reference.py)."""
import numpy as np
import pytest

from catcher_kinematics import exp_so3, rotation_error_angle, vee
from rocket_catcher.grasp_reference_core import (GraspReference, axis_vector, build_grasp_rotation,
                                                 clamp_to_workspace, standoff_profile)

D0 = 0.10


def rocket(p, v=(0, 0, 0), a=(0, 0, 1), w=(0, 0, 0), valid=True):
    return dict(position=np.array(p, float), velocity=np.array(v, float), axis=np.array(a, float),
                angular_velocity=np.array(w, float), valid=valid)


def is_rotation(R):
    return np.allclose(R.T @ R, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1.0) < 1e-9


def tilted_axis():
    a = np.array([0.2, -0.1, 1.0])
    return a / np.linalg.norm(a)


# ---------------------------------------------------------------- rotation
def test_rotation_default_config_columns():
    a = tilted_axis()
    n = np.array([0.0, 1.0, 0.0])
    n = n - n.dot(a) * a
    n /= np.linalg.norm(n)
    R = build_grasp_rotation(a, n, 'z', 'y')
    assert is_rotation(R)
    assert np.allclose(R, np.column_stack([a, np.cross(n, a), n]))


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
    long_axis = [i for i in range(3) if i not in (np.argmax(np.abs(axis_vector(approach))),
                                                   np.argmax(np.abs(axis_vector(closing))))][0]
    assert np.allclose(np.abs(R[:, long_axis] @ a), 1.0)


def test_same_axis_rejected():
    with pytest.raises(ValueError):
        GraspReference(approach_axis='z', closing_axis='-z')


# ---------------------------------------------------------------- pose geometry
def test_track_pose_standoff_and_n():
    gr = GraspReference(n_filter_tau=0.0)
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
    assert np.isclose(np.linalg.norm(g[:3, 3] - p_g), D0)
    assert np.isclose(out['standoff'], D0)
    assert is_rotation(g[:3, :3])
    assert np.allclose(g[:3, :3], np.column_stack([a, np.cross(n, a), n]))


def test_degenerate_horizontal_rocket_keeps_previous_n():
    gr = GraspReference(n_filter_tau=0.0)
    gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45]))
    n_prev = gr.n.copy()
    assert np.allclose(n_prev, [0, 1, 0])
    # Rocket swings to horizontal (axis along x): keep n.
    out = gr.update(0.01, 'TRACK', rocket([0.0, 0.55, 0.45], a=[1.0, 0.0, 0.0]))
    assert np.allclose(out['n'], n_prev)
    assert is_rotation(out['pose'][:3, :3])
    # Grasp point right above the base (h ~ 0): keep n as well.
    out = gr.update(0.02, 'TRACK', rocket([0.0, 0.01, 0.45]))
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
    d, ddot = standoff_profile('APPROACH', 0.0, D0, D0, T, 0.8)
    assert np.isclose(d, D0) and np.isclose(ddot, 0.0)
    d, ddot = standoff_profile('APPROACH', T, D0, D0, T, 0.8)
    assert np.isclose(d, 0.0) and np.isclose(ddot, 0.0)
    d, ddot = standoff_profile('APPROACH', 0.5 * T, D0, D0, T, 0.8)
    assert np.isclose(d, D0 / 2) and ddot < 0
    # ddot matches the derivative of d
    h = 1e-6
    for t in (0.1, 0.3, 0.7):
        fd = (standoff_profile('APPROACH', t + h, D0, D0, T, 0.8)[0]
              - standoff_profile('APPROACH', t - h, D0, D0, T, 0.8)[0]) / (2 * h)
        assert np.isclose(standoff_profile('APPROACH', t, D0, D0, T, 0.8)[1], fd, atol=1e-6)
    # RETREAT goes 0 -> d0
    assert np.isclose(standoff_profile('RETREAT', 0.0, 0.0, D0, T, 0.8)[0], 0.0)
    d, ddot = standoff_profile('RETREAT', 0.8, 0.0, D0, T, 0.8)
    assert np.isclose(d, D0) and np.isclose(ddot, 0.0)
    assert standoff_profile('CLAMP', 0.3, 0.0, D0, T, 0.8) == (0.0, 0.0)
    assert standoff_profile('TRACK', 0.3, 0.0, D0, T, 0.8) == (D0, 0.0)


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
    # CLAMP keeps d = 0 while following
    out = gr.update(1.6, 'CLAMP', rocket([0.05, 0.55, 0.45]))
    assert np.isclose(out['standoff'], 0.0)
    # RETREAT starts at 0 and ends at d0
    out = gr.update(2.0, 'RETREAT', r)
    assert np.isclose(out['standoff'], 0.0)
    out = gr.update(2.8, 'RETREAT', r)
    assert np.isclose(out['standoff'], D0)


# ---------------------------------------------------------------- feedforward
def test_feedforward_matches_finite_difference_moving_rocket():
    # Rocket moves up and radially outward (n stays constant) while the standoff closes.
    v = np.array([0.0, 0.15, 0.2])
    p0 = np.array([0.0, 0.5, 0.4])

    def rocket_at(t):
        return rocket(p0 + v * t, v=v)

    for mode, t in (('TRACK', 0.4), ('APPROACH', 0.4), ('RETREAT', 0.3)):
        gr = GraspReference(n_filter_tau=0.2)
        gr.update(0.0, 'TRACK' if mode != 'RETREAT' else 'CLAMP', rocket_at(0.0))
        gr.update(0.0001, mode, rocket_at(0.0001))
        h = 1e-4
        ts = np.arange(0.0001, t + 2 * h, h)
        outs = [gr.update(tt, mode, rocket_at(tt)) for tt in ts]
        p_minus, mid, p_plus = outs[-3]['pose'][:3, 3], outs[-2], outs[-1]['pose'][:3, 3]
        pdot_fd = (p_plus - p_minus) / (2 * h)
        V = mid['twist']
        pdot_ff = V[:3] + np.cross(V[3:], mid['pose'][:3, 3])
        assert np.allclose(pdot_ff, pdot_fd, atol=1e-6), mode
        if mode == 'APPROACH':
            assert np.linalg.norm(pdot_ff - v) > 0.05     # the standoff rate really is in there


def test_feedforward_with_tilt_rate():
    # Rocket tilts about the base x axis (toward/away from the robot) with use_omega_ff = 1 in CLAMP (d = 0):
    # the whole grasp frame rotates rigidly with w, and the grasp point moves with w x (grasp_offset a).
    wx = 0.8
    p_r = np.array([0.0, 0.55, 0.45])

    def rocket_at(t):
        R = exp_so3([wx * t, 0, 0])
        return rocket(p_r, a=R @ np.array([0, 0, 1.0]), w=[wx, 0, 0])

    gr = GraspReference(n_filter_tau=0.0, use_omega_ff=1.0)
    gr.update(0.0, 'CLAMP', rocket_at(0.0))
    h = 1e-5
    t = 0.3
    gm, mid, gp_ = (gr.update(tt, 'CLAMP', rocket_at(tt)) for tt in (t - h, t, t + h))
    gm, gp_ = gm['pose'], gp_['pose']
    V = mid['twist']
    p = mid['pose'][:3, 3]
    pdot_fd = (gp_[:3, 3] - gm[:3, 3]) / (2 * h)
    Rdot = (gp_[:3, :3] - gm[:3, :3]) / (2 * h)
    w_fd = vee(Rdot @ mid['pose'][:3, :3].T)
    assert np.allclose(V[3:], [wx, 0, 0])
    assert np.allclose(w_fd, V[3:], atol=1e-5)
    assert np.allclose(V[:3] + np.cross(V[3:], p), pdot_fd, atol=1e-6)


# ---------------------------------------------------------------- BRAKE / HOLD
def test_brake_decelerates_and_stops():
    v = np.array([0.3, 0.0, 0.1])          # tangential motion; only feedforward speed matters here
    p0 = np.array([0.0, 0.55, 0.45])
    gr = GraspReference(brake_decel=0.5)
    for k in range(10):
        t = 0.01 * k
        last = gr.update(t, 'CLAMP', rocket(p0 + v * t, v=v))
    pose0 = last['pose'].copy()
    t_b0 = 0.1
    T_b = np.linalg.norm(v) / 0.5
    speeds, positions = [], []
    ts = np.arange(0.0, T_b + 0.5, 0.01)
    for tau in ts:
        out = gr.update(t_b0 + tau, 'BRAKE', None)          # rocket state ignored
        speeds.append(np.linalg.norm(out['twist'][:3]))
        positions.append(out['pose'][:3, 3])
        assert np.allclose(out['pose'][:3, :3], pose0[:3, :3])   # orientation held
        assert np.allclose(out['twist'][3:], 0.0)
    speeds = np.array(speeds)
    assert np.isclose(speeds[0], np.linalg.norm(v))
    decel = -np.diff(speeds[ts < T_b - 0.01]) / 0.01
    assert np.allclose(decel, 0.5, atol=1e-6)               # constant deceleration = brake_decel
    assert np.all(speeds[ts >= T_b] < 1e-12)                # stopped after T_b
    assert np.allclose(positions[-1], pose0[:3, 3] + v * T_b / 2)
    # HOLD keeps the final pose with zero twist
    out = gr.update(t_b0 + 5.0, 'HOLD', rocket([0.3, 0.3, 0.3]))
    assert np.allclose(out['pose'], gr._hold_pose) and np.allclose(out['pose'][:3, 3], positions[-1])
    assert np.allclose(out['twist'], 0.0) and out['active']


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
    assert np.isclose(out['pose'][2, 3], 0.90)
    assert out['twist'][2] <= 0.0                       # no push further up
    out = gr.update(0.01, 'TRACK', rocket([0.0, 0.55, 0.45]))
    assert out['reachable']


def test_min_radius_clamp():
    p, pdot, clamped = clamp_to_workspace([0.0, 0.1, 0.4], [0.0, -0.2, 0.1], [-1, -1, 0], [1, 1, 1], 0.25)
    assert clamped and np.isclose(np.hypot(p[0], p[1]), 0.25)
    assert np.allclose(pdot, [0.0, 0.0, 0.1])           # inward radial part removed, rest kept


def test_invalid_state_holds_last_reference():
    gr = GraspReference()
    good = gr.update(0.0, 'TRACK', rocket([0.0, 0.55, 0.45], v=[0.1, 0, 0]))
    out = gr.update(0.01, 'TRACK', rocket([0.3, 0.3, 0.3], valid=False))
    assert out['active'] and np.allclose(out['pose'], good['pose']) and np.allclose(out['twist'], 0.0)
    out = gr.update(0.02, 'APPROACH', None)
    assert out['active'] and np.allclose(out['pose'], good['pose'])


def test_search_and_safe_stop():
    gr = GraspReference()
    out = gr.update(0.0, 'INIT', None)
    assert not out['active']                            # no search pose yet
    g = np.eye(4)
    g[:3, 3] = [0.1, 0.4, 0.5]
    gr.set_search_pose(g)
    out = gr.update(0.01, 'SEARCH', rocket([0.0, 0.55, 0.45]))
    assert out['active'] and np.allclose(out['pose'], g) and np.allclose(out['twist'], 0.0)
    out = gr.update(0.02, 'SAFE_STOP', rocket([0.0, 0.55, 0.45]))
    assert not out['active'] and np.allclose(out['twist'], 0.0)


def test_init_never_moves_the_arm():
    """INIT (startup, and after a SAFE_STOP reset) must not command motion before the operator's 'g'."""
    gr = GraspReference()
    g = np.eye(4)
    g[:3, 3] = [0.1, 0.4, 0.5]
    gr.set_search_pose(g)
    assert not gr.update(0.0, 'INIT', rocket([0.0, 0.55, 0.45]))['active']
    assert gr.update(0.01, 'SEARCH', None)['active']
    assert not gr.update(0.02, 'INIT', None)['active']


# ---------------------------------------------------------------- pose blend
def _search_pose():
    g = np.eye(4)
    g[:3, :3] = exp_so3([np.pi, 0, 0])          # gripper pointing down, far from the TRACK orientation
    g[:3, 3] = [0.25, 0.35, 0.60]
    return g


def _run(gr, schedule, rocket_at, tcp_pose=None):
    """schedule: list of (t, mode). Returns list of outputs."""
    return [gr.update(t, m, rocket_at(t), tcp_pose=tcp_pose) for t, m in schedule]


def test_blend_no_jump_at_mode_change_and_completes():
    v = np.array([0.0, 0.1, 0.05])
    p0 = np.array([0.0, 0.5, 0.45])

    def rocket_at(t):
        return rocket(p0 + v * t, v=v)

    dt = 0.01
    sched = [(k * dt, 'SEARCH') for k in range(20)] + [(k * dt, 'TRACK') for k in range(20, 120)]
    gr, ref = GraspReference(blend_time=0.5), GraspReference(blend_time=0.0)
    gr.set_search_pose(_search_pose())
    ref.set_search_pose(_search_pose())
    outs, raw = _run(gr, sched, rocket_at), _run(ref, sched, rocket_at)
    # the unblended reference really jumps at SEARCH -> TRACK ...
    assert np.linalg.norm(raw[20]['pose'][:3, 3] - raw[19]['pose'][:3, 3]) > 0.1
    # ... the blended one does not (position and rotation change little per 10 ms tick)
    P = np.array([o['pose'][:3, 3] for o in outs])
    assert np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)) < 0.012
    for a, b in zip(outs[:-1], outs[1:]):
        assert rotation_error_angle(a['pose'][:3, :3], b['pose'][:3, :3]) < 0.1
        assert is_rotation(b['pose'][:3, :3])
    assert np.allclose(outs[20]['pose'], outs[19]['pose'])       # blend starts exactly at the old pose
    # blend done at blend_time: identical to the unblended reference from then on
    for k in range(70, 120):
        assert np.allclose(outs[k]['pose'], raw[k]['pose'], atol=1e-12)
        assert np.allclose(outs[k]['twist'], raw[k]['twist'], atol=1e-12)
    assert not np.allclose(outs[60]['pose'], raw[60]['pose'])     # still blending mid-way


@pytest.mark.parametrize('moving', [False, True])
def test_blend_feedforward_matches_finite_difference(moving):
    v = np.array([0.0, 0.12, 0.08]) if moving else np.zeros(3)
    p0 = np.array([0.0, 0.5, 0.45])

    def rocket_at(t):
        return rocket(p0 + v * t, v=v)

    gr = GraspReference(blend_time=0.5)
    gr.set_search_pose(_search_pose())
    gr.update(0.0, 'SEARCH', None)
    h = 1e-4
    ts = np.arange(0.01, 0.3 + 2 * h, h)
    outs = [gr.update(t, 'TRACK', rocket_at(t)) for t in ts]
    for i in (500, 1500, len(outs) - 2):
        gm, mid, gp_ = outs[i - 1]['pose'], outs[i], outs[i + 1]['pose']
        V, p = mid['twist'], mid['pose'][:3, 3]
        pdot_fd = (gp_[:3, 3] - gm[:3, 3]) / (2 * h)
        w_fd = vee((gp_[:3, :3] - gm[:3, :3]) / (2 * h) @ mid['pose'][:3, :3].T)
        assert np.allclose(V[:3] + np.cross(V[3:], p), pdot_fd, atol=1e-5)
        assert np.allclose(V[3:], w_fd, atol=1e-5)
        assert np.linalg.norm(V[3:]) > 0.1                    # the blend's own rotation rate is in there


def test_no_blend_into_approach_or_brake_without_jump():
    r = rocket([0.0, 0.55, 0.45], v=[0.2, 0.0, 0.0])
    gr, ref = GraspReference(blend_time=0.5), GraspReference(blend_time=0.0)
    sched = [(0.0, 'TRACK'), (0.01, 'TRACK'), (0.02, 'APPROACH'), (0.5, 'APPROACH'), (1.03, 'APPROACH'),
             (1.04, 'CLAMP'), (1.05, 'VERIFY'), (1.06, 'BRAKE'), (1.07, 'BRAKE')]
    for (t, m) in sched:
        a, b = gr.update(t, m, r), ref.update(t, m, r)
        assert np.allclose(a['pose'], b['pose']) and np.allclose(a['twist'], b['twist']), m
    assert np.isclose(np.linalg.norm(a['twist'][:3]), 0.2 - 0.5 * 0.01)   # BRAKE kept its initial speed
    # A real jump (CLAMP called while still 10 cm back) IS blended.
    gr = GraspReference(blend_time=0.5)
    before = gr.update(0.0, 'TRACK', r)['pose']
    assert np.allclose(gr.update(0.01, 'CLAMP', r)['pose'], before)


def test_blend_after_hold_and_from_tcp_pose():
    # HOLD -> RETREAT with the rocket somewhere else: blend from the hold pose.
    gr = GraspReference(blend_time=0.5)
    gr.update(0.0, 'CLAMP', rocket([0.0, 0.55, 0.45]))
    held = gr.update(0.1, 'HOLD', None)['pose']
    out = gr.update(0.2, 'RETREAT', rocket([0.1, 0.55, 0.45]))
    assert np.allclose(out['pose'], held)
    # SAFE_STOP -> SEARCH: there was no active reference, so start at the measured tcp pose.
    gr.update(0.3, 'SAFE_STOP', None)
    gr.set_search_pose(_search_pose())
    tcp = np.eye(4)
    tcp[:3, 3] = [0.3, 0.3, 0.3]
    out = gr.update(0.4, 'SEARCH', None, tcp_pose=tcp)
    assert np.allclose(out['pose'], tcp)
    out = gr.update(0.9, 'SEARCH', None, tcp_pose=tcp)
    assert np.allclose(out['pose'], _search_pose())
