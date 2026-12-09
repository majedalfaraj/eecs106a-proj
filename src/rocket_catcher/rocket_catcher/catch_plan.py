"""Catch planning for main v5 (pure Python + numpy, no ROS): where to grab, when to go in, how long the
move-in takes, and whether to close.

1. Grasp point (low on the rocket, so the camera above the jaws keeps the top in view)
   The wrist camera sits 13 cm above the jaw axis (lab 7 G1, closing_axis -x puts it above), so near the
   rocket it sees the upper part best. The tracked feature is the top end (/rocket_top = the 95th percentile
   of the colour inliers along the rocket axis); the grasp point is the point at `grasp_percentile` of the
   rocket's length, measured from the bottom:
        p_grasp = p_top - (top_percentile - grasp_percentile) / 100 * L * a
   (a = rocket axis, up). When only part of the rocket is in view the 95th percentile sits a little higher
   (at most 5 % of L = 8 mm), which moves the grasp point UP, away from the bottom end: the safe side.
   Axis: the PCA axis from /rocket_axis, low-passed and limited to max_tilt from vertical; vertical when
   none has come for axis_timeout s.

2. Approach timing from the motion budget (both reviews: approach and tracking share the arm's limits)
   The jaws follow the rocket AND close the standoff d0 along a quintic, d(s) = d0 (1 - (10 s^3 - 15 s^4 +
   6 s^5)), s = t / T, whose peak speed is 1.875 d0 / T and peak acceleration 5.774 d0 / T^2. The rocket
   needs up to w A and w^2 A (pendulum, w = sqrt(g / L)). In the worst case both point the same way, so
        T >= 1.875 d0 / (v_max - w A),   T >= sqrt(5.774 d0 / (a_max - w^2 A)),   T >= T_min.
   T_min is a trial setting (start slow, shorten once the recorded jaw error at contact is small).

3. Two permissions (review 2, point 1)
   * go (TRACK -> APPROACH): a feasible intercept: locked track, fresh wrist point, arm on the hover
     reference, grasp point at arrival inside the workspace, jaws open, the robot not slowed by its own
     speed scaling, and a T from (2).
   * close (APPROACH -> CLOSE), checked from T - t_c on, where t_c = time from the toggle to the jaws
     touching the rocket (MEASURE: film it; not the full jaw travel). Using the latest measured arm pose:
        rel = d(contact) n + e_now exp(-Kp t_c) + (v_ref - v_tcp) (1 - exp(-Kp t_c)) / Kp
     (rocket grasp point relative to the jaw centre; e_now = reference - measured tcp, which the P loop
     shrinks as exp(-Kp t), while a lagging arm, v_tcp behind v_ref, keeps adding to it), in the
     gripper's own axes c (closing), n (approach), k (up along the rocket). Each coordinate is treated as
     Gaussian with spread (independent sources, root-sum-square)
        s_u = sqrt((k_sigma sigma_u)^2 + calib_error^2 + (v_rel . u timing_jitter)^2)
     (sigma_u from the tracker covariance predicted to contact: it grows with observation age, and z only
     shrinks with wrist points), and the predicted capture probability is
        P = P(|side| <= jaw_half_clearance) P(-depth_out <= depth <= depth_in) P(-down <= along <= up)
     The jaws close when P >= p_min (and the tilt, when measured, is <= tilt_max).
     down = grasp_percentile L + finger_width / 2 - min_overlap  (the pads may hang below the end as long
     as min_overlap of them is on the rocket), up = (top_percentile - grasp_percentile) L. If the check
     still fails close_wait past the planned arrival, the close is skipped (no toggle) and the arm backs
     off to hover.
"""
import math
from dataclasses import dataclass

import numpy as np

from .grasp_reference import axis_vector

QUINTIC_PEAK_V = 1.875                      # max of d/ds (10 s^3 - 15 s^4 + 6 s^5)
QUINTIC_PEAK_A = 10.0 / math.sqrt(3.0)      # max |d^2/ds^2| = 5.774
UP = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------- grasp point
def grasp_point_from_top(p_top, axis, length, grasp_percentile, top_percentile=95.0):
    """Grasp point = top point moved down the rocket axis to grasp_percentile of the length."""
    a = UP if axis is None else np.asarray(axis, dtype=float)
    return np.asarray(p_top, dtype=float) - (top_percentile - grasp_percentile) / 100.0 * length * a


class AxisFilter:
    """Low-passed rocket axis (unit, pointing up), limited to max_tilt from vertical."""

    def __init__(self, tau=0.2, max_tilt_deg=30.0, timeout=0.5):
        self.tau, self.timeout = float(tau), float(timeout)
        self.max_tilt = math.radians(max_tilt_deg)
        self.a = None
        self.t = None

    def add(self, t, axis):
        a = np.asarray(axis, dtype=float)
        n = np.linalg.norm(a)
        if not np.isfinite(n) or n < 1e-6:
            return
        a = a / n
        if a[2] < 0:
            a = -a
        if self.a is None or self.t is None or t - self.t > self.timeout:
            self.a = a
        else:
            alpha = 1.0 - math.exp(-max(t - self.t, 0.0) / self.tau)
            self.a = self.a + alpha * (a - self.a)
            self.a /= np.linalg.norm(self.a)
        self.t = float(t)

    def axis(self, t):
        """The filtered axis, or None (= vertical) when stale."""
        if self.a is None or self.t is None or t - self.t > self.timeout:
            return None
        tilt = math.acos(float(np.clip(self.a[2], -1.0, 1.0)))
        if tilt <= self.max_tilt:
            return self.a.copy()
        h = self.a.copy()
        h[2] = 0.0
        h /= np.linalg.norm(h)
        return math.sin(self.max_tilt) * h + math.cos(self.max_tilt) * UP

    def tilt_deg(self, t):
        a = self.axis(t)
        return float('nan') if a is None else math.degrees(math.acos(float(np.clip(a[2], -1.0, 1.0))))


# ----------------------------------------------------------------------------- approach timing
def quintic(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def quintic_rate(s):
    s = min(max(s, 0.0), 1.0)
    return 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


def approach_time(d0, v_max, a_max, omega, amplitude, t_min, t_max):
    """(T, note): shortest move-in time inside the speed / acceleration budget, None if over t_max."""
    v_t, a_t = omega * amplitude, omega ** 2 * amplitude
    if v_max <= v_t or a_max <= a_t:
        return None, (f'no budget: rocket needs {v_t:.2f} m/s, {a_t:.2f} m/s^2 of the '
                      f'{v_max:.2f} m/s, {a_max:.2f} m/s^2 limits')
    t_v = QUINTIC_PEAK_V * d0 / (v_max - v_t)
    t_a = math.sqrt(QUINTIC_PEAK_A * d0 / (a_max - a_t))
    T = max(t_min, t_v, t_a)
    which = 'speed' if T == t_v else ('acceleration' if T == t_a else 'minimum')
    if T > t_max:
        return None, f'move-in would take {T:.2f} s (> {t_max:.2f} s, {which} limit)'
    return T, f'T {T:.2f} s ({which} limit)'


class PushProfile:
    """Move-in that pushes into the jaws (lab Dec 8, Majed: "push into the bucket"): d goes from d_start to 0
    (rocket at the jaw centre) at t0 + T, arriving at push_speed instead of stopping, then keeps going at
    push_speed until d = -push_max and holds there. The first part is a quintic Hermite curve with zero
    speed and acceleration at the start, speed -push_speed and zero acceleration at the arrival:
        d(s) = d_start (1 - q(s)) - push_speed T h4(s),   q = 10s^3 - 15s^4 + 6s^5,  h4 = -4s^3 + 7s^4 - 3s^5
    The palm keeps the rocket in the gripper while the jaws close (a light pendulum is carried along)."""

    def __init__(self, t0, d_start, T, push_speed, push_max):
        self.t0, self.d_start, self.T = float(t0), float(d_start), max(float(T), 1e-3)
        self.v, self.push_max = float(push_speed), float(push_max)

    def at(self, t):
        tau = t - self.t0
        if tau <= 0.0:
            return self.d_start, 0.0
        if tau < self.T:
            s, T = tau / self.T, self.T
            q, qd = quintic(s), quintic_rate(s)
            h4, h4d = -4 * s ** 3 + 7 * s ** 4 - 3 * s ** 5, -12 * s ** 2 + 28 * s ** 3 - 15 * s ** 4
            return (self.d_start * (1.0 - q) - self.v * T * h4,
                    (-self.d_start * qd - self.v * T * h4d) / T)
        d = -self.v * (tau - self.T)
        if d <= -self.push_max:
            return -self.push_max, 0.0
        return d, -self.v

    def t_arrival(self):
        """When the rocket is at the jaw centre (d = 0)."""
        return self.t0 + self.T

    def done(self, t):
        return t >= self.t0 + self.T + self.push_max / max(self.v, 1e-6)


class StandoffProfile:
    """d(t): a quintic from d_start to d_end over T (moving in, or backing off to hover)."""

    def __init__(self, t0, d_start, d_end, T):
        self.t0, self.d_start, self.d_end, self.T = float(t0), float(d_start), float(d_end), max(float(T), 1e-3)

    def at(self, t):
        s = (t - self.t0) / self.T
        dd = self.d_end - self.d_start
        return self.d_start + dd * quintic(s), dd * quintic_rate(s) / self.T

    def t_arrival(self):
        return self.t0 + self.T

    def done(self, t):
        return t >= self.t0 + self.T


# ----------------------------------------------------------------------------- close check
@dataclass
class CloseParams:
    contact_time: float = 0.35      # s, toggle -> pads touch the rocket. MEASURE (film at 60+ fps)
    jaw_open_width: float = 0.085   # m, open gap between the pads. MEASURE
    rocket_diameter: float = 0.0286
    finger_width: float = 0.022     # m, pad size along the rocket. MEASURE
    min_overlap: float = 0.010      # m of pad that must be on the rocket
    depth_in: float = 1.0           # m the rocket may sit past the pad centre: no limit, the palm stops it (lab Dec 9:
                                    # a centred rocket read 6.7 cm 'deep' after the push and the close was skipped; was 0.06)
    depth_out: float = 0.019        # m it may sit short of the pad centre (half the pad length). MEASURE
    calib_error: float = 0.010      # m, camera + TCP calibration error (bound). MEASURE
    timing_jitter: float = 0.05     # s, spread of t_c and of the command delay
    k_sigma: float = 1.0            # scale on the tracker's predicted sigma (1 = trust it as is)
    p_min: float = 0.3              # close when the predicted capture probability is at least this (closed-loop
                                    # check Dec 9: P sits near 0.3-0.45 for good closes; raise as the lab data allow)
    tilt_max_deg: float = 20.0
    close_wait: float = 0.25        # s past the planned arrival the check may still pass
    kp: float = 3.3                 # 1/s, the controller gain (error decay over t_c)

    @property
    def half_clearance(self):
        return 0.5 * (self.jaw_open_width - self.rocket_diameter)


def gripper_axes(R_tcp, approach_axis, closing_axis):
    """(c, n, k): closing, approach and up-along-the-rocket directions of the gripper in base_link."""
    c = R_tcp @ axis_vector(closing_axis)
    n = R_tcp @ axis_vector(approach_axis)
    k = np.cross(n, c)
    if k[2] < 0:
        k = -k
    return c, n, k


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def interval_probability(x, s, lo, hi):
    """P(lo <= X <= hi) for X ~ N(x, s^2)."""
    if s <= 1e-9:
        return 1.0 if lo <= x <= hi else 0.0
    return max(0.0, _phi((hi - x) / s) - _phi((lo - x) / s))


def close_check(rel, Sigma, v_rel, R_tcp, axis, params, grasp_percentile, length,
                approach_axis='z', closing_axis='-x', top_percentile=95.0):
    """Will the jaws close around the rocket? rel = predicted (grasp point - jaw centre) at contact (m),
    Sigma = predicted 3x3 position covariance at contact, v_rel = rocket - tcp velocity, axis = rocket
    axis or None. Returns (ok, info): info['p'] = predicted capture probability, info['fail'] = the axes
    that make it too low (or 'tilt')."""
    p = params
    c, n, k = gripper_axes(R_tcp, approach_axis, closing_axis)
    rel = np.asarray(rel, dtype=float)
    v_rel = np.asarray(v_rel, dtype=float)

    def spread(u):
        # independent error sources add in quadrature
        sig = math.sqrt(max(float(u @ Sigma @ u), 0.0))
        return math.sqrt((p.k_sigma * sig) ** 2 + p.calib_error ** 2 + (float(v_rel @ u) * p.timing_jitter) ** 2)

    s_c, s_n, s_k = spread(c), spread(n), spread(k)
    side = float(rel @ c)                   # rocket off the jaw centre along the closing direction
    depth = -float(rel @ n)                 # > 0: rocket deeper than the pad centre (toward the palm)
    along = -float(rel @ k)                 # > 0: the jaws sit above the grasp point on the rocket
    down = grasp_percentile / 100.0 * length + 0.5 * p.finger_width - p.min_overlap
    up = (top_percentile - grasp_percentile) / 100.0 * length
    probs = {'side': interval_probability(side, s_c, -p.half_clearance, p.half_clearance),
             'depth': interval_probability(depth, s_n, -p.depth_out, p.depth_in),
             'along': interval_probability(along, s_k, -down, up)}
    p_all = probs['side'] * probs['depth'] * probs['along']
    fail = []
    if p_all < p.p_min:
        fail = [name for name, pr in sorted(probs.items(), key=lambda kv: kv[1]) if pr < 0.9] or \
               [min(probs, key=probs.get)]
    tilt = float('nan')
    if axis is not None:
        tilt = math.degrees(math.acos(float(np.clip(abs(np.asarray(axis) @ k), -1.0, 1.0))))
        if tilt > p.tilt_max_deg:
            fail.append('tilt')
    info = dict(side=abs(side), side_margin=s_c, side_limit=p.half_clearance,
                depth=depth, depth_margin=s_n, along=along, along_margin=s_k, down=down, up=up,
                tilt=tilt, p=p_all, probs=probs, fail=fail)
    return not fail, info


def close_text(info):
    pr = info['probs']
    return (f'P(catch) {info["p"]:.2f} = side {pr["side"]:.2f} ({100 * info["side"]:.1f} +- '
            f'{100 * info["side_margin"]:.1f} cm of {100 * info["side_limit"]:.1f}) x depth {pr["depth"]:.2f} '
            f'({100 * info["depth"]:+.1f} +- {100 * info["depth_margin"]:.1f} cm) x along {pr["along"]:.2f} '
            f'({100 * info["along"]:+.1f} +- {100 * info["along_margin"]:.1f} cm, -{100 * info["down"]:.1f}..'
            f'+{100 * info["up"]:.1f}), tilt {info["tilt"]:.0f} deg'
            + (f' -> FAIL {",".join(info["fail"])}' if info['fail'] else ' -> ok'))


def predicted_relative(d_contact, n_dir, e_now, kp, t_c, v_err=None):
    """rel at contact = d(contact) n + e(contact), with the arm's tracking error e = p_ref - p_tcp predicted
    from the measured pose AND velocity: the P loop shrinks e as exp(-kp t), and a velocity mismatch
    v_err = v_ref - v_tcp (an arm that lags its reference) keeps adding to it while it decays:
        e(t_c) = e_now exp(-kp t_c) + v_err (1 - exp(-kp t_c)) / kp"""
    decay = math.exp(-kp * t_c)
    e = np.asarray(e_now, dtype=float) * decay
    if v_err is not None:
        e = e + np.asarray(v_err, dtype=float) * (1.0 - decay) / kp
    return d_contact * np.asarray(n_dir, dtype=float) + e
