"""Rocket tracker for main v5 (pure Python + numpy, no ROS): a Kalman filter on the GRASP point.

What it estimates: the 3D position and velocity of the point the jaws should close on (the grasp point,
see catch_plan.grasp_point_from_top), in base_link, at the camera stamps.

Model (Singer 1970, "Estimating optimal tracking filter performance for manned maneuvering targets",
IEEE TAES 6(4)): per axis, position p and velocity v with an Ornstein-Uhlenbeck velocity
        dp = v dt,      dv = -(v / tau) dt + dW,     E[dW^2] = q dt.
tau is how long the velocity stays correlated (the swing reverses every half period, so tau is a fraction
of it), and q sets the velocity spread: the stationary variance of v is q tau / 2. For a swing of amplitude
A at w = sqrt(g / L) the RMS velocity is w A / sqrt(2), so q = (w A)^2 / tau.
Exact discretisation over dt (e = exp(-dt / tau), a = 1 / tau), per axis:
        F = [[1, tau (1 - e)], [0, e]]
        Q = q [[ (dt - 2 (1 - e) / a + (1 - e^2) / (2 a)) / a^2 ,  (1 - e)^2 / (2 a^2) ],
               [ (1 - e)^2 / (2 a^2)                             ,  (1 - e^2) / (2 a)  ]]
(Bar-Shalom, Li, Kirubarajan 2001, "Estimation with Applications to Tracking and Navigation", ch. 8.2;
checked against a fine Euler integration in test_kf_tracker.py.)

Pendulum model (default, motion_model 'pendulum'): the Dec 8 closed-loop check showed the damped
constant-velocity model predicting a 10 cm swing 0.3 s ahead with a ~6 cm error (its own sigma ~5.5 cm), more
than the jaw clearance, so the close check could never pass. For x and y the default model is a pendulum
about a pivot point c that the hand moves (Myhre & Egeland 2016 track a pendulum the same way; the pivot is
a random walk here because the rod is hand-held):
        p'' = -w^2 (p - c),     c' = random walk (q_c = pivot_speed^2 pivot_time),
        plus white acceleration noise q_a = accel_noise^2 accel_time for everything the model misses
        (w from line_length being off, hand pushes, air drag).
Exact transition over h (per horizontal axis, state [p, v, c]):
        Phi(h) = [[cos wh, sin(wh) / w, 1 - cos wh], [-w sin wh, cos wh, w sin wh], [0, 0, 1]]
and Q = int_0^h Phi(s) diag(0, q_a, q_c) Phi(s)^T ds (5-point Gauss-Legendre, exact to ~1e-10 here).
z keeps the Singer model above. motion_model 'cv' gives the Singer model on all three axes; the recorded
runs decide between them (score_predictors).

Measurements:
  * wrist camera: the grasp point, all three axes, noise sigma_wrist (isotropic).
  * tripod camera: x, y only (it looks up at the bottom cap; its z and the rocket's orientation are not
    measured), noise sigma_tripod, plus an offset b = (wrist grasp estimate - tripod point) in x, y that is
    learned only while hovering (TRACK) with a fresh wrist estimate. Z is never updated by the tripod, so the
    z variance keeps growing while only the tripod sees the rocket: the close check sees that.
Gating: a measurement whose normalised innovation squared nu' S^-1 nu is above the chi-square 99.9 % point
(16.27 for 3 dof, 13.82 for 2 dof) is rejected. restart_after wrist rejections in a row re-initialise the
filter at the new point (the rocket was moved by hand faster than the model allows). Tripod rejections
never restart it. Mean NIS is kept separately for the two cameras (it should be close to 3 and 2 when the
noise values are right; Bar-Shalom 2001 sec. 5.4).
Out-of-order stamps: the two cameras have different delays. Every update keeps a snapshot; a measurement
older than the newest one is inserted and the filter is re-run from the snapshot before it (history s).
"""
import math
from dataclasses import dataclass, field

import numpy as np

CHI2_999 = {2: 13.82, 3: 16.27}


@dataclass
class TrackerParams:
    tau: float = 0.35               # s, velocity correlation time
    swing_amplitude: float = 0.10   # m, A (horizontal), MEASURE: half the side-to-side travel
    line_length: float = 0.84       # m, rod tip to rocket (Dec 4 fit 0.69-1.26 m)
    z_amplitude: float = 0.01       # m, scale of the vertical motion (pendulum: A^2 / 2L = 0.6 cm; hand bounce)
    gravity: float = 9.81
    sigma_wrist: float = 0.015      # m, wrist grasp-point noise (Dec 4 bag: ~1-2 cm scatter)
    sigma_tripod: float = 0.020     # m, tripod x, y noise. MEASURE (passive run: NIS tripod)
    restart_after: int = 3
    lock_time: float = 0.3          # s since (re)start before the track counts as locked
    lock_min_updates: int = 5
    history: float = 1.0            # s of measurements kept for out-of-order stamps
    max_predict: float = 0.8        # s, predictions never go further than this past the newest point
    offset_max: float = 0.04        # m, |b| above this: the tripod is not used (calibration is off)
    offset_tau: float = 1.0         # s, averaging time of the offset
    offset_min_pairs: int = 10
    offset_spread_max: float = 0.025  # m, RMS scatter of recent offset samples above this: not used
    pair_window: float = 0.07       # s, a tripod point pairs with the wrist only if a wrist update is this close
    nis_window: int = 50
    motion_model: str = 'pendulum'  # pendulum (x, y) | cv (Singer on all axes)
    accel_noise: float = 0.1        # m/s^2 RMS of what the pendulum model misses (pendulum model)
    accel_time: float = 0.3         # s, its correlation time (q_a = accel_noise^2 accel_time)
    pivot_speed: float = 0.03       # m/s RMS of the hand moving the rod tip
    pivot_time: float = 0.3         # s (q_c = pivot_speed^2 pivot_time)

    @property
    def omega(self):
        return math.sqrt(self.gravity / self.line_length)

    def q(self):
        """Per-axis q = (w A)^2 / tau (x, y) and (w A_z)^2 / tau (z)."""
        qxy = (self.omega * self.swing_amplitude) ** 2 / self.tau
        qz = (self.omega * self.z_amplitude) ** 2 / self.tau
        return np.array([qxy, qxy, qz])


def ou_transition(dt, tau):
    """(f, g, q11, q12, q22) for q = 1: p' = p + g v, v' = f v, and the process noise per unit q."""
    dt = max(float(dt), 0.0)
    a = 1.0 / tau
    e = math.exp(-dt * a)
    g = tau * (1.0 - e)
    q22 = (1.0 - e * e) / (2.0 * a)
    q12 = (1.0 - e) ** 2 / (2.0 * a * a)
    q11 = (dt - 2.0 * (1.0 - e) / a + (1.0 - e * e) / (2.0 * a)) / (a * a)
    return e, g, q11, q12, q22


def predict_state(x, P, dt, tau, q):
    """Singer model: propagate x = [p(3), v(3)], P (6x6) by dt with per-axis q (3,)."""
    e, g, q11, q12, q22 = ou_transition(dt, tau)
    F = np.eye(6)
    F[0:3, 3:6] = g * np.eye(3)
    F[3:6, 3:6] = e * np.eye(3)
    Qd = np.diag(q)
    Q = np.block([[q11 * Qd, q12 * Qd], [q12 * Qd, q22 * Qd]])
    return F @ x, F @ P @ F.T + Q


_GL_X = np.array([-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640])
_GL_W = np.array([0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665,
                  0.2369268850561891])


def pendulum_phi(h, w):
    c, s = math.cos(w * h), math.sin(w * h)
    return np.array([[c, s / w, 1.0 - c], [-w * s, c, w * s], [0.0, 0.0, 1.0]])


def pendulum_q(h, w, q_a, q_c):
    """Q = int_0^h Phi(s) diag(0, q_a, q_c) Phi(s)^T ds for one horizontal axis ([p, v, c])."""
    h = max(float(h), 0.0)
    if h == 0.0:
        return np.zeros((3, 3))
    Qc = np.diag([0.0, q_a, q_c])
    Q = np.zeros((3, 3))
    for xg, wg in zip(_GL_X, _GL_W):
        Ph = pendulum_phi(0.5 * h * (xg + 1.0), w)
        Q += wg * Ph @ Qc @ Ph.T
    return 0.5 * h * Q


class MotionModel:
    """State x: cv = [p(3), v(3)]; pendulum = [p(3), v(3), c_x, c_y] (c = pivot under the rod tip)."""

    def __init__(self, p):
        self.p = p
        self.kind = p.motion_model
        if self.kind not in ('cv', 'pendulum'):
            raise ValueError("motion_model must be 'cv' or 'pendulum'")
        self.n = 6 if self.kind == 'cv' else 8
        self.q = p.q()
        self.w = p.omega
        self.q_a = p.accel_noise ** 2 * p.accel_time
        self.q_c = p.pivot_speed ** 2 * p.pivot_time
        self._cache = {}

    def init(self, pos, sigma):
        x = np.zeros(self.n)
        x[:3] = pos
        var_v = self.q * self.p.tau / 2.0
        if self.kind == 'pendulum':
            var_v[:2] = (self.w * self.p.swing_amplitude) ** 2 / 2.0
            x[6:8] = pos[:2]                       # pivot first guess: straight above
            diag = [sigma ** 2] * 3 + list(var_v) + [self.p.swing_amplitude ** 2] * 2
        else:
            diag = [sigma ** 2] * 3 + list(var_v)
        return x, np.diag(diag)

    def _FQ(self, dt):
        key = round(float(dt), 5)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        dt = max(key, 0.0)
        if self.kind == 'cv':
            e, g, q11, q12, q22 = ou_transition(dt, self.p.tau)
            F = np.eye(6)
            F[0:3, 3:6] = g * np.eye(3)
            F[3:6, 3:6] = e * np.eye(3)
            Qd = np.diag(self.q)
            Q = np.block([[q11 * Qd, q12 * Qd], [q12 * Qd, q22 * Qd]])
        else:
            F, Q = np.eye(8), np.zeros((8, 8))
            Ph, Qh = pendulum_phi(dt, self.w), pendulum_q(dt, self.w, self.q_a, self.q_c)
            for i in (0, 1):
                idx = [i, 3 + i, 6 + i]
                F[np.ix_(idx, idx)] = Ph
                Q[np.ix_(idx, idx)] = Qh
            e, g, q11, q12, q22 = ou_transition(dt, self.p.tau)
            F[2, 5], F[5, 5] = g, e
            qz = self.q[2]
            Q[2, 2], Q[2, 5], Q[5, 2], Q[5, 5] = q11 * qz, q12 * qz, q12 * qz, q22 * qz
        if len(self._cache) > 2000:
            self._cache.clear()
        self._cache[key] = (F, Q)
        return F, Q

    def predict(self, x, P, dt):
        F, Q = self._FQ(dt)
        return F @ x, F @ P @ F.T + Q


@dataclass
class TrackState:
    valid: bool = False             # initialised
    locked: bool = False
    t: float = float('nan')         # time of this estimate
    p: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    P: np.ndarray = field(default_factory=lambda: np.eye(6))
    age_wrist: float = float('inf')   # s since the newest accepted wrist point (camera stamp)
    age_tripod: float = float('inf')  # s since the newest fused tripod point
    age_any: float = float('inf')
    capped: bool = False            # prediction horizon hit max_predict
    pivot: np.ndarray = None        # pendulum model: estimated pivot (x, y)

    def sigma_pos(self):
        return np.sqrt(np.clip(np.diag(self.P)[:3], 0.0, None))


class _Snap:
    __slots__ = ('t', 'x', 'P', 'rej', 'n_upd', 't_start', 't_wrist', 't_tripod', 'inited')

    def __init__(self, t, x, P, rej, n_upd, t_start, t_wrist, t_tripod, inited):
        self.t, self.x, self.P = t, x, P
        self.rej, self.n_upd, self.t_start = rej, n_upd, t_start
        self.t_wrist, self.t_tripod, self.inited = t_wrist, t_tripod, inited


class GraspTracker:
    """add_wrist(t, p) / add_tripod(t, xy, ...) with camera stamps, state(t) / predict(t) for any later time."""

    def __init__(self, params=None):
        self.p = params or TrackerParams()
        self.q = self.p.q()
        self.model = MotionModel(self.p)
        self.reset()
        # tripod offset b (x, y): grasp estimate - tripod point, learned while hovering
        self.offset = np.zeros(2)
        self.offset_pairs = 0
        self._offset_recent = []
        self._t_offset = None
        # statistics
        self.nis = {'wrist': [], 'tripod': []}
        self.restarts = 0
        self.rejected = {'wrist': 0, 'tripod': 0}
        self.last_tripod_correction = 0.0   # m, how far the last fused tripod point moved the estimate
        self.last_tripod_raw = None         # (t, xy) newest tripod point (any mode)

    def reset(self):
        self._entries = []          # (t, kind, z, fuse) sorted by t
        self._snaps = []            # _Snap after each entry, same order
        n = 6 if (self.p.motion_model == 'cv') else 8
        self._cur = _Snap(float('-inf'), np.zeros(n), np.eye(n), 0, 0, None, None, None, False)

    # ------------------------------------------------------------------ measurement updates
    def _init_at(self, s, t, p):
        x, P = self.model.init(np.asarray(p, dtype=float), self.p.sigma_wrist)
        return _Snap(t, x, P, 0, 1, t, t, s.t_tripod, True)

    def _apply(self, s, t, kind, z, record=True):
        """One entry applied to snapshot s; returns the new snapshot."""
        if kind == 'wrist':
            if not s.inited:
                return self._init_at(s, t, z)
            x, P = self.model.predict(s.x, s.P, t - s.t)
            H = np.zeros((3, self.model.n))
            H[:, :3] = np.eye(3)
            R = self.p.sigma_wrist ** 2 * np.eye(3)
            dof = 3
        else:  # tripod (x, y), z already offset-corrected
            if not s.inited:
                return _Snap(s.t, s.x, s.P, s.rej, s.n_upd, s.t_start, s.t_wrist, s.t_tripod, False)
            x, P = self.model.predict(s.x, s.P, t - s.t)
            H = np.zeros((2, self.model.n))
            H[0, 0] = H[1, 1] = 1.0
            R = self.p.sigma_tripod ** 2 * np.eye(2)
            dof = 2
        nu = np.asarray(z, dtype=float) - H @ x
        S = H @ P @ H.T + R
        nis = float(nu @ np.linalg.solve(S, nu))
        if nis > CHI2_999[dof]:
            if record:
                self.rejected[kind] += 1
            if kind == 'wrist':
                if s.rej + 1 >= self.p.restart_after:
                    if record:
                        self.restarts += 1
                    return self._init_at(s, t, z)
                return _Snap(t, x, P, s.rej + 1, s.n_upd, s.t_start, s.t_wrist, s.t_tripod, True)
            return _Snap(t, x, P, s.rej, s.n_upd, s.t_start, s.t_wrist, s.t_tripod, True)
        if record:
            lst = self.nis[kind]
            lst.append(nis)
            if len(lst) > self.p.nis_window:
                del lst[0]
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ nu
        x = x + dx
        IKH = np.eye(self.model.n) - K @ H
        P = IKH @ P @ IKH.T + K @ R @ K.T          # Joseph form (stays symmetric positive definite)
        if kind == 'wrist':
            return _Snap(t, x, P, 0, s.n_upd + 1, s.t_start, t, s.t_tripod, True)
        if record:
            self.last_tripod_correction = float(np.linalg.norm(dx[:3]))
        return _Snap(t, x, P, s.rej, s.n_upd, s.t_start, s.t_wrist, t, True)

    def _add(self, t, kind, z):
        t = float(t)
        newest = self._entries[-1][0] if self._entries else float('-inf')
        if t >= newest:
            self._cur = self._apply(self._cur, t, kind, z)
            self._entries.append((t, kind, np.asarray(z, dtype=float)))
            self._snaps.append(self._cur)
        else:
            # out of order: insert and re-run from the snapshot before it
            idx = int(np.searchsorted([e[0] for e in self._entries], t, side='right'))
            if idx == 0:
                return False          # older than everything kept: drop
            self._entries.insert(idx, (t, kind, np.asarray(z, dtype=float)))
            s = self._snaps[idx - 1]
            new_snaps = self._snaps[:idx]
            for j in range(idx, len(self._entries)):
                tj, kj, zj = self._entries[j]
                s = self._apply(s, tj, kj, zj, record=(j == idx))
                new_snaps.append(s)
            self._snaps = new_snaps
            self._cur = s
        self._prune()
        return True

    def _prune(self):
        t_new = self._entries[-1][0]
        k = 0
        while k < len(self._entries) - 1 and self._entries[k][0] < t_new - self.p.history:
            k += 1
        if k:
            del self._entries[:k]
            del self._snaps[:k]

    def add_wrist(self, t, p):
        """Grasp point from the wrist camera (base_link, camera stamp)."""
        p = np.asarray(p, dtype=float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            return False
        return self._add(t, 'wrist', p)

    def add_tripod(self, t, xy, learn=False, fuse=False):
        """Tripod point (x, y in base_link, camera stamp). learn: update the offset (only while hovering with
        a fresh wrist estimate). fuse: use it as a measurement (x, y only). Returns the disagreement
        (grasp estimate - tripod point) in x, y at its stamp, or None when there is no estimate."""
        xy = np.asarray(xy, dtype=float)[:2]
        if not np.all(np.isfinite(xy)):
            return None
        t = float(t)
        self.last_tripod_raw = (t, xy.copy())
        est = self._estimate_at(t)
        diff = None if est is None else est[:2] - xy
        if learn and diff is not None and self._cur.inited and self._cur.t_wrist is not None \
                and abs(t - self._cur.t_wrist) <= self.p.pair_window and self.locked(t):
            self._learn_offset(t, diff)
        if fuse and self.offset_ok():
            self._add(t, 'tripod', xy + self.offset)
        return diff

    def _learn_offset(self, t, diff):
        if self.offset_pairs == 0:
            self.offset = diff.copy()
        else:
            n = self.offset_pairs + 1
            if n <= self.p.offset_min_pairs:
                alpha = 1.0 / n                      # plain mean for the first pairs
            else:
                dt = max(t - (self._t_offset if self._t_offset is not None else t), 1e-3)
                alpha = 1.0 - math.exp(-dt / self.p.offset_tau)
            self.offset = self.offset + alpha * (diff - self.offset)
        self._t_offset = t
        self.offset_pairs += 1
        self._offset_recent.append(diff.copy())
        if len(self._offset_recent) > 30:
            del self._offset_recent[0]

    def offset_spread(self):
        if len(self._offset_recent) < 3:
            return float('nan')
        D = np.array(self._offset_recent)
        return float(np.sqrt(np.mean(np.sum((D - D.mean(axis=0)) ** 2, axis=1))))

    def offset_ok(self):
        """The tripod may steer: enough pairs, a plausible offset, and a steady one."""
        sp = self.offset_spread()
        return (self.offset_pairs >= self.p.offset_min_pairs
                and float(np.linalg.norm(self.offset)) <= self.p.offset_max
                and np.isfinite(sp) and sp <= self.p.offset_spread_max)

    def offset_note(self):
        if self.offset_pairs == 0:
            return 'no pairs yet'
        sp = self.offset_spread()
        return (f'offset ({100 * self.offset[0]:+.1f}, {100 * self.offset[1]:+.1f}) cm from {self.offset_pairs} '
                f'pairs, scatter {100 * sp:.1f} cm -> {"usable" if self.offset_ok() else "NOT usable"}')

    # ------------------------------------------------------------------ estimates
    def _estimate_at(self, t):
        """Position estimate at time t (from the newest snapshot not after t), or None."""
        if not self._cur.inited:
            return None
        s = self._cur
        if t < s.t:
            times = [sn.t for sn in self._snaps]
            idx = int(np.searchsorted(times, t, side='right')) - 1
            if idx < 0 or not self._snaps[idx].inited:
                return None
            s = self._snaps[idx]
        x, _ = self.model.predict(s.x, s.P, t - s.t)
        return x[:3]

    def locked(self, t):
        s = self._cur
        return bool(s.inited and s.n_upd >= self.p.lock_min_updates and s.t_start is not None
                    and t - s.t_start >= self.p.lock_time)

    def state(self, t, cap=True):
        """Estimate at time t (t >= newest stamp: predicted; capped at max_predict past the newest point unless
        cap is False: the go timing looks a whole move-in ahead)."""
        s = self._cur
        out = TrackState()
        if not s.inited:
            return out
        h = float(t) - s.t
        capped = cap and h > self.p.max_predict
        h = min(max(h, 0.0), self.p.max_predict) if cap else max(h, 0.0)
        x, P = self.model.predict(s.x, s.P, h)
        out.valid = True
        out.locked = self.locked(t)
        out.t = float(t)
        out.p, out.v, out.P = x[:3].copy(), x[3:6].copy(), P[:6, :6]
        if self.model.n == 8:
            out.pivot = x[6:8].copy()
        out.age_wrist = float(t - s.t_wrist) if s.t_wrist is not None else float('inf')
        out.age_tripod = float(t - s.t_tripod) if s.t_tripod is not None else float('inf')
        out.age_any = min(out.age_wrist, out.age_tripod)
        out.capped = capped
        return out

    def mean_nis(self, kind):
        lst = self.nis[kind]
        return float(np.mean(lst)) if lst else float('nan')
