"""Tripod camera math (pure Python, no ROS; tested in test/test_tripod.py).

The wrist camera needs no setup because TF already knows where it is at every instant: base_link ->
wrist_3_link comes from the joint angles (forward kinematics) and wrist_3_link -> camera is the fixed lab 7
G1 (static_tf_transform.py). The tripod stands somewhere new every session, so its pose g_bt (tripod camera
frame -> base_link) is the one unknown. It is found here from the rocket itself, with no tape measure:
whenever both cameras see the rocket, the wrist camera gives the point in base_link (p_b) and the tripod
gives the same point in its own frame (p_t), so p_b = R p_t + t. With enough pairs spread out in space,
R and t follow from least squares.

1. Calibration (calibrate_tripod node): pair each tripod detection with the wrist track interpolated at the
   tripod stamp (interpolate_track), fit (R, t) (fit_rigid: the SVD solution of the orthogonal Procrustes
   problem, ASSUMPTION: not course material, the course has rotations and least squares but not this
   solution) inside RANSAC so wrong detections are left out (robust_fit), and accept only a well-spread,
   accurate fit.
2. Approach fallback (main.py): TripodFallback learns the offset b between the two cameras while hovering
   (TRACK), freezes it when the arm goes in, and in APPROACH / CLAMP feeds tripod points + b only when the
   wrist camera has lost the rocket (newest wrist point older than `after`). Everywhere else the tripod is
   ignored: the wrist camera alone steers TRACK, and from VERIFY on the tripod would see the rocket held in
   the gripper and make the arm chase itself.
"""
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------- calibration
def interpolate_track(times, points, t, max_gap=0.1):
    """Wrist position at time t, linearly interpolated between the two wrist points around t.
    None if t is outside the track or the two points are more than max_gap apart (the rocket was lost)."""
    times = np.asarray(times, dtype=float)
    if len(times) < 2 or t < times[0] or t > times[-1]:
        return None
    i = int(np.searchsorted(times, t))
    if i == 0:
        return np.asarray(points[0], dtype=float)
    t0, t1 = times[i - 1], times[i]
    if t1 - t0 > max_gap:
        return None
    a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    return (1 - a) * np.asarray(points[i - 1], dtype=float) + a * np.asarray(points[i], dtype=float)


def fit_rigid(p_t, p_b):
    """Least-squares R, t with p_b ~ R p_t + t (orthogonal Procrustes / Kabsch, ASSUMPTION: not from the
    course). Center both sets, H = sum (p_t - c_t)(p_b - c_b)^T = U S V^T, R = V diag(1, 1, det(V U^T)) U^T
    (the last sign keeps det R = +1, a rotation and not a reflection), t = c_b - R c_t."""
    p_t = np.asarray(p_t, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    c_t, c_b = p_t.mean(axis=0), p_b.mean(axis=0)
    H = (p_t - c_t).T @ (p_b - c_b)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, c_b - R @ c_t


def residuals(R, t, p_t, p_b):
    """Distance (m) between each wrist point and the tripod point moved into base_link."""
    return np.linalg.norm(np.asarray(p_b) - (np.asarray(p_t) @ R.T + t), axis=1)


def spread(points):
    """Standard deviation (m) of the points along their 3 principal directions, largest first."""
    p = np.asarray(points, dtype=float)
    return np.linalg.svd(p - p.mean(axis=0), compute_uv=False) / np.sqrt(len(p))


@dataclass
class CalibParams:
    min_pairs: int = 60            # pairs needed before a fit is accepted (~3-4 s of normal tracking with both
                                   # cameras seeing the rocket). Simulated: 1 cm point noise gives ~1.7 cm pose
                                   # error from 60 pairs (0.7 cm from 150); main's offset b removes most of that
                                   # near the grab, so short wins (Majed: no long calibration)
    min_spread: float = 0.05       # m, the 2nd principal spread must be this big: points along one line
                                   # leave the rotation about that line unknown (ASSUMPTION: starting value)
    rms_max: float = 0.02          # m, RMS distance per inlier pair after the fit (point noise of both cameras
                                   # plus timing); above it the cameras do not agree
    inlier_dist: float = 0.04      # m, a pair within this of the fit is an inlier (RANSAC)
    inlier_fraction_min: float = 0.5   # at least this share of the pairs must agree with the fit
    iterations: int = 300          # RANSAC tries
    check_window: int = 40         # pairs used to check a running calibration
    check_max: float = 0.03        # m, median error of the last check_window pairs above this = tripod moved


@dataclass
class CalibResult:
    ok: bool
    reason: str
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rms: float = float('nan')
    n_used: int = 0
    spread: tuple = (0.0, 0.0, 0.0)


def _spread_text(sp):
    return f'{sp[0]:.2f} x {sp[1]:.2f} x {sp[2]:.2f} m'


def robust_fit(p_t, p_b, params=CalibParams(), seed=0):
    """RANSAC (ASSUMPTION: not course material): fit (R, t) to many random triples of pairs, keep the one
    most pairs agree with (within inlier_dist), refit on those inliers. Wrong detections (another pink
    thing, a half-seen rocket, a stale arm pose) are left out instead of being averaged in. Then check the
    number of pairs, the spread and the inliers' RMS error."""
    p_t = np.asarray(p_t, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    n = len(p_t)
    if n < params.min_pairs:
        return CalibResult(False, f'{n}/{params.min_pairs} pairs: keep moving the rocket where both cameras see it')
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(params.iterations):
        idx = rng.choice(n, 3, replace=False)
        a, b, c = p_b[idx]
        if np.linalg.norm(np.cross(b - a, c - a)) < 0.002:        # nearly on one line: no rotation from it
            continue
        R, t = fit_rigid(p_t[idx], p_b[idx])
        inl = residuals(R, t, p_t, p_b) < params.inlier_dist
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        return CalibResult(False, 'points all on one line (no spread): move the rocket left-right AND up-down')
    inl = best
    for _ in range(2):                                            # refit on the inliers, twice
        R, t = fit_rigid(p_t[inl], p_b[inl])
        new = residuals(R, t, p_t, p_b) < params.inlier_dist
        if new.sum() < 3:
            break
        inl = new
    R, t = fit_rigid(p_t[inl], p_b[inl])
    frac = inl.mean()
    sp = tuple(float(s) for s in spread(p_b[inl]))
    rms = float(np.sqrt(np.mean(residuals(R, t, p_t[inl], p_b[inl]) ** 2)))
    if frac < params.inlier_fraction_min:
        # a rigid move keeps distances, so both cameras' points should spread the same: whichever spreads
        # much more is detecting other things too
        sw, st = spread(p_b), spread(p_t)
        who = ('the TRIPOD seems to detect other things too (check its colour profile / other pink objects)'
               if st[0] > 1.5 * sw[0] else
               'the WRIST camera seems to detect other things too' if sw[0] > 1.5 * st[0] else
               'check both cameras see the same rocket, and that RViz shows the arm where it really is')
        return CalibResult(False, f'only {100 * frac:.0f}% of {n} pairs agree (wrist points spread '
                                  f'{_spread_text(sw)}, tripod {_spread_text(st)}): {who}', R, t, rms, int(inl.sum()), sp)
    if sp[1] < params.min_spread:
        return CalibResult(False, f'points too close together (spread {sp[0]:.2f} x {sp[1]:.2f} m, need '
                                  f'{params.min_spread:.2f} m both ways): move the rocket left-right AND up-down',
                           R, t, rms, int(inl.sum()), sp)
    if rms > params.rms_max:
        return CalibResult(False, f'error {100 * rms:.1f} cm > {100 * params.rms_max:.1f} cm: move the rocket '
                                  'slower', R, t, rms, int(inl.sum()), sp)
    return CalibResult(True, f'error {100 * rms:.1f} cm from {int(inl.sum())} of {n} pairs', R, t, rms,
                       int(inl.sum()), sp)


def still_valid(R, t, p_t, p_b, params=CalibParams()):
    """(ok, median error) of a running calibration on the newest pairs: False once the tripod was moved."""
    if len(p_t) < params.check_window:
        return True, float('nan')
    err = float(np.median(residuals(R, t, p_t[-params.check_window:], p_b[-params.check_window:])))
    return err <= params.check_max, err


def rot_to_quat_xyzw(R):
    """Rotation matrix -> unit quaternion (x, y, z, w) for a TransformStamped."""
    R = np.asarray(R, dtype=float)
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------------------- approach fallback
@dataclass
class FallbackParams:
    after: float = 0.15            # s, use the tripod only when the newest wrist point is older than this
    offset_window: float = 1.0     # s of TRACK pairs the offset b is the median of
    offset_max: float = 0.05       # m, a larger offset means a bad calibration: no tripod for that try
    pair_dt: float = 0.03          # s, a wrist and a tripod point closer in time than this make a pair
    min_pairs: int = 5             # pairs needed for an offset


class TripodFallback:
    """Decides, per tripod point (already in base_link), whether main feeds it to the estimator.

    b = median over the last offset_window s of TRACK of (wrist point - tripod point): it removes what is
    left of the calibration error, so the target does not jump when the source switches. It is frozen while
    the arm goes in (the wrist camera is then too close to be trusted for it)."""

    def __init__(self, params=FallbackParams()):
        self.p = params
        self.last_wrist = None        # (t, p)
        self.pairs = []               # (t, wrist - tripod) during TRACK
        self.offset = None            # frozen b for this approach, or None
        self.note = 'no tripod points yet'
        self.used = 0                 # tripod points fed in this approach

    def add_wrist(self, t, p):
        self.last_wrist = (float(t), np.asarray(p, dtype=float))

    def set_mode(self, mode, previous):
        """Freeze b when the arm starts going in; forget it when the try ends."""
        if mode == 'APPROACH' and previous != 'APPROACH':
            self.offset = self.current_offset()
            self.used = 0
            self.note = ('offset ' + ('none' if self.offset is None else
                                     f'{100 * np.linalg.norm(self.offset):.1f} cm') + ' frozen for the approach')
        elif mode not in ('APPROACH', 'CLAMP'):
            self.offset = None

    def current_offset(self):
        if len(self.pairs) < self.p.min_pairs:
            return None
        b = np.median(np.array([d for _, d in self.pairs]), axis=0)
        return b if np.linalg.norm(b) <= self.p.offset_max else None

    def add_tripod(self, t, p, mode):
        """Tripod point p (base_link) at time t. Returns the point to feed main's estimator, or None."""
        t = float(t)
        p = np.asarray(p, dtype=float)
        if mode == 'TRACK':
            if self.last_wrist is not None and abs(t - self.last_wrist[0]) <= self.p.pair_dt:
                self.pairs.append((t, self.last_wrist[1] - p))
            self.pairs = [(tp, d) for tp, d in self.pairs if tp > t - self.p.offset_window]
            return None
        if mode not in ('APPROACH', 'CLAMP') or self.offset is None:
            return None
        if self.last_wrist is not None and t - self.last_wrist[0] <= self.p.after:
            return None                                   # wrist camera still sees it: wrist only
        self.used += 1
        return p + self.offset
