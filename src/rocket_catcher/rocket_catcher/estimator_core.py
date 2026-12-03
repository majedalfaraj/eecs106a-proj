"""Rocket state estimator core (module 3). Pure Python + numpy, no ROS.

Model
-----
The rocket is a light foam body yanked around on a fishing line by a hand we cannot model, so we
do NOT use a pendulum or any dynamics. The only assumption is local: over a short window
(window_sec, ~0.25 s) the acceleration is roughly constant. Each axis of the centroid is then a
quadratic in time

    p(t) = p0 + v0 (t - t_ref) + 1/2 a0 (t - t_ref)^2,     t_ref = newest accepted sample time,

so p0, v0, a0 are the position, velocity and acceleration AT THE NEWEST SAMPLE. The three
coefficients come from weighted least squares (WLS): with design matrix rows
A_i = [1, dt_i, dt_i^2 / 2] and weights W = diag(w_i) we minimise sum_i w_i (y_i - A_i c)^2,
i.e. solve (sqrt(W) A) c = sqrt(W) y with np.linalg.lstsq (same normal equations
A^T W A c = A^T W y as in lecture). Samples without valid depth (depth_valid = False: the detector
guessed the depth from the last good one) get weight no_depth_weight < 1.

Model order (bias vs noise)
---------------------------
Fitting an acceleration from ~8 noisy points amplifies noise a lot: with 3 mm noise at 30 Hz the
endpoint velocity of a quadratic fit is ~3.5x noisier than a straight-line fit. So we only keep a0
when the data supports it:
  * 1-2 points (or no time spread):     constant position   (v0 = a0 = 0)
  * < accel_min_points, small spread,
    or an ill-conditioned design:       constant velocity   (a0 = 0)
  * otherwise:                          quadratic, but per axis a0 is kept only if it is
                                        statistically significant: |a0| / std(a0) >= accel_min_t
                                        (a regression t-test; std(a0) from the fit residual).
    accel_min_t = 0 disables the test (always quadratic).
|a0| is then clamped to max_accel and p0, v0 are refit with that a0 held fixed.

Constant velocity near the grasp (constant_velocity_modes)
----------------------------------------------------------
Close to the grasp the gripper covers more and more of the rocket, so the visible centroid creeps
by a few mm per frame although the rocket barely moves. A quadratic fit reads such a creep at the
end of the window as an acceleration and its endpoint velocity jumps (a ~6 mm shift became
~0.16 m/s, enough for a relative_speed abort). In the supervisor modes listed in
constant_velocity_modes the fit order is capped at 1 (constant velocity, a0 = 0). The node passes
the mode with set_mode(); mode None (no supervisor, or use_mode false) never caps.
Default: CLAMP only. Adding APPROACH is possible, but switching the model at the TRACK -> APPROACH
transition makes the velocity jump for a swinging rocket (the constant-velocity fit gives the
window-average velocity, ~a * window / 2 behind: 0.15 m/s in a simulated swing), which itself
trips the relative_speed abort right at the start of the approach. Below blind_standoff the
readiness monitor no longer aborts on relative_speed anyway (blind commit).

Prediction (latency compensation)
---------------------------------
The image that produced the newest sample is old by the time the arm acts on it (camera +
processing + control delay = latency_tau). state(t_now) evaluates the fit at
t_ref + h with h = (t_now - t_ref) + tau, but caps h at max_extrapolation so a stale fit is not
extrapolated into nonsense. prediction_horizon = (t_ref + h) - t_now is reported, so
"t_now + prediction_horizon" is always the true time the returned state is for (equal to
t_now + tau unless the cap kicked in).

Outlier gate
------------
A new detection is compared with the current fit's prediction at its own time. If the distance is
larger than max(gate_min, gate_k * fit_residual) it is rejected (wrong blob, reflection, hand).
After gate_max_rejections consecutive rejections we assume the rocket really moved (or the old
track was wrong): the window is reset to the new detection.

Axis and tilt rate
------------------
See RocketEstimator._fit_axis.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from catcher_kinematics import exp_so3


@dataclass
class EstimatorParams:
    """Every tunable of the estimator. Defaults = config/rocket_estimator.yaml (+ robot.yaml for latency_tau)."""
    window_sec: float = 0.25            # starting value: sliding window length (s of image time)
    min_points: int = 4                 # starting value: points needed for a valid state
    accel_min_points: int = 5           # starting value: points needed before fitting an acceleration
    accel_min_span: float = 0.1         # starting value: s, min time spread for a quadratic fit
    vel_min_span: float = 0.02          # starting value: s, min time spread for a velocity fit
    max_condition: float = 1.0e4        # starting value: max condition number of the (time-normalised) design
    accel_min_t: float = 3.0            # starting value: keep a0 on an axis only if |a0| / std(a0) >= this
    no_depth_weight: float = 0.3        # starting value: WLS weight of depth_valid = False samples
    max_accel: float = 20.0             # starting value: m/s^2, clamp on |a0|
    gate_min: float = 0.05              # starting value: m, smallest outlier gate radius
    gate_k: float = 4.0                 # starting value: gate radius = gate_k * fit_residual (if larger)
    gate_max_rejections: int = 5        # starting value: consecutive rejections before re-locking
    detection_window: float = 0.5       # starting value: s, window for detection_rate
    latency_tau: float = 0.08           # starting value (robot.yaml): s, prediction horizon tau
    max_extrapolation: float = 0.3      # starting value: s, cap on how far past the newest sample we predict
    lost_timeout: float = 0.3           # starting value: s without accepted data -> valid = False
    reset_after: float = 1.0            # starting value: s without accepted data -> window cleared
    constant_velocity_modes: tuple = ('CLAMP',)  # starting value: modes with fit order <= 1 (see docstring)


@dataclass
class RocketStateEstimate:
    """Plain result of RocketEstimator.state(); the node copies it into catcher_interfaces/RocketState."""
    valid: bool = False
    stamp: float = 0.0                  # time this state is for = t_now + prediction_horizon
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fit_residual: float = 0.0           # weighted RMS of the 3D position residuals (m)
    measurement_age: float = math.inf   # t_now - newest accepted image time (inf if never)
    detection_rate: float = 0.0
    prediction_horizon: float = 0.0
    n_points: int = 0                   # samples in the window
    fit_order: int = 0                  # 0 const position, 1 const velocity, 2 acceleration on >= 1 axis
    measured_position: np.ndarray = None  # newest accepted measurement (for debug markers), None if empty


@dataclass
class _Sample:
    t: float
    p: np.ndarray
    axis: np.ndarray
    w: float


@dataclass
class _Fit:
    t_ref: float
    p0: np.ndarray
    v0: np.ndarray
    a0: np.ndarray
    residual: float
    order: int

    def predict(self, dt):
        """Position, velocity at t_ref + dt."""
        return (self.p0 + self.v0 * dt + 0.5 * self.a0 * dt * dt,
                self.v0 + self.a0 * dt)


class RocketEstimator:
    """Sliding-window WLS estimator of the rocket centroid, velocity, acceleration, axis and tilt rate.

    Usage:  est.add_measurement(t_image, detected, p, axis, depth_valid)  for every camera frame,
            est.state(t_now)                                             whenever a state is needed.
    """

    def __init__(self, params=None):
        self.p = params if params is not None else EstimatorParams()
        self._window = []          # accepted _Sample's, oldest first
        self._frames = []          # (t, accepted) for every frame, for detection_rate
        self._rejections = 0       # consecutive gate rejections
        self._last_accepted_t = None  # survives a window reset, so measurement_age stays meaningful
        self._fit_cache = None
        self.mode = None           # supervisor mode (CatcherMode.state), None = unknown

    def set_mode(self, mode):
        """Latest supervisor mode; in constant_velocity_modes the fit has no acceleration term."""
        mode = None if mode is None else str(mode)
        if mode != self.mode:
            self.mode = mode
            self._fit_cache = None   # the model order may change

    def max_order(self):
        """Highest fit order allowed in the current mode (1 in constant_velocity_modes, else 2)."""
        return 1 if (self.mode is not None and self.mode in tuple(self.p.constant_velocity_modes)) else 2

    # ------------------------------------------------------------------ input
    def reset(self):
        """Forget the track (window + gate counter). Detection history is kept."""
        self._window = []
        self._rejections = 0
        self._fit_cache = None

    def add_measurement(self, t, detected, position=None, axis=None, depth_valid=True):
        """Feed one camera frame (t = IMAGE time). Returns True if the detection was accepted."""
        t = float(t)
        accepted = False
        if detected and position is not None:
            p = np.asarray(position, dtype=float).reshape(3)
            if np.all(np.isfinite(p)):
                accepted = self._try_accept(t, p, axis, depth_valid)
        self._frames.append((t, accepted))
        self._frames = [f for f in self._frames if f[0] > t - self.p.detection_window]
        return accepted

    def _try_accept(self, t, p, axis, depth_valid):
        if self._window:
            newest = self._window[-1].t
            if t <= newest:
                if newest - t > self.p.reset_after:   # clock jumped back (e.g. a bag restarted)
                    self.reset()
                    self._frames = []
                else:                                  # duplicate / out-of-order frame: ignore
                    return False
            elif t - newest > self.p.reset_after:      # long gap: old track is meaningless
                self.reset()

        # Outlier gate, only while we are tracking (enough recent points for a trustworthy fit).
        if (len(self._window) >= self.p.min_points
                and t - self._window[-1].t < self.p.lost_timeout):
            fit = self._fit()
            pred, _ = fit.predict(min(t - fit.t_ref, self.p.max_extrapolation))
            gate = max(self.p.gate_min, self.p.gate_k * fit.residual)
            if np.linalg.norm(p - pred) > gate:
                self._rejections += 1
                if self._rejections <= self.p.gate_max_rejections:
                    return False
                # Too many in a row: the rocket really is over there. Re-lock on this detection.
                self.reset()

        a = np.zeros(3) if axis is None else np.asarray(axis, dtype=float).reshape(3)
        n = np.linalg.norm(a)
        a = a / n if (np.isfinite(n) and n > 1e-9) else np.zeros(3)   # zero = "no axis this frame"
        w = 1.0 if depth_valid else self.p.no_depth_weight
        self._window.append(_Sample(t, p, a, w))
        self._window = [s for s in self._window if s.t >= t - self.p.window_sec - 1e-9]
        self._rejections = 0
        self._last_accepted_t = t
        self._fit_cache = None
        return True

    # ------------------------------------------------------------------ fitting
    def _fit(self):
        """Weighted LSQ fit of the window (cached until the window changes). See module docstring."""
        if self._fit_cache is not None:
            return self._fit_cache
        S = self._window
        n = len(S)
        t_ref = S[-1].t
        dt = np.array([s.t for s in S]) - t_ref          # <= 0
        Y = np.array([s.p for s in S])                    # n x 3
        w = np.array([s.w for s in S])
        span = -dt[0]

        # Normalise time by the span (s in [-1, 0]) so the condition number only reflects how the
        # samples are spread, not the units. v0 = c1 / span, a0 = c2 / span^2.
        if n <= 2 or span < self.p.vel_min_span:
            order = 0
        elif n < self.p.accel_min_points or span < self.p.accel_min_span:
            order = 1
        else:
            order = 2
        order = min(order, self.max_order())
        sc = span if span > 0 else 1.0
        s = dt / sc
        A_full = np.column_stack([np.ones(n), s, 0.5 * s * s])
        sw = np.sqrt(w)
        while order > 0 and np.linalg.cond(A_full[:, :order + 1] * sw[:, None]) > self.p.max_condition:
            order -= 1

        a0 = np.zeros(3)
        if order == 2:
            Aw = A_full * sw[:, None]
            C, *_ = np.linalg.lstsq(Aw, Y * sw[:, None], rcond=None)    # 3 x 3: rows p0, v0, a0
            a0 = C[2] / sc**2
            if self.p.accel_min_t > 0.0:
                # t-test per axis: std(c2) = sqrt(s2 * [(A^T W A)^-1]_22), s2 = sum w r^2 / (n - 3).
                R = Y - A_full @ C
                s2 = (w[:, None] * R * R).sum(axis=0) / max(n - 3, 1)
                cov22 = np.linalg.inv(Aw.T @ Aw)[2, 2]
                std_a = np.sqrt(np.maximum(s2 * cov22, 0.0)) / sc**2
                t_stat = np.abs(a0) / np.maximum(std_a, 1e-12)
                a0 = np.where(t_stat >= self.p.accel_min_t, a0, 0.0)
            na = np.linalg.norm(a0)
            if na > self.p.max_accel:
                a0 *= self.p.max_accel / na
            if not np.any(a0):
                order = 1

        # With a0 fixed, p0 and v0 are a (constant velocity / constant position) WLS fit of
        # y - a0 dt^2 / 2. When a0 is the unclamped quadratic solution this gives the same p0, v0
        # as the full quadratic fit.
        Yr = Y - 0.5 * np.outer(dt * dt, a0)
        k = min(order, 1)                       # 0: fit p0 only, 1: fit p0 and v0
        A = A_full[:, :k + 1]
        C, *_ = np.linalg.lstsq(A * sw[:, None], Yr * sw[:, None], rcond=None)
        p0 = C[0]
        v0 = C[1] / sc if k >= 1 else np.zeros(3)
        R = Yr - A @ C
        residual = float(np.sqrt((w * (R * R).sum(axis=1)).sum() / w.sum()))
        self._fit_cache = _Fit(t_ref, p0, v0, a0, residual, order)
        return self._fit_cache

    def _fit_axis(self):
        """Mean axis, its time and the tilt rate omega over the window.

        1. Sign-align: the detector's axis sign can flip (e.g. a nearly horizontal rocket), so every
           window axis is flipped to agree with the newest one before averaging.
        2. Linear WLS per component: a(t) ~= a_bar + adot (t - t_bar). The weighted average a_bar is
           exactly that fit's value at the weighted mean time t_bar; we normalise it.
        3. Tilt rate omega = a x adot. Why: for the body rotation R(t), a = R e_z, and between two
           frames R_k R_{k-1}^T ~= exp(hat(w) dt), so (1/dt) log(R_k R_{k-1}^T) = w (spatial angular
           velocity) and a_k ~= a_{k-1} + (w x a_{k-1}) dt, i.e. adot = w x a. Crossing with a gives
           a x (w x a) = w - (a . w) a = the part of w perpendicular to the axis: the TILT part of
           (1/dt) log(R_k R_{k-1}^T). The part along a (spin about the body axis) does not move a
           and is unobservable for a one-colour body of revolution, so it is set to 0.
        Returns (axis_unit at t_bar, t_bar, omega).
        """
        S = [s for s in self._window if np.any(s.axis)]
        if not S:
            return np.array([0.0, 0.0, 1.0]), (self._window[-1].t if self._window else 0.0), np.zeros(3)
        ref = S[-1].axis
        A = np.array([s.axis if s.axis @ ref >= 0.0 else -s.axis for s in S])
        t = np.array([s.t for s in S])
        w = np.array([s.w for s in S])
        t_bar = float((w * t).sum() / w.sum())
        a_bar = (w[:, None] * A).sum(axis=0) / w.sum()
        na = np.linalg.norm(a_bar)
        if na < 1e-9:
            return ref.copy(), S[-1].t, np.zeros(3)
        a = a_bar / na
        dtc = t - t_bar
        den = (w * dtc * dtc).sum()
        if len(S) < 2 or (t[-1] - t[0]) < self.p.vel_min_span or den <= 0.0:
            return a, t_bar, np.zeros(3)
        adot = (w[:, None] * dtc[:, None] * (A - a_bar)).sum(axis=0) / den
        return a, t_bar, np.cross(a, adot)

    # ------------------------------------------------------------------ output
    def detection_rate(self, t_now):
        """Share of frames with image time in (t_now - detection_window, ...] that were accepted."""
        recent = [acc for (t, acc) in self._frames if t > t_now - self.p.detection_window]
        return float(sum(recent)) / len(recent) if recent else 0.0

    def state(self, t_now):
        """Latency-compensated estimate for t_now + tau (see module docstring)."""
        t_now = float(t_now)
        out = RocketStateEstimate()
        out.detection_rate = self.detection_rate(t_now)
        if self._last_accepted_t is not None:
            out.measurement_age = max(0.0, t_now - self._last_accepted_t)
            if out.measurement_age > self.p.reset_after and self._window:
                self.reset()                          # nothing for a long time: forget the track
        out.n_points = len(self._window)
        out.prediction_horizon = self.p.latency_tau
        out.stamp = t_now + self.p.latency_tau
        if not self._window:
            return out

        fit = self._fit()
        h = min(t_now - fit.t_ref + self.p.latency_tau, self.p.max_extrapolation)
        out.position, out.velocity = fit.predict(h)
        out.acceleration = fit.a0.copy()
        out.fit_residual = fit.residual
        out.fit_order = fit.order
        out.prediction_horizon = fit.t_ref + h - t_now
        out.stamp = fit.t_ref + h
        out.measured_position = self._window[-1].p.copy()

        a, t_bar, omega = self._fit_axis()
        # Rotate the averaged axis (valid at t_bar) forward to the prediction time: a(t) = exp(hat(w) dt) a.
        axis = exp_so3(omega * (out.stamp - t_bar)) @ a
        if axis[2] < 0.0:                             # convention: axis points up (z >= 0)
            axis = -axis
        out.axis = axis / np.linalg.norm(axis)
        out.angular_velocity = omega

        out.valid = (out.n_points >= self.p.min_points
                     and out.measurement_age < self.p.lost_timeout)
        return out
