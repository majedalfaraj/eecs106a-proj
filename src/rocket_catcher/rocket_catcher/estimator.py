"""Rocket state estimator (pure Python + numpy, no ROS).

Source: port of v3 rocket_catcher/estimator_core.py. Input is now /rocket_pose (PointStamped in
base_link from the lab 5 style point-cloud node), so v3's "no depth" sample weights are gone
(a point-cloud detection always has depth), and the detection rate is computed differently (below).

Model
-----
The rocket is a light foam body moved by a hand we cannot model, so there is no dynamics model.
Over a short window (window_sec, ~0.25 s) the acceleration is taken as roughly constant, so each
axis of the measured point is a quadratic in time

    p(t) = p0 + v0 (t - t_ref) + 1/2 a0 (t - t_ref)^2,     t_ref = newest accepted sample time,

fit by least squares (np.linalg.lstsq on the design rows [1, dt, dt^2 / 2]). p0, v0, a0 are the
position, velocity and acceleration at the newest sample. Fitting an acceleration from ~8 noisy points
amplifies noise, so a0 is only kept on an axis when it is statistically significant
(|a0| / std(a0) >= accel_min_t) and there are enough points / time spread; otherwise the fit drops to
constant velocity (or constant position for 1-2 points). |a0| is clamped to max_accel.

In the modes listed in constant_velocity_modes (default CLAMP) the fit is capped at constant velocity:
near the grasp the gripper and the camera's minimum depth cut off more and more of the rocket, so the
visible centroid creeps; a quadratic fit reads that creep as an acceleration.

Prediction: state(t_now) evaluates the fit at t_ref + h with h = (t_now - t_ref) + latency_tau, capped at
max_extrapolation past the newest sample.

Outlier gate: a new point farther than max(gate_min, gate_k * fit_residual) from the fit's prediction is
rejected; after gate_max_rejections in a row the window re-locks on the new point.

Axis: optional per measurement (PCA in perception). Signs are aligned, averaged, and the tilt rate
w = a x adot is fit (the spin about the axis is unobservable). Without any axis the axis is straight up.

Detection rate (changed from v3): /rocket_pose only arrives when the rocket was found, so missed frames
are not seen directly. The frame period is estimated from the arrival times instead (a low percentile of
the recent inter-arrival times, i.e. the spacing of back-to-back frames, then the mean of the gaps up to
1.5x that value so stamp jitter does not bias it), and
    detection_rate = (accepted samples in the last detection_window) / (detection_window / period),
clipped to [0, 1]. Until a few samples have arrived, nominal_period is used.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .kinematics import exp_so3


@dataclass
class EstimatorParams:
    """Every tunable of the estimator. All are starting values (from v3) to tune on the arm."""
    window_sec: float = 0.4             # s of measurement time kept in the fit (v3: 0.25 at 30 Hz; at the
                                        # cloud's ~15 Hz that held only ~4 points = min_points, so the gate
                                        # and the quadratic fit were mostly off. Assumption: 0.4 s ~ 7 points)
    min_points: int = 4                 # points needed for a valid state
    accel_min_points: int = 5           # points needed before fitting an acceleration
    accel_min_span: float = 0.1         # s, min time spread for a quadratic fit
    vel_min_span: float = 0.02          # s, min time spread for a velocity fit
    max_condition: float = 1.0e4        # max condition number of the (time-normalised) design
    accel_min_t: float = 3.0            # keep a0 on an axis only if |a0| / std(a0) >= this
    max_accel: float = 20.0             # m/s^2, clamp on |a0|
    gate_min: float = 0.05              # m, smallest outlier gate radius
    gate_k: float = 4.0                 # gate radius = gate_k * fit_residual (if larger)
    gate_max_rejections: int = 3        # consecutive rejections before re-locking (v3: 5 at 30 Hz; 3 frames
                                        # = 0.2 s at 15 Hz stays inside lost_timeout. Assumption)
    detection_window: float = 0.5       # s, window for detection_rate
    nominal_period: float = 1.0 / 15.0  # s, assumed frame period before it can be measured (assumption)
    period_percentile: float = 20.0     # percentile of inter-arrival times taken as the frame period
    period_history: int = 60            # inter-arrival times kept for the period estimate
    latency_tau: float = 0.08           # s, prediction horizon (camera + processing + control delay). PLACEHOLDER
    max_extrapolation: float = 0.3      # s, cap on how far past the newest sample we predict
    lost_timeout: float = 0.3           # s without accepted data -> valid = False
    reset_after: float = 1.0            # s without accepted data -> window cleared
    constant_velocity_modes: tuple = ('CLAMP',)


@dataclass
class RocketStateEstimate:
    """Plain result of RocketEstimator.state()."""
    valid: bool = False
    stamp: float = 0.0                  # time this state is for = t_now + prediction_horizon
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fit_residual: float = 0.0           # RMS of the 3D position residuals (m)
    measurement_age: float = math.inf   # t_now - newest accepted measurement time (inf if never)
    detection_rate: float = 0.0
    prediction_horizon: float = 0.0
    n_points: int = 0
    fit_order: int = 0                  # 0 const position, 1 const velocity, 2 acceleration on >= 1 axis
    measured_position: np.ndarray = None

    def as_dict(self):
        """The dict GraspReference.update / ReadinessMonitor.update take."""
        return dict(valid=self.valid, position=self.position, velocity=self.velocity, axis=self.axis,
                    angular_velocity=self.angular_velocity, measurement_age=self.measurement_age,
                    detection_rate=self.detection_rate, fit_residual=self.fit_residual, n_points=self.n_points)


@dataclass
class _Sample:
    t: float
    p: np.ndarray
    axis: np.ndarray


@dataclass
class _Fit:
    t_ref: float
    p0: np.ndarray
    v0: np.ndarray
    a0: np.ndarray
    residual: float
    order: int

    def predict(self, dt):
        return (self.p0 + self.v0 * dt + 0.5 * self.a0 * dt * dt,
                self.v0 + self.a0 * dt)


class RocketEstimator:
    """Sliding-window least-squares estimator of the rocket point, velocity, acceleration, axis.

    Usage:  est.add_measurement(t_stamp, position, axis_or_None)  for every /rocket_pose,
            est.state(t_now)                                       whenever a state is needed.
    """

    def __init__(self, params=None):
        self.p = params if params is not None else EstimatorParams()
        self._window = []
        self._accepted_times = []
        self._arrivals = []            # every measurement time (accepted or not), for the frame period
        self._frames = []              # times of every frame perception processed, hit or miss (add_frame)
        self._rejections = 0
        self._last_accepted_t = None
        self._fit_cache = None
        self.mode = None

    def set_mode(self, mode):
        mode = None if mode is None else str(mode)
        if mode != self.mode:
            self.mode = mode
            self._fit_cache = None

    def max_order(self):
        return 1 if (self.mode is not None and self.mode in tuple(self.p.constant_velocity_modes)) else 2

    # ------------------------------------------------------------------ input
    def reset(self):
        """Forget the track (window + gate counter)."""
        self._window = []
        self._rejections = 0
        self._fit_cache = None

    def add_measurement(self, t, position, axis=None):
        """Feed one detection (t = measurement stamp). Returns True if it was accepted."""
        t = float(t)
        p = np.asarray(position, dtype=float).reshape(3)
        if not np.all(np.isfinite(p)):
            return False
        if self._arrivals and t <= self._arrivals[-1]:
            if self._arrivals[-1] - t > self.p.reset_after:     # clock jumped back (bag restart)
                self.reset()
                self._arrivals, self._accepted_times = [], []
            else:
                return False                                   # duplicate / out of order
        self._arrivals.append(t)
        self._arrivals = self._arrivals[-(self.p.period_history + 1):]
        accepted = self._try_accept(t, p, axis)
        if accepted:
            self._accepted_times.append(t)
        self._accepted_times = [x for x in self._accepted_times if x > t - self.p.detection_window]
        return accepted

    def _try_accept(self, t, p, axis):
        if self._window and t - self._window[-1].t > self.p.reset_after:
            self.reset()
        if (len(self._window) >= self.p.min_points
                and t - self._window[-1].t < self.p.lost_timeout):
            fit = self._fit()
            pred, _ = fit.predict(min(t - fit.t_ref, self.p.max_extrapolation))
            gate = max(self.p.gate_min, self.p.gate_k * fit.residual)
            if np.linalg.norm(p - pred) > gate:
                self._rejections += 1
                if self._rejections <= self.p.gate_max_rejections:
                    return False
                self.reset()
        a = np.zeros(3) if axis is None else np.asarray(axis, dtype=float).reshape(3)
        n = np.linalg.norm(a)
        a = a / n if (np.isfinite(n) and n > 1e-9) else np.zeros(3)
        self._window.append(_Sample(t, p, a))
        self._window = [s for s in self._window if s.t >= t - self.p.window_sec - 1e-9]
        self._rejections = 0
        self._last_accepted_t = t
        self._fit_cache = None
        return True

    # ------------------------------------------------------------------ fitting
    def _fit(self):
        if self._fit_cache is not None:
            return self._fit_cache
        S = self._window
        n = len(S)
        t_ref = S[-1].t
        dt = np.array([s.t for s in S]) - t_ref
        Y = np.array([s.p for s in S])
        span = -dt[0]
        if n <= 2 or span < self.p.vel_min_span:
            order = 0
        elif n < self.p.accel_min_points or span < self.p.accel_min_span:
            order = 1
        else:
            order = 2
        order = min(order, self.max_order())
        sc = span if span > 0 else 1.0
        s = dt / sc                         # time normalised to [-1, 0]: condition reflects spread only
        A_full = np.column_stack([np.ones(n), s, 0.5 * s * s])
        while order > 0 and np.linalg.cond(A_full[:, :order + 1]) > self.p.max_condition:
            order -= 1

        a0 = np.zeros(3)
        if order == 2:
            C, *_ = np.linalg.lstsq(A_full, Y, rcond=None)
            a0 = C[2] / sc**2
            if self.p.accel_min_t > 0.0:
                # t-test per axis: std(c2) = sqrt(s2 [(A^T A)^-1]_22), s2 = sum r^2 / (n - 3)
                R = Y - A_full @ C
                s2 = (R * R).sum(axis=0) / max(n - 3, 1)
                cov22 = np.linalg.inv(A_full.T @ A_full)[2, 2]
                std_a = np.sqrt(np.maximum(s2 * cov22, 0.0)) / sc**2
                a0 = np.where(np.abs(a0) / np.maximum(std_a, 1e-12) >= self.p.accel_min_t, a0, 0.0)
            na = np.linalg.norm(a0)
            if na > self.p.max_accel:
                a0 *= self.p.max_accel / na
            if not np.any(a0):
                order = 1

        # With a0 fixed, p0 and v0 come from a constant-velocity (or constant-position) fit of y - a0 dt^2 / 2.
        Yr = Y - 0.5 * np.outer(dt * dt, a0)
        k = min(order, 1)
        A = A_full[:, :k + 1]
        C, *_ = np.linalg.lstsq(A, Yr, rcond=None)
        p0 = C[0]
        v0 = C[1] / sc if k >= 1 else np.zeros(3)
        R = Yr - A @ C
        residual = float(np.sqrt((R * R).sum(axis=1).mean()))
        self._fit_cache = _Fit(t_ref, p0, v0, a0, residual, order)
        return self._fit_cache

    def _fit_axis(self):
        """Mean axis (sign-aligned to the newest one), its mean time and the tilt rate w = a x adot."""
        S = [s for s in self._window if np.any(s.axis)]
        if not S:
            return np.array([0.0, 0.0, 1.0]), (self._window[-1].t if self._window else 0.0), np.zeros(3)
        ref = S[-1].axis
        A = np.array([s.axis if s.axis @ ref >= 0.0 else -s.axis for s in S])
        t = np.array([s.t for s in S])
        t_bar = float(t.mean())
        a_bar = A.mean(axis=0)
        na = np.linalg.norm(a_bar)
        if na < 1e-9:
            return ref.copy(), S[-1].t, np.zeros(3)
        a = a_bar / na
        dtc = t - t_bar
        den = (dtc * dtc).sum()
        if len(S) < 2 or (t[-1] - t[0]) < self.p.vel_min_span or den <= 0.0:
            return a, t_bar, np.zeros(3)
        adot = (dtc[:, None] * (A - a_bar)).sum(axis=0) / den
        return a, t_bar, np.cross(a, adot)

    # ------------------------------------------------------------------ output
    def frame_period(self):
        """Estimated time between perception frames (s), see the module docstring."""
        gaps = np.diff(self._arrivals)
        gaps = gaps[gaps > 1e-4]
        if len(gaps) < 3:
            return self.p.nominal_period
        # the low percentile picks a back-to-back gap even when many frames are missed; averaging every gap
        # up to 1.5x that value removes the bias the percentile has under stamp jitter (0.06 / 0.07 s gaps
        # read as a 0.06 s period would make a perfect 15 Hz stream look like a 90 % detection rate)
        base = float(np.percentile(gaps, self.p.period_percentile))
        return float(np.mean(gaps[gaps <= 1.5 * base]))

    def add_frame(self, t):
        """Note one frame that perception processed, whether or not it found the rocket (main.py: every
        /rocket_points message, which process_pointcloud publishes empty on a miss)."""
        t = float(t)
        self._frames.append(t)
        self._frames = [x for x in self._frames if x > t - self.p.detection_window]

    def detection_rate(self, t_now):
        recent = [t for t in self._accepted_times if t > t_now - self.p.detection_window]
        frames = [t for t in self._frames if t > t_now - self.p.detection_window]
        if frames:
            # Measured directly: detections / frames perception actually processed. The arrival-time
            # estimate below counts camera frames that perception skipped (it runs ~20 Hz on a 30 Hz
            # camera) as misses, which capped the rate near 0.67 in the lab (2026-12-03).
            return float(np.clip(len(recent) / len(frames), 0.0, 1.0))
        expected = self.p.detection_window / max(self.frame_period(), 1e-3)
        return float(np.clip(len(recent) / expected, 0.0, 1.0)) if expected > 0 else 0.0

    def state(self, t_now):
        """Latency-compensated estimate for t_now + latency_tau."""
        t_now = float(t_now)
        out = RocketStateEstimate()
        out.detection_rate = self.detection_rate(t_now)
        if self._last_accepted_t is not None:
            out.measurement_age = max(0.0, t_now - self._last_accepted_t)
            if out.measurement_age > self.p.reset_after and self._window:
                self.reset()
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
        axis = exp_so3(omega * (out.stamp - t_bar)) @ a
        if axis[2] < 0.0:
            axis = -axis
        out.axis = axis / np.linalg.norm(axis)
        out.angular_velocity = omega
        out.valid = (out.n_points >= self.p.min_points
                     and out.measurement_age < self.p.lost_timeout)
        return out
