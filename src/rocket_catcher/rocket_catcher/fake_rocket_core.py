"""Fake rocket (test tool), pure Python: a synthetic rocket trajectory in base_link.

Lets us run the estimator / grasp reference / controller chain without the real camera or a person
swinging the line. Each pattern is a smooth closed-form position p(t) and axis a(t) (unit, tail -> nose,
pointing up). Velocity, acceleration and the tilt rate are derived from those:

  velocity      v(t) = pdot(t)        central difference, step 1e-4 s (error ~1e-8 m/s, i.e. "true")
  acceleration  pddot(t)              second central difference, step 1e-3 s
  tilt rate     w(t) = a x adot       for a unit vector, adot = w x a; spin about a is unobservable (= 0),
                                      so we report the w perpendicular to a, same as the estimator.

Patterns (all around `center`, sizes set by `amplitude` [m] and `period` [s]):
  static    rocket hangs still, axis straight up.
  line      back and forth along `line_direction`: p = c + A sin(2 pi t / T) u.
  circle    horizontal circle of radius A at constant angular rate 2 pi / T (Lab 7 CircularTrajectory shape,
            but looping forever instead of one trapezoidal lap).
  pendulum  hanging from a pivot `pendulum_length` above the center, swinging +-A (arc length) with period T
            in a vertical plane that slowly turns (one turn per `precession_period`); the body tilts with the
            line, so the axis points from the rocket to the pivot.
  jerky     "a person moving it by hand": a seeded sum of sinusoids per axis (smooth wandering, size ~A)
            plus occasional quick out-and-back moves (min-jerk, `jerk_duration` each way, random direction,
            size ~A, on average every `jerk_interval` s), and a small random axis wobble (`tilt_amplitude` rad).
"""
import numpy as np

from catcher_kinematics import min_jerk

PATTERNS = ('static', 'line', 'circle', 'pendulum', 'jerky')

_H_VEL = 1e-4
_H_ACC = 1e-3


class FakeRocket:
    def __init__(self, pattern='static', center=(0.0, 0.55, 0.45), amplitude=0.10, period=4.0, seed=0,
                 line_direction=(1.0, 0.0, 0.0), pendulum_length=0.6, precession_period=20.0,
                 jerk_interval=3.0, jerk_duration=0.25, jerk_hold=0.3, tilt_amplitude=0.10,
                 horizon=3600.0):
        if pattern not in PATTERNS:
            raise ValueError(f'pattern must be one of {PATTERNS} (got {pattern!r})')
        if period <= 0:
            raise ValueError('period must be > 0')
        self.pattern = pattern
        self.c = np.asarray(center, dtype=float)
        self.A = float(amplitude)
        self.T = float(period)
        u = np.asarray(line_direction, dtype=float)
        self.line_dir = u / np.linalg.norm(u)
        self.L = float(pendulum_length)
        self.T_prec = float(precession_period)
        self.jerk_duration = float(jerk_duration)
        self.jerk_hold = float(jerk_hold)
        self.tilt_amplitude = float(tilt_amplitude)

        rng = np.random.default_rng(seed)
        # Sum of sinusoids for 'jerky': 4 components per axis, frequencies 0.1-0.8 Hz, random phases.
        # Amplitudes normalized so each horizontal axis wanders by at most A (z by A / 2).
        k = 4
        self.sin_f = rng.uniform(0.1, 0.8, size=(3, k))
        self.sin_ph = rng.uniform(0.0, 2 * np.pi, size=(3, k))
        amp = rng.uniform(0.5, 1.0, size=(3, k))
        amp /= amp.sum(axis=1, keepdims=True)
        self.sin_amp = amp * (self.A * np.array([1.0, 1.0, 0.5]))[:, None]
        # Axis wobble: 2 tilt angles (about x and y), 3 components each, 0.1-0.5 Hz.
        self.tilt_f = rng.uniform(0.1, 0.5, size=(2, 3))
        self.tilt_ph = rng.uniform(0.0, 2 * np.pi, size=(2, 3))
        # Quick moves: Poisson-ish start times (exponential gaps >= the move length), random directions.
        self.jerks = []
        move_len = 2 * self.jerk_duration + self.jerk_hold
        t = rng.exponential(jerk_interval) if jerk_interval > 0 else np.inf
        while t < horizon:
            d = rng.normal(size=3)
            d[2] *= 0.3                                  # mostly sideways, like a hand flick
            d *= rng.uniform(0.5, 1.0) * self.A / np.linalg.norm(d)
            self.jerks.append((t, d))
            t += move_len + rng.exponential(jerk_interval)
        self.jerk_starts = np.array([j[0] for j in self.jerks])

    # ------------------------------------------------------------------ closed-form p(t), a(t)
    def position_axis(self, t):
        """(position, unit axis) at time t, both in base_link."""
        z = np.array([0.0, 0.0, 1.0])
        w0 = 2 * np.pi / self.T
        if self.pattern == 'static':
            return self.c.copy(), z
        if self.pattern == 'line':
            return self.c + self.A * np.sin(w0 * t) * self.line_dir, z
        if self.pattern == 'circle':
            return self.c + self.A * np.array([np.cos(w0 * t), np.sin(w0 * t), 0.0]), z
        if self.pattern == 'pendulum':
            pivot = self.c + np.array([0.0, 0.0, self.L])
            phi = (self.A / self.L) * np.sin(w0 * t)          # swing angle (arc length A)
            psi = 2 * np.pi * t / self.T_prec if self.T_prec > 0 else 0.0  # direction of the swing plane
            s = np.array([np.sin(phi) * np.cos(psi), np.sin(phi) * np.sin(psi), -np.cos(phi)])  # pivot -> rocket
            return pivot + self.L * s, -s
        # jerky
        p = self.c + np.sum(self.sin_amp * np.sin(2 * np.pi * self.sin_f * t + self.sin_ph), axis=1)
        p = p + self._quick_move(t)
        tilt = self.tilt_amplitude / 3.0 * np.sum(np.sin(2 * np.pi * self.tilt_f * t + self.tilt_ph), axis=1)
        a = np.array([np.sin(tilt[1]), -np.sin(tilt[0]), 1.0])
        return p, a / np.linalg.norm(a)

    def _quick_move(self, t):
        """Displacement of the active quick move (out with min-jerk, hold, back with min-jerk), else 0."""
        if len(self.jerks) == 0:
            return np.zeros(3)
        i = int(np.searchsorted(self.jerk_starts, t, side='right')) - 1
        if i < 0:
            return np.zeros(3)
        t0, d = self.jerks[i]
        tau = t - t0
        Td, Th = self.jerk_duration, self.jerk_hold
        if tau < Td:
            return d * min_jerk(tau / Td)
        if tau < Td + Th:
            return d.copy()
        if tau < 2 * Td + Th:
            return d * (1.0 - min_jerk((tau - Td - Th) / Td))
        return np.zeros(3)

    # ------------------------------------------------------------------ full state
    def state(self, t):
        """dict(position, velocity, acceleration, axis, angular_velocity) at time t."""
        p, a = self.position_axis(t)
        p_plus, a_plus = self.position_axis(t + _H_VEL)
        p_minus, a_minus = self.position_axis(t - _H_VEL)
        v = (p_plus - p_minus) / (2 * _H_VEL)
        adot = (a_plus - a_minus) / (2 * _H_VEL)
        pa, _ = self.position_axis(t + _H_ACC)
        pb, _ = self.position_axis(t - _H_ACC)
        acc = (pa - 2 * p + pb) / (_H_ACC ** 2)
        return dict(position=p, velocity=v, acceleration=acc, axis=a, angular_velocity=np.cross(a, adot))


def noisy_measurement(rocket_state, rng, noise_std=0.003, axis_noise_std=0.02, dropout_prob=0.05):
    """A fake camera measurement from a true state: Gaussian position noise (noise_std, m, per axis),
    a small random axis tilt (axis_noise_std, rad), and with probability dropout_prob no detection.
    Returns dict(detected, position, axis, depth_valid)."""
    if rng.random() < dropout_prob:
        return dict(detected=False, position=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), depth_valid=False)
    p = np.asarray(rocket_state['position'], dtype=float) + rng.normal(0.0, noise_std, size=3)
    a = np.asarray(rocket_state['axis'], dtype=float) + rng.normal(0.0, axis_noise_std, size=3)
    a = a / np.linalg.norm(a)
    if a[2] < 0:            # contract: axis points up
        a = -a
    return dict(detected=True, position=p, axis=a, depth_valid=True)
