"""Readiness monitor core (module 5): "is the arm locked on well enough to go in?"

Pure Python + numpy, no ROS. The node (readiness_monitor.py) gathers the latest
GripperReference, RocketState, CatcherMode, joint states and the TF pose of grasp_tcp,
turns them into plain dicts / arrays and calls ReadinessMonitor.update() at 100 Hz.

The eight checks (in this order everywhere, also in Readiness.check_names):

  name               value x                                   pass if
  position_error     |p_d - p_tcp|                              x <  position_error_max
  orientation_error  angle of R_d R_tcp^T                       x <  orientation_error_max (rad)
  relative_speed     |pdot_d - pdot_tcp|                        x <  relative_speed_max
  measurement_age    RocketState.measurement_age                x <  measurement_age_max
                                                                  (measurement_age_relaxed close in, see below)
  detection_rate     RocketState.detection_rate                 x >= detection_rate_min
  fit_residual       RocketState.fit_residual                   x <  fit_residual_max
  rocket_speed       |RocketState.velocity|                     x <  rocket_speed_max
  reachable          GripperReference.reachable                 true

Point velocities (spatial-twist convention of Lab 7, V = [v; w] with v = pdot - w x p):
  * reference:  pdot_d   = v_ff + w_ff x p_d            (twist_ff from GripperReference)
  * gripper:    pdot_tcp = v_s  + w    x p_tcp, with V_s = J_s(q) qdot
    The spatial Jacobian maps joint rates to the spatial velocity of ANY frame rigidly
    attached to the last link, so grasp_tcp needs no extra offset bookkeeping.

Decisions:
  * ready  = every check has passed continuously for hold_time. held_time is the length of
             the current passing streak. Any failing tick or a mode change resets it.
  * abort  = some check is clearly beyond its threshold (hysteresis band, see below),
             or reachable is false. Only meaningful in APPROACH, computed always.
  * Both are forced false outside TRACK / APPROACH (all values are still computed).
  * Stale or missing inputs (reference / rocket state / joint states / tcp pose older than
    stale_timeout, or missing), an invalid RocketState (valid=false) or an inactive
    reference (active=false): ready = false, abort = true (still only in TRACK / APPROACH).

Hysteresis band (abort rule). With A = abort_factor >= 1:
  * "<" checks:   pass if x < thr,     abort if x > A * thr.
  * detection_rate ("x >= thr" check, mirrored): pass if x >= thr, abort if x < thr / A.
  Between the two limits a check blocks ready but does not abort, so a value hovering
  around its threshold doesn't make the approach start and stop every tick.

Score (0 = at/over the abort limit, 1 = perfect):
  * "<" checks:      clip(1 - x / x_max, 0, 1) with x_max = A * thr
  * detection_rate:  clip((x - x_min) / (1 - x_min), 0, 1) with x_min = thr / A
                     (the same straight line, mirrored: 1 at rate 1, 0 at the abort limit)
  * reachable:       1 if true, 0 if false
  score = min over all checks (0 while inputs are stale / missing).

Close-range relaxation: during APPROACH with GripperReference.standoff < blind_standoff the
camera is inside its minimum depth range, so measurements get sparse; measurement_age is
then compared to measurement_age_relaxed (its abort limit becomes A * measurement_age_relaxed).
"""
import math

import numpy as np

from catcher_kinematics import UR7E_TWISTS, rotation_error_angle, spatial_jacobian

# Order of Readiness.check_names / check_passed.
CHECK_NAMES = ('position_error', 'orientation_error', 'relative_speed', 'measurement_age',
               'detection_rate', 'fit_residual', 'rocket_speed', 'reachable')

# Modes in which ready / abort may be true.
ACTIVE_MODES = ('TRACK', 'APPROACH')

# Small tolerance so "held for exactly hold_time" counts despite float rounding of tick times.
_TIME_EPS = 1e-9


def tcp_point_velocity(q, qdot, p_tcp, twists=UR7E_TWISTS):
    """Velocity (m/s, base_link) of the grasp_tcp origin from joint positions and rates.

    V_s = J_s(q) qdot = [v_s; w] is the spatial velocity of the end effector (Lab 7 / PoE
    spatial Jacobian). v_s is the velocity of the (imaginary) body point at the base origin,
    so the actual tool point p_tcp moves with pdot = v_s + w x p_tcp.

    q, qdot: 6 joint values in UR7E_JOINT_NAMES order. p_tcp: tool origin in base_link.
    """
    V = spatial_jacobian(twists, np.asarray(q, dtype=float)) @ np.asarray(qdot, dtype=float)
    return V[:3] + np.cross(V[3:], np.asarray(p_tcp, dtype=float))


def reference_point_velocity(p_d, twist_ff):
    """Velocity of the desired tool point: pdot_d = v_ff + w_ff x p_d (twist_ff = [v; w], spatial)."""
    twist_ff = np.asarray(twist_ff, dtype=float)
    return twist_ff[:3] + np.cross(twist_ff[3:], np.asarray(p_d, dtype=float))


class ReadinessMonitor:
    """Evaluates the lock-on checks each tick and keeps the hold timer.

    Every constructor argument is a ROS parameter of the node (same names, same defaults as
    config/readiness_monitor.yaml). Angles here are radians: the node converts
    orientation_error_max_deg.
    """

    def __init__(self, position_error_max=0.02, orientation_error_max=math.radians(10.0),
                 relative_speed_max=0.10, measurement_age_max=0.10, measurement_age_relaxed=0.40,
                 detection_rate_min=0.90, fit_residual_max=0.01, rocket_speed_max=0.5,
                 hold_time=0.5, abort_factor=1.5, blind_standoff=0.04, stale_timeout=0.2):
        if abort_factor < 1.0:
            raise ValueError('abort_factor must be >= 1 (abort limit outside the pass threshold)')
        self.position_error_max = float(position_error_max)
        self.orientation_error_max = float(orientation_error_max)
        self.relative_speed_max = float(relative_speed_max)
        self.measurement_age_max = float(measurement_age_max)
        self.measurement_age_relaxed = float(measurement_age_relaxed)
        self.detection_rate_min = float(detection_rate_min)
        self.fit_residual_max = float(fit_residual_max)
        self.rocket_speed_max = float(rocket_speed_max)
        self.hold_time = float(hold_time)
        self.abort_factor = float(abort_factor)
        self.blind_standoff = float(blind_standoff)
        self.stale_timeout = float(stale_timeout)

        self._pass_since = None   # time the current all-pass streak started (None = not passing)
        self._last_mode = None

    def reset(self):
        """Forget the hold timer (e.g. after a mode change)."""
        self._pass_since = None

    # ------------------------------------------------------------------ helpers
    def _is_fresh(self, t, stamp):
        return stamp is not None and (t - stamp) <= self.stale_timeout

    def _upper_check(self, x, thr):
        """'x < thr' check -> (passed, abort, score). NaN (unknown) fails and scores 0."""
        x_max = self.abort_factor * thr
        if not math.isfinite(x):
            return False, True, 0.0
        score = float(np.clip(1.0 - x / x_max, 0.0, 1.0)) if x_max > 0 else 0.0
        return x < thr, x > x_max, score

    def _lower_check(self, x, thr):
        """Mirrored 'x >= thr' check (detection_rate, values in [0, 1])."""
        x_min = thr / self.abort_factor
        if not math.isfinite(x):
            return False, True, 0.0
        score = float(np.clip((x - x_min) / (1.0 - x_min), 0.0, 1.0)) if x_min < 1.0 else 0.0
        return x >= thr, x < x_min, score

    # ------------------------------------------------------------------ main
    def update(self, t, mode, ref_dict, rocket_dict, tcp_pose_4x4, tcp_point_velocity,
               joint_time=None):
        """One evaluation at time t (s, node clock).

        mode: supervisor state string (CatcherMode.state), or None if not received yet.
        ref_dict: latest GripperReference or None:
            {'time': receipt time (s), 'active': bool, 'g_d': 4x4 desired grasp_tcp pose,
             'twist_ff': [v; w] spatial feedforward twist, 'standoff': m, 'reachable': bool}
        rocket_dict: latest RocketState or None:
            {'time': receipt time (s), 'valid': bool, 'velocity': 3-vector,
             'measurement_age': s, 'detection_rate': 0..1, 'fit_residual': m}
        tcp_pose_4x4: g_{base_link, grasp_tcp} from TF, or None.
        tcp_point_velocity: pdot_tcp (3-vector, see tcp_point_velocity()), or None.
        joint_time: receipt time of the joint states used for pdot_tcp (None = don't check age;
            pass tcp_point_velocity=None instead when there are no joint states).

        Returns a dict with every Readiness message field plus 'stale' (bool) and
        'failed' (names of failing checks, plus 'stale_<input>' entries) for logging.
        """
        t = float(t)
        nan = float('nan')

        # ---- input freshness
        problems = []
        if ref_dict is None or not self._is_fresh(t, ref_dict.get('time')):
            problems.append('stale_reference')
        elif not ref_dict.get('active', True):
            problems.append('reference_inactive')
        if rocket_dict is None or not self._is_fresh(t, rocket_dict.get('time')):
            problems.append('stale_rocket_state')
        elif not rocket_dict.get('valid', True):
            problems.append('rocket_invalid')
        if tcp_point_velocity is None or (joint_time is not None and not self._is_fresh(t, joint_time)):
            problems.append('stale_joint_states')
        if tcp_pose_4x4 is None:
            problems.append('no_tcp_tf')
        stale = len(problems) > 0

        # ---- raw values (NaN when the input needed is missing)
        position_error = orientation_error = relative_speed = nan
        standoff = nan
        reachable = False
        if ref_dict is not None:
            g_d = np.asarray(ref_dict['g_d'], dtype=float)
            standoff = float(ref_dict.get('standoff', nan))
            reachable = bool(ref_dict.get('reachable', False))
            if tcp_pose_4x4 is not None:
                g = np.asarray(tcp_pose_4x4, dtype=float)
                position_error = float(np.linalg.norm(g_d[:3, 3] - g[:3, 3]))
                orientation_error = float(rotation_error_angle(g_d[:3, :3], g[:3, :3]))
            if tcp_point_velocity is not None:
                pdot_d = reference_point_velocity(g_d[:3, 3], ref_dict['twist_ff'])
                relative_speed = float(np.linalg.norm(pdot_d - np.asarray(tcp_point_velocity, dtype=float)))

        measurement_age = detection_rate = fit_residual = rocket_speed = nan
        if rocket_dict is not None:
            measurement_age = float(rocket_dict['measurement_age'])
            detection_rate = float(rocket_dict['detection_rate'])
            fit_residual = float(rocket_dict['fit_residual'])
            rocket_speed = float(np.linalg.norm(np.asarray(rocket_dict['velocity'], dtype=float)))

        # ---- close-range relaxation of the age threshold
        age_thr = self.measurement_age_max
        if mode == 'APPROACH' and math.isfinite(standoff) and standoff < self.blind_standoff:
            age_thr = self.measurement_age_relaxed

        # ---- the eight checks: (passed, abort, score)
        results = [
            self._upper_check(position_error, self.position_error_max),
            self._upper_check(orientation_error, self.orientation_error_max),
            self._upper_check(relative_speed, self.relative_speed_max),
            self._upper_check(measurement_age, age_thr),
            self._lower_check(detection_rate, self.detection_rate_min),
            self._upper_check(fit_residual, self.fit_residual_max),
            self._upper_check(rocket_speed, self.rocket_speed_max),
            (reachable, not reachable, 1.0 if reachable else 0.0),
        ]
        check_passed = [bool(r[0]) for r in results]
        any_abort = any(r[1] for r in results)
        score = float(min(r[2] for r in results))
        all_pass = all(check_passed) and not stale

        # ---- hold timer (reset on mode change and on any failing tick)
        if mode != self._last_mode:
            self._pass_since = None
            self._last_mode = mode
        if all_pass:
            if self._pass_since is None:
                self._pass_since = t
            held_time = t - self._pass_since
        else:
            self._pass_since = None
            held_time = 0.0

        ready = all_pass and held_time >= self.hold_time - _TIME_EPS
        abort = stale or any_abort
        if mode not in ACTIVE_MODES:
            ready = False
            abort = False

        failed = [n for n, ok in zip(CHECK_NAMES, check_passed) if not ok] + problems
        return {
            'position_error': position_error,
            'orientation_error': orientation_error,
            'relative_speed': relative_speed,
            'measurement_age': measurement_age,
            'detection_rate': detection_rate,
            'fit_residual': fit_residual,
            'rocket_speed': rocket_speed,
            'reachable': reachable,
            'check_names': list(CHECK_NAMES),
            'check_passed': check_passed,
            'score': score if not stale else 0.0,
            'held_time': float(held_time),
            'ready': bool(ready),
            'abort': bool(abort),
            'stale': stale,
            'failed': failed,
        }
