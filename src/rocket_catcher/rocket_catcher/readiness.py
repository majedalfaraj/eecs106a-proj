"""Readiness checks (pure Python + numpy, no ROS): "is the arm locked on well enough to go in?"

Source: port of v3 rocket_catcher/readiness_core.py. In v4 everything runs inside main.py's loop, so
the inputs are plain values from the same tick (no message ages for the reference). v3's per-axis
position tolerance option (off by default in v3) was dropped.

The eight checks:
  name               value x                                   pass if
  position_error     |p_d - p_tcp|                              x <  position_error_max
  orientation_error  angle of R_d R_tcp^T                       x <  orientation_error_max (rad)
  relative_speed     |pdot_d - pdot_tcp|                        x <  relative_speed_max
  measurement_age    rocket measurement age                     x <  measurement_age_max
  detection_rate     rocket detection rate                      x >= detection_rate_min
  fit_residual       estimator fit residual                     x <  fit_residual_max
  rocket_speed       |rocket velocity|                          x <  rocket_speed_max
  reachable          reference not clamped by the workspace box true

Point velocities (lab 7 spatial convention): pdot_d = v_ff + w_ff x p_d for the reference, and for the
gripper V_s = J_s(q) qdot (lab 7 spatial Jacobian), pdot_tcp = v_s + w x p_tcp. The spatial Jacobian
gives the spatial velocity of ANY frame fixed to the last link, so grasp_tcp needs no extra offset.

Decisions:
  * ready = every check passed continuously for hold_time (a failing tick or a mode change resets it).
  * abort = some check is clearly beyond its threshold (hysteresis: '<' checks abort above
    abort_factor * thr, detection_rate below thr / abort_factor), or not reachable.
  * Both are forced false outside TRACK / APPROACH.
  * Missing / invalid rocket state or missing arm data (joint states, TF): ready = false, abort = true.

Blind commit (from v3, still needed): with the lab camera mount the camera is 13 cm off the jaw axis and the
RealSense has a minimum depth, so in the last centimetres of APPROACH the cloud loses the rocket. Backing
off there throws away a nearly finished grasp, so below blind_standoff the attempt is committed: only
position_error (with its own larger limit blind_position_error_abort), orientation_error and reachable may
still abort, and a stale / invalid rocket state does not. Missing arm data always aborts.

Arm lag during APPROACH (lab, 2026-12-04): the move-in reference runs at up to ~0.28 m/s (0.15 m min-jerk in
1 s), so the arm trails it by a few cm and the 1.5x abort limits on position_error (3 cm) and relative_speed
(0.15 m/s) ended every approach ~0.3 s in. Above blind_standoff, APPROACH therefore aborts on the rocket
checks and reachable as before, but on the arm-tracking checks only past approach_position_error_abort /
approach_orientation_error_abort, and never on relative_speed. ASSUMPTION: 6 cm and 25 deg.
The next run still aborted every try at 5.2-5.8 cm, right after the standoff passed blind_standoff, where
blind_position_error_abort was 5 cm (stricter than above it). It is now 6 cm like the approach limit, and
the grasp reference paces the move-in so the arm stays within ~4 cm (grasp_reference.py, "Paced approach").
With the real rocket, APPROACH was also ended by one-tick 'rocket_invalid' blips (the estimator re-locking after
a jumpy detection) while the arm was 1 cm from the reference; in APPROACH that problem alone no longer aborts.
"""
import math

import numpy as np

from .kinematics import UR7E_TWISTS, point_velocity, rotation_error_angle, spatial_jacobian

CHECK_NAMES = ('position_error', 'orientation_error', 'relative_speed', 'measurement_age',
               'detection_rate', 'fit_residual', 'rocket_speed', 'reachable')
ACTIVE_MODES = ('TRACK', 'APPROACH')
BLIND_ABORT_CHECKS = ('position_error', 'orientation_error', 'reachable')
TRACKING_CHECKS = ('position_error', 'orientation_error', 'relative_speed')
ARM_PROBLEMS = ('no_arm_data',)
_TIME_EPS = 1e-9


def tcp_point_velocity(q, qdot, p_tcp, twists=UR7E_TWISTS):
    """Velocity (m/s, base_link) of the grasp_tcp origin: V_s = J_s(q) qdot, pdot = v_s + w x p_tcp.
    q, qdot in UR7E_JOINT_NAMES order."""
    V = spatial_jacobian(twists, np.asarray(q, dtype=float)) @ np.asarray(qdot, dtype=float)
    return point_velocity(V, p_tcp)


def reference_point_velocity(p_d, twist_ff):
    """pdot_d = v_ff + w_ff x p_d."""
    return point_velocity(twist_ff, p_d)


class ReadinessMonitor:
    """Evaluates the checks each tick and keeps the hold timer. Defaults are v3's starting values."""

    def __init__(self, position_error_max=0.02, orientation_error_max=math.radians(10.0),
                 relative_speed_max=0.10, measurement_age_max=0.25, measurement_age_relaxed=0.50,
                 detection_rate_min=0.80, fit_residual_max=0.01, rocket_speed_max=0.30,
                 hold_time=0.5, abort_factor=1.5, blind_standoff=0.08,
                 blind_commit=True, blind_position_error_abort=0.06,
                 approach_position_error_abort=0.06, approach_orientation_error_abort=math.radians(25.0)):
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
        self.blind_commit = bool(blind_commit)
        self.blind_position_error_abort = float(blind_position_error_abort)
        self.approach_position_error_abort = float(approach_position_error_abort)
        self.approach_orientation_error_abort = float(approach_orientation_error_abort)
        self._pass_since = None
        self._last_mode = None

    def reset(self):
        self._pass_since = None

    def _upper_check(self, x, thr):
        """'x < thr' -> (passed, abort, score). NaN fails, aborts and scores 0."""
        x_max = self.abort_factor * thr
        if not math.isfinite(x):
            return False, True, 0.0
        score = float(np.clip(1.0 - x / x_max, 0.0, 1.0)) if x_max > 0 else 0.0
        return x < thr, x > x_max, score

    def _lower_check(self, x, thr):
        """Mirrored 'x >= thr' (detection_rate in [0, 1])."""
        x_min = thr / self.abort_factor
        if not math.isfinite(x):
            return False, True, 0.0
        score = float(np.clip((x - x_min) / (1.0 - x_min), 0.0, 1.0)) if x_min < 1.0 else 0.0
        return x >= thr, x < x_min, score

    def update(self, t, mode, ref, rocket, tcp_pose, tcp_velocity):
        """One evaluation.

        ref: dict from GraspReference.update (pose, twist, standoff, reachable, active) or None.
        rocket: dict from RocketStateEstimate.as_dict() or None.
        tcp_pose: 4x4 base_link <- grasp_tcp, or None (no TF). tcp_velocity: pdot_tcp or None (no joints).
        Returns a dict with the values, check_passed, score, held_time, ready, abort, committed, failed."""
        t = float(t)
        nan = float('nan')
        problems = []
        if ref is None or not ref.get('active', False):
            problems.append('no_reference')
        if rocket is None:
            problems.append('no_rocket_state')
        elif not rocket.get('valid', False):
            problems.append('rocket_invalid')
        if tcp_pose is None or tcp_velocity is None:
            problems.append('no_arm_data')
        stale = len(problems) > 0

        position_error = orientation_error = relative_speed = nan
        standoff = nan
        reachable = False
        if ref is not None:
            g_d = np.asarray(ref['pose'], dtype=float)
            standoff = float(ref.get('standoff', nan))
            reachable = bool(ref.get('reachable', False))
            if tcp_pose is not None:
                g = np.asarray(tcp_pose, dtype=float)
                position_error = float(np.linalg.norm(g_d[:3, 3] - g[:3, 3]))
                orientation_error = float(rotation_error_angle(g_d[:3, :3], g[:3, :3]))
            if tcp_velocity is not None:
                pdot_d = reference_point_velocity(g_d[:3, 3], ref['twist'])
                relative_speed = float(np.linalg.norm(pdot_d - np.asarray(tcp_velocity, dtype=float)))

        measurement_age = detection_rate = fit_residual = rocket_speed = nan
        if rocket is not None:
            measurement_age = float(rocket.get('measurement_age', nan))
            detection_rate = float(rocket.get('detection_rate', nan))
            fit_residual = float(rocket.get('fit_residual', nan))
            rocket_speed = float(np.linalg.norm(np.asarray(rocket.get('velocity', (nan,) * 3), dtype=float)))

        blind = mode == 'APPROACH' and math.isfinite(standoff) and standoff < self.blind_standoff
        age_thr = self.measurement_age_relaxed if blind else self.measurement_age_max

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
        committed = blind and self.blind_commit
        if committed:
            blind_aborts = [r[1] for n, r in zip(CHECK_NAMES, results)
                            if n in BLIND_ABORT_CHECKS and n != 'position_error']
            blind_aborts.append(not (position_error <= self.blind_position_error_abort))   # NaN aborts
            abort = any(p in ARM_PROBLEMS for p in problems) or any(blind_aborts)
            aborted_by = ([n for n, r in zip(CHECK_NAMES, results)
                           if n in BLIND_ABORT_CHECKS and n != 'position_error' and r[1]]
                          + (['position_error'] if not (position_error <= self.blind_position_error_abort) else [])
                          + [p for p in problems if p in ARM_PROBLEMS])
        elif mode == 'APPROACH':
            aborts = [r[1] for n, r in zip(CHECK_NAMES, results) if n not in TRACKING_CHECKS]
            aborts.append(not (position_error <= self.approach_position_error_abort))         # NaN aborts
            aborts.append(not (orientation_error <= self.approach_orientation_error_abort))
            # A short 'rocket_invalid' (estimator window re-locking after an outlier, real rocket 2026-12-04)
            # does not abort: measurement_age above and the FSM's lost timeout catch a rocket that is gone.
            dropout_only = [p for p in problems if p != 'rocket_invalid']
            abort = bool(dropout_only) or any(aborts)
            problems = dropout_only if abort else problems
            aborted_by = ([n for n, r in zip(CHECK_NAMES, results) if n not in TRACKING_CHECKS and r[1]]
                          + (['position_error'] if not (position_error <= self.approach_position_error_abort) else [])
                          + (['orientation_error'] if not (orientation_error <= self.approach_orientation_error_abort)
                             else [])
                          + problems)
        else:
            abort = stale or any_abort
            aborted_by = [n for n, r in zip(CHECK_NAMES, results) if r[1]] + problems
        if mode not in ACTIVE_MODES:
            ready = False
            abort = False
            aborted_by = []

        failed = [n for n, ok in zip(CHECK_NAMES, check_passed) if not ok] + problems
        return {
            'position_error': position_error, 'orientation_error': orientation_error,
            'relative_speed': relative_speed, 'measurement_age': measurement_age,
            'detection_rate': detection_rate, 'fit_residual': fit_residual,
            'rocket_speed': rocket_speed, 'reachable': reachable,
            'check_names': list(CHECK_NAMES), 'check_passed': check_passed,
            'score': score if not stale else 0.0, 'held_time': float(held_time),
            'ready': bool(ready), 'abort': bool(abort), 'committed': bool(committed),
            'stale': stale, 'failed': failed, 'aborted_by': aborted_by if abort else [],
        }


def jaw_alignment(tcp, target, axis, offset, velocity, tcp_velocity, age, residual,
                  approach, closing, half_clearance, depth_limit, axial_limit, speed_bound,
                  calibration_error, close_time):
    """Conservative pre-close envelope around the latest observed grasp point (SI units)."""
    from .grasp_reference import axis_vector
    if tcp is None or target is None:
        return False, {}
    limits = [half_clearance, depth_limit, axial_limit, speed_bound, calibration_error, close_time]
    if not (np.isfinite(age) and np.isfinite(residual) and 0 <= age and 0 <= residual):
        return False, {}
    rotation = tcp[:3, :3].T
    delta = rotation @ (target + axis * offset - tcp[:3, 3])
    relative = rotation @ (velocity - tcp_velocity)
    axes = np.array([axis_vector(closing), axis_vector(approach),
                     np.cross(axis_vector(approach), axis_vector(closing))])
    error = np.abs(axes @ delta)
    if not np.all(np.isfinite(limits)) or min(limits) <= 0:
        return False, {'jaw_error_m': error.tolist(), 'age_s': age, 'envelope_configured': False}
    margin = calibration_error + residual + age * speed_bound
    required = error + margin + np.abs(axes @ relative) * close_time
    valid = np.all(np.isfinite(required)) and np.linalg.norm(velocity) <= speed_bound
    return bool(valid and np.all(required < [half_clearance, depth_limit, axial_limit])), {
        'jaw_error_m': error.tolist(), 'required_clearance_m': required.tolist(), 'age_s': age}
