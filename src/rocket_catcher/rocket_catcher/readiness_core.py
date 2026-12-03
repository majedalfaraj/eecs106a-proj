"""Readiness monitor core (module 5): "is the arm locked on well enough to go in?"

Pure Python + numpy, no ROS. The node (readiness_monitor.py) gathers the latest
GripperReference, RocketState, CatcherMode, joint states and the TF pose of grasp_tcp,
turns them into plain dicts / arrays and calls ReadinessMonitor.update() at 100 Hz.

The eight checks (in this order everywhere, also in Readiness.check_names):

  name               value x                                   pass if
  position_error     |p_d - p_tcp|                              x <  position_error_max
                     (per_axis_position_error: see "Per-axis position tolerance" below)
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

Blind commit (blind_commit, on by default): in the last cm of APPROACH the gripper housing hides
the rocket, the detection rate drops and the estimate gets old. Backing off there throws away an
almost finished grasp, and the rocket cannot get far in the ~0.4 s left, so below blind_standoff
the monitor COMMITS: only the checks in blind_abort_checks may still abort (default
position_error, orientation_error, reachable: a large jump of the target or a bad gripper pose),
and a stale / invalid rocket state does not abort. "Large" for the position: in this zone the
housing covers part of the rocket, so the visible centroid creeps along the body by 1-2 cm and the
arm lags the last cm of the min-jerk standoff ramp; the normal abort limit (abort_factor *
position_error_max = 3 cm) then fires on attempts that would have succeeded. So position_error
aborts there only when |p_d - p_tcp| > blind_position_error_abort (default 5 cm: a yanked rocket
jumps much more, and the open jaws only reach ~4 cm to each side). A stale reference, stale joint states or a
missing tcp TF still abort (that is the arm's own data), and the safety filter / SAFE_STOP work as
always. The result has 'committed' = True while this applies.

Per-axis position tolerance (per_axis_position_error, off by default, try it on the arm): the gripper does not need
the same accuracy in every direction. The error is expressed in the DESIRED gripper frame,
e = R_d^T (p_d - p_tcp), and split along the approach axis (into the jaws: the rocket must end
up between the fingertips), the closing axis (the jaws open ~85 mm around a 30 mm rocket, so
this one can be looser) and the remaining axis along the rocket (the body is long). The check
value is the normalised ratio
    rho = max(|e_approach| / position_error_max_approach, |e_closing| / position_error_max_closing,
              |e_along| / position_error_max_along)
which passes if rho < 1 and aborts if rho > abort_factor (score 1 - rho / abort_factor).
The reported position_error stays the plain norm |p_d - p_tcp|; position_error_ratio is added.
"""
import math

import numpy as np

from catcher_kinematics import UR7E_TWISTS, rotation_error_angle, spatial_jacobian
from rocket_catcher.grasp_reference_core import parse_axis

# Order of Readiness.check_names / check_passed.
CHECK_NAMES = ('position_error', 'orientation_error', 'relative_speed', 'measurement_age',
               'detection_rate', 'fit_residual', 'rocket_speed', 'reachable')

# Modes in which ready / abort may be true.
ACTIVE_MODES = ('TRACK', 'APPROACH')

# Checks that may still abort in the blind commit zone (default of blind_abort_checks).
BLIND_ABORT_CHECKS = ('position_error', 'orientation_error', 'reachable')

# Input problems that are about the arm's own data: they abort even in the blind commit zone.
ARM_PROBLEMS = ('stale_reference', 'reference_inactive', 'stale_joint_states', 'no_tcp_tf')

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
                 hold_time=0.5, abort_factor=1.5, blind_standoff=0.04, stale_timeout=0.2,
                 blind_commit=True, blind_abort_checks=BLIND_ABORT_CHECKS, blind_position_error_abort=0.05,
                 per_axis_position_error=False, position_error_max_approach=0.02,
                 position_error_max_closing=0.025, position_error_max_along=0.03,
                 approach_axis='z', closing_axis='y'):
        if abort_factor < 1.0:
            raise ValueError('abort_factor must be >= 1 (abort limit outside the pass threshold)')
        unknown = set(blind_abort_checks) - set(CHECK_NAMES)
        if unknown:
            raise ValueError(f'blind_abort_checks: unknown check names {sorted(unknown)}')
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
        self.blind_commit = bool(blind_commit)
        self.blind_abort_checks = tuple(str(c) for c in blind_abort_checks)
        self.blind_position_error_abort = float(blind_position_error_abort)
        self.per_axis_position_error = bool(per_axis_position_error)
        ia, _ = parse_axis(approach_axis)
        ic, _ = parse_axis(closing_axis)
        if ia == ic:
            raise ValueError('approach_axis and closing_axis must be different axes')
        # tolerance along gripper axis x, y, z (index = axis); the remaining axis is "along the rocket"
        self.axis_tol = np.full(3, float(position_error_max_along))
        self.axis_tol[ia] = float(position_error_max_approach)
        self.axis_tol[ic] = float(position_error_max_closing)
        if self.per_axis_position_error and np.any(self.axis_tol <= 0.0):
            raise ValueError('per-axis position tolerances must be > 0')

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
        position_ratio = nan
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
                e_grip = g_d[:3, :3].T @ (g_d[:3, 3] - g[:3, 3])     # error in the desired gripper frame
                position_ratio = float(np.max(np.abs(e_grip) / self.axis_tol))
            if tcp_point_velocity is not None:
                pdot_d = reference_point_velocity(g_d[:3, 3], ref_dict['twist_ff'])
                relative_speed = float(np.linalg.norm(pdot_d - np.asarray(tcp_point_velocity, dtype=float)))

        measurement_age = detection_rate = fit_residual = rocket_speed = nan
        if rocket_dict is not None:
            measurement_age = float(rocket_dict['measurement_age'])
            detection_rate = float(rocket_dict['detection_rate'])
            fit_residual = float(rocket_dict['fit_residual'])
            rocket_speed = float(np.linalg.norm(np.asarray(rocket_dict['velocity'], dtype=float)))

        # ---- close-range relaxation of the age threshold (and the blind commit zone)
        age_thr = self.measurement_age_max
        blind = mode == 'APPROACH' and math.isfinite(standoff) and standoff < self.blind_standoff
        if blind:
            age_thr = self.measurement_age_relaxed

        # ---- the eight checks: (passed, abort, score)
        if self.per_axis_position_error:
            pos_check = self._upper_check(position_ratio, 1.0)
        else:
            pos_check = self._upper_check(position_error, self.position_error_max)
        results = [
            pos_check,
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
        committed = blind and self.blind_commit
        if committed:
            # only the arm's own data and the blind_abort_checks may still abort; the position error
            # with its own (larger) limit: only a real jump of the target counts
            blind_aborts = [r[1] for n, r in zip(CHECK_NAMES, results)
                            if n in self.blind_abort_checks and n != 'position_error']
            if 'position_error' in self.blind_abort_checks:
                blind_aborts.append(not (position_error <= self.blind_position_error_abort))   # NaN aborts
            abort = any(p in ARM_PROBLEMS for p in problems) or any(blind_aborts)
        else:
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
            'position_error_ratio': position_ratio,
            'committed': bool(committed),
        }
