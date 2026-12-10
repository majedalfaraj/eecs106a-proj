"""The catcher's logic for main v5, one tick at a time (pure Python + numpy, no ROS, so the same code runs
in the unit tests and the closed-loop test).

main.py feeds it the camera points (with their camera stamps), the arm's tcp pose and velocity, operator
commands and the robot's speed scaling, and sends the velocity it returns. Everything is in base_link.

Per tick:
  1. tracker estimate of the grasp point (kf_tracker), `lead` s ahead (command delay).
  2. go check (TRACK) or close check (APPROACH) against the last reference and the measured arm
     (catch_plan), grasp verification / slip watch from the newest points.
  3. state machine step (fsm_v5) and its actions (gripper toggles, verification start).
  4. reference for the new state:
       TRACK / APPROACH / CLOSE / VERIFY:  p_ref = p_grasp - d(t) n,   v_ff = v_grasp - d'(t) n
         n = horizontal direction from the robot base to the rocket (low-passed in TRACK, frozen from the go
         on), d = standoff profile (hover d0 in TRACK, quintic to 0 in APPROACH, 0 after), level gripper
         with the jaws closing horizontally (build_grasp_rotation with a = up).
       TRACK with the wrist estimate older than lost_timeout: hold still (no feedforward).
       BRAKE / HOLD / INSPECT / RELEASE: constant deceleration from the last command to zero, then hold.
       SEARCH: back to the start pose at search_speed.
  5. controller_v5 (v = v_ff + Kp e, rate and speed limits) -> linear and angular velocity.

Smooth starts (lab Dec 8: "super jerky, hit a joint limit almost instantly"):
  * pose blend: on entering SEARCH, or a following state from a non-following one, the reference goes from
    the arm's pose (p0, R0) to the moving target (p_T, R_T) with s = min_jerk(t / T_b):
        p = p0 + s (p_T - p0),  v = sdot (p_T - p0) + s v_T,  R = R0 exp(s phi),  w = sdot R0 phi,
        phi = log(R0^T R_T),  T_b = max(blend_min, 1.875 |p_T - p0| / blend_speed, 1.875 |phi| / blend_rate)
    (1.875 = peak / mean speed of the min-jerk profile), so the arm never starts with a step in pose or speed.
  * reference low-pass (as main_v4's target_tau): p_f <- p_f + alpha (p - p_f), v_f likewise,
    alpha = 1 - exp(-dt / ref_tau); the reference is p_f + ref_tau v_f (no lag on a steady motion), v_f.
    The Kalman estimate moves by ~1 cm at each detection (sim, 1.5 cm noise); Kp turns that into steps.
    tau = ref_tau d / d0: full at hover, none at the grasp (the close check predicts from the reference).
  * a start that needs the gripper turned by more than max_start_turn is refused (the arm holds and the log
    says why): from a camera-down start the turn to the level grasp swung wrist 1 by ~180 deg in the
    joint-level sim (a wrist flip; the real arm stopped at a joint limit).
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .catch_plan import (AxisFilter, CloseParams, PushProfile, StandoffProfile, approach_time, close_check,
                         close_text, grasp_point_from_top, predicted_relative, quintic, quintic_rate, UP,
                         QUINTIC_PEAK_A, QUINTIC_PEAK_V)
from .controller_v5 import CartesianController
from .fsm import GripperModel, SlipWatch
from .fsm_v5 import (APPROACH, BRAKE, CLOSE, HOLD, INSPECT, RELEASE, SEARCH, STATES, STOP, TRACK, VERIFY,
                     CatcherFsmV5, FsmV5Inputs, FsmV5Params, VerifyV5, top_jaw_region)
from .grasp_reference import build_grasp_rotation, clamp_to_workspace, in_workspace
from .kinematics import exp_so3, log_so3, min_jerk, min_jerk_rate, rotation_error_angle
from .kf_tracker import GraspTracker, TrackerParams

FOLLOW = (TRACK, APPROACH, CLOSE, VERIFY)
STOPPING = (BRAKE, HOLD, INSPECT, RELEASE)
TRIPOD_MODES = ('off', 'passive', 'steer')

DEBUG_FIELDS = ('t', 'state', 'gx', 'gy', 'gz', 'gvx', 'gvy', 'gvz', 'sx', 'sy', 'sz',
                'rx', 'ry', 'rz', 'ffx', 'ffy', 'ffz', 'vx', 'vy', 'vz', 'tx', 'ty', 'tz', 'tvx', 'tvy', 'tvz',
                'd', 'age_wrist', 'age_tripod', 'nis_wrist', 'nis_tripod', 'trip_dx', 'trip_dy',
                'close_side', 'close_depth', 'close_along', 'close_ok', 'scaling')


@dataclass
class CoreParams:
    grasp_percentile: float = 10.0     # % of the rocket length from the bottom where the jaws aim
    top_percentile: float = 95.0       # percentile perception reports as the top (/rocket_top)
    rocket_length: float = 0.165       # m, MEASURED
    approach_axis: str = 'z'
    closing_axis: str = '-x'           # MEASURED (puts the camera above the jaws)
    standoff: float = 0.20             # m, hover distance d0 (camera ~0.33 m from the rocket)
    blind_distance: float = 0.07       # m, below this standoff the wrist depth is expected to drop out
    lead: float = 0.15                 # s, the reference uses the estimate this far ahead (arm lag)
    t_min: float = 1.2                 # s, shortest move-in (main default; 0.9 faulted C306A3 in the lab, Dec 9)
    t_max: float = 1.4                 # s, longest move-in worth trying
    back_time: float = 0.6             # s, SHORTEST back-off to hover after a skipped close or a release
    back_margin: float = 0.8           # the back-off's peak speed / acceleration <= this x v_max / a_max
    swing_amplitude: float = 0.10      # m, A for the motion budget (same as TrackerParams)
    line_length: float = 0.84          # m
    search_speed: float = 0.15         # m/s cap going home
    capture_speed: float = 0.30        # m/s cap while the arm is > capture_dist from the reference
    capture_dist: float = 0.10
    brake_decel: float = 0.5           # m/s^2 (peak force on the rocket = mass * this)
    hover_tol: float = 0.06            # m, arm within this of the hover reference to go (0.03 never let a
                                       # swinging rocket go: the arm trails it by a few cm)
    go_age: float = 0.4                # s, newest wrist point younger than this to go
    settle_time: float = 0.15          # s at hover before a go
    lost_timeout: float = 0.3          # s, TRACK holds still when the wrist estimate is older
    min_speed_scaling: float = 0.9     # robot speed scaling below this: no new catch
    n_tau: float = 0.3                 # s, low-pass of the approach direction in TRACK
    workspace_min: tuple = (-0.60, 0.15, 0.00)
    workspace_max: tuple = (0.60, 0.85, 0.80)
    workspace_min_radius: float = 0.25
    tripod_mode: str = 'steer'         # off | passive (only logged) | steer (x, y fused in APPROACH / CLOSE)
    ref_tau: float = 0.08              # s, low-pass of the estimate the arm follows (main_v4 target_tau)
    blend_min: float = 0.8             # s, shortest pose blend (main_v4 blend_time)
    blend_speed: float = 0.25          # m/s, mean tcp speed of a blend
    blend_rate: float = 0.5            # rad/s, mean turn rate of a blend
    max_start_turn_deg: float = 60.0   # deg, larger turns to the grasp orientation are refused
    hover_deadband: float = 0.01       # m, TRACK: position error below this is not chased (detection noise)
    hover_ff_deadband: float = 0.05    # m/s, TRACK: estimated rocket speed below this is not fed forward
    push_through: float = 0.08       # m (0.05 until Dec 9 sim: 0.08 + no depth limit = fewest skips), the push ends this far PAST the jaw centre (lab Dec 8: it stopped
                                       # ~1 inch short and closed on air; jaw opening assumed 5 cm deep)
    push_speed: float = 0.08         # m/s faster than the rocket at the jaw centre and after it (palm push)
    close_lead: float = 0.0          # (unused since Dec 9: see close_depth)
    close_depth: float = 0.015       # m the jaw centre must be PAST the rocket (measured arm vs estimate) to close
    back_dist: float = 0.15          # m, after the close: back off (jaws closed) so a missed rocket is > 0.195 m
                                     # from the camera (0.14 m behind the jaws; the push left it ~4 cm deep)
    back_check_time: float = 0.8     # s for that back-off
    look_time: float = 0.5           # s watching after it
    miss_dist: float = 0.06          # m, rocket seen farther than this from the jaws = missed
    # continuous miss watch (Majed, Dec 9): from the close (VERIFY) through BRAKE / HOLD until d or r, a rocket
    # seen MOVING away from the jaws = not caught -> open and retry (same as r). See MissWatch.
    watch_window: float = 1.0        # s of detections looked at
    watch_points: int = 5            # at least this many of them farther than watch_far from the jaws
    watch_far: float = 0.08          # m
    watch_travel: float = 0.08       # m the rocket moved relative to the jaws (early vs late third) in the window
    watch_max: float = 0.8           # m, points farther than this are background, not the rocket on its line
    watch_confirm: int = 3           # that many new detections in a row (one noisy frame never fires)
    turn_speed: float = 1e9          # OFF (no gain in the sim, Dec 9). m/s, go when the rocket's predicted SIDEWAYS speed at arrival is below this
                                     # (a turning point of a side swing; along the approach the push absorbs it)
    turn_wait: float = 2.0           # s after the other go checks first passed (in this TRACK) without such a
                                     # moment: go on the normal rule anyway
    approach_speed_gain: float = 1.0   # OFF (1.4 / 1.35 faulted C306A3 on a go, lab Dec 9 9:30 AM). APPROACH / CLOSE only: v_max x this (lab Dec 9: "snappier, more aggression
                                       # ONLY on that last part"); hover tracking keeps v_max / a_max
    approach_accel_gain: float = 1.0   # OFF. APPROACH / CLOSE only: a_max x this (0.4 / 1.2 -> 0.56 / 1.62); main raises
                                       # its joint acceleration cap by the same factor, at most to 4 rad/s^2
    lost_back: float = 0.10            # m, TRACK with the rocket lost: back off this far along -n (wider view:
                                       # the D435i sees ~0.65 m across at 0.34 m, ~0.85 m at 0.44 m) ...
    lost_back_after: float = 0.5       # s after the hold starts (short dropouts never move the arm) ...
    lost_back_time: float = 1.2        # s, over this long (min-jerk); then hold there until lost_hold -> SEARCH
    amp_margin: float = 0.02           # m, added to the measured swing amplitude for the move-in budget
    amp_window: float = 2.0            # s (> one swing period, 1.8 s at 0.84 m), window of that measurement


@dataclass
class TickOut:
    active: bool = False
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    p_ref: np.ndarray = None
    R_ref: np.ndarray = None
    gripper: list = field(default_factory=list)       # 'open' / 'close' toggles to send now
    logs: list = field(default_factory=list)          # (level, text)
    debug: list = field(default_factory=list)
    speed_gain: float = 1.0                           # approach boost now applied (main scales its joint caps)
    accel_gain: float = 1.0


class CatcherCore:
    def __init__(self, cp=None, tp=None, closep=None, fp=None, controller=None, gripper=None):
        self.cp = cp or CoreParams()
        if self.cp.tripod_mode not in TRIPOD_MODES:
            raise ValueError(f'tripod_mode must be one of {TRIPOD_MODES}')
        self.tp = tp or TrackerParams()
        self.closep = closep or CloseParams()
        self.fp = fp or FsmV5Params(contact_time=self.closep.contact_time)
        self.ctrl = controller or CartesianController(kp=self.closep.kp)
        self._v_base, self._a_base = self.ctrl.v_max, self.ctrl.a_max     # hover limits (approach: x gains)
        self.gripper = gripper or GripperModel('open', 0.5, 0.5)
        self.tracker = GraspTracker(self.tp)
        self.axisf = AxisFilter()
        self.fsm = CatcherFsmV5(self.fp)
        self.verify = VerifyV5()
        self.slip = SlipWatch()
        self.mwatch = MissWatch(self.cp.watch_window, self.cp.watch_points, self.cp.watch_far,
                                self.cp.watch_travel, self.cp.watch_max, self.cp.watch_confirm)
        self._arm_hist = deque()    # (t, p, R) of the last ~1 s, to put detections in the jaw frame AT their stamp
        self.region = None
        self.omega = math.sqrt(9.81 / self.cp.line_length)
        self.wmin = np.asarray(self.cp.workspace_min, dtype=float)
        self.wmax = np.asarray(self.cp.workspace_max, dtype=float)
        self.search_p = None
        self.search_R = None
        self.n = None
        self.dprof = None
        self.T_go = None
        self.p_ref = None
        self.R_ref = None
        self.brake = None           # (t0, p0, v0, T_b, R)
        self.scaling = None         # (t, value 0-1)
        self.commands = []
        self._tops = []             # (t, p_top) since the last tick
        self._trips = []            # (t, xy) since the last tick
        self.go_note = ''
        self.close_note = ''
        self.close_info = None
        self.tripod_note = ''
        self.max_tripod_jump = 0.0  # m, largest estimate correction by one tripod point on this approach
        self.trip_diff = np.full(2, np.nan)
        self.d = self.cp.standoff
        self._lost_anchor = None
        self._blend = None          # (t0, p0, R0, T_b)
        self._filt = None           # (p_f, v_f) of the low-passed estimate
        self.turn_note = ''
        self._amps = []             # (t, swing amplitude) of the estimate
        self.bcheck = None          # BackoffCheck after a close
        self._ready_since = None    # when the go check first passed everything but the timing
        self.back = None            # (t0, n) of the back-off after a close

    # ------------------------------------------------------------------ inputs
    def set_search_pose(self, p, R):
        self.search_p = np.asarray(p, dtype=float).copy()
        self.search_R = np.asarray(R, dtype=float).copy()

    def add_axis(self, t, axis):
        self.axisf.add(t, axis)

    def add_top(self, t, p_top):
        """/rocket_top (base_link, camera stamp) -> grasp point -> tracker."""
        p_top = np.asarray(p_top, dtype=float)
        g = grasp_point_from_top(p_top, self.axisf.axis(t), self.cp.rocket_length, self.cp.grasp_percentile,
                                 self.cp.top_percentile)
        self.tracker.add_wrist(t, g)
        self._tops.append((float(t), p_top))
        return g

    def add_tripod(self, t, xy):
        """/tripod/rocket_pose_base x, y. Learns the offset while hovering, steers only in APPROACH / CLOSE."""
        if self.cp.tripod_mode == 'off':
            return None
        learn = self.fsm.state == TRACK
        fuse = self.cp.tripod_mode == 'steer' and self.fsm.state in (APPROACH, CLOSE)
        diff = self.tracker.add_tripod(t, xy, learn=learn, fuse=fuse)
        if fuse and self.tracker.offset_ok():
            self.max_tripod_jump = max(self.max_tripod_jump, self.tracker.last_tripod_correction)
        if diff is not None:
            self.trip_diff = diff
        self._trips.append((float(t), np.asarray(xy, dtype=float)[:2]))
        return diff

    def set_speed_scaling(self, t, value):
        self.scaling = (float(t), float(value))

    def command(self, text):
        self.commands.append(text)

    # ------------------------------------------------------------------ helpers
    def _rotation(self, n):
        return build_grasp_rotation(UP, n, self.cp.approach_axis, self.cp.closing_axis)

    def _update_n(self, p_g, dt):
        h = np.array([p_g[0], p_g[1], 0.0])
        r = np.linalg.norm(h)
        if r < 0.05:
            return
        n_raw = h / r
        if self.n is None:
            self.n = n_raw
            return
        alpha = 1.0 - math.exp(-max(dt, 0.0) / self.cp.n_tau)
        n = self.n + alpha * (n_raw - self.n)
        self.n = n / np.linalg.norm(n)

    def _start_brake(self, t, arm):
        v0 = self.ctrl.v_out.copy()
        p0 = arm['p'].copy() if arm is not None else (self.p_ref.copy() if self.p_ref is not None else np.zeros(3))
        R = arm['R'].copy() if arm is not None else (self.R_ref if self.R_ref is not None else np.eye(3))
        T_b = float(np.linalg.norm(v0)) / self.cp.brake_decel if self.cp.brake_decel > 0 else 0.0
        self.brake = (float(t), p0, v0, T_b, R)

    def _brake_ref(self, t):
        t0, p0, v0, T_b, R = self.brake
        tau = t - t0
        if T_b <= 0.0 or tau >= T_b:
            return p0 + v0 * (0.5 * T_b), np.zeros(3), R
        return p0 + v0 * (tau - tau * tau / (2 * T_b)), v0 * (1.0 - tau / T_b), R

    def _current_d(self, est, arm):
        if est is None or not est.valid or arm is None or self.n is None:
            return self.cp.standoff
        return float(np.clip((est.p - arm['p']) @ self.n, 0.0, self.cp.standoff + 0.1))

    def _start_blend(self, t, arm):
        if arm is not None:
            self._blend = (float(t), arm['p'].copy(), arm['R'].copy(), None)
        elif self.p_ref is not None and self.R_ref is not None:
            self._blend = (float(t), self.p_ref.copy(), self.R_ref.copy(), None)
        else:
            self._blend = None

    def _apply_blend(self, t, p_T, v_T, R_T):
        """(p, v, R, w_ff) on the way from the blend start to the moving target (see the module docstring)."""
        if self._blend is None:
            return p_T, v_T, R_T, np.zeros(3)
        t0, p0, R0, T_b = self._blend
        phi = log_so3(R0.T @ R_T)
        if T_b is None:          # duration fixed from the first target
            T_b = max(self.cp.blend_min, 1.875 * float(np.linalg.norm(p_T - p0)) / self.cp.blend_speed,
                      1.875 * float(np.linalg.norm(phi)) / self.cp.blend_rate)
            self._blend = (t0, p0, R0, T_b)
        tau = t - t0
        if tau >= T_b:
            self._blend = None
            return p_T, v_T, R_T, np.zeros(3)
        s, sdot = min_jerk(tau / T_b), min_jerk_rate(tau / T_b, T_b)
        p = p0 + s * (p_T - p0)
        v = sdot * (p_T - p0) + s * np.asarray(v_T, dtype=float)
        R = R0 @ exp_so3(s * phi)
        return p, v, R, sdot * (R0 @ phi)

    def _smooth(self, p, v, dt, scale=1.0):
        """Low-pass with tau = ref_tau * scale (scale = d / d0: full at hover, fading to 0 at the grasp, so the
        end of the move-in follows the estimate the close check uses)."""
        p, v = np.asarray(p, dtype=float), np.asarray(v, dtype=float)
        tau = self.cp.ref_tau * scale
        if tau <= 1e-4:
            self._filt = (p.copy(), v.copy())
            return p, v
        if (self.cp.ref_tau <= 0.0 or self._filt is None or dt <= 0.0
                or np.linalg.norm(p - self._filt[0]) > 0.15):          # (re)start, or the tracker restarted
            self._filt = (p.copy(), v.copy())
            return p, v
        alpha = 1.0 - math.exp(-dt / tau)
        p_f = self._filt[0] + alpha * (p - self._filt[0])
        v_f = self._filt[1] + alpha * (v - self._filt[1])
        self._filt = (p_f, v_f)
        return p_f + tau * v_f, v_f.copy()

    def _turn_check(self, est, arm):
        """'' if the turn from the arm's orientation to the grasp orientation is small enough, else why not."""
        if arm is None or est is None or not est.valid:
            return ''
        h = np.array([est.p[0], est.p[1], 0.0])
        if np.linalg.norm(h) < 0.05:
            return ''
        ang = math.degrees(rotation_error_angle(self._rotation(h / np.linalg.norm(h)), arm['R']))
        if ang <= self.cp.max_start_turn_deg:
            return ''
        return (f'the gripper would have to turn {ang:.0f} deg to face the rocket (max '
                f'{self.cp.max_start_turn_deg:.0f}): not following. Stop (x), free-drive the gripper level, '
                f'pointing at the rocket with the camera on top, and start main again')

    def _swing_amplitude(self, t, est):
        """Swing amplitude for the move-in budget: the largest pendulum amplitude
        A = sqrt(|p_xy - c|^2 + |v_xy|^2 / w^2) of the estimate over the last amp_window s, + amp_margin,
        at most swing_amplitude (lab Dec 8: with the worst case A = 0.10 m a hanging-still rocket at
        v_max 0.5 needed a 2.4 s move-in and it never went in)."""
        if est.valid:
            c = est.pivot if est.pivot is not None else est.p[:2]
            a = math.sqrt(float(np.sum((est.p[:2] - c) ** 2)) + float(np.sum(est.v[:2] ** 2)) / self.omega ** 2)
            self._amps.append((float(t), a))
        self._amps = [(tm, a) for tm, a in self._amps if t - tm <= self.cp.amp_window]
        if not self._amps or self._amps[-1][0] - self._amps[0][0] < 0.5 * self.cp.amp_window:
            return self.cp.swing_amplitude
        return min(self.cp.swing_amplitude, max(a for _, a in self._amps) + self.cp.amp_margin)

    def _scaling_ok(self, t):
        if self.scaling is None or t - self.scaling[0] > 1.0:
            return True, 'unknown'
        return self.scaling[1] >= self.cp.min_speed_scaling, f'{self.scaling[1]:.2f}'

    # ------------------------------------------------------------------ go / close checks
    def _go_check(self, t, est, arm):
        why = []
        if not est.locked:
            why.append('not locked')
        if est.age_wrist >= self.cp.go_age:
            why.append(f'wrist point {est.age_wrist:.2f} s old')
        if arm is None or self.p_ref is None:
            why.append('no arm data')
        elif np.linalg.norm(self.p_ref - arm['p']) > self.cp.hover_tol:
            why.append(f'arm {100 * np.linalg.norm(self.p_ref - arm["p"]):.1f} cm off hover')
        if (self.dprof is None or not self.dprof.done(t) or self.fsm.time_in_state() < self.cp.settle_time
                or self._blend is not None):
            why.append('settling at hover')
        if not self.gripper.is_open() or self.gripper.toggles_in_flight:
            why.append(f'jaws {self.gripper.state}')
        if self.turn_note:
            why.append('start turn too large (see the log)')
        ok_s, s_txt = self._scaling_ok(t)
        if not ok_s:
            why.append(f'robot speed scaling {s_txt} (slider / safety): not starting a catch')
        # the move-in budget no longer reserves speed for the swing (lab Dec 8: it only ever went for a still
        # rocket): T from the move-in alone; the feedforward follows the swing on top, clipped at v_max
        T, note = approach_time(self.cp.standoff, self._v_base * self.cp.approach_speed_gain,
                                self._a_base * self.cp.approach_accel_gain, self.omega,
                                0.0, self.cp.t_min, self.cp.t_max)
        if T is None:
            why.append(note)
        else:
            arrival = self.tracker.state(t + T)
            if arrival.valid and not in_workspace(arrival.p, self.wmin, self.wmax, self.cp.workspace_min_radius):
                why.append('grasp point at arrival outside the workspace')
        self.T_go = T
        if why:
            return False, '; '.join(why)
        # timing: arrive when the rocket is near a turning point (it keeps tracking meanwhile)
        if self._ready_since is None:
            self._ready_since = t
        arr = self.tracker.state(t + T, cap=False)
        sp = 0.0
        if arr.valid and self.n is not None:       # sideways speed (across the jaws); the push absorbs along-n motion
            side = np.cross(UP, self.n)
            sp = abs(float(arr.v @ side))
        waited = t - self._ready_since
        if sp > self.cp.turn_speed and waited < self.cp.turn_wait:
            return False, f'waiting for a turning point (rocket {sp:.2f} m/s sideways at arrival, waited {waited:.1f} s)'
        self._ready_since = None
        when = (f'rocket {sp:.2f} m/s sideways at arrival' if sp <= self.cp.turn_speed
                else f'no turning point in {self.cp.turn_wait:.0f} s, going anyway')
        return True, f'{note}, {when}, sigma {100 * float(np.max(est.sigma_pos())):.1f} cm'

    def _close_check(self, t, est, arm):
        if arm is None or self.dprof is None or self.p_ref is None:
            return False, False, False, 'no arm data'
        t_c = self.closep.contact_time
        t_arr = self.dprof.t_arrival()
        # close on where the ARM is, not on the clock (lab Dec 9: aligned but closed a bit early: the arm trails
        # its reference, so at the planned arrival the rocket was not in the jaws yet). The close window opens
        # when the measured jaw centre is close_depth PAST the rocket (pushed into the bucket), or at the end of
        # the push as a fallback; give up close_wait after that.
        depth_now = float((arm['p'] - est.p) @ self.n) if (est.valid and self.n is not None) else -1.0
        self.depth_now = depth_now
        t_push_end = t_arr + self.cp.push_through / max(self.cp.push_speed, 1e-6)
        window = depth_now >= self.cp.close_depth or t >= t_push_end
        late = t > t_push_end + self.closep.close_wait
        if not window:
            return False, False, late, ''
        d_contact = self.dprof.at(t + t_c)[0]
        e_now = self.p_ref - arm['p']
        v_ref = getattr(self, '_v_ff', None)
        rel = predicted_relative(d_contact, self.n, e_now, self.ctrl.kp, t_c,
                                 None if v_ref is None else v_ref - arm['v'])
        Sigma = self.tracker.state(t + t_c).P[:3, :3]
        v_rel = est.v - arm['v']
        ok, info = close_check(rel, Sigma, v_rel, arm['R'], self.axisf.axis(t), self.closep,
                               self.cp.grasp_percentile, self.cp.rocket_length, self.cp.approach_axis,
                               self.cp.closing_axis, self.cp.top_percentile)
        self.close_info = info
        return True, ok, late, close_text(info)

    # ------------------------------------------------------------------ grasp checks
    def _feed_checks(self, t, arm):
        if arm is None:
            self._tops, self._trips = [], []
            return
        R, p = arm['R'], arm['p']
        self._arm_hist.append((float(t), np.asarray(p, dtype=float).copy(), np.asarray(R, dtype=float).copy()))
        while self._arm_hist and self._arm_hist[0][0] < t - 1.0:
            self._arm_hist.popleft()
        watching = self.fsm.state in (VERIFY, BRAKE, HOLD)
        for tm, top in self._tops:
            p_tcp = R.T @ (top - p)
            if self.fsm.state == VERIFY and self.bcheck is not None:
                g = grasp_point_from_top(top, self.axisf.axis(tm), self.cp.rocket_length, self.cp.grasp_percentile,
                                         self.cp.top_percentile)
                self.bcheck.add(tm, float(np.linalg.norm(g - p)))
            if self.fsm.state in (BRAKE, HOLD):
                self.slip.add(tm, p_tcp)
            if watching:
                g = grasp_point_from_top(top, self.axisf.axis(tm), self.cp.rocket_length, self.cp.grasp_percentile,
                                         self.cp.top_percentile)
                ps, Rs = self._arm_at(tm, p, R)
                self.mwatch.add(tm, Rs.T @ (g - ps))
        for tm, xy in self._trips:
            if self.tracker.offset_ok():
                self.verify.add_tripod(tm, float(np.linalg.norm(xy + self.tracker.offset - p[:2])))
        self._tops, self._trips = [], []

    def _arm_at(self, tm, p, R):
        """Arm pose (p, R) closest in time to tm (a detection stamp, ~0.1 s old), else the current one."""
        if not self._arm_hist:
            return p, R
        _, ps, Rs = min(self._arm_hist, key=lambda h: abs(h[0] - tm))
        return ps, Rs

    # ------------------------------------------------------------------ one tick
    def tick(self, t, dt, arm):
        """arm = dict(p=tcp position, R=tcp rotation, v=tcp linear velocity) or None (stale arm data)."""
        out = TickOut()
        self.gripper.tick(t)
        est = self.tracker.state(t)
        self._feed_checks(t, arm)
        verify_result = (self.bcheck.update(t) if (self.fsm.state == VERIFY and self.bcheck is not None)
                         else None)
        # no slip watch any more (lab Dec 8, 11:50 PM: it 'saw' a slip 0.18 s after the back-off check said held
        # and dropped a real catch; a held rocket is too close for the camera to see). Held = held until 'r'.
        slipped = False
        # continuous miss watch instead (Majed, Dec 9): only a rocket seen clearly MOVING relative to the jaws
        # (>= 8 cm within 1 s, > 8 cm away, 3 detections in a row) counts; seeing nothing / a still blob never does
        if self.fsm.state in (VERIFY, BRAKE, HOLD) and self.mwatch.check(t):
            out.logs.append(('warn', f'miss watch: {self.mwatch.reason}'))
            if self.fsm.state == VERIFY:
                verify_result = ('missed', self.mwatch.reason)
                if self.bcheck is not None:
                    self.bcheck.done = True
            else:
                slipped = True
            self.mwatch.reset()

        state = self.fsm.state
        inp = FsmV5Inputs(locked=est.locked, age_wrist=est.age_wrist, age_any=est.age_any,
                          gripper=self.gripper.state, slipped=bool(slipped), commands=self.commands)
        self.commands = []
        if verify_result is not None:
            inp.verify_result, inp.verify_reason = verify_result
        if state == TRACK:
            inp.go_ok, inp.go_reason = self._go_check(t, est, arm)
            self.go_note = inp.go_reason
        elif state == APPROACH:
            inp.close_window, inp.close_ok, inp.close_late, inp.close_reason = self._close_check(t, est, arm)
            if inp.close_reason:
                self.close_note = inp.close_reason
            inp.blind_expected = self.d < self.cp.blind_distance
        if state in STOPPING and self.brake is not None:
            t0, _, _, T_b, _ = self.brake
            inp.brake_done = (t - t0 >= T_b) and (arm is None or np.linalg.norm(arm['v']) < 0.01)

        for a in self.fsm.step(t, inp):
            if a[0] == 'transition':
                _, src, dst, reason = a
                level = 'warn' if dst in (INSPECT, STOP) else 'info'
                out.logs.append((level, f'[{src} -> {dst}] {reason}'))
                self._enter(t, src, dst, est, arm, out)
            elif a[0] == 'gripper':
                if self.gripper.request(a[1], t):
                    out.gripper.append(a[1])
            elif a[0] == 'verify' and arm is not None:
                self.region = top_jaw_region(self.cp.approach_axis, self.cp.closing_axis, arm['R'],
                                             self.cp.grasp_percentile, self.cp.rocket_length, self.cp.top_percentile)
                self._start_brake(t, arm)
                self.back = (float(t), self.n.copy() if self.n is not None else -arm['R'][:, 2].copy())
                self.bcheck = BackoffCheck(t + self.cp.back_check_time, self.cp.look_time, self.cp.miss_dist)
                self.mwatch.reset()

        state = self.fsm.state
        if state == STOP or arm is None:
            self.ctrl.reset()
            out.debug = self._debug(t, est, arm, out)
            return out
        p_ref, v_ff, R_ref, v_cap = self._reference(t, dt, state, arm)
        w_ff = np.zeros(3)
        if p_ref is not None and state in (SEARCH,) + FOLLOW:
            p_ref, v_ff, R_ref, w_ff = self._apply_blend(t, p_ref, v_ff, R_ref)
        if p_ref is None:
            self.ctrl.reset()
            out.debug = self._debug(t, est, arm, out)
            return out
        if np.linalg.norm(p_ref - arm['p']) > self.cp.capture_dist:
            v_cap = min(v_cap or 1e9, self.cp.capture_speed)
        deadband = 0.0
        if state == TRACK and self._blend is None:
            deadband = self.cp.hover_deadband
            sp = float(np.linalg.norm(v_ff))
            if sp > 0.0:
                v_ff = v_ff * max(0.0, 1.0 - self.cp.hover_ff_deadband / sp)
        boost = state in (APPROACH, CLOSE)
        out.speed_gain = self.cp.approach_speed_gain if boost else 1.0
        out.accel_gain = self.cp.approach_accel_gain if boost else 1.0
        # back to the hover limits after it: the controller brakes from the faster speed at the hover a_max
        self.ctrl.v_max, self.ctrl.a_max = self._v_base * out.speed_gain, self._a_base * out.accel_gain
        v, w, _ = self.ctrl.step(dt, p_ref, v_ff, R_ref, arm['p'], arm['R'], v_cap=v_cap, w_ff=w_ff,
                                 deadband=deadband, smooth=state not in (APPROACH, CLOSE))
        self.p_ref, self.R_ref = p_ref, R_ref
        out.active, out.v, out.w, out.p_ref, out.R_ref = True, v, w, p_ref, R_ref
        self._v_ff = v_ff
        out.debug = self._debug(t, est, arm, out)
        return out

    def _enter(self, t, src, dst, est, arm, out):
        if src == TRACK:
            self._ready_since = None
        if dst == TRACK:
            self._lost_anchor = None
        if dst == SEARCH or (dst in FOLLOW and src not in FOLLOW):
            self._start_blend(t, arm)
            self._filt = None
        if dst in FOLLOW and src not in FOLLOW:
            self.turn_note = self._turn_check(est, arm)
            if self.turn_note:
                out.logs.append(('warn', self.turn_note))
        elif dst not in FOLLOW:
            self.turn_note = ''
        if dst == TRACK:
            d_now = self.d if src in (APPROACH, CLOSE, VERIFY) else self._current_d(est, arm)
            self.dprof = StandoffProfile(t, d_now, self.cp.standoff, self._back_duration(d_now))
            self.brake = None
            if src == APPROACH and self.cp.tripod_mode == 'steer':
                out.logs.append(('info', f'tripod: largest estimate jump on that approach {100 * self.max_tripod_jump:.1f} cm'))
        elif dst == APPROACH:
            self.max_tripod_jump = 0.0
            self.dprof = PushProfile(t, self.d, self.T_go, self.cp.push_speed, self.cp.push_through)
            if self.cp.tripod_mode != 'off':
                out.logs.append(('info', f'tripod {self.cp.tripod_mode}: {self.tracker.offset_note()}'))
        elif dst in STOPPING:
            if src not in STOPPING or self.brake is None:
                self._start_brake(t, arm)
            if dst == BRAKE and self.region is not None:
                self.slip.start(self.region)

    def _back_duration(self, d_now):
        """Time to go from standoff d_now back to hover: at least back_time, and long enough that the quintic's
        peak speed / acceleration stay inside back_margin x the hover v_max / a_max (lab Dec 9, 4:30 PM: an
        approach given up 4 cm past the rocket backed 24 cm in a fixed 0.6 s = 0.75 m/s, 3.8 m/s^2 peak, the
        controller sat saturated in a stretched pose and the UR faulted C306A3)."""
        dd = abs(float(d_now) - self.cp.standoff)
        if dd <= 1e-3:
            return 1e-3
        v = self.cp.back_margin * self._v_base
        a = self.cp.back_margin * self._a_base
        return max(self.cp.back_time, QUINTIC_PEAK_V * dd / v, math.sqrt(QUINTIC_PEAK_A * dd / a))

    def _reference(self, t, dt, state, arm):
        """(p_ref, v_ff, R_ref, v_cap) for the current state."""
        if state == SEARCH:
            if self.search_p is None:
                return None, None, None, None
            return self.search_p, np.zeros(3), self.search_R, self.cp.search_speed
        if state in STOPPING:
            if self.brake is None:
                self._start_brake(t, arm)
            p, v, R = self._brake_ref(t)
            return p, v, R, None
        if state == VERIFY and self.back is not None and self.brake is not None:
            # jaws closed: stop following, brake what is left of the motion and back off along -n (see BackoffCheck)
            p, v, R = self._brake_ref(t)
            t0, n = self.back
            sb = min(max((t - t0) / self.cp.back_check_time, 0.0), 1.0)
            return (p - self.cp.back_dist * quintic(sb) * n,
                    v - self.cp.back_dist * quintic_rate(sb) / self.cp.back_check_time * n, R, None)
        # following states
        est = self.tracker.state(t + self.cp.lead)
        age = est.age_wrist - self.cp.lead if est.valid else float('inf')
        if state == TRACK and (not est.valid or min(age, est.age_any - self.cp.lead) > self.cp.lost_timeout):
            # rocket lost: hold still, but finish backing off to hover (a skipped close ends with the camera
            # too close to see anything; holding there would never find the rocket again)
            if self.p_ref is None:
                return None, None, None, None
            if self._lost_anchor is None:
                self._lost_anchor = (self.p_ref.copy(), self.d, float(t), self.R_ref)
            p0, d0, t_lost, R0 = self._lost_anchor
            if self.n is None:
                return p0, np.zeros(3), R0, None
            d, ddot = self.dprof.at(t) if self.dprof is not None else (d0, 0.0)
            self.d = d
            # Dec 9 (lab: lost a hand-moved rocket, held still, went home and never saw it again): after
            # lost_back_after, back off lost_back along -n for a wider view; the lost_hold timer is unchanged
            # (starts only once the back-off to hover is finished: the two never add up, lab Dec 9 4:30 PM)
            t_back = max(t_lost + self.cp.lost_back_after,
                         self.dprof.t_arrival() if hasattr(self.dprof, "t_arrival") else t_lost)
            s = (t - t_back) / max(self.cp.lost_back_time, 1e-6)
            s = min(max(s, 0.0), 1.0)
            back = self.cp.lost_back * min_jerk(s)
            back_rate = self.cp.lost_back * min_jerk_rate(s, max(self.cp.lost_back_time, 1e-6))
            p = p0 - (d - d0 + back) * self.n
            v = -(ddot + back_rate) * self.n
            p, v, _ = clamp_to_workspace(p, v, self.wmin, self.wmax, self.cp.workspace_min_radius)
            return p, v, R0, None
        self._lost_anchor = None
        if not est.valid:
            return None, None, None, None
        if self.turn_note and state == TRACK:
            if self.search_p is None:
                return None, None, None, None
            return self.search_p, np.zeros(3), self.search_R, self.cp.search_speed
        d_prev = self.dprof.at(t)[0] if self.dprof is not None else self.cp.standoff
        p_e, v_e = self._smooth(est.p, est.v, dt, float(np.clip(d_prev / max(self.cp.standoff, 1e-6), 0.0, 1.0)))
        if state == TRACK:
            self._update_n(p_e, dt)
        if self.n is None:
            self._update_n(p_e, dt)
            if self.n is None:
                return None, None, None, None
        if self.dprof is None:
            self.dprof = StandoffProfile(t, self.cp.standoff, self.cp.standoff, 1e-3)
        d, ddot = self.dprof.at(t)
        self.d = d
        p = p_e - d * self.n
        v = v_e - ddot * self.n
        p, v, _ = clamp_to_workspace(p, v, self.wmin, self.wmax, self.cp.workspace_min_radius)
        return p, v, self._rotation(self.n), None

    # ------------------------------------------------------------------ logging
    def _debug(self, t, est, arm, out):
        nan3 = [float('nan')] * 3
        info = self.close_info or {}
        sc = self.scaling[1] if self.scaling is not None else float('nan')
        return ([t, float(STATES.index(self.fsm.state))]
                + (list(est.p) if est.valid else nan3) + (list(est.v) if est.valid else nan3)
                + (list(est.sigma_pos()) if est.valid else nan3)
                + (list(out.p_ref) if out.p_ref is not None else nan3)
                + (list(getattr(self, '_v_ff', np.zeros(3))) if out.active else nan3)
                + list(out.v)
                + (list(arm['p']) if arm is not None else nan3) + (list(arm['v']) if arm is not None else nan3)
                + [self.d, est.age_wrist, est.age_tripod, self.tracker.mean_nis('wrist'),
                   self.tracker.mean_nis('tripod'), float(self.trip_diff[0]), float(self.trip_diff[1]),
                   info.get('side', float('nan')), info.get('depth', float('nan')), info.get('along', float('nan')),
                   float(not info.get('fail', [1])) if info else float('nan'), sc])

    def status(self, t, arm):
        est = self.tracker.state(t)
        e = float('nan') if (arm is None or self.p_ref is None) else float(np.linalg.norm(self.p_ref - arm['p']))
        s = (f'{self.fsm.state} | track {"locked" if est.locked else ("on" if est.valid else "--")} '
             f'wrist age {min(est.age_wrist, 9.9):.2f}s')
        if est.valid:
            s += f' sigma {100 * float(np.max(est.sigma_pos())):.1f}cm |v| {np.linalg.norm(est.v):.2f}m/s'
        s += f' | d {100 * self.d:.0f}cm |e| {100 * e:.1f}cm | jaws {self.gripper.state}'
        s += f' | NIS wrist {self.tracker.mean_nis("wrist"):.1f} (3 ideal)'
        if self.cp.tripod_mode != 'off':
            s += (f' tripod {self.tracker.mean_nis("tripod"):.1f} (2 ideal), age {min(est.age_tripod, 9.9):.2f}s, '
                  f'{self.tracker.offset_note()}')
        if self.turn_note:
            s += f' | HOLDING: {self.turn_note}'
        elif self.fsm.state == TRACK and self.go_note:
            s += f' | go: {self.go_note}'
        if self.fsm.state == APPROACH and self.close_note:
            s += f' | close: {self.close_note}'
        return s


class MissWatch:
    """Continuous miss watch (Majed, Dec 9): from the close (VERIFY, during and after the back-off) through
    BRAKE and HOLD, until d (dock) or r. A rocket in the jaws moves WITH them (and is normally too close for the
    camera); a missed one hangs on its line and moves relative to them.

    Grasp points in the jaw frame (arm pose at each detection's stamp), kept if farther than `far` from the
    jaw centre and closer than max_dist (background). Over the last `window` s, with >= min_points of them:
    moved = |median of the newest third - median of the oldest third|. missed <=> moved >= travel on `confirm`
    new detections in a row. Sim (still blob, 1.2-3 cm noise, 20-30 Hz): ~1 false alarm per 300 s at 3 cm,
    none at <= 2 cm; an 8 cm swing or the 15 cm back-off from a still missed rocket always fires."""

    def __init__(self, window=1.0, min_points=5, far=0.08, travel=0.08, max_dist=0.8, confirm=3):
        self.window, self.min_points, self.far, self.travel, self.max_dist, self.confirm = (
            float(window), int(min_points), float(far), float(travel), float(max_dist), int(confirm))
        self.reset()

    def reset(self):
        self.pts = deque()
        self.reason = ''
        self.hits = 0
        self._new = False

    def add(self, t, g_jaw):
        g = np.asarray(g_jaw, dtype=float)
        if self.far < float(np.linalg.norm(g)) < self.max_dist:
            self.pts.append((float(t), g.copy()))
            self._new = True

    def check(self, t):
        while self.pts and self.pts[0][0] < t - self.window:
            self.pts.popleft()
        n = len(self.pts)
        if n < self.min_points:
            self.hits = 0
            return False
        if not self._new:
            return False
        self._new = False
        pts = sorted(self.pts, key=lambda x: x[0])
        k = max(1, n // 3)
        a = np.median([g for _, g in pts[:k]], axis=0)
        b = np.median([g for _, g in pts[-k:]], axis=0)
        moved = float(np.linalg.norm(b - a))
        self.hits = self.hits + 1 if moved >= self.travel else 0
        if self.hits < self.confirm:
            return False
        self.reason = (f'rocket seen {100 * float(np.linalg.norm(b)):.0f} cm from the jaws and moving '
                       f'({100 * moved:.0f} cm in {pts[-1][0] - pts[0][0]:.2f} s, {n} points): not caught, '
                       'opening and trying again')
        return True


class BackoffCheck:
    """Grasp check after the close (lab Dec 8, Majed's rule): the jaws stay closed and the arm backs off
    back_dist; a rocket in the jaws moves with them and stays ~0.14 m from the wrist camera, inside the D435i
    minimum depth (0.195 m at 848x480), so it is NOT seen; a missed rocket stays hanging and is seen >= 0.25 m
    away. Over look_time after the back-off: >= min_samples grasp points farther than miss_dist from the jaw
    centre -> 'missed' (open, track again), otherwise 'held'. A missed rocket that swung out of view reads as
    held: harmless (r releases), and a real catch is never dropped on missing data."""

    def __init__(self, t_watch, look_time=0.5, miss_dist=0.06, min_samples=3):
        self.t_watch, self.look_time, self.miss_dist, self.min_samples = (float(t_watch), float(look_time),
                                                                          float(miss_dist), int(min_samples))
        self.far, self.near = [], []
        self.done = False

    def add(self, t, dist):
        if t >= self.t_watch:
            (self.far if dist > self.miss_dist else self.near).append(float(dist))

    def update(self, t):
        if self.done or t < self.t_watch + self.look_time:
            return None
        self.done = True
        if len(self.far) >= self.min_samples:
            return 'missed', (f'after backing off the rocket is still seen {100 * float(np.median(self.far)):.0f} cm '
                              f'from the jaws ({len(self.far)} points): opening and trying again')
        return 'held', (f'after backing off the rocket is not seen away from the jaws ({len(self.far)} far, '
                        f'{len(self.near)} near points)')
