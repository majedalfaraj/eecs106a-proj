"""Grasp reference (pure Python + numpy, no ROS): rocket state + FSM mode -> desired grasp_tcp pose
and feedforward spatial twist for the lab 7 workspace controller.

Source: port of v3 rocket_catcher/grasp_reference_core.py. Changes for v4: RETREAT goes back to the
start (search) pose recorded at startup instead of backing off along the approach direction; INIT and
SAFE_STOP are replaced by STOP; the search pose is NOT clamped to the workspace box (it is where the
operator free-drove the arm, and clamping it would move the arm at startup); the default gripper roll
puts the wrist camera above the jaws (see closing_axis below).

Everything is in base_link. Twists are [v; w] (linear first) with the lab 7 spatial convention
v_s = pdot - w x p, so V_ff can be added to the lab's workspace controller output directly.

Geometry:
  grasp point    p_g = p_r + grasp_offset * a          a = rocket axis (unit, tail -> nose, up)
  approach dir   h   = horizontal part of p_g           (base_link origin is the robot base)
                 n   = normalize(h - (h . a) a)          (horizontal "away from the robot", perpendicular to a)
  rotation       R_d e(approach_axis) = n,  R_d e(closing_axis) = n x a,  remaining axis = +-a (det = +1)
  position       p_d = p_g - d(t) n                      (d = standoff, set by the mode)

Camera and roll (ASSUMPTION, check on the arm): the lab camera transform puts the camera 0.13 m along
wrist_3_link +y, looking along +z. With approach_axis 'z' and closing_axis '-x' the remaining column is
R_d e_y = +a, i.e. the camera sits ABOVE the jaws along the rocket and keeps the upper part of the rocket
in view down to the camera's minimum depth. If the jaws actually close along wrist y, the camera ends up
beside the rocket (13 cm off the jaw axis at ~43 deg from the optical axis): set closing_axis to 'y' and
expect the last ~20 cm of the approach to be blind (raise blind_standoff and the standoff).

Feedforward (point velocity of p_d):  pdot_d = v_g - ddot n,   v_g = v_r + w x (grasp_offset a);
the -d ndot term is dropped (n only turns when the rocket moves around the base, and the PID absorbs it).
V_ff = [pdot_d - w x p_d; w],  w = use_omega_ff * (rocket tilt rate); lab 7 used w = 0.

Pose blend (no reference jumps): when the mode changes or the reference becomes active again and the new
target is more than blend_min_jump / blend_min_angle away, blend from the old pose g0 to the moving target
g_T over blend_time with s = min_jerk(t / blend_time):
  p = p0 + s (p_T - p0)        pdot = sdot (p_T - p0) + s pdot_T
  R = R0 exp(s phi^)           w = sdot R0 phi + s w_T,   phi = log(R0^T R_T)

Paced approach (lab, 2026-12-04): the APPROACH clock advances only as fast as the arm keeps up. With
lag = |p_tcp - p_ref| (the previous reference), the min-jerk time runs at rate
  1 while lag <= approach_lag_ok,  falling linearly to 0 at approach_lag_stop,
and ddot is scaled by the same rate. When the arm trails (joint speed cap, low Kp) the standoff stops
shrinking until it catches up, so it never falls behind by more than ~approach_lag_stop. Before this the
arm trailed the 1 s move-in by ~5.5 cm and every approach was aborted on position_error. No tcp_pose (as in
most tests) means rate 1, i.e. the plain timed profile.

Real rocket (lab, 2026-12-04): the target moved in steps at every detection (~15-20 Hz) and the arm shook at
a 50% speed slider. With target_tau > 0 the rocket position and velocity used here are low-passed first
(x_f <- x_f + alpha (x - x_f), alpha = 1 - exp(-dt / target_tau)); 0 turns it off. And a swing that leaves the
camera's small field of view used to hold the arm still in TRACK: with coast_time > 0, TRACK keeps following
the estimator's (capped) prediction, or the first points of a re-locked track, for up to coast_time after the
newest detection, with zero feedforward, so the camera follows the swing and finds the rocket again.

Camera centring (lab, 2026-12-04): the camera sits 13 cm from the jaw axis (lab 7 G1: wrist_3 x -0.025,
y 0.13), so with the jaws aimed at the grasp point the rocket was at the edge of the color image (+-21 deg
vertically at ~0.29 m) and any swing left the view. With center_camera = c > 0 the reference is shifted
sideways by  s(d) shift,  s(d) = c min(1, d / d0),  shift = -grasp_offset a - R_d[:, :2] camera_xy,
which puts the camera's optical axis (parallel to n) through the rocket point in TRACK and fades to the jaw
axis as the standoff closes (feedforward sdot shift, sdot = c ddot / d0 while d < d0).

Catching a swing (lab, 2026-12-04, "it looks at the rocket and acts 2 s later"): (1) the low-pass above lags
a moving rocket by v target_tau, so its output is p_f + target_tau v_f (no lag on a constant velocity);
(2) when the rocket is out of view at the end of APPROACH and in CLAMP, the reference used the last seen
position standing still. With blind_extrapolation > 0 it dead-reckons instead:
p = p_last + v_last h, h = min(t - t_last, blind_extrapolation), with feedforward v_last while h is under the
cap, so the jaws go where the rocket is heading, not where it was last seen.

BRAKE: v_ref(t) = v0 max(0, 1 - t / T_b), T_b = |v0| / brake_decel (constant deceleration, so the peak
force on the rocket and the line is rocket_mass * brake_decel); orientation held.
"""
import numpy as np

from .kinematics import exp_so3, log_so3, min_jerk, min_jerk_rate, rotation_error_angle, spatial_twist

# Modes that follow the rocket (pose comes from the rocket state).
FOLLOW_MODES = ('TRACK', 'APPROACH', 'CLAMP', 'VERIFY')
# Modes that go to / hold the start (search) pose recorded at startup.
SEARCH_MODES = ('SEARCH', 'RETREAT')

_AXES = {'x': 0, 'y': 1, 'z': 2}


def parse_axis(name):
    """'x', '-y', 'z', ... -> (index, sign). Raises ValueError for anything else."""
    s = str(name).strip().lower()
    sign = 1.0
    if s.startswith('-'):
        sign, s = -1.0, s[1:]
    elif s.startswith('+'):
        s = s[1:]
    if s not in _AXES:
        raise ValueError(f"axis must be one of x, y, z, -x, -y, -z (got {name!r})")
    return _AXES[s], sign


def axis_vector(name):
    """Unit vector e(name) in the gripper frame, e.g. axis_vector('-y') = [0, -1, 0]."""
    i, s = parse_axis(name)
    e = np.zeros(3)
    e[i] = s
    return e


def build_grasp_rotation(a, n, approach_axis='z', closing_axis='-x'):
    """Desired grasp_tcp orientation R_d from the rocket axis a and the approach direction n (unit, perpendicular).

    Columns of R_d are where the gripper's x, y, z axes point in base_link:
      R_d e(approach_axis) = n,  R_d e(closing_axis) = n x a,  remaining column = +a or -a (det = +1)."""
    ia, sa = parse_axis(approach_axis)
    ic, sc = parse_axis(closing_axis)
    if ia == ic:
        raise ValueError('approach_axis and closing_axis must be different axes')
    a = np.asarray(a, dtype=float)
    n = np.asarray(n, dtype=float)
    k = 3 - ia - ic
    R = np.zeros((3, 3))
    R[:, ia] = sa * n
    R[:, ic] = sc * np.cross(n, a)
    R[:, k] = a
    if np.linalg.det(R) < 0:
        R[:, k] = -a
    return R


def standoff_profile(mode, t_in_mode, d_entry, d0, approach_time):
    """Standoff d(t) and its rate for the current mode.

    TRACK: d0.  APPROACH: d_entry -> 0 with min-jerk over approach_time.  CLAMP / VERIFY: 0.  Other: (d0, 0)."""
    if mode == 'APPROACH':
        s = t_in_mode / approach_time if approach_time > 0 else 1.0
        return d_entry * (1.0 - min_jerk(s)), -d_entry * min_jerk_rate(s, approach_time)
    if mode in ('CLAMP', 'VERIFY'):
        return 0.0, 0.0
    return d0, 0.0


def perpendicular_unit(v, a, eps=1e-6):
    """normalize(v - (v . a) a), or None if that is (nearly) zero."""
    v = np.asarray(v, dtype=float)
    u = v - np.dot(v, a) * a
    norm = np.linalg.norm(u)
    return u / norm if norm > eps else None


def clamp_to_workspace(p, pdot, wmin, wmax, rmin):
    """Clamp a point into the workspace box and outside the min radius around the base z-axis.

    Returns (p_clamped, pdot_clamped, clamped). Velocity components that would push further out of the
    allowed region are zeroed (the rest is kept, so the arm can slide along the boundary)."""
    p = np.array(p, dtype=float)
    pdot = np.array(pdot, dtype=float)
    clamped = False
    r = float(np.hypot(p[0], p[1]))
    if r < rmin:
        u = p[:2] / r if r > 1e-9 else np.array([1.0, 0.0])
        p[:2] = u * rmin
        clamped = True
        inward = float(np.dot(pdot[:2], u))
        if inward < 0.0:
            pdot[:2] -= inward * u
    for i in range(3):
        if p[i] > wmax[i]:
            p[i] = wmax[i]
            clamped = True
            pdot[i] = min(pdot[i], 0.0)
        elif p[i] < wmin[i]:
            p[i] = wmin[i]
            clamped = True
            pdot[i] = max(pdot[i], 0.0)
    return p, pdot, clamped


def in_workspace(p, wmin, wmax, rmin):
    """True if clamp_to_workspace would leave p unchanged."""
    return not clamp_to_workspace(p, np.zeros(3), wmin, wmax, rmin)[2]


class GraspReference:
    """(time, FSM mode, rocket state) -> grasp_tcp reference.

    update() takes the rocket state as a dict with 'position', 'velocity', 'axis', 'angular_velocity',
    'valid' (or None) and returns dict(pose=4x4 g_d, twist=6-vector V_ff, standoff=d, reachable=bool,
    active=bool, blending=bool, n=approach direction or None)."""

    def __init__(self, grasp_offset=-0.03, approach_axis='z', closing_axis='-x',
                 workspace_min=(-0.60, 0.15, 0.00), workspace_max=(0.60, 0.85, 0.80),
                 workspace_min_radius=0.25, standoff_d0=0.15, approach_time=1.0,
                 n_filter_tau=0.2, use_omega_ff=0.0, brake_decel=0.5,
                 min_horizontal_dist=0.05, min_axis_z=0.3,
                 blend_time=0.8, blend_min_jump=0.01, blend_min_angle=0.05,
                 approach_lag_ok=0.02, approach_lag_stop=0.04, target_tau=0.0, coast_time=0.0,
                 center_camera=0.0, camera_xy=(-0.025, 0.13), blind_extrapolation=0.0):
        if parse_axis(approach_axis)[0] == parse_axis(closing_axis)[0]:
            raise ValueError('approach_axis and closing_axis must be different axes')
        self.grasp_offset = float(grasp_offset)
        self.approach_axis = approach_axis
        self.closing_axis = closing_axis
        self.wmin = np.asarray(workspace_min, dtype=float)
        self.wmax = np.asarray(workspace_max, dtype=float)
        self.rmin = float(workspace_min_radius)
        self.d0 = float(standoff_d0)
        self.approach_time = float(approach_time)
        self.n_filter_tau = float(n_filter_tau)
        self.use_omega_ff = float(use_omega_ff)
        self.brake_decel = float(brake_decel)
        self.min_horizontal_dist = float(min_horizontal_dist)
        self.min_axis_z = float(min_axis_z)
        self.blend_time = float(blend_time)
        self.blend_min_jump = float(blend_min_jump)
        self.blend_min_angle = float(blend_min_angle)
        self.approach_lag_ok = float(approach_lag_ok)
        self.approach_lag_stop = float(approach_lag_stop)
        self.target_tau = float(target_tau)
        self.coast_time = float(coast_time)
        self.center_camera = float(np.clip(center_camera, 0.0, 1.0))
        self.blind_extrapolation = max(0.0, float(blind_extrapolation))
        self._last_rocket_t = None
        self.camera_xy = np.asarray(camera_xy, dtype=float).reshape(2)
        if not 0.0 <= self.approach_lag_ok < self.approach_lag_stop:
            raise ValueError('need 0 <= approach_lag_ok < approach_lag_stop')

        self.search_pose = None      # 4x4 grasp_tcp pose recorded at startup
        self.mode = None
        self.t_entry = 0.0
        self.d = self.d0
        self.d_entry = self.d0
        self.n = None
        self._t_prev = None
        self._last_pose = None
        self._last_pdot = np.zeros(3)
        self._last_reachable = True
        self._brake = None
        self._hold_pose = None
        self._blend = None
        self._prev_active = False
        self._prev_holding = False
        self._last_rocket = None     # last valid rocket state (for the blind end of APPROACH)
        self.approach_clock = 0.0    # s, paced APPROACH time (see "Paced approach")
        self.pace = 1.0              # latest pace rate in [0, 1] (for logging)
        self._filt = None            # (position, velocity) of the low-passed rocket (target_tau)

    # ------------------------------------------------------------------ helpers
    def set_search_pose(self, g):
        self.search_pose = None if g is None else np.array(g, dtype=float)

    def brake_time(self, v0):
        speed = float(np.linalg.norm(v0))
        return speed / self.brake_decel if self.brake_decel > 0 else 0.0

    def raw_approach_direction(self, p_g, a):
        """n from the geometry, or None when degenerate (rocket nearly horizontal, grasp point nearly
        above the base, or the horizontal direction parallel to a)."""
        if abs(a[2]) < self.min_axis_z:
            return None
        h = np.array([p_g[0], p_g[1], 0.0])
        if np.linalg.norm(h) < self.min_horizontal_dist:
            return None
        return perpendicular_unit(h, a)

    def _update_n(self, p_g, a, dt):
        """Approach direction with the degenerate fallback and a first-order low-pass
        (n <- n + alpha (n_raw - n), alpha = 1 - exp(-dt / tau), re-made perpendicular to a)."""
        n_raw = self.raw_approach_direction(p_g, a)
        if n_raw is None:
            if self.n is not None:
                n_raw = perpendicular_unit(self.n, a)
            if n_raw is None:
                for v in (np.array([p_g[0], p_g[1], 0.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
                    n_raw = perpendicular_unit(v, a)
                    if n_raw is not None:
                        break
        if self.n is None or dt is None or dt <= 0.0 or self.n_filter_tau <= 0.0:
            n_new = n_raw
        else:
            alpha = 1.0 - np.exp(-dt / self.n_filter_tau)
            n_new = perpendicular_unit(self.n + alpha * (n_raw - self.n), a)
            if n_new is None:
                n_new = n_raw
        self.n = n_new
        return n_new

    def _output(self, pose, twist, active, reachable=True, pdot=None):
        if active and pose is not None:
            self._last_pose = pose.copy()
            self._last_pdot = np.zeros(3) if pdot is None else np.array(pdot, dtype=float)
            self._last_reachable = reachable
        return dict(pose=(np.eye(4) if pose is None else pose.copy()), twist=np.asarray(twist, dtype=float),
                    standoff=float(self.d), reachable=bool(reachable), active=bool(active and pose is not None),
                    n=None if self.n is None else self.n.copy())

    def _hold_last(self):
        """Hold the last reference with zero feedforward (rocket state invalid while following)."""
        self._last_pdot = np.zeros(3)
        return dict(pose=(np.eye(4) if self._last_pose is None else self._last_pose.copy()),
                    twist=np.zeros(6), standoff=float(self.d), reachable=self._last_reachable,
                    active=self._last_pose is not None, n=None if self.n is None else self.n.copy(),
                    holding=True)

    def _enter(self, mode, t):
        prev = self.mode
        self.mode = mode
        self.t_entry = t
        self.d_entry = self.d
        self.approach_clock = 0.0
        self.pace = 1.0
        if mode in FOLLOW_MODES and prev not in FOLLOW_MODES:
            self.n = None
            self._last_rocket = None
            self._filt = None
        if mode == 'BRAKE':
            if self._last_pose is not None:
                v0 = self._last_pdot.copy()
                self._brake = (self._last_pose[:3, 3].copy(), self._last_pose[:3, :3].copy(), v0,
                               self.brake_time(v0))
            else:
                self._brake = None
        if mode == 'HOLD':
            self._hold_pose = None if self._last_pose is None else self._last_pose.copy()

    # ------------------------------------------------------------------ main entry
    def update(self, t, mode, rocket, tcp_pose=None):
        """One reference for time t (s), FSM mode string and rocket state dict (or None).

        tcp_pose (optional 4x4 base_link <- grasp_tcp) is where a blend starts when there was no active
        reference just before (startup, or after the arm was held with zero velocity)."""
        mode_changed = mode != self.mode
        prev_pose = None if self._last_pose is None else self._last_pose.copy()
        out = self._target(t, mode, rocket, tcp_pose)
        holding = out.pop('holding', False)

        if not out['active'] or holding:
            self._blend = None
        elif mode_changed or not self._prev_active or self._prev_holding:
            g0 = prev_pose if self._prev_active else (tcp_pose if tcp_pose is not None else prev_pose)
            self._blend = None
            if g0 is not None and self.blend_time > 0 and self._is_jump(g0, out['pose']):
                self._blend = (t, np.array(g0, dtype=float))
        if self._blend is not None:
            out = self._apply_blend(t, out)
        out['blending'] = self._blend is not None
        self._prev_active = out['active']
        self._prev_holding = holding
        return out

    def _is_jump(self, g0, g1):
        return (np.linalg.norm(g1[:3, 3] - g0[:3, 3]) > self.blend_min_jump
                or rotation_error_angle(g1[:3, :3], g0[:3, :3]) > self.blend_min_angle)

    def _apply_blend(self, t, out):
        t0, g0 = self._blend
        tau = t - t0
        if tau >= self.blend_time:
            self._blend = None
            return out
        s = min_jerk(tau / self.blend_time)
        sdot = min_jerk_rate(tau / self.blend_time, self.blend_time)
        p0, R0 = g0[:3, 3], g0[:3, :3]
        pT, RT = out['pose'][:3, 3], out['pose'][:3, :3]
        wT = out['twist'][3:]
        pdotT = out['twist'][:3] + np.cross(wT, pT)
        phi = log_so3(R0.T @ RT)
        p = p0 + s * (pT - p0)
        pdot = sdot * (pT - p0) + s * pdotT
        w = sdot * (R0 @ phi) + s * wT
        if self.mode in SEARCH_MODES:          # the search pose is never clamped (see module docstring)
            p_c, pdot_c, clamped = p, pdot, False
        else:
            p_c, pdot_c, clamped = clamp_to_workspace(p, pdot, self.wmin, self.wmax, self.rmin)
        pose = np.eye(4)
        pose[:3, :3] = R0 @ exp_so3(s * phi)
        pose[:3, 3] = p_c
        self._last_pose = pose.copy()
        self._last_pdot = pdot_c.copy()
        out = dict(out, pose=pose, twist=spatial_twist(p_c, pdot_c, w),
                   reachable=bool(out['reachable'] and not clamped))
        self._last_reachable = out['reachable']
        return out

    def pace_rate(self, tcp_pose):
        """1 while the arm is within approach_lag_ok of the last reference, 0 at approach_lag_stop."""
        if tcp_pose is None or self._last_pose is None:
            return 1.0
        lag = float(np.linalg.norm(np.asarray(tcp_pose, dtype=float)[:3, 3] - self._last_pose[:3, 3]))
        if not np.isfinite(lag):
            return 1.0
        return float(np.clip((self.approach_lag_stop - lag) / (self.approach_lag_stop - self.approach_lag_ok),
                             0.0, 1.0))

    def _target(self, t, mode, rocket, tcp_pose=None):
        if mode != self.mode:
            self._enter(mode, t)
        dt = None if self._t_prev is None else t - self._t_prev
        self._t_prev = t
        tau = t - self.t_entry
        rate = 1.0
        if mode == 'APPROACH':
            rate = self.pace = self.pace_rate(tcp_pose)
            if dt is not None and dt > 0.0:
                self.approach_clock += rate * min(dt, tau)    # tau = 0 on the entry tick
            tau = self.approach_clock

        if mode in FOLLOW_MODES:
            if rocket is None or not rocket.get('valid', True):
                if mode in ('APPROACH', 'CLAMP') and self._last_rocket is not None:
                    # Blind part of the approach (the camera is too close to see the rocket): finish the
                    # standoff profile toward the last valid rocket state, without its velocity. Holding the
                    # last reference here froze d(t) and APPROACH never ended. Whether going on blind is
                    # allowed at all is decided by readiness (blind commit) and the FSM, not here.
                    return self._follow(mode, tau, self._dead_reckon(t), dt, rate)
                if mode == 'TRACK' and self._can_coast(rocket):
                    coast = dict(rocket, velocity=np.zeros(3), angular_velocity=np.zeros(3), valid=True)
                    return self._follow(mode, tau, coast, dt, rate)
                return self._hold_last()
            self._last_rocket = dict(rocket)
            self._last_rocket_t = t
            return self._follow(mode, tau, rocket, dt, rate)
        if mode == 'BRAKE':
            self.d = 0.0
            return self._brake_step(tau)
        if mode == 'HOLD':
            self.d = 0.0
            return self._output(self._hold_pose, np.zeros(6), self._hold_pose is not None)
        if mode in SEARCH_MODES:
            self.d = self.d0
            if self.search_pose is None:
                return self._output(None, np.zeros(6), False)
            return self._output(self.search_pose.copy(), np.zeros(6), True)
        # STOP (or anything unknown): no reference, main sends zero velocity.
        return dict(pose=(np.eye(4) if self._last_pose is None else self._last_pose.copy()),
                    twist=np.zeros(6), standoff=float(self.d), reachable=self._last_reachable,
                    active=False, n=None if self.n is None else self.n.copy())

    def _dead_reckon(self, t):
        """Last valid rocket state carried forward with its velocity (see "Catching a swing")."""
        last = self._last_rocket
        v = np.asarray(last.get('velocity', np.zeros(3)), dtype=float)
        h = 0.0 if self._last_rocket_t is None else min(max(t - self._last_rocket_t, 0.0), self.blind_extrapolation)
        budget = self.blind_extrapolation
        if 'measurement_stamp' in last:
            budget = max(0.0, last['measurement_stamp'] + budget - last['prediction_stamp'])
            h = min(h, budget)
        moving = h < budget
        return dict(last, position=np.asarray(last['position'], dtype=float) + v * h,
                    velocity=v if moving else np.zeros(3), angular_velocity=np.zeros(3), valid=True)

    def _can_coast(self, rocket):
        """TRACK may follow an invalid rocket state that still comes from recent detections (see docstring)."""
        if self.coast_time <= 0.0 or rocket is None or int(rocket.get('n_points', 0)) < 1:
            return False
        age = float(rocket.get('measurement_age', np.inf))
        p = np.asarray(rocket.get('position', (np.nan,) * 3), dtype=float)
        return bool(np.isfinite(age) and age <= self.coast_time and np.all(np.isfinite(p)))

    def _smooth(self, p, v, dt):
        """First-order low-pass of the rocket position and velocity (target_tau; 0 = off)."""
        if self.target_tau <= 0.0 or self._filt is None or dt is None or dt <= 0.0:
            self._filt = (p.copy(), v.copy())
            return p, v
        alpha = 1.0 - np.exp(-dt / self.target_tau)
        p_f = self._filt[0] + alpha * (p - self._filt[0])
        v_f = self._filt[1] + alpha * (v - self._filt[1])
        self._filt = (p_f, v_f)
        return p_f + self.target_tau * v_f, v_f.copy()       # + tau v: no lag on a steady motion

    def _follow(self, mode, tau, rocket, dt, rate=1.0):
        p_r = np.asarray(rocket['position'], dtype=float)
        v_r = np.asarray(rocket.get('velocity', np.zeros(3)), dtype=float)
        p_r, v_r = self._smooth(p_r, v_r, dt)
        a = np.asarray(rocket.get('axis', (0.0, 0.0, 1.0)), dtype=float)
        a = a / np.linalg.norm(a)
        w = self.use_omega_ff * np.asarray(rocket.get('angular_velocity', np.zeros(3)), dtype=float)

        r_ga = self.grasp_offset * a
        p_g = p_r + r_ga
        n = self._update_n(p_g, a, dt)
        R_d = build_grasp_rotation(a, n, self.approach_axis, self.closing_axis)

        d, ddot = standoff_profile(mode, tau, self.d_entry, self.d0, self.approach_time)
        ddot *= rate                                  # paced clock: d/dt d(clock) = d'(clock) * rate
        self.d = d
        p_d = p_g - d * n
        v_g = v_r + np.cross(w, r_ga)
        pdot = v_g - ddot * n
        if self.center_camera > 0.0 and self.d0 > 0.0:
            shift = -self.grasp_offset * a - R_d[:, :2] @ self.camera_xy
            s = self.center_camera * min(1.0, d / self.d0)
            sdot = self.center_camera * ddot / self.d0 if d < self.d0 else 0.0
            p_d = p_d + s * shift
            pdot = pdot + sdot * shift

        p_c, pdot_c, clamped = clamp_to_workspace(p_d, pdot, self.wmin, self.wmax, self.rmin)
        pose = np.eye(4)
        pose[:3, :3] = R_d
        pose[:3, 3] = p_c
        return self._output(pose, spatial_twist(p_c, pdot_c, w), True, reachable=not clamped, pdot=pdot_c)

    def _brake_step(self, tau):
        """Gentle stop after the clamp (the rocket state is ignored: the rocket is in the jaws).
        p(t) = p0 + v0 (t - t^2 / (2 T_b)) until T_b, then p0 + v0 T_b / 2."""
        if self._brake is None:
            return self._output(None, np.zeros(6), False)
        p0, R0, v0, T_b = self._brake
        if T_b <= 0.0:
            p, v = p0.copy(), np.zeros(3)
        elif tau < T_b:
            p = p0 + v0 * (tau - tau * tau / (2.0 * T_b))
            v = v0 * (1.0 - tau / T_b)
        else:
            p = p0 + v0 * (T_b / 2.0)
            v = np.zeros(3)
        p_c, v_c, clamped = clamp_to_workspace(p, v, self.wmin, self.wmax, self.rmin)
        pose = np.eye(4)
        pose[:3, :3] = R0
        pose[:3, 3] = p_c
        return self._output(pose, spatial_twist(p_c, v_c, np.zeros(3)), True, reachable=not clamped, pdot=v_c)
