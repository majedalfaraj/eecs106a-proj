"""Grasp reference (module 4), pure Python: rocket state + supervisor mode -> desired grasp_tcp pose and
feedforward twist.

Everything is in base_link. Twists are [v; w] (linear first) with the spatial convention from Lab 7:
v_s = pdot - w x p, so the controller can feed V_ff straight through the spatial Jacobian.

The geometry (see the design doc):

  grasp point    p_g = p_r + grasp_offset * a          a = rocket axis (unit, tail -> nose)
  approach dir   h   = horizontal part of p_g           (base origin is (0, 0, 0) in base_link)
                 n   = normalize(h - (h . a) a)          (horizontal "away from the robot", made perpendicular to a)
  rotation       R_d e(approach_axis) = n,  R_d e(closing_axis) = n x a,  remaining axis = +-a
                 (default approach 'z', closing 'y' gives R_d = [a, n x a, n])
  position       p_d = p_g - d(t) n                      (d = standoff, set by the mode)
  pose           g_d = [[R_d, p_d], [0, 1]]

The gripper sits on the robot's side of the rocket and moves outward along n to reach it, with the
rocket body lying along the jaws' long direction and the jaws closing across it (along n x a).

Feedforward (point velocity of p_d):
  pdot_d = v_g - ddot n,   v_g = v_r + w x (grasp_offset a)
  We drop the -d ndot term: n only turns when the rocket moves around the robot's base (|ndot| ~
  v_tangential / r with r >= 0.25 m), d <= d0 = 0.10 m and goes to 0 exactly when precision matters
  (APPROACH end, CLAMP), and n is low-passed so differentiating it would mostly add noise. The PID part of
  the controller absorbs the small leftover.
  V_ff = [pdot_d - w x p_d; w], w = use_omega_ff * (rocket tilt rate). Lab 7 used w = 0 (use_omega_ff = 0).

Pose blend (no reference jumps): when the mode changes, the reference becomes active again, or following
resumes after a hold, and the new target is more than blend_min_jump (m) / blend_min_angle (rad) away from
where the reference was, we blend from that start pose g0 = (p0, R0) to the (moving) target g_T over
blend_time with s = min_jerk(t / blend_time):
  p = p0 + s (p_T - p0)                    pdot = sdot (p_T - p0) + s pdot_T
  R = R0 exp(s phi^),  phi = log(R0^T R_T)   w = sdot R0 phi + s w_T
(w is exact for a still target; with a turning target it ignores how log() itself changes, a small term the
PID absorbs). Small jumps are not blended: e.g. TRACK -> APPROACH or VERIFY -> BRAKE continue from the same
pose, and a blend there would only zero the feedforward at its start (and spoil BRAKE's initial velocity).
"""
import numpy as np

from catcher_kinematics import exp_so3, log_so3, min_jerk, min_jerk_rate, rotation_error_angle

# Modes that follow the rocket (pose comes from the rocket state).
FOLLOW_MODES = ('TRACK', 'APPROACH', 'CLAMP', 'VERIFY', 'RETREAT')
# Modes that hold the operator's search pose. INIT is deliberately NOT one of them: it outputs no
# reference (controller sends zeros), so the arm never moves before the operator's 'g' - neither at
# launch (search_xyz override / workspace clamp) nor after a SAFE_STOP 'reset', which re-enters INIT
# wherever the arm stopped.
SEARCH_MODES = ('SEARCH',)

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


def build_grasp_rotation(a, n, approach_axis='z', closing_axis='y'):
    """Desired grasp_tcp orientation R_d (3x3) from the rocket axis a and the approach direction n.

    The columns of a rotation matrix are where the gripper's x, y, z axes point in base_link, so we
    simply fill in columns:
      R_d e(approach_axis) = n        -> column of approach_axis = sign * n
      R_d e(closing_axis)  = n x a    -> column of closing_axis  = sign * (n x a)
      the remaining column = +a or -a, whichever makes det(R_d) = +1 (right-handed, a real rotation).
    a and n must be unit and perpendicular (the caller guarantees that), so {a, n x a, n} is orthonormal.
    """
    ia, sa = parse_axis(approach_axis)
    ic, sc = parse_axis(closing_axis)
    if ia == ic:
        raise ValueError('approach_axis and closing_axis must be different axes')
    a = np.asarray(a, dtype=float)
    n = np.asarray(n, dtype=float)
    k = 3 - ia - ic                       # index of the remaining ("long") axis
    R = np.zeros((3, 3))
    R[:, ia] = sa * n
    R[:, ic] = sc * np.cross(n, a)
    R[:, k] = a
    if np.linalg.det(R) < 0:
        R[:, k] = -a
    return R


def standoff_profile(mode, t_in_mode, d_entry, d0, approach_time, retreat_time):
    """Standoff d(t) and its rate ddot for the current mode.

    TRACK: hold d0.  APPROACH: d_entry -> 0 with min-jerk over approach_time.  CLAMP / VERIFY: 0.
    RETREAT: d_entry -> d0 with min-jerk over retreat_time.  Min-jerk (10s^3 - 15s^4 + 6s^5) starts and
    ends with zero velocity and acceleration, so the arm doesn't get kicked at either end.
    Any other mode: (d0, 0).
    """
    if mode == 'APPROACH':
        s = t_in_mode / approach_time if approach_time > 0 else 1.0
        return d_entry * (1.0 - min_jerk(s)), -d_entry * min_jerk_rate(s, approach_time)
    if mode in ('CLAMP', 'VERIFY'):
        return 0.0, 0.0
    if mode == 'RETREAT':
        s = t_in_mode / retreat_time if retreat_time > 0 else 1.0
        return (d_entry + (d0 - d_entry) * min_jerk(s),
                (d0 - d_entry) * min_jerk_rate(s, retreat_time))
    return d0, 0.0


def perpendicular_unit(v, a, eps=1e-6):
    """normalize(v - (v . a) a), or None if that is (nearly) zero."""
    v = np.asarray(v, dtype=float)
    u = v - np.dot(v, a) * a
    norm = np.linalg.norm(u)
    return u / norm if norm > eps else None


def clamp_to_workspace(p, pdot, wmin, wmax, rmin):
    """Clamp a point into the workspace box and outside the min radius around the base z-axis.

    Returns (p_clamped, pdot_clamped, clamped). When clamped, velocity components that would push the
    point further out of the allowed region are zeroed (the rest of the feedforward is kept, so the arm
    can still slide along the boundary while the rocket is out of reach).
    """
    p = np.array(p, dtype=float)
    pdot = np.array(pdot, dtype=float)
    clamped = False
    # Min radius: push radially outward to rmin.
    r = float(np.hypot(p[0], p[1]))
    if r < rmin:
        u = p[:2] / r if r > 1e-9 else np.array([1.0, 0.0])
        p[:2] = u * rmin
        clamped = True
        inward = float(np.dot(pdot[:2], u))
        if inward < 0.0:
            pdot[:2] -= inward * u
    # Box (applied last: it is the hard limit the safety filter also enforces).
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


def spatial_twist(p, pdot, w):
    """Point velocity pdot of the tcp origin p and angular velocity w -> spatial twist [pdot - w x p; w]."""
    w = np.asarray(w, dtype=float)
    return np.concatenate([np.asarray(pdot, dtype=float) - np.cross(w, p), w])


class GraspReference:
    """Turns (time, supervisor mode, rocket state) into the grasp_tcp reference.

    update() takes the rocket state as a dict with numpy-able 'position', 'velocity', 'axis',
    'angular_velocity' and a bool 'valid' (or None when there is no fresh state) and returns
    dict(pose=4x4 g_d, twist=6-vector V_ff [v_s; w], standoff=d, reachable=bool, active=bool,
         n=approach direction or None).
    """

    def __init__(self, grasp_offset=-0.03, approach_axis='z', closing_axis='y',
                 workspace_min=(-0.70, -0.70, 0.10), workspace_max=(0.90, 0.70, 0.90),
                 workspace_min_radius=0.25, standoff_d0=0.10, approach_time=1.0, retreat_time=0.8,
                 n_filter_tau=0.2, use_omega_ff=0.0, brake_decel=0.5,
                 min_horizontal_dist=0.05, min_axis_z=0.3,
                 blend_time=0.5, blend_min_jump=0.01, blend_min_angle=0.05):
        parse_axis(approach_axis)
        parse_axis(closing_axis)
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
        self.retreat_time = float(retreat_time)
        self.n_filter_tau = float(n_filter_tau)
        self.use_omega_ff = float(use_omega_ff)
        self.brake_decel = float(brake_decel)
        self.min_horizontal_dist = float(min_horizontal_dist)
        self.min_axis_z = float(min_axis_z)
        self.blend_time = float(blend_time)
        self.blend_min_jump = float(blend_min_jump)
        self.blend_min_angle = float(blend_min_angle)

        self.search_pose = None      # 4x4, set by the node (TF capture or params)
        self.mode = None
        self.t_entry = 0.0
        self.d = self.d0             # current standoff
        self.d_entry = self.d0       # standoff when the current mode was entered
        self.n = None                # filtered approach direction
        self._t_prev = None
        self._last_pose = None       # last reference pose sent (4x4)
        self._last_pdot = np.zeros(3)  # last reference point velocity (for BRAKE)
        self._last_reachable = True
        self._brake = None           # (p0, R0, v0, T_b) captured on BRAKE entry
        self._hold_pose = None       # captured on HOLD entry
        self._blend = None           # (t_start, g0) while a pose blend is running
        self._prev_active = False    # was the previous published reference active?
        self._prev_holding = False   # was it a hold (following, rocket state invalid)?

    # ------------------------------------------------------------------ helpers
    def set_search_pose(self, g):
        self.search_pose = None if g is None else np.array(g, dtype=float)

    def brake_time(self, v0):
        """T_b = |v0| / brake_decel: time to ramp the speed linearly to zero."""
        speed = float(np.linalg.norm(v0))
        return speed / self.brake_decel if self.brake_decel > 0 else 0.0

    def raw_approach_direction(self, p_g, a):
        """n from the geometry, or None in the degenerate cases (rocket nearly horizontal, grasp point
        nearly above the base, or the horizontal direction parallel to a)."""
        if abs(a[2]) < self.min_axis_z:
            return None
        h = np.array([p_g[0], p_g[1], 0.0])
        if np.linalg.norm(h) < self.min_horizontal_dist:
            return None
        return perpendicular_unit(h, a)

    def _update_n(self, p_g, a, dt):
        """Approach direction with the degenerate fallback and a first-order low-pass.

        Low-pass on the unit vector: n <- n + alpha (n_raw - n), alpha = 1 - exp(-dt / tau), then re-made
        perpendicular to the current a and re-normalized so R_d stays an exact rotation.
        """
        n_raw = self.raw_approach_direction(p_g, a)
        if n_raw is None:
            # Degenerate: keep the previous n (re-projected onto the plane perpendicular to a).
            if self.n is not None:
                n_raw = perpendicular_unit(self.n, a)
            if n_raw is None:   # no history either: horizontal direction of p_g, else base x, else base y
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
        if mode in FOLLOW_MODES and prev not in FOLLOW_MODES:
            self.n = None                 # start the n filter fresh when we (re)start following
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
        """One reference for time t (s), supervisor mode string and rocket state dict (or None).

        tcp_pose (optional 4x4, base_link <- grasp_tcp from TF) is where a blend starts when there was no
        active reference just before (e.g. after SAFE_STOP); otherwise blends start at the last reference.
        """
        mode_changed = mode != self.mode
        prev_pose = None if self._last_pose is None else self._last_pose.copy()
        out = self._target(t, mode, rocket)
        holding = out.pop('holding', False)

        if not out['active'] or holding:
            self._blend = None
        elif mode_changed or not self._prev_active or self._prev_holding:
            # Something may have jumped: start a blend if the target is far from where we were.
            g0 = prev_pose if self._prev_active else (tcp_pose if tcp_pose is not None else prev_pose)
            self._blend = None
            if g0 is not None and self.blend_time > 0 and self._is_jump(g0, out['pose']):
                self._blend = (t, np.array(g0, dtype=float))
        if self._blend is not None:
            out = self._apply_blend(t, out)
        self._prev_active = out['active']
        self._prev_holding = holding
        return out

    def _is_jump(self, g0, g1):
        return (np.linalg.norm(g1[:3, 3] - g0[:3, 3]) > self.blend_min_jump
                or rotation_error_angle(g1[:3, :3], g0[:3, :3]) > self.blend_min_angle)

    def _apply_blend(self, t, out):
        """Min-jerk blend from the start pose g0 to this tick's target (see the module docstring)."""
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
        pdotT = out['twist'][:3] + np.cross(wT, pT)      # target point velocity from its spatial twist
        phi = log_so3(R0.T @ RT)
        p = p0 + s * (pT - p0)
        pdot = sdot * (pT - p0) + s * pdotT
        w = sdot * (R0 @ phi) + s * wT
        p_c, pdot_c, clamped = clamp_to_workspace(p, pdot, self.wmin, self.wmax, self.rmin)
        pose = np.eye(4)
        pose[:3, :3] = R0 @ exp_so3(s * phi)
        pose[:3, 3] = p_c
        self._last_pose = pose.copy()                    # BRAKE / HOLD / holds start from what we published
        self._last_pdot = pdot_c.copy()
        out = dict(out, pose=pose, twist=spatial_twist(p_c, pdot_c, w),
                   reachable=bool(out['reachable'] and not clamped))
        self._last_reachable = out['reachable']
        return out

    def _target(self, t, mode, rocket):
        """The reference for this mode before blending."""
        if mode != self.mode:
            self._enter(mode, t)
        dt = None if self._t_prev is None else t - self._t_prev
        self._t_prev = t
        tau = t - self.t_entry

        if mode in FOLLOW_MODES:
            if rocket is None or not rocket.get('valid', True):
                return self._hold_last()
            return self._follow(mode, tau, rocket, dt)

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
            p, _, clamped = clamp_to_workspace(self.search_pose[:3, 3], np.zeros(3),
                                               self.wmin, self.wmax, self.rmin)
            pose = self.search_pose.copy()
            pose[:3, 3] = p
            return self._output(pose, np.zeros(6), True, reachable=not clamped)

        # INIT, SAFE_STOP (or anything unknown): no valid reference, controller outputs zero.
        return dict(pose=(np.eye(4) if self._last_pose is None else self._last_pose.copy()),
                    twist=np.zeros(6), standoff=float(self.d), reachable=self._last_reachable,
                    active=False, n=None if self.n is None else self.n.copy())

    def _follow(self, mode, tau, rocket, dt):
        p_r = np.asarray(rocket['position'], dtype=float)
        v_r = np.asarray(rocket.get('velocity', np.zeros(3)), dtype=float)
        a = np.asarray(rocket['axis'], dtype=float)
        a = a / np.linalg.norm(a)
        w = self.use_omega_ff * np.asarray(rocket.get('angular_velocity', np.zeros(3)), dtype=float)

        r_ga = self.grasp_offset * a                 # centroid -> grasp point
        p_g = p_r + r_ga
        n = self._update_n(p_g, a, dt)
        R_d = build_grasp_rotation(a, n, self.approach_axis, self.closing_axis)

        d, ddot = standoff_profile(mode, tau, self.d_entry, self.d0, self.approach_time, self.retreat_time)
        self.d = d
        p_d = p_g - d * n

        v_g = v_r + np.cross(w, r_ga)                # velocity of the grasp point (rigid body)
        pdot = v_g - ddot * n                        # (-d ndot dropped, see module docstring)

        p_c, pdot_c, clamped = clamp_to_workspace(p_d, pdot, self.wmin, self.wmax, self.rmin)
        pose = np.eye(4)
        pose[:3, :3] = R_d
        pose[:3, 3] = p_c
        return self._output(pose, spatial_twist(p_c, pdot_c, w), True, reachable=not clamped, pdot=pdot_c)

    def _brake_step(self, tau):
        """Gentle stop after the clamp: the rocket is in the gripper, so the rocket state is ignored.

        v_ref(t) = v0 max(0, 1 - t / T_b), T_b = |v0| / brake_decel: constant deceleration brake_decel, so the
        peak force on the rocket (and the line) is rocket_mass * brake_decel. Position integrates v_ref:
        p(t) = p0 + v0 (t - t^2 / (2 T_b)) until T_b, then p0 + v0 T_b / 2. Orientation held.
        """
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
