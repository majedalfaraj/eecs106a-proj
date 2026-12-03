"""Safety filter core (module 7): the last stop between the controller and the arm.

Pure Python + numpy, no ROS. The node (safety_filter.py) feeds it the controller's joint
velocity command (set_command), the latest joint angles q and the grasp_tcp position
p_tcp (from TF, base_link), and calls step() at a fixed rate. Whatever step() returns is
the ONLY thing ever sent to /forward_velocity_controller/commands.

Pipeline, every tick (each stage only makes the command "safer"):

  0. Pick the target.
       no joint states       -> output zeros right away         status 'no_joint_states'
       stop latched          -> target 0, decelerate (stop_decel) status 'latched'
       command older than    -> target 0, decelerate (stop_decel) status 'watchdog'
         watchdog_timeout
       otherwise             -> target = controller command
  1. Speed cap (same as Lab 7's send_velocity): if any |qdot_i| > max_joint_speed, scale the
     WHOLE vector by max_joint_speed / max_i |qdot_i|. Scaling keeps the direction of qdot,
     so the tool still moves along the same Cartesian direction, just slower. Clipping each
     joint separately would bend the tool path.
  2. Workspace (see below): remove the part of qdot that would carry grasp_tcp out of the
     safe box / inside the minimum radius within `lookahead` seconds.  status 'workspace'
  3. Joint limits: a joint that is near its limit may only move toward it at
     (limit - q) / lookahead, so it slows down and stops at the limit; moving away is free.
     If clipping a joint re-breaks the workspace constraint, the target becomes 0.
  4. Acceleration cap: the change of the output per tick is limited to a_max * dt per joint,
     with a_max = max_joint_accel normally and stop_decel while stopping (watchdog / latch /
     workspace). We scale the whole change vector (not each joint), so when starting from
     rest the output stays parallel to the target (no path bending while ramping up).

Workspace math (Lab 7 conventions, twists [v; w]):
  The spatial Jacobian J_s(q) = [J_v; J_w] maps qdot to the spatial velocity V_s = [v_s; w]
  of ANY frame rigidly attached to the last link, and the velocity of a point p attached
  to it is pdot = v_s + w x p = v_s - hat(p) w. So the 3xn point Jacobian of grasp_tcp is

        J_p = J_v - hat(p) J_w,      pdot = J_p qdot.

  Predicted point:  p_next = p + lookahead * pdot.
  Each wall of the safe region is a linear inequality n . p <= b (n = outward normal):
        box faces:   +x <= x_max, -x <= -x_min, ... (6 walls)
        cylinder:    the tool must stay at least r_min from the base z-axis. Linearized at p
                     with the radial unit vector e_r = [x, y, 0] / rho:  -e_r . p <= -r_min.
                     (rho(p') >= e_r . p', so meeting the linear wall also meets the real one.)
  n . p_next <= b  <=>  (n^T J_p) qdot <= (b - n . p) / lookahead,   i.e.  a_k qdot <= c_k.
  If a command breaks some walls we look for the SMALLEST change dq (least squares,
  min |dq|) that puts it exactly on those walls:
        A_S (qdot + dq) = c_S   ->   dq = A_S^+ (c_S - A_S qdot)
  with A_S^+ the (lightly damped) pseudo-inverse = catcher_kinematics.dls_inverse. Only the
  outward point-velocity component is removed; motion along the wall and back inside is kept,
  so the controller can always bring the arm back. A few active-set passes catch walls that
  only break after the first correction (e.g. a box corner).
  If the tool is ALREADY outside a wall (c_k would be < 0) we use c_k = 0 (no further
  outward motion) and, as asked by the design, stop completely unless the command moves
  the tool back inward through that wall.
"""
import numpy as np

from catcher_kinematics import UR7E_TWISTS, dls_inverse, hat, spatial_jacobian

STATUSES = ('ok', 'watchdog', 'workspace', 'latched', 'no_joint_states')

# UR7e joint position limits used by default (rad), UR7E_JOINT_NAMES order. Same as
# ur_description's config/ur7e/joint_limits.yaml: every joint +-2 pi except the elbow, which
# ur_description limits to +-pi (beyond that the forearm hits the upper arm).
UR7E_JOINT_MIN = [-2 * np.pi, -2 * np.pi, -np.pi, -2 * np.pi, -2 * np.pi, -2 * np.pi]
UR7E_JOINT_MAX = [2 * np.pi, 2 * np.pi, np.pi, 2 * np.pi, 2 * np.pi, 2 * np.pi]


def cap_speed(qdot, max_speed):
    """Lab 7 send_velocity: scale the whole vector so max_i |qdot_i| <= max_speed (keeps direction)."""
    qdot = np.asarray(qdot, dtype=float)
    m = float(np.max(np.abs(qdot))) if qdot.size else 0.0
    if m > max_speed > 0.0:
        return qdot * (max_speed / m)
    return qdot.copy()


def limit_change(prev, target, max_step):
    """Move from prev toward target by at most max_step per joint, scaling the whole change
    vector (so the change keeps its direction)."""
    delta = np.asarray(target, dtype=float) - np.asarray(prev, dtype=float)
    m = float(np.max(np.abs(delta))) if delta.size else 0.0
    if m > max_step:
        delta = delta * (max_step / m) if max_step > 0.0 else np.zeros_like(delta)
    return prev + delta


def point_jacobian(J_s, p):
    """3xn Jacobian of the point p (base_link) rigidly attached to the last link:
    pdot = v_s + w x p = J_v qdot - hat(p) J_w qdot."""
    return J_s[:3, :] - hat(p) @ J_s[3:, :]


class SafetyFilter:
    """Speed cap, acceleration cap, workspace box, joint limits, watchdog and stop latch.

    All numbers are the node's ROS parameters (see config/safety_filter.yaml).
    """

    def __init__(self, max_joint_speed=1.0, max_joint_accel=4.0, stop_decel=8.0,
                 watchdog_timeout=0.05, lookahead=0.1,
                 workspace_min=(-0.70, -0.70, 0.10), workspace_max=(0.90, 0.70, 0.90),
                 workspace_min_radius=0.25, workspace_enabled=True, workspace_damping=0.001,
                 joint_limits_enabled=True, joint_min=UR7E_JOINT_MIN, joint_max=UR7E_JOINT_MAX,
                 max_dt=0.1, twists=UR7E_TWISTS):
        self.max_joint_speed = float(max_joint_speed)
        self.max_joint_accel = float(max_joint_accel)
        self.stop_decel = float(stop_decel)
        self.watchdog_timeout = float(watchdog_timeout)
        self.lookahead = max(float(lookahead), 1e-3)  # must be > 0 (it divides)
        self.workspace_min = np.asarray(workspace_min, dtype=float).reshape(3)
        self.workspace_max = np.asarray(workspace_max, dtype=float).reshape(3)
        self.workspace_min_radius = float(workspace_min_radius)
        self.workspace_enabled = bool(workspace_enabled)
        self.workspace_damping = float(workspace_damping)
        self.joint_limits_enabled = bool(joint_limits_enabled)
        self.twists = np.asarray(twists, dtype=float)
        self.n = self.twists.shape[1]
        self.joint_min = np.asarray(joint_min, dtype=float).reshape(self.n)
        self.joint_max = np.asarray(joint_max, dtype=float).reshape(self.n)
        self.max_dt = float(max_dt)   # a long pause between ticks must not allow a big jump

        self._cmd = None              # last accepted command (n,)
        self._cmd_time = None         # time it arrived (s)
        self._latched = False
        self._out = np.zeros(self.n)  # last output (what the arm was told)
        # Diagnostics for the node / tests (from the latest step()).
        self.joint_limit_active = False
        self.workspace_active = False

    # ------------------------------------------------------------------ inputs
    def set_command(self, t, qdot):
        """Store a new controller command. Returns False (and ignores it) if it has the wrong
        length or contains NaN / inf, so a bad message can never reach the arm."""
        qdot = np.asarray(qdot, dtype=float).reshape(-1)
        if qdot.size != self.n or not np.all(np.isfinite(qdot)):
            return False
        self._cmd = qdot.copy()
        self._cmd_time = float(t)
        return True

    def latch(self):
        """Emergency stop: decelerate to zero and stay there until reset()."""
        self._latched = True
        self._cmd = None
        self._cmd_time = None

    def reset(self):
        """Release the latch. The old command is dropped, so the arm only moves again once the
        controller sends a fresh command."""
        self._latched = False
        self._cmd = None
        self._cmd_time = None

    @property
    def latched(self):
        return self._latched

    @property
    def last_output(self):
        return self._out.copy()

    # ------------------------------------------------------------------ main step
    def step(self, t, q, p_tcp, dt):
        """One filter tick.

        t:      now (s); q: joint angles (n,) in UR7E_JOINT_NAMES order, or None if joint
        states are missing / stale; p_tcp: grasp_tcp origin in base_link (3,), or None if TF
        can't answer; dt: time since the previous tick (s).
        Returns (qdot_out, status) with qdot_out always finite.
        """
        self.joint_limit_active = False
        self.workspace_active = False
        dt = float(np.clip(dt if np.isfinite(dt) else 0.0, 0.0, self.max_dt))

        if q is not None:
            q = np.asarray(q, dtype=float).reshape(-1)
            if q.size != self.n or not np.all(np.isfinite(q)):
                q = None
        if p_tcp is not None:
            p_tcp = np.asarray(p_tcp, dtype=float).reshape(-1)
            if p_tcp.size != 3 or not np.all(np.isfinite(p_tcp)):
                p_tcp = None

        # 0. No joint states: we know nothing about the arm, so command zeros right away.
        if q is None:
            self._out = np.zeros(self.n)
            return self._out.copy(), ('latched' if self._latched else 'no_joint_states')

        stopping = True
        if self._latched:
            target, status = np.zeros(self.n), 'latched'
        elif self._cmd is None or (t - self._cmd_time) > self.watchdog_timeout:
            target, status = np.zeros(self.n), 'watchdog'
        else:
            stopping = False
            status = 'ok'
            # 1. Speed cap (direction preserving).
            target = cap_speed(self._cmd, self.max_joint_speed)
            # 2. Workspace.
            if self.workspace_enabled:
                if p_tcp is None:
                    # Can't check the workspace without the tool position -> stop.
                    target = np.zeros(self.n)
                    self.workspace_active = True
                else:
                    target, self.workspace_active = self.workspace_filter(q, p_tcp, target)
                    # The least-squares correction can raise some joint speed: re-cap. Scaling by
                    # s < 1 keeps every wall a_k qdot <= c_k satisfied because c_k >= 0.
                    target = cap_speed(target, self.max_joint_speed)
            # 3. Joint limits.
            if self.joint_limits_enabled:
                limited = self.joint_limit_filter(q, target)
                self.joint_limit_active = not np.allclose(limited, target)
                if (self.joint_limit_active and self.workspace_enabled and p_tcp is not None
                        and self.workspace_violation(q, p_tcp, limited) > 1e-6):
                    limited = np.zeros(self.n)   # can't satisfy both -> stop
                    self.workspace_active = True
                target = limited
            if self.workspace_active:
                status = 'workspace'
                stopping = True

        # 4. Acceleration cap (firm stop decel while stopping, gentler ramp otherwise).
        a_max = self.stop_decel if stopping else self.max_joint_accel
        out = limit_change(self._out, target, a_max * dt)
        if not np.all(np.isfinite(out)):     # paranoia: never send NaN to the arm
            out = np.zeros(self.n)
        self._out = out
        return out.copy(), status

    # ------------------------------------------------------------------ workspace
    def walls(self, q, p):
        """Linear workspace walls at configuration q, tool point p: returns (A, c, outside)
        so that "predicted point stays inside" <=> A qdot <= c, and outside[k] says the tool
        is already beyond wall k (its c_k was clamped to 0)."""
        J_p = point_jacobian(spatial_jacobian(self.twists, q), p)
        normals, bounds = [], []
        for i in range(3):
            e = np.zeros(3)
            e[i] = 1.0
            normals.append(e)
            bounds.append(self.workspace_max[i])        #  p_i <= max_i
            normals.append(-e)
            bounds.append(-self.workspace_min[i])       # -p_i <= -min_i
        if self.workspace_min_radius > 0.0:
            rho = float(np.hypot(p[0], p[1]))
            e_r = np.array([p[0], p[1], 0.0]) / rho if rho > 1e-6 else np.array([1.0, 0.0, 0.0])
            normals.append(-e_r)                        # -e_r . p <= -r_min
            bounds.append(-self.workspace_min_radius)
        N = np.array(normals)
        b = np.array(bounds)
        margin = b - N @ p                               # >= 0 inside, < 0 outside
        A = N @ J_p                                      # row k: n_k^T J_p
        c = np.maximum(margin, 0.0) / self.lookahead
        return A, c, margin < 0.0

    def workspace_violation(self, q, p, qdot):
        """Largest amount (m/s of point velocity) by which qdot breaks a wall (<= 0: fine)."""
        A, c, _ = self.walls(q, p)
        return float(np.max(A @ qdot - c))

    def workspace_filter(self, q, p, qdot, iterations=6, tol=1e-6):
        """Return (qdot_safe, active). See the module docstring for the math."""
        A, c, outside = self.walls(q, p)
        qdot = np.asarray(qdot, dtype=float)
        # Already outside a wall: only a command that moves back in through it may continue.
        if np.any(outside) and np.any(A[outside] @ qdot >= 0.0):
            return np.zeros(self.n), True
        if np.all(A @ qdot <= c + tol):
            return qdot.copy(), False                   # predicted point stays inside
        # Active-set least squares: smallest dq putting the command on the broken walls.
        active = np.zeros(len(c), dtype=bool)
        out = qdot.copy()
        for _ in range(iterations):
            broken = A @ out > c + tol
            if not np.any(broken):
                return out, True
            active |= broken
            A_S = A[active]
            dq = dls_inverse(A_S, self.workspace_damping) @ (c[active] - A_S @ qdot)
            out = qdot + dq
        if np.all(A @ out <= c + 1e-4):                 # tiny leftover from the damping is fine
            return out, True
        return np.zeros(self.n), True                   # no fix found: stop (0 meets every wall)

    # ------------------------------------------------------------------ joint limits
    def joint_limit_filter(self, q, qdot):
        """Velocity damper: a joint may move toward its limit at most (limit - q) / lookahead,
        so it slows down approaching the limit and can't go past it; past the limit that bound
        is 0 (blocked), while moving back away from the limit is always allowed."""
        upper = np.maximum(self.joint_max - q, 0.0) / self.lookahead
        lower = -np.maximum(q - self.joint_min, 0.0) / self.lookahead
        return np.clip(qdot, lower, upper)
