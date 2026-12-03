"""Workspace PID + feedforward controller (pure Python, no ROS).

This is Lab 7's `workspace_controller` / `control_step` (visual_servoing/main.py) turned
into a small class that a 100 Hz timer can call once per tick.

Math (all in base_link, twists ordered [v; w], spatial convention v_s = pdot - w x p):

  1. Configuration error as a twist (Lab 7 `find_error`):
         eta = vee( log( g_d g^-1 ) )
     g_d g^-1 is the rigid motion that carries the current grasp_tcp pose g onto the
     desired pose g_d, written in the spatial frame. Its log is the spatial twist that,
     held for 1 s, does exactly that motion. So eta is a "velocity that fixes the error
     in one second", which is why a proportional gain on it has units of 1/s.

  2. Spatial velocity command (PID + feedforward):
         V_s = V_ff + Kp eta + Kd d(eta)/dt + Ki nu
         nu  <- alpha nu + eta dt          (leaky integral, as in Lab 7)
     V_ff is the reference's own spatial velocity (from GripperReference.twist_ff). With a
     good V_ff the feedback terms only need to remove small residual errors; with V_ff = 0
     the arm must lag behind a moving target to create the error that drives it
     (Lab 7 section 3.4.2).
     Translational and rotational rows get separate gains (the first three entries of eta
     are metres, the last three radians, so one number cannot suit both).

  3. Joint velocities from the spatial Jacobian (resolved-rate / least squares):
         qdot = J_s^T (J_s J_s^T + lambda^2 I)^-1 V_s
     J_s(q) = [xi_1, Ad_{e^{xi_1 q_1}} xi_2, ...] maps qdot to the spatial velocity of any
     frame rigidly attached to the last link, so it works for grasp_tcp directly.
     The damped least-squares inverse solves min |J_s qdot - V_s|^2 + lambda^2 |qdot|^2:
     away from singularities it equals pinv(J_s) (lambda is tiny next to J's singular
     values), and near a singularity each singular value sigma is inverted as
     sigma / (sigma^2 + lambda^2) <= 1 / (2 lambda) instead of 1 / sigma, so qdot stays
     bounded where Lab 7's plain pinv would blow up.

Changes from Lab 7 (see tracking_controller.py for the node-level ones):
  * separate lin/ang gains, retuned for a 100 Hz loop and a camera-driven reference
    (see the DEFAULT_GAINS comment below for how they relate to Lab 7's numbers);
  * derivative of eta is low-pass filtered (eta now inherits camera noise through g_d);
  * the derivative is skipped on the first tick after reset() (no derivative kick), the
    same reason Lab 7 initialised eta_prev = find_error(...) before its loop;
  * anti-windup: |Ki nu| is clamped (lin and ang separately) and nu is back-computed so
    it cannot keep growing behind the clamp;
  * no speed clamping (the safety_filter node does that); the unclamped joint speed is
    reported in `info` for logging.
"""
import numpy as np

from catcher_kinematics import (
    UR7E_TWISTS, dls_inverse, inverse_se3, log_se3, spatial_jacobian,
)

# How these starting values relate to Lab 7 (Kp = 7, Kd = 2 * 0.1 = 0.2 s, Ki = 1 / 0.1 = 10,
# alpha = 0.8, with nominal_dt = 0.1 s i.e. 10 Hz, one gain for all 6 rows, tracking an AR tag
# or a clean scripted trajectory):
#
# * Kp (1/s): Kp is the inverse of the closed-loop time constant when the arm follows qdot
#   exactly (eta' = -Kp eta). Lab 7's 7 /s (tau ~ 0.14 s) is fine for a crisp, slow target,
#   but here g_d is built from camera estimates: every millimetre of reference noise becomes
#   Kp mm/s of commanded velocity, and the ~80 ms camera + control latency eats phase margin
#   (margin ~ 90 deg - Kp * latency, i.e. 58 deg at Kp = 7 vs 76 deg at Kp = 3). Since the
#   feedforward now carries most of the motion, feedback only fixes residuals, so we use
#   Kp_lin = 3 /s (tau ~ 0.33 s) and a softer Kp_ang = 2 /s for the wrist (rotation errors
#   come from the noisier rocket-axis estimate, and fast wrist motion shakes the camera).
# * Kd (s): Lab 7's Kd / Kp = 0.2 / 7 ~ 0.03 s. At 100 Hz a raw difference quotient on a noisy
#   eta is ~10x noisier than at 10 Hz, so we keep Kd small (Kd/Kp ~ 0.017 s lin, 0.01 s ang)
#   and low-pass it (d_filter_tau = 0.03 s). It mostly damps the step when a new mode starts.
# * Ki (1/s^2) and alpha: alpha is applied once per tick, so the integral's memory is
#   tau_leak = -dt / ln(alpha): Lab 7: 0.1 / -ln(0.8) ~ 0.45 s; here 0.01 / -ln(0.98) ~ 0.5 s,
#   i.e. alpha 0.98 at 100 Hz keeps the same ~0.5 s memory as Lab 7's 0.8 at 10 Hz.
#   For a constant error nu settles at eta dt / (1 - alpha) ~ 0.5 s * eta, so the integral acts
#   like an extra proportional gain of Ki * 0.5 s: Lab 7's Ki = 10 added ~5 /s (almost doubling
#   Kp, which made its loop jumpy), ours adds 0.15 /s (lin) and 0.1 /s (ang). It is only meant
#   to trim slow biases (joint-velocity tracking error, gravity sag of the wrist), and its
#   output is clamped to i_limit (0.05 m/s, 0.1 rad/s) so it can never dominate.
# * dls_lambda (same units as J's singular values, ~m): 0.02 is tiny next to the UR7e's typical
#   singular values (0.2 - 2) so it changes nothing in normal poses, but caps the gain
#   1 / sigma at 1 / (2 lambda) = 25 near a singularity.
DEFAULT_GAINS = dict(
    Kp_lin=3.0,         # 1/s, starting value
    Kp_ang=2.0,         # 1/s, starting value
    Ki_lin=0.3,         # 1/s^2, starting value
    Ki_ang=0.2,         # 1/s^2, starting value
    Kd_lin=0.05,        # s, starting value
    Kd_ang=0.02,        # s, starting value
    alpha=0.98,         # per-tick integral leak (at 100 Hz), starting value
    dls_lambda=0.02,    # DLS damping, starting value
    d_filter_tau=0.03,  # s, derivative low-pass time constant, starting value
    i_limit_lin=0.05,   # m/s, max |Ki nu| translational, starting value
    i_limit_ang=0.1,    # rad/s, max |Ki nu| rotational, starting value
)


def pose_error_twist(g_d, g):
    """Spatial error twist eta = vee(log(g_d g^-1)) (Lab 7 find_error)."""
    return log_se3(np.asarray(g_d, dtype=float) @ inverse_se3(g))


def _split_gain(lin, ang):
    """Scalar lin/ang gains -> 6-vector [lin, lin, lin, ang, ang, ang]."""
    return np.array([lin] * 3 + [ang] * 3, dtype=float)


def _clamp_norm(x, limit):
    """Scale vector x down so |x| <= limit (limit <= 0 means 'clamp to zero')."""
    n = np.linalg.norm(x)
    if n <= limit:
        return x
    if limit <= 0.0 or n == 0.0:
        return np.zeros_like(x)
    return x * (limit / n)


class WorkspacePID:
    """Lab 7 workspace PID + feedforward with lin/ang gains, filtered D and anti-windup.

    Usage (one call per control tick):
        pid = WorkspacePID()
        pid.reset()                                   # on mode change / reference re-activation
        qdot, info = pid.step(g_d, V_ff, g, q, dt)

    Internal state: nu (leaky integral of eta), eta_prev (for the derivative) and the
    filtered derivative. reset() clears all three.
    """

    def __init__(self, twists=UR7E_TWISTS, **gains):
        self.twists = np.asarray(twists, dtype=float)
        self.set_gains(**{**DEFAULT_GAINS, **gains})
        self.reset()

    def set_gains(self, **gains):
        """Update any subset of DEFAULT_GAINS' keys (live tuning from ROS parameters)."""
        for k, v in gains.items():
            if k not in DEFAULT_GAINS:
                raise KeyError(f'unknown gain {k!r}')
            setattr(self, k, float(v))
        self.Kp = _split_gain(self.Kp_lin, self.Kp_ang)
        self.Ki = _split_gain(self.Ki_lin, self.Ki_ang)
        self.Kd = _split_gain(self.Kd_lin, self.Kd_ang)

    def reset(self):
        """Zero the integral and forget the previous error so the next step has no D term."""
        self.nu = np.zeros(6)
        self.eta_prev = None
        self.d_filt = np.zeros(6)

    def _integral_term(self):
        """Ki nu with |lin| <= i_limit_lin and |ang| <= i_limit_ang (anti-windup).

        When the clamp is active nu is rescaled to match (back-calculation), so the
        integral state can never wind up beyond what the clamp lets through.
        """
        I = self.Ki * self.nu
        for sl, lim, ki in ((slice(0, 3), self.i_limit_lin, self.Ki_lin),
                            (slice(3, 6), self.i_limit_ang, self.Ki_ang)):
            if np.linalg.norm(I[sl]) > lim:
                clamped = _clamp_norm(I[sl], lim)
                I[sl] = clamped
                self.nu[sl] = clamped / ki if ki > 0.0 else 0.0
        return I

    def step(self, g_d, V_ff, g, q, dt):
        """One control tick.

        g_d  : 4x4 desired grasp_tcp pose in base_link
        V_ff : 6-vector feedforward spatial twist [v_s; w] (zeros for none)
        g    : 4x4 current grasp_tcp pose in base_link (from TF)
        q    : 6 joint angles, UR7E_JOINT_NAMES order
        dt   : seconds since the previous tick (<= 0: no derivative, no integral update)

        Returns (qdot, info). qdot is NOT speed-limited. info holds eta, V_s, the separate
        P / I / D / FF terms, error norms and the unclamped joint-speed norms for logging.
        """
        V_ff = np.zeros(6) if V_ff is None else np.asarray(V_ff, dtype=float).reshape(6)
        eta = pose_error_twist(g_d, g)

        # Derivative: first-order low-pass of the difference quotient,
        #   d_filt <- d_filt + dt / (tau + dt) * ((eta - eta_prev) / dt - d_filt).
        # Skipped on the first tick after reset (eta_prev unknown -> no derivative kick).
        if self.eta_prev is not None and dt > 0.0:
            d_raw = (eta - self.eta_prev) / dt
            a = dt / (self.d_filter_tau + dt) if self.d_filter_tau > 0.0 else 1.0
            self.d_filt = self.d_filt + a * (d_raw - self.d_filt)
        self.eta_prev = eta

        P = self.Kp * eta
        D = self.Kd * self.d_filt
        I = self._integral_term()          # uses nu from previous ticks, like Lab 7
        V_s = V_ff + P + I + D

        # Leaky integral update (Lab 7: nu = alpha nu + eta dt).
        if dt > 0.0:
            self.nu = self.alpha * self.nu + eta * dt

        J = spatial_jacobian(self.twists, q)
        qdot = dls_inverse(J, self.dls_lambda) @ V_s

        info = {
            'eta': eta,
            'V_s': V_s,
            'terms': {'P': P, 'I': I, 'D': D, 'FF': V_ff},
            'nu': self.nu.copy(),
            'eta_lin_norm': float(np.linalg.norm(eta[:3])),
            'eta_ang_norm': float(np.linalg.norm(eta[3:])),
            'qdot_norm': float(np.linalg.norm(qdot)),          # unclamped, for logging
            'qdot_max_abs': float(np.max(np.abs(qdot))),       # unclamped, for logging
            'sigma_min': float(np.linalg.svd(J, compute_uv=False)[-1]),
        }
        return qdot, info
