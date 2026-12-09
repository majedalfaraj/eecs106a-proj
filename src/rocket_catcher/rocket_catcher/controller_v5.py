"""Velocity controller for main v5 (pure Python + numpy, no ROS).

Control law (target-velocity feedforward + proportional feedback, lab 7 structure without D):
        v = v_ff + Kp e + Ki integral(e),        e = p_ref - p_tcp
        w = w_ff + Kr log(R_ref R_tcp^T)         (spatial rotation error, axis-angle)
  * Kp = 1 / (2 theta) = 3.3 1/s for the measured command delay theta ~ 0.15 s (SIMC rule, Skogestad 2003,
    J. Process Control 13: Kc = tau / (K (tau_c + theta)) with tau_c = theta for an integrating process).
    A starting value: raise it only while the recorded error keeps shrinking without oscillation.
  * Kd = 0: the reference moves in steps at every detection, and differentiating it kicked the arm
    (Dec 4). Damping comes from the plant (the UR's own joint velocity loop).
  * Ki = 0 by default. If turned on: tau_I = 8 theta (SIMC), and conditional integration (no
    integration while the command is saturated). It removes steady following error, but NOT a camera
    calibration bias (it drives the measured error to zero, not the physical one).
  * Limits: |v| <= v_max, |dv/dt| <= a_max (applied to the command, so a jump in the estimate never jumps
    the arm), |w| <= w_max, |dw/dt| <= alpha_max (lab Dec 8: without the last one the wrist command stepped
    from 0 to w_max in one tick when tracking started).
  * No division by the robot's reported speed scaling (it includes the robot's own safety slow-downs);
    the go check refuses to start a catch while the scaling is low instead.
Joint speeds: damped least squares (Nakamura & Hanafusa 1986; Chiaverini 1997, IEEE TRA 13(3)):
        qdot = J^T (J J^T + lambda^2 I)^-1 V_s,  lambda^2 = (1 - (s_min / eps)^2) lambda_max^2 when s_min < eps
with J the lab spatial Jacobian of wrist_3_link and V_s = [v - w x p_tcp; w] the spatial twist.
"""

import numpy as np

from .kinematics import log_so3


def clip_norm(v, limit):
    n = float(np.linalg.norm(v))
    if limit is None or n <= limit or n == 0.0:
        return v
    return v * (limit / n)


class CartesianController:
    def __init__(self, kp=3.3, kr=2.0, ki=0.0, tau_i=1.2, v_max=0.35, a_max=1.0, w_max=0.5, alpha_max=1.5, out_tau=0.05):
        self.kp, self.kr, self.ki, self.tau_i = float(kp), float(kr), float(ki), float(tau_i)
        self.v_max, self.a_max, self.w_max = float(v_max), float(a_max), float(w_max)
        self.alpha_max = float(alpha_max)
        self.out_tau = float(out_tau)
        self.reset()

    def reset(self, v_now=None):
        self.v_prev = np.zeros(3) if v_now is None else np.asarray(v_now, dtype=float).copy()
        self.w_prev = np.zeros(3)
        self.v_out = self.v_prev.copy()
        self.w_out = np.zeros(3)
        self.integral = np.zeros(3)
        self.saturated = False

    def step(self, dt, p_ref, v_ff, R_ref, p_tcp, R_tcp, v_cap=None, kp_scale=1.0, w_ff=(0.0, 0.0, 0.0),
             deadband=0.0, smooth=True):
        """Returns (v, w, e): linear / angular velocity command (base_link) and the position error.
        w_ff: angular velocity of the reference orientation (feedforward, e.g. during a pose blend)."""
        e = np.asarray(p_ref, dtype=float) - np.asarray(p_tcp, dtype=float)
        en = float(np.linalg.norm(e))
        e_fb = e * max(0.0, 1.0 - deadband / en) if (deadband > 0.0 and en > 0.0) else e
        v = np.asarray(v_ff, dtype=float) + kp_scale * self.kp * e_fb
        if self.ki > 0.0:
            v = v + self.ki * self.integral
        cap = self.v_max if v_cap is None else min(self.v_max, float(v_cap))
        v_c = clip_norm(v, cap)
        dv = clip_norm(v_c - self.v_prev, self.a_max * max(dt, 0.0))
        v_out = self.v_prev + dv
        self.saturated = (np.linalg.norm(v_c - v) > 1e-9) or (np.linalg.norm(dv - (v_c - self.v_prev)) > 1e-9)
        if self.ki > 0.0 and not self.saturated:           # conditional integration
            self.integral = self.integral + e * dt
        self.v_prev = v_out
        R_err = np.asarray(R_ref, dtype=float) @ np.asarray(R_tcp, dtype=float).T
        w_c = clip_norm(np.asarray(w_ff, dtype=float) + self.kr * log_so3(R_err), self.w_max)
        w = self.w_prev + clip_norm(w_c - self.w_prev, self.alpha_max * max(dt, 0.0))
        self.w_prev = w
        # output low-pass (lab Dec 8, 10:45 PM: the joints ground / clicked while hovering: the UR reaches each new
        # speed command within ~1 ms (speedj, 40 rad/s^2), so per-tick changes of the command are audible)
        # (off while moving in: the 0.05 s lag would make the close check skip more often)
        b = 1.0 - np.exp(-max(dt, 0.0) / self.out_tau) if (self.out_tau > 0 and smooth) else 1.0
        self.v_out = self.v_out + b * (v_out - self.v_out)
        self.w_out = self.w_out + b * (w - self.w_out)
        return self.v_out.copy(), self.w_out.copy(), e


def spatial_twist_at(v, w, p):
    """Spatial twist [v_s; w] of a body whose point p moves at v while turning at w: v_s = v - w x p."""
    return np.concatenate([np.asarray(v, dtype=float) - np.cross(w, p), np.asarray(w, dtype=float)])


def dls_joint_velocities(J, V, eps=0.04, lambda_max=0.05):
    """Damped least squares qdot for a 6x6 Jacobian (damping only near a singularity)."""
    s = np.linalg.svd(J, compute_uv=False)
    s_min = float(s[-1])
    lam2 = 0.0 if s_min >= eps else (1.0 - (s_min / eps) ** 2) * lambda_max ** 2
    return J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(J.shape[0]), V), s_min


def cap_joint_speeds(qdot, max_speed):
    m = float(np.max(np.abs(qdot))) if len(qdot) else 0.0
    if m > max_speed > 0:
        return qdot * (max_speed / m)
    return qdot


JOINT_NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')
# rad, UR7e (= UR5e arm): +-360 deg on every joint, elbow +-180 deg (ur_description joint_limits.yaml: the
# elbow cannot turn further without hitting the arm). The lab's safety configuration may be tighter.
JOINT_LIMITS = (2 * np.pi, 2 * np.pi, np.pi, 2 * np.pi, 2 * np.pi, 2 * np.pi)


def joint_guard(q, qdot, s_min, margin=np.radians(10.0), horizon=0.2, s_stop=0.02, limits=JOINT_LIMITS):
    """'' if the command is safe to send, else why not (the caller stops the arm).

    Stops (a) when a joint would come within `margin` of its limit within `horizon` s while moving towards it,
    and (b) near a singularity (smallest singular value of the Jacobian below s_stop; DLS damping starts at
    eps = 0.04), where small tcp motions need large joint motions (Dec 8: from a camera-down start the wrist
    flipped and the arm stopped at a joint limit)."""
    q, qdot = np.asarray(q, dtype=float), np.asarray(qdot, dtype=float)
    for i, (qi, wi, lim) in enumerate(zip(q, qdot, limits)):
        q_next = qi + wi * horizon
        if abs(q_next) > lim - margin and abs(q_next) > abs(qi):
            return (f'{JOINT_NAMES[i]} joint at {np.degrees(qi):.0f} deg, moving towards its limit '
                    f'(+-{np.degrees(lim):.0f} deg)')
    if s_min < s_stop:
        return (f'near a singularity (smallest Jacobian singular value {s_min:.3f}): joints '
                + ' '.join(f'{np.degrees(x):.0f}' for x in q) + ' deg')
    return ''


def joint_text(q, s_min, limits=JOINT_LIMITS):
    """Status text: the joint closest to its limit and the singularity measure."""
    q = np.asarray(q, dtype=float)
    room = [lim - abs(x) for x, lim in zip(q, limits)]
    i = int(np.argmin(room))
    return f'closest joint {JOINT_NAMES[i]} {np.degrees(q[i]):.0f} deg ({np.degrees(room[i]):.0f} to limit), s_min {s_min:.2f}'
