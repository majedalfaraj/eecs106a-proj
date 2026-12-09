"""Docking a caught rocket (lab Dec 9): 'd' + Enter in main while it HOLDS the rocket.

Pure logic (no ROS; main sends what it returns through the same DLS + joint-ramp path as catching, so the
C306A3 limits hold here too). Phases:
  to_dock    joint-space quintic move to the saved 'dock' pose (pose save dock: rocket upright over the
             target, bottom ~10 cm above it), q_dot = q_dot_ref + kq (q_ref - q); the joint that moves most
             averages joint_speed rad/s (peak 1.875x).
  down_fast  straight down (x, y and orientation held at the dock pose) at fast_speed to z_slow.
  down_slow  straight down at slow_speed until a force bump (|F - F_0| > force_bump N, F_0 = mean force over the
             first force_window s of this phase; UR7e built-in F/T sensor) or z_stop (hard floor).
  settle     hold still settle_time s.
  open       ask main to open the jaws, wait open_wait s.
  lift       straight up lift_dist at lift_speed.
  to_start   joint-space move back to the saved 'start' pose (if there is one).
  done
Heights: with a saved 'dock_touch' pose (rocket bottom just touching): z_slow = z_touch + slow_above,
z_stop = z_touch - press_max. Without it: z_slow = z_dock - fast_dist, z_stop = z_dock - max_down_no_touch, and
without force data the descent stops at z_dock - expected_drop (the bottom ~10 cm above the surface when saved).
"""
import math
from dataclasses import dataclass

import numpy as np

from .kinematics import UR7E_TWISTS, log_so3
from .kin_func_skeleton import forward_kinematics

# wrist_3_link at q = 0 and grasp_tcp 0.14 m along its z (lab 5): FK matches the lab TF to ~3 mm (Dec 9 start pose
# [0.173, 0.415, 0.66] vs 0.173, 0.412, 0.661). Only height DIFFERENCES between two saved poses are used.
G_W3_HOME = np.eye(4)
G_W3_HOME[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]).T
G_W3_HOME[:3, 3] = [0.8172, 0.2329, 0.0628]
G_TCP = np.eye(4)
G_TCP[2, 3] = 0.14


def tcp_z(q):
    return float((forward_kinematics(UR7E_TWISTS, np.asarray(q, float)) @ G_W3_HOME @ G_TCP)[2, 3])


@dataclass
class DockParams:
    joint_speed: float = 0.35        # rad/s, average speed of the joint that moves most (as `pose go`)
    min_move_time: float = 2.0       # s
    kq: float = 2.0                  # 1/s, joint tracking gain
    kp: float = 3.0                  # 1/s, Cartesian position gain while going down / up
    kr: float = 2.0                  # 1/s, orientation hold gain
    fast_speed: float = 0.05         # m/s
    slow_speed: float = 0.02         # m/s
    fast_dist: float = 0.05          # m of fast descent below the dock pose (no dock_touch)
    slow_above: float = 0.04         # m above the touch height where the slow descent starts (dock_touch)
    press_max: float = 0.015         # m below the touch height the descent may go at most (dock_touch)
    max_down_no_touch: float = 0.16  # m below the dock pose, hard floor (no dock_touch, force data)
    expected_drop: float = 0.10      # m below the dock pose where the bottom should touch (no dock_touch, no force)
    force_bump: float = 4.0          # N
    force_window: float = 0.3        # s
    settle_time: float = 0.2         # s
    open_wait: float = 0.8           # s
    lift_dist: float = 0.10          # m
    lift_speed: float = 0.05         # m/s
    joint_tol_deg: float = 0.7
    joint_timeout: float = 3.0       # s past the planned move time


def quintic(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def quintic_rate(s):
    if s <= 0.0 or s >= 1.0:
        return 0.0
    return 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


class JointMove:
    def __init__(self, t0, q0, q1, p):
        self.t0, self.q0, self.q1 = float(t0), np.asarray(q0, float), np.asarray(q1, float)
        dq = float(np.max(np.abs(self.q1 - self.q0)))
        self.T = max(p.min_move_time, dq / max(p.joint_speed, 1e-3))
        self.p = p

    def cmd(self, t, q):
        s = (t - self.t0) / self.T
        q_ref = self.q0 + quintic(s) * (self.q1 - self.q0)
        qd_ref = quintic_rate(s) / self.T * (self.q1 - self.q0)
        return qd_ref + self.p.kq * (q_ref - np.asarray(q, float))

    def done(self, t, q):
        close = float(np.max(np.abs(self.q1 - np.asarray(q, float)))) < math.radians(self.p.joint_tol_deg)
        return (t - self.t0 >= self.T and close) or t - self.t0 >= self.T + self.p.joint_timeout


class Docker:
    def __init__(self, q_dock, q_start=None, q_touch=None, params=None):
        """q_touch: joints of the saved 'dock_touch' pose (rocket bottom just touching) or None."""
        self.p = params or DockParams()
        self.q_dock = np.asarray(q_dock, float)
        self.q_start = None if q_start is None else np.asarray(q_start, float)
        self.touch_drop = None if q_touch is None else tcp_z(self.q_dock) - tcp_z(q_touch)
        self.z_touch = None
        self.phase = None
        self.t_phase = 0.0
        self.move = None
        self.hold = None            # (p, R) held while going down / up
        self.f0 = []                # force samples for the baseline
        self.contact = None         # why the descent stopped
        self.logs = []

    # -------------------------------------------------------------- helpers
    def _go(self, t, phase, why=''):
        self.logs.append(f'[dock] {self.phase or "start"} -> {phase}' + (f': {why}' if why else ''))
        self.phase, self.t_phase = phase, float(t)

    def _cart(self, arm, vz):
        p_h, R_h = self.hold
        p = arm['p']
        v = np.array([self.p.kp * (p_h[0] - p[0]), self.p.kp * (p_h[1] - p[1]), vz])
        w = self.p.kr * log_so3(R_h @ arm['R'].T)
        return 'cart', (v, w)

    def heights(self, z_dock):
        if self.z_touch is not None:
            return self.z_touch + self.p.slow_above, self.z_touch - self.p.press_max
        return z_dock - self.p.fast_dist, z_dock - self.p.max_down_no_touch

    # -------------------------------------------------------------- one tick
    def tick(self, t, arm, force=None):
        """arm = dict(p, R, q); force = latest (3,) force in N or None (no sensor data).
        Returns (mode, cmd, events): mode 'joint' -> cmd = q_dot (6,), 'cart' -> cmd = (v, w) of grasp_tcp in
        base_link, 'stop' -> cmd None; events: list of 'open' / 'done'."""
        ev = []
        q = arm['q']
        if self.phase is None:
            self.move = JointMove(t, q, self.q_dock, self.p)
            self._go(t, 'to_dock', f'{self.move.T:.1f} s joint move to the dock pose')
        if self.phase == 'to_dock':
            if self.move.done(t, q):
                self.hold = (arm['p'].copy(), arm['R'].copy())
                if self.touch_drop is not None:
                    self.z_touch = arm['p'][2] - self.touch_drop
                self.z_slow, self.z_stop = self.heights(arm['p'][2])
                if force is None:
                    self.logs.append('[dock] no force data: stopping on height only')
                    if self.z_touch is None:
                        self.z_stop = max(self.z_stop, arm['p'][2] - self.p.expected_drop)
                self._go(t, 'down_fast', f'slow from z {self.z_slow:.3f}, floor z {self.z_stop:.3f}')
            else:
                return 'joint', self.move.cmd(t, q), ev
        if self.phase == 'down_fast':
            if arm['p'][2] <= self.z_slow:
                self.f0 = []
                self._go(t, 'down_slow')
            else:
                return self._cart(arm, -self.p.fast_speed) + (ev,)
        if self.phase == 'down_slow':
            if force is not None:
                f = np.asarray(force, float)
                if t - self.t_phase <= self.p.force_window or not self.f0:
                    self.f0.append(f)
                else:
                    bump = float(np.linalg.norm(f - np.mean(self.f0, axis=0)))
                    if bump > self.p.force_bump:
                        self.contact = f'force bump {bump:.1f} N'
            if self.contact is None and arm['p'][2] <= self.z_stop:
                self.contact = f'reached the floor height z {self.z_stop:.3f}'
            if self.contact is not None:
                self.hold = (arm['p'].copy(), self.hold[1])
                self._go(t, 'settle', f'touched down ({self.contact})')
            else:
                return self._cart(arm, -self.p.slow_speed) + (ev,)
        if self.phase == 'settle':
            if t - self.t_phase >= self.p.settle_time:
                ev.append('open')
                self._go(t, 'open')
            return 'stop', None, ev
        if self.phase == 'open':
            if t - self.t_phase >= self.p.open_wait:
                self.z_lift = arm['p'][2] + self.p.lift_dist
                self._go(t, 'lift')
            else:
                return 'stop', None, ev
        if self.phase == 'lift':
            if arm['p'][2] >= self.z_lift - 0.005:
                if self.q_start is not None:
                    self.move = JointMove(t, q, self.q_start, self.p)
                    self._go(t, 'to_start', f'{self.move.T:.1f} s back to the start pose')
                else:
                    self._go(t, 'done')
            else:
                return self._cart(arm, self.p.lift_speed) + (ev,)
        if self.phase == 'to_start':
            if self.move.done(t, q):
                self._go(t, 'done')
            else:
                return 'joint', self.move.cmd(t, q), ev
        if self.phase == 'done':
            ev.append('done')
        return 'stop', None, ev
