"""State machine for main v5 (pure Python, no ROS).

    SEARCH --locked--> TRACK --go--> APPROACH --close check passes--> CLOSE --t_c + follow--> VERIFY
      ^                 ^  |            |  (toggle not sent yet)        (toggle sent)          |
      |   lost > hold   |  |            +--skipped / stale / no camera--> TRACK (backs off)    |
      +-----------------+  |                                                                   |
                           +<-- RELEASE (jaws open) <-- missed / slip / operator 'r' ----------+
    VERIFY: held -> BRAKE -> HOLD;  missed or unverified -> RELEASE (opens, tracks again: automatic retry)
    CLOSE / VERIFY / RELEASE with the jaws in an unexpected state (toggle failed) -> INSPECT
    INSPECT: the arm brakes to a stop and waits: 'r' opens the jaws and tracks again, 'h' = it is holding.
    STOP from any state ('x').

Recovery depends on whether the toggle was sent (review 2, point 2): before it (TRACK, APPROACH) stale or
uncertain vision only ever leads back to hovering; after it, anything unclear stops the arm and asks the
operator. A rocket that is simply not visible after the close is 'unverified', never 'held'.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .fsm import JawRegion, held_axis_tcp

SEARCH, TRACK, APPROACH, CLOSE, VERIFY, BRAKE, HOLD, INSPECT, RELEASE, STOP = STATES = (
    'SEARCH', 'TRACK', 'APPROACH', 'CLOSE', 'VERIFY', 'BRAKE', 'HOLD', 'INSPECT', 'RELEASE', 'STOP')
CMD_STOP, CMD_RELEASE, CMD_HELD = 'stop', 'release', 'held'
ALIASES = {'x': CMD_STOP, 'q': CMD_STOP, 'stop': CMD_STOP, 'r': CMD_RELEASE, 'release': CMD_RELEASE,
           'h': CMD_HELD, 'held': CMD_HELD, 'hold': CMD_HELD}


def parse_command(text):
    return ALIASES.get(str(text).strip().lower())


@dataclass
class FsmV5Params:
    stale_age: float = 0.25        # s, newest usable point older than this = stale (outside the blind zone)
    blind_max: float = 1.0         # s with no usable point from either camera: approach given up even before
                                   # close_late (the normal blind end of a move-in is ~0.4-0.7 s)
    lost_hold: float = 1.5         # s without the wrist seeing the rocket in TRACK before going home
    contact_time: float = 0.35     # s, toggle -> pads touch (same as CloseParams.contact_time)
    follow_time: float = 0.25      # s the jaws keep following after contact before checking the grasp
    release_timeout: float = 3.0   # s for the jaws to open in RELEASE before INSPECT


@dataclass
class FsmV5Inputs:
    locked: bool = False
    age_wrist: float = float('inf')
    age_any: float = float('inf')
    go_ok: bool = False
    go_reason: str = ''
    close_window: bool = False     # time to contact <= t_c
    close_ok: bool = False
    close_reason: str = ''
    close_late: bool = False       # past the planned arrival + close_wait
    blind_expected: bool = False   # inside the distance where the wrist camera cannot measure
    gripper: str = 'open'
    verify_result: Optional[str] = None
    verify_reason: str = ''
    slipped: bool = False
    brake_done: bool = False
    commands: List[str] = field(default_factory=list)


class CatcherFsmV5:
    def __init__(self, params=None):
        self.p = params or FsmV5Params()
        self.state = SEARCH
        self.t_entry = 0.0
        self.t = 0.0
        self.stats = dict(approaches=0, closes=0, skipped=0, aborted=0, held=0, missed=0, unverified=0)
        self.skip_reasons = {}

    def time_in_state(self):
        return self.t - self.t_entry

    def stats_text(self):
        s = self.stats
        skip = ', '.join(f'{k} {v}' for k, v in sorted(self.skip_reasons.items())) or 'none'
        return (f'approaches {s["approaches"]}, closes {s["closes"]} (held {s["held"]}, missed {s["missed"]}, '
                f'unverified {s["unverified"]}), skipped closes {s["skipped"]} ({skip}), aborted {s["aborted"]}')

    def _go(self, dst, reason, actions):
        actions.append(('transition', self.state, dst, reason))
        self.state = dst
        self.t_entry = self.t

    def step(self, t, inp):
        self.t = float(t)
        actions = []
        cmds = [c for c in (parse_command(x) for x in inp.commands) if c]
        if CMD_STOP in cmds and self.state != STOP:
            self._go(STOP, 'operator stop', actions)
            return actions
        s = self.state
        gr = inp.gripper
        if s == SEARCH:
            if inp.locked and inp.age_wrist < self.p.stale_age:
                self._go(TRACK, 'rocket locked', actions)
        elif s == TRACK:
            if inp.age_wrist > self.p.lost_hold:
                self._go(SEARCH, f'rocket not seen for {inp.age_wrist:.1f} s: going home', actions)
            elif inp.go_ok:
                self.stats['approaches'] += 1
                self._go(APPROACH, f'go: {inp.go_reason}', actions)
        elif s == APPROACH:
            if inp.close_window and inp.close_ok:
                self.stats['closes'] += 1
                self._go(CLOSE, f'close: {inp.close_reason}', actions)
                actions.append(('gripper', 'close'))
            elif inp.close_late:
                self.stats['skipped'] += 1
                for name in (inp.close_reason.split('FAIL ')[-1].split(',') if 'FAIL' in inp.close_reason else ['?']):
                    self.skip_reasons[name] = self.skip_reasons.get(name, 0) + 1
                self._go(TRACK, f'close skipped (no toggle sent): {inp.close_reason}', actions)
            elif inp.age_any > self.p.blind_max:
                self.stats['aborted'] += 1
                self._go(TRACK, f'no usable point from either camera for {inp.age_any:.2f} s', actions)
            # (no abort on a merely stale estimate any more: lab Dec 8 it backed out of 6 go's within 0.3 s on
            # 0.25 s detection gaps, and the reversals ended in a protective stop. Once it goes it commits:
            # it keeps going on the prediction and the close check decides at the end)
        elif s == CLOSE:
            if gr not in ('closing', 'closed'):
                self._go(INSPECT, f'jaws are {gr!r} after the close toggle (service failed?)', actions)
            elif self.time_in_state() >= self.p.contact_time + self.p.follow_time:
                self._go(VERIFY, 'jaws closed on the rocket, checking the grasp', actions)
                actions.append(('verify', 'start'))
        elif s == VERIFY:
            if gr not in ('closing', 'closed'):
                self._go(INSPECT, f'jaws are {gr!r} while verifying', actions)
            elif inp.verify_result == 'held':
                self.stats['held'] += 1
                self._go(BRAKE, f'held: {inp.verify_reason}', actions)
            elif inp.verify_result == 'missed':
                self.stats['missed'] += 1
                self._go(RELEASE, f'missed: {inp.verify_reason}', actions)
            elif inp.verify_result == 'unverified':
                self.stats['unverified'] += 1
                # lab Dec 8 (Majed): after a miss it sat in INSPECT with the jaws closed. Now it opens and tries
                # again by itself (type h within the release if it is actually holding)
                self._go(RELEASE, f'unverified: {inp.verify_reason}: opening and trying again', actions)
        elif s == BRAKE:
            if inp.slipped:
                self._go(RELEASE, 'rocket slipped out while braking', actions)
            elif inp.brake_done:
                self._go(HOLD, 'stopped, holding the rocket (r = release)', actions)
        elif s == HOLD:
            if CMD_RELEASE in cmds:
                self._go(RELEASE, 'operator release', actions)
            elif inp.slipped:
                self._go(RELEASE, 'rocket slipped out', actions)
        elif s == INSPECT:
            if CMD_RELEASE in cmds:
                self._go(RELEASE, 'operator: open the jaws and track again', actions)
            elif CMD_HELD in cmds:
                self.stats['held'] += 1
                self._go(HOLD, 'operator: it is holding', actions)
        elif s == RELEASE:
            if CMD_HELD in cmds:
                self.stats['held'] += 1
                self._go(HOLD, 'operator: it is holding', actions)
            elif gr == 'open':
                self._go(TRACK if inp.locked else SEARCH, 'jaws open', actions)
            elif gr == 'unknown' or self.time_in_state() > self.p.release_timeout:
                self._go(INSPECT, f'jaws did not open ({gr})', actions)
        for a in actions:
            if a[0] == 'transition' and a[2] == RELEASE:
                actions.append(('gripper', 'open'))
                break
        return actions


# ----------------------------------------------------------------------------- grasp verification
def top_jaw_region(approach_axis, closing_axis, R_base_tcp, grasp_percentile, length, top_percentile=95.0,
                   max_tilt_deg=20.0):
    """Where the tracked TOP point sits in the tcp frame when the rocket is held as planned:
    (top_percentile - grasp_percentile) L up the held axis from the jaw centre."""
    k = held_axis_tcp(approach_axis, closing_axis, R_base_tcp)
    up = (top_percentile - grasp_percentile) / 100.0 * length
    return JawRegion(up * k, k, length, max_tilt_deg)


class VerifyV5:
    """held / missed / unverified after the close, from wrist top points (tcp frame) and tripod x, y.

    wrist: >= min_samples points -> held if their mean is inside the jaw region (hold_tol) and steady
           (spread < spread_tol: a clamped rocket moves with the gripper), else missed.
    tripod (when the wrist saw too little): median horizontal distance between the tripod point (+ offset)
           and the jaw centre <= tripod_hold_tol -> held, >= tripod_miss_tol -> missed, between -> unverified.
    nothing usable -> unverified (an unseen rocket is not evidence of a catch)."""

    def __init__(self, window=0.4, hold_tol=0.03, spread_tol=0.015, min_samples=3,
                 tripod_hold_tol=0.02, tripod_miss_tol=0.05):
        self.window, self.hold_tol, self.spread_tol = window, hold_tol, spread_tol
        self.min_samples = min_samples
        self.tripod_hold_tol, self.tripod_miss_tol = tripod_hold_tol, tripod_miss_tol
        self.running = False
        self.t0 = None
        self.region = None
        self.wrist, self.tripod = [], []

    def start(self, t, region):
        self.running, self.t0, self.region = True, float(t), region
        self.wrist, self.tripod = [], []

    def add_wrist(self, t, p_tcp):
        if self.running and t >= self.t0:
            self.wrist.append(np.asarray(p_tcp, dtype=float))

    def add_tripod(self, t, dist_xy):
        if self.running and t >= self.t0:
            self.tripod.append(float(dist_xy))

    def update(self, t):
        if not self.running or t - self.t0 + 1e-9 < self.window:
            return None
        self.running = False
        return self.evaluate()

    def evaluate(self):
        if len(self.wrist) >= self.min_samples:
            P = np.array(self.wrist)
            m = P.mean(axis=0)
            spread = float(np.sqrt(np.mean(np.sum((P - m) ** 2, axis=1))))
            s, d = self.region.coords(m)
            if self.region.inside(m, self.hold_tol) and spread < self.spread_tol:
                return 'held', f'wrist: {len(P)} points in the jaws (off-axis {100 * d:.1f} cm)'
            return 'missed', (f'wrist: rocket {100 * d:.1f} cm off the jaw axis / {100 * s:+.1f} cm along it, '
                              f'spread {100 * spread:.1f} cm')
        if len(self.tripod) >= self.min_samples:
            med = float(np.median(self.tripod))
            if med <= self.tripod_hold_tol:
                return 'held', f'tripod: rocket {100 * med:.1f} cm from the jaw centre'
            if med >= self.tripod_miss_tol:
                return 'missed', f'tripod: rocket {100 * med:.1f} cm from the jaw centre'
            return 'unverified', f'tripod: rocket {100 * med:.1f} cm from the jaw centre (between the limits)'
        return 'unverified', (f'only {len(self.wrist)} wrist and {len(self.tripod)} tripod points after the close')
