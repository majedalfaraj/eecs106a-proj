"""Catcher state machine, gripper model and grasp / slip checks (pure Python + numpy, no ROS).

Source: port of v3 rocket_catcher/supervisor_core.py (state machine) and gripper_core.py (gripper
model, jaw region, grasp check, slip watch), simplified for one process:
  * states SEARCH, TRACK, APPROACH, CLAMP, VERIFY, BRAKE, HOLD, RETREAT, STOP (v3's INIT and SAFE_STOP
    are gone: the arm starts in SEARCH at the pose it was free-driven to, and STOP ends main.py's loop,
    which then zeroes the arm and switches controllers back like lab 7's finally block);
  * no message-age bookkeeping between nodes; the safety filter node is gone (main.py does lab 7's
    1 rad/s cap, the workspace clamp and the stale-data zeroing itself);
  * the grasp and slip checks keep v3's 3D jaw region (it works on a point-cloud position) and drop the
    image-plane (pixel) fallbacks, which needed the 2D blob of v3's detector.

Time is always a float argument (seconds), never time.time(), so tests drive the clock.

States
  SEARCH   hold / go back to the start pose; -> TRACK when the rocket is seen steadily
  TRACK    follow at the standoff d0; -> APPROACH when readiness is 'ready' (and the jaws are open)
  APPROACH standoff d0 -> 0 (min-jerk); abort or timeout -> RETREAT (miss); standoff closed -> CLAMP
  CLAMP    close the jaws (one /toggle_gripper), keep following at d = 0; -> VERIFY when they are closed
  VERIFY   grasp check over a short window -> BRAKE (holding) or RETREAT (miss)
  BRAKE    ramp the reference velocity to 0 at brake_decel; slip -> RETREAT (miss); -> HOLD when stopped
  HOLD     hold still; slip / yank -> RETREAT (miss); operator release -> RETREAT (release)
  RETREAT  open the jaws, wait until they are open, go back to the start pose; -> SEARCH
           (after max_retries misses in a row SEARCH waits for the operator's 'go')
  STOP     operator stop (key / topic): main.py leaves its loop
"""
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

STATES = ('SEARCH', 'TRACK', 'APPROACH', 'CLAMP', 'VERIFY', 'BRAKE', 'HOLD', 'RETREAT', 'STOP')
SEARCH, TRACK, APPROACH, CLAMP, VERIFY, BRAKE, HOLD, RETREAT, STOP = STATES

CMD_STOP, CMD_RELEASE, CMD_GO = 'stop', 'release', 'go'
COMMANDS = (CMD_STOP, CMD_RELEASE, CMD_GO)
# Short forms accepted from the keyboard / the /catcher/command topic.
COMMAND_ALIASES = {'x': CMD_STOP, 'q': CMD_STOP, 'r': CMD_RELEASE, 'g': CMD_GO}

MISS, RELEASE = 'miss', 'release'


def parse_command(text):
    """'x' / 'stop' -> 'stop', 'r' -> 'release', 'g' -> 'go', else None."""
    s = str(text).strip().lower()
    s = COMMAND_ALIASES.get(s, s)
    return s if s in COMMANDS else None


# ----------------------------------------------------------------------------- gripper model
class GripperModel:
    """What the jaws are doing. /toggle_gripper (std_srvs/Trigger, lab 5) only FLIPS them and gives no
    position feedback, so we count toggles and time the motion (close_time / open_time are PLACEHOLDERS:
    film the jaws and measure).

    request(kind, t) returns True when a toggle must be sent. on_result(ok, t) reports the service answer;
    a failed toggle is rolled back if it was the newest one in flight, otherwise the parity is lost and the
    state becomes 'unknown' (an open request from 'unknown' toggles and ASSUMES the jaws end up open)."""

    def __init__(self, initial_state='open', close_time=0.6, open_time=0.6):
        if initial_state not in ('open', 'closed', 'unknown'):
            raise ValueError("initial_state must be 'open', 'closed' or 'unknown'")
        self.state = initial_state
        self.close_time = float(close_time)
        self.open_time = float(open_time)
        self._t_motion = None
        self._pending = deque()        # (prev_state, prev_t_motion) per toggle in flight, oldest first

    @property
    def toggles_in_flight(self):
        return len(self._pending)

    def is_open(self):
        return self.state == 'open'

    def is_closed(self):
        return self.state == 'closed'

    def request(self, kind, t):
        """kind 'open' or 'close'. Returns True if a toggle is needed (and starts the timed motion)."""
        if kind == 'open':
            if self.state in ('open', 'opening'):
                return False
            self._start('opening', t)
            return True
        if kind == 'close':
            if self.state in ('closed', 'closing', 'unknown'):   # never close blind from 'unknown'
                return False
            self._start('closing', t)
            return True
        raise ValueError(f'unknown gripper request {kind!r}')

    def _start(self, new_state, t):
        self._pending.append((self.state, self._t_motion))
        self.state = new_state
        self._t_motion = float(t)

    def on_result(self, ok, t=None):
        """Answer of the oldest toggle in flight. Returns True if the state changed."""
        if not self._pending:
            return False
        prev_state, prev_t = self._pending.popleft()
        if ok:
            return False
        if self._pending:                    # newer toggles were sent after the failed one: parity lost
            self._pending.clear()
            self.state = 'unknown'
            self._t_motion = None
        else:
            self.state = prev_state
            self._t_motion = prev_t
        return True

    def tick(self, t):
        """Finish timed motions. Returns True if the state changed."""
        if self.state == 'closing' and t - self._t_motion + 1e-9 >= self.close_time:
            self.state, self._t_motion = 'closed', None
            return True
        if self.state == 'opening' and t - self._t_motion + 1e-9 >= self.open_time:
            self.state, self._t_motion = 'open', None
            return True
        return False


# ----------------------------------------------------------------------------- jaw record (--pose)
# /toggle_gripper has no state feedback: main writes the last jaw state it sent here, so `main --pose` can open
# the jaws without a blind toggle
GRIPPER_STATE_FILE = os.path.expanduser('~/.rocket_gripper_state')


def jaw_word(text):
    """'open' / 'closed' from a gripper message such as 'Gripper opened', else None."""
    t = (text or '').lower()
    has_open, has_close = 'open' in t, 'clos' in t
    if has_open == has_close:
        return None
    return 'open' if has_open else 'closed'


def read_jaw_record(path=GRIPPER_STATE_FILE):
    """(state, written-at unix time) from the record file, or (None, None)."""
    try:
        with open(path) as fh:
            parts = fh.read().split()
        state = parts[0] if parts and parts[0] in ('open', 'closed') else None
        return state, (float(parts[1]) if state and len(parts) > 1 else None)
    except (OSError, ValueError):
        return None, None


def write_jaw_record(state, path=GRIPPER_STATE_FILE):
    if state not in ('open', 'closed'):
        return
    try:
        with open(path, 'w') as fh:
            fh.write(f'{state} {time.time():.0f}\n')
    except OSError:
        pass


def find_open_service(services):
    """An explicit open-only gripper service (std_srvs/Trigger, name with 'grip' and 'open', not a toggle)
    from node.get_service_names_and_types(), else the lab gripper's /reset_gripper (ur7e_utils enable_gripper:
    "Resetting gripper to open state"), else None."""
    reset = None
    for name, types in services:
        n = name.lower()
        if 'std_srvs/srv/Trigger' not in types or 'grip' not in n or 'toggle' in n:
            continue
        if 'open' in n:
            return name
        if 'reset' in n:
            reset = name
    return reset


# ----------------------------------------------------------------------------- jaw region (3D)
def held_axis_tcp(approach_axis, closing_axis, R_base_tcp=None):
    """Rocket axis (tail -> nose) in the grasp_tcp frame while held: perpendicular to the approach and
    closing directions, sign chosen so it points up in base_link (if R_base_tcp is given)."""
    from .grasp_reference import axis_vector
    a = axis_vector(approach_axis)
    c = axis_vector(closing_axis)
    n = np.cross(a, c)
    if R_base_tcp is not None and (np.asarray(R_base_tcp) @ n)[2] < 0.0:
        n = -n
    return n


class JawRegion:
    """Where the tracked rocket point can be while the rocket is between the jaws (v3 gripper_core,
    3D part only). The body passes through the grasp point (the tcp origin) but may pivot in the jaws and
    be grasped a bit off the planned spot, so the point lies in a double cone with its apex at the grasp
    point, its axis along the held rocket axis, half-angle max_tilt, cut at |s| <= rocket_length:
        s = n . (p - apex),  d = |(p - apex) - s n|,   inside <=> |s| <= L + tol and d <= tol + min(|s|, L) tan(max_tilt)
    A rocket that missed hangs in front of / beside the jaws: off the axis, outside."""

    def __init__(self, center_tcp, axis_tcp, rocket_length=0.15, max_tilt_deg=20.0):
        self.center = np.asarray(center_tcp, dtype=float)
        self.length = float(rocket_length)
        self.tan_tilt = float(np.tan(np.radians(max_tilt_deg)))
        self.n = np.asarray(axis_tcp, dtype=float) / np.linalg.norm(axis_tcp)
        self.apex = self.center - (self.center @ self.n) * self.n

    def coords(self, p_tcp):
        r = np.asarray(p_tcp, dtype=float) - self.apex
        s = float(r @ self.n)
        return s, float(np.linalg.norm(r - s * self.n))

    def inside(self, p_tcp, tol):
        s, d = self.coords(p_tcp)
        if abs(s) > self.length + tol:
            return False
        return d <= tol + min(abs(s), self.length) * self.tan_tilt


def make_jaw_region(approach_axis, closing_axis, grasp_offset, R_base_tcp, rocket_length=0.15, max_tilt_deg=20.0):
    """Jaw region for a rocket held as planned: the tracked point sits -grasp_offset along the held axis
    from the tcp origin (p_grasp = p_tracked + grasp_offset * a)."""
    n = held_axis_tcp(approach_axis, closing_axis, R_base_tcp)
    return JawRegion(-float(grasp_offset) * n, n, rocket_length, max_tilt_deg)


@dataclass
class GraspResult:
    result: str            # 'holding' or 'missed'
    reason: str = ''
    samples: int = 0
    error: float = float('nan')     # distance of the mean point off the held axis (m)
    spread: float = float('nan')    # RMS scatter of the points (m)


class GraspCheck:
    """VERIFY: after the jaws close, is the rocket between the fingers?

    Every /rocket_pose in the window, expressed in the tcp frame (p_tcp = g_base_tcp^-1 p), is tested:
        enough samples:   holding <=> mean inside the jaw region (hold_tol) and RMS spread < spread_tol
                          (a clamped rocket moves WITH the gripper, so it sits still in the tcp frame)
        too few samples:  unseen_result (default 'holding').
    ASSUMPTION behind unseen_result: with the lab camera mount a HELD rocket is closer to the camera than
    the RealSense minimum depth (and partly outside the color image), so seeing nothing is the normal
    outcome of a good grasp, while a missed rocket usually swings away into view. A miss that stays out of
    view is then caught by the slip watch once the rocket shows up outside the jaws."""

    def __init__(self, verify_window=0.4, hold_tol=0.03, spread_tol=0.015, min_samples=3,
                 unseen_result='holding'):
        if unseen_result not in ('holding', 'missed'):
            raise ValueError("unseen_result must be 'holding' or 'missed'")
        self.verify_window = float(verify_window)
        self.hold_tol = float(hold_tol)
        self.spread_tol = float(spread_tol)
        self.min_samples = int(min_samples)
        self.unseen_result = unseen_result
        self.running = False
        self.t0 = None
        self.region = None
        self._points = []

    def start(self, t, region):
        self.running = True
        self.t0 = float(t)
        self.region = region
        self._points = []

    def add(self, t, p_tcp):
        if self.running and t >= self.t0:
            self._points.append(np.asarray(p_tcp, dtype=float))

    def update(self, t):
        """Returns a GraspResult once the window is over (and stops), else None."""
        if not self.running or t - self.t0 + 1e-9 < self.verify_window:
            return None
        self.running = False
        return self.evaluate()

    def evaluate(self):
        if len(self._points) < self.min_samples:
            return GraspResult(self.unseen_result, f'only {len(self._points)} rocket points in view '
                               f'(< {self.min_samples}): unseen_result', len(self._points))
        P = np.array(self._points)
        mean_p = P.mean(axis=0)
        spread = float(np.sqrt(np.mean(np.sum((P - mean_p) ** 2, axis=1))))
        s, err = self.region.coords(mean_p)
        inside = self.region.inside(mean_p, self.hold_tol)
        ok = inside and spread < self.spread_tol
        if ok:
            reason = ''
        elif not inside:
            reason = f'point {err:.3f} m off the jaw axis / {s:+.3f} m along it (tol {self.hold_tol})'
        else:
            reason = f'spread {spread:.3f} m (tol {self.spread_tol})'
        return GraspResult('holding' if ok else 'missed', reason, len(P), err, spread)


class SlipWatch:
    """BRAKE / HOLD: did the rocket leave the jaws (a yank, or a grasp that slipped)?

    slipped <=> the rocket point (tcp frame) has been OUTSIDE the jaw region (slip_tol) for longer than
    slip_time (any sample inside resets the timer, so one bad frame does not count).
    Seeing nothing is NOT a slip here (unlike v3's lost_time rule): with the lab mount a held rocket is
    normally too close to the camera to be measured."""

    def __init__(self, slip_tol=0.05, slip_time=0.2):
        self.slip_tol = float(slip_tol)
        self.slip_time = float(slip_time)
        self.region = None
        self.reason = ''
        self.drift = 0.0
        self._t_out = None

    def start(self, region):
        self.region = region
        self._t_out = None
        self.reason = ''

    def add(self, t, p_tcp):
        if self.region is None:
            return
        self.drift = self.region.coords(p_tcp)[1]
        if self.region.inside(p_tcp, self.slip_tol):
            self._t_out = None
        elif self._t_out is None:
            self._t_out = float(t)

    def check(self, t):
        if self._t_out is not None and t - self._t_out > self.slip_time:
            self.reason = (f'rocket {self.drift:.3f} m off the jaw axis (tol {self.slip_tol}) '
                           f'for > {self.slip_time} s')
            return True
        return False


# ----------------------------------------------------------------------------- state machine
@dataclass
class FsmParams:
    """All starting values (from v3 catch_supervisor.yaml unless marked)."""
    search_min_detection: float = 0.7    # detection rate needed to lock on
    search_confirm_time: float = 0.3     # s the rocket must be seen continuously in SEARCH
    lost_timeout: float = 0.5            # s of measurement age that counts as lost (TRACK)
    lost_timeout_approach: float = 0.6   # s, same in APPROACH above blind_standoff
    blind_standoff: float = 0.08         # m, APPROACH standoff below which a lost rocket no longer ends the try
    standoff_eps: float = 0.003          # m, APPROACH is done when the standoff is below this
    approach_timeout: float = 3.0        # s, APPROACH longer than this is a miss (new safety net; main.py sets
                                         # 2 * approach_time + 2 s, as the approach is paced. ASSUMPTION)
    clamp_timeout: float = 2.0           # s to wait for the gripper model to report 'closed'
    verify_timeout: float = 1.5          # s to wait for the grasp check
    brake_min_time: float = 0.2          # s in BRAKE before it may end
    retreat_timeout: float = 6.0         # s, RETREAT ends after this no matter what (new: it now drives home)
    max_retries: int = 5                 # misses in a row before SEARCH waits for 'go' (0 = never wait)
    swing_timing: bool = False           # TRACK -> APPROACH only when the rocket is predicted to be slow (end of
                                         # a swing) as the jaws arrive (FsmInputs.timing_ok, from main.py)
    max_timing_wait: float = 1.5         # s ready without a good moment: go anyway (the rod moves erratically)
    retrack: bool = False                # after a miss, go back to TRACK as soon as the jaws are open (rocket
                                         # in view) instead of driving home to the start pose first
    close_standoff: float = 0.0          # m, APPROACH starts closing the jaws below this standoff (0 = only in
                                         # CLAMP). The jaws take ~0.5 s, so closing at the end let a swinging
                                         # rocket move away (lab, 2026-12-04). Once they are closing the try is
                                         # committed: no abort / lost check until CLAMP.


@dataclass
class FsmInputs:
    """Snapshot of everything the FSM looks at, filled by main.py each tick."""
    rocket_valid: bool = False
    rocket_age: float = float('inf')
    detection_rate: float = 0.0
    ready: bool = False
    abort: bool = False
    standoff: float = float('nan')
    gripper: str = 'open'                 # GripperModel.state
    timing_ok: bool = True                # swing timing says go now (see FsmParams.swing_timing)
    timing_note: str = ''                 # why, for the log
    grasp_result: Optional[str] = None    # 'holding' / 'missed' once the VERIFY window ends
    slipped: bool = False
    brake_done: bool = False              # reference speed ~ 0 in BRAKE
    at_search_pose: bool = False          # tcp at the start pose and the blend finished
    commands: List[str] = field(default_factory=list)


class CatcherFSM:
    """Call step(t, inputs) every control tick. Returns a list of actions:
        ('transition', from, to, reason)    log it
        ('gripper', 'open' | 'close')       ask the GripperModel / call /toggle_gripper
        ('info', text)"""

    def __init__(self, params=None):
        self.p = params if params is not None else FsmParams()
        self.state = SEARCH
        self.entered = 0.0
        self.retry_count = 0
        self.waiting_for_go = False
        self.approaches = 0
        self.successes = 0
        self.misses = 0
        self._release = False
        self._search_good_since = None
        self._ready_since = None     # TRACK: first tick of the current ready streak (swing timing)
        self._started = False
        self._t = 0.0
        self._last_valid_t = None    # last step with a valid rocket state (see _lost)
        self._in = FsmInputs()

    def time_in_state(self):
        return self._t - self.entered

    def stats_text(self):
        rate = 100.0 * self.successes / self.approaches if self.approaches else 0.0
        return (f'catches {self.successes}/{self.approaches} approaches = {rate:.0f}% '
                f'(misses {self.misses}, retries in a row {self.retry_count})')

    def reference_mode(self):
        """Mode for GraspReference: RETREAT holds still ('HOLD') until the jaws are open, so the
        arm never drags a rocket it is letting go of."""
        if self.state == RETREAT and self._in.gripper != 'open':
            return HOLD
        return self.state

    def step(self, t, inputs):
        self._t = float(t)
        self._in = inputs
        if inputs.rocket_valid or self._last_valid_t is None:
            self._last_valid_t = self._t
        actions = []
        if not self._started:
            self._started = True
            self.entered = self._t
            actions.append(('transition', '', SEARCH, 'startup'))
            actions.append(('gripper', 'open'))
        cmds = set()
        for c in inputs.commands:
            pc = parse_command(c)
            if pc is None:
                actions.append(('info', f'ignored unknown command {c!r}'))
            else:
                cmds.add(pc)
        if self.state == STOP:
            return actions
        if CMD_STOP in cmds:
            return actions + self._go(STOP, 'operator stop', None)
        if CMD_GO in cmds:
            if self.state == SEARCH and self.waiting_for_go:
                actions.append(('info', "operator 'go': searching again"))
            self.waiting_for_go = False
            self.retry_count = 0
        if CMD_RELEASE in cmds and self.state != HOLD:
            actions.append(('info', f"ignored 'release' in {self.state} (only in HOLD)"))

        i = inputs
        s = self.state
        if s == SEARCH:
            good = (not self.waiting_for_go and i.rocket_valid and i.detection_rate >= self.p.search_min_detection)
            if not good:
                self._search_good_since = None
            elif self._search_good_since is None:
                self._search_good_since = self._t
            if (self._search_good_since is not None
                    and self._t - self._search_good_since >= self.p.search_confirm_time):
                return actions + self._go(TRACK, 'rocket seen steadily', None)
        elif s == TRACK:
            if self._lost(self.p.lost_timeout):
                return actions + self._go(SEARCH, 'rocket lost', None)
            if not (i.ready and i.gripper == 'open'):
                self._ready_since = None
            else:
                if self._ready_since is None:
                    self._ready_since = self._t
                if not self.p.swing_timing:
                    return actions + self._go(APPROACH, 'readiness: ready', None)
                if i.timing_ok:
                    return actions + self._go(APPROACH, f'readiness: ready, timed: {i.timing_note}', None)
                if self._t - self._ready_since >= self.p.max_timing_wait:
                    return actions + self._go(APPROACH, 'readiness: ready, no slow moment found: going anyway',
                                              None)
        elif s == APPROACH:
            closing = self.p.close_standoff > 0.0 and i.gripper in ('closing', 'closed')
            if (self.p.close_standoff > 0.0 and i.gripper == 'open' and np.isfinite(i.standoff)
                    and i.standoff < self.p.close_standoff):
                actions.append(('gripper', 'close'))
                actions.append(('info', f'closing early at standoff {i.standoff:.3f} (committed)'))
                closing = True
            if closing:
                if np.isfinite(i.standoff) and i.standoff <= self.p.standoff_eps:
                    return actions + self._go(CLAMP, 'standoff closed (jaws already closing)', None)
                if self.time_in_state() >= self.p.approach_timeout:
                    return actions + self._go(RETREAT, 'approach timeout', MISS)
                return actions
            if i.abort:
                return actions + self._go(RETREAT, 'readiness: abort', MISS)
            blind = np.isfinite(i.standoff) and i.standoff < self.p.blind_standoff
            if not blind and self._lost(self.p.lost_timeout_approach):
                return actions + self._go(SEARCH, 'rocket lost during approach', None)
            if np.isfinite(i.standoff) and i.standoff <= self.p.standoff_eps:
                return actions + self._go(CLAMP, 'standoff closed', None)
            if self.time_in_state() >= self.p.approach_timeout:
                return actions + self._go(RETREAT, 'approach timeout', MISS)
        elif s == CLAMP:
            if i.gripper == 'closed':
                return actions + self._go(VERIFY, 'gripper closed (timed)', None)
            if self.time_in_state() >= self.p.clamp_timeout:
                return actions + self._go(RETREAT, 'clamp timeout', MISS)
        elif s == VERIFY:
            if i.grasp_result == 'holding':
                return actions + self._go(BRAKE, 'grasp verified', None)
            if i.grasp_result == 'missed':
                return actions + self._go(RETREAT, 'grasp missed', MISS)
            if self.time_in_state() >= self.p.verify_timeout:
                return actions + self._go(RETREAT, 'verify timeout', MISS)
        elif s == BRAKE:
            if i.slipped:
                return actions + self._go(RETREAT, 'rocket left the jaws while braking', MISS)
            if self.time_in_state() >= self.p.brake_min_time and i.brake_done:
                return actions + self._go(HOLD, 'brake done', None)
        elif s == HOLD:
            if i.slipped:
                return actions + self._go(RETREAT, 'rocket left the jaws (yank?)', MISS)
            if CMD_RELEASE in cmds:
                return actions + self._go(RETREAT, 'operator release', RELEASE)
        elif s == RETREAT:
            limit = self.p.max_retries > 0 and self.retry_count >= self.p.max_retries
            if (self.p.retrack and not self._release and not limit and i.gripper == 'open'
                    and i.rocket_valid and i.rocket_age <= self.p.lost_timeout):
                return actions + self._go(TRACK, 'jaws open, rocket in view: tracking again', None)
            done = (i.gripper == 'open' and i.at_search_pose)
            if done or self.time_in_state() >= self.p.retreat_timeout:
                why = 'back at the start pose' if done else 'retreat timeout'
                if not self._release and limit:
                    self.waiting_for_go = True
                    return actions + self._go(SEARCH, f"{why}; {self.retry_count} misses in a row: waiting for 'go'", None)
                return actions + self._go(SEARCH, why + ('' if self._release else ', retrying'), None)
        return actions

    def _lost(self, timeout):
        """Lost = no valid rocket state for `timeout`, or no detection for `timeout`. A single invalid tick
        (the estimator's window briefly too short after a miss or an outlier re-lock) used to end TRACK at
        once and the state flapped TRACK <-> SEARCH in the lab (2026-12-03). While invalid, the reference
        holds (TRACK) or closes on the last valid state (APPROACH), so waiting out the timeout is safe."""
        return (self._t - self._last_valid_t > timeout) or self._in.rocket_age > timeout

    def _go(self, target, reason, effect):
        source = self.state
        if effect == MISS:
            self.retry_count += 1
            self.misses += 1
        if target == RETREAT:
            self._release = (effect == RELEASE)
        self._ready_since = None
        if target == APPROACH:
            self.approaches += 1
        if target == HOLD:
            self.successes += 1
            self.retry_count = 0
        if target == SEARCH:
            self._search_good_since = None
        self.state = target
        self.entered = self._t
        actions = [('transition', source, target, reason)]
        if target == CLAMP:
            actions.append(('gripper', 'close'))
        if target in (RETREAT, SEARCH, TRACK) and self._in.gripper != 'open':
            actions.append(('gripper', 'open'))
        if target == HOLD or effect == MISS:
            actions.append(('info', self.stats_text()))
        return actions
