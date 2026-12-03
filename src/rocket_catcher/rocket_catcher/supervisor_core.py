"""Catch supervisor state machine (module 9), pure Python - no rclpy, no ROS messages.

This is the only module with behavior logic. Every other node is a "function" of its
inputs plus the current mode; this one decides the mode.

Design
------
* `SupervisorInputs` is a plain snapshot of the latest message of every input topic,
  together with the time it was RECEIVED (node clock). The node fills it in its
  callbacks; tests fill it by hand.
* `SupervisorCore.step(t, inputs)` evaluates the transition table for the current
  state, takes at most ONE transition per call, and returns a list of actions for the
  node to carry out:
      ('transition', from_state, to_state, reason)   log it, write a CSV row, publish the mode
      ('gripper', 'open') / ('gripper', 'close')     async Trigger on /catcher/gripper/open|close
      ('stop',)                                      publish std_msgs/Empty on /catcher/stop
      ('stop_reset',)                                async Trigger on /catcher/stop_reset
      ('info', text)                                 a one-off message worth logging
  Entry actions run exactly once, in the step that enters the state.
* The transition table `TRANSITIONS` lists, per state, the guards in priority order.
  The first guard that is true fires. A guard is a method name on the core
  (e.g. '_g_rocket_lost'), so the table reads like the state diagram in the plan doc.

Time is always a float argument (seconds, ROS clock), never time.time(), so the tests
drive time exactly.

States (same strings as topics.STATES / CatcherMode):
  INIT -> SEARCH -> TRACK -> APPROACH -> CLAMP -> VERIFY -> BRAKE -> HOLD
  any miss          -> RETREAT -> TRACK (retry), or SEARCH waiting for 'g' after max_retries
  'r' in HOLD       -> RETREAT -> SEARCH (release, not a miss)
  'x' / safety fault from anywhere -> SAFE_STOP -> ('reset') -> INIT
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from rocket_catcher import topics  # plain strings only, no ROS imports

# State names come from topics.STATES (same strings as the CatcherMode constants).
STATES = topics.STATES
INIT, SEARCH, TRACK, APPROACH, CLAMP, VERIFY, BRAKE, HOLD, RETREAT, SAFE_STOP = STATES

# States in which the arm is moving toward the rocket and needs fresh data from the
# estimator, readiness monitor and grasp reference.
DATA_STATES = (TRACK, APPROACH, CLAMP, VERIFY)

# Operator commands (std_msgs/String payloads on /catcher/operator, or keys g/r/x/c).
OP_GO = 'g'          # start from INIT; clear "waiting for operator" in SEARCH (resets retry_count)
OP_RELEASE = 'r'     # in HOLD: open the gripper and back off
OP_STOP = 'x'        # SAFE_STOP from any state
OP_RESET = 'reset'   # leave SAFE_STOP: unlatch the safety filter, go to INIT
OPERATOR_COMMANDS = (OP_GO, OP_RELEASE, OP_STOP, OP_RESET)

# Side effects a transition can have (third element of a table row).
MISS = 'miss'          # counts a failed attempt: retry_count += 1
RELEASE = 'release'    # operator release: the following RETREAT ends in SEARCH, not a retry
WAIT = 'wait'          # park in SEARCH until the operator sends 'g'


@dataclass
class SupervisorParams:
    """Every tunable of the supervisor. Defaults = config/catch_supervisor.yaml."""
    auto_start: bool = False             # leave INIT without waiting for 'g'
    search_min_detection: float = 0.8    # starting value: RocketState.detection_rate needed to lock on
    search_confirm_time: float = 0.3     # starting value: s the rocket must be seen continuously in SEARCH
    lost_timeout: float = 0.3            # starting value: s of measurement age that counts as "lost" (TRACK)
    lost_timeout_approach: float = 0.5   # starting value: same in APPROACH (depth drops out near the end)
    standoff_eps: float = 0.003          # starting value: m, APPROACH is done when standoff <= this
    clamp_timeout: float = 2.0           # starting value: s to wait for the gripper to report 'closed'
    verify_timeout: float = 1.5          # starting value: s to wait for 'holding' / 'missed'
    brake_done_speed: float = 0.005      # starting value: m/s, reference point speed that ends BRAKE
    brake_min_time: float = 0.2          # starting value: s spent in BRAKE before it may end
    retreat_done_standoff: float = 0.095  # starting value: m, just under the tracking standoff d0
    retreat_timeout: float = 3.0         # starting value: s, RETREAT ends after this no matter what
    max_retries: int = 5                 # starting value: consecutive misses before parking for 'g'
    stale_timeout: float = 0.5           # starting value: s without Readiness/RocketState/Reference = stale
    fault_statuses: Tuple[str, ...] = ('latched',)  # safety status strings that force SAFE_STOP
    safety_reset_grace: float = 1.0      # starting value: s after 'reset' during which an old fault is ignored
    blind_standoff: float = 0.04         # starting value (robot.yaml): m, APPROACH standoff below which a lost
                                         # rocket no longer ends the attempt (the gripper hides it; committed)


@dataclass
class SupervisorInputs:
    """Latest value of every input, with the node-clock time it was received (None = never).

    The node copies message fields in here; nothing ROS-specific is stored.
    """
    # catcher_interfaces/RocketState
    rocket_rx: Optional[float] = None
    rocket_valid: bool = False
    rocket_measurement_age: float = math.inf
    rocket_detection_rate: float = 0.0
    # catcher_interfaces/Readiness
    readiness_rx: Optional[float] = None
    ready: bool = False
    abort: bool = False
    # catcher_interfaces/GripperReference
    reference_rx: Optional[float] = None
    reference_mode: str = ''                     # the supervisor state this reference was made for
    standoff: float = math.nan                   # m
    reference_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # p_d (base_link)
    reference_v_ff: Tuple[float, float, float] = (0.0, 0.0, 0.0)       # twist_ff.linear  (v_s)
    reference_w_ff: Tuple[float, float, float] = (0.0, 0.0, 0.0)       # twist_ff.angular (w)
    # std_msgs/String on topics.GRIPPER_STATE (one of topics.GRIPPER_STATES)
    gripper_rx: Optional[float] = None
    gripper_state: str = 'unknown'
    # std_msgs/String on topics.SAFETY_STATUS
    safety_rx: Optional[float] = None
    safety_status: str = 'ok'
    # Operator commands received since the previous step, oldest first. The node clears it.
    operator: List[str] = field(default_factory=list)


def feedforward_point_speed(v_ff, w_ff, p_d):
    """Speed of the reference point p_d under the feedforward spatial twist [v_ff; w_ff].

    With the Lab 7 spatial convention v_s = pdot - w x p, the velocity of a point p riding
    on the moving frame is pdot = v_s + w x p. In BRAKE the grasp reference ramps this
    speed to zero; once it is (almost) zero the rocket is at rest in the gripper -> HOLD.
    """
    v = np.asarray(v_ff, dtype=float)
    w = np.asarray(w_ff, dtype=float)
    p = np.asarray(p_d, dtype=float)
    return float(np.linalg.norm(v + np.cross(w, p)))


# ----------------------------------------------------------------------------------------------
# Transition table: state -> [(guard method, next state, effect or None, reason), ...]
# Checked top to bottom; the first true guard fires. SAFE_STOP entry (operator 'x' or a safety
# fault) is checked before this table for every state except SAFE_STOP itself.
# ----------------------------------------------------------------------------------------------
TRANSITIONS = {
    INIT: [
        ('_g_start', SEARCH, None, "gripper open and start requested ('g' or auto_start)"),
    ],
    SEARCH: [
        ('_g_rocket_confirmed', TRACK, None, 'rocket seen steadily for search_confirm_time'),
    ],
    TRACK: [
        ('_g_stale', SEARCH, None, 'stale inputs (no readiness/rocket/reference), holding search pose'),
        ('_g_rocket_lost', SEARCH, None, 'rocket lost'),
        ('_g_ready', APPROACH, None, 'readiness ready'),
    ],
    APPROACH: [
        ('_g_stale', SEARCH, None, 'stale inputs (no readiness/rocket/reference), holding search pose'),
        ('_g_abort', RETREAT, MISS, 'readiness abort'),
        ('_g_rocket_lost_approach', SEARCH, None, 'rocket lost during approach'),
        ('_g_standoff_closed', CLAMP, None, 'standoff closed'),
    ],
    CLAMP: [
        ('_g_stale', SEARCH, None, 'stale inputs (no readiness/rocket/reference), holding search pose'),
        ('_g_gripper_closed', VERIFY, None, 'gripper closed'),
        ('_g_clamp_timeout', RETREAT, MISS, 'clamp timeout'),
    ],
    VERIFY: [
        ('_g_stale', SEARCH, None, 'stale inputs (no readiness/rocket/reference), holding search pose'),
        ('_g_holding', BRAKE, None, 'grasp verified (holding)'),
        ('_g_grasp_failed', RETREAT, MISS, 'grasp failed (missed/slipped)'),
        ('_g_verify_timeout', RETREAT, MISS, 'verify timeout'),
    ],
    BRAKE: [
        ('_g_slipped', RETREAT, MISS, 'rocket slipped while braking'),
        ('_g_brake_done', HOLD, None, 'brake done (reference at rest)'),
    ],
    HOLD: [
        ('_g_slipped', RETREAT, MISS, 'rocket slipped while holding'),
        ('_g_release', RETREAT, RELEASE, "operator release 'r'"),
    ],
    RETREAT: [
        ('_g_retreat_done_release', SEARCH, None, 'retreat done after release'),
        ('_g_retreat_done_give_up', SEARCH, WAIT, 'retreat done, max_retries reached: waiting for operator g'),
        ('_g_retreat_done', TRACK, None, 'retreat done, retrying'),
    ],
    SAFE_STOP: [
        ('_g_reset', INIT, None, "operator 'reset'"),
    ],
}

# Gripper position each state wants (used to decide whether a refused open/close request is
# still worth re-sending). SAFE_STOP wants nothing: never actuate while stopped.
GRIPPER_WANTED = {
    INIT: 'open', SEARCH: 'open', TRACK: 'open', APPROACH: 'open', RETREAT: 'open',
    CLAMP: 'close', VERIFY: 'close', BRAKE: 'close', HOLD: 'close',
    SAFE_STOP: None,
}

# Actions run once when a state is entered (TRACK adds a conditional one, see _entry_actions).
ENTRY_ACTIONS = {
    INIT: [('gripper', 'open')],
    CLAMP: [('gripper', 'close')],
    RETREAT: [('gripper', 'open')],
    SAFE_STOP: [('stop',)],
}


class SupervisorCore:
    """The catch state machine. Create once, call step(t, inputs) at a fixed rate (50 Hz)."""

    def __init__(self, params: Optional[SupervisorParams] = None):
        self.p = params if params is not None else SupervisorParams()
        self.state = INIT
        self.entered = 0.0              # time the current state was entered
        self.retry_count = 0            # consecutive misses since the last success / operator 'g'
        self.waiting_for_operator = False
        # statistics for the presentation
        self.approaches = 0             # APPROACH entries (attempts started)
        self.successes = 0              # HOLD entries
        self.misses = 0
        # internal flags
        self._started = False           # first step has run INIT's entry actions
        self._start_requested = False   # 'g' seen in INIT (latched until the gripper is open)
        self._release = False           # current RETREAT came from an operator release
        self._search_good_since = None  # start of the current "rocket seen" streak in SEARCH
        self._reset_t = -math.inf       # time of the last operator 'reset'
        self._ok_since_reset = True     # a non-fault safety status arrived after the last reset
        self._ops = set()               # operator commands of the current step
        self._t = 0.0
        self._in = SupervisorInputs()

    # ------------------------------------------------------------------ main entry point
    def step(self, t: float, inputs: SupervisorInputs) -> list:
        """Advance the machine to time t with the latest inputs. Returns the action list."""
        self._t = float(t)
        self._in = inputs
        actions = []

        if not self._started:
            self._started = True
            self.entered = self._t
            actions.append(('transition', '', INIT, 'startup'))
            actions.extend(self._entry_actions(INIT))

        actions.extend(self._handle_operator(inputs.operator))
        self._update_safety_reset_watch()

        # 1) SAFE_STOP beats everything.
        if self.state != SAFE_STOP:
            if OP_STOP in self._ops:
                return actions + self._go(SAFE_STOP, "operator 'x'", None)
            if self._safety_fault():
                return actions + self._go(SAFE_STOP, f"safety status '{inputs.safety_status}'", None)

        # 2) The transition table for the current state.
        if self.state == SEARCH:
            self._update_search_streak()
        for guard, target, effect, reason in TRANSITIONS[self.state]:
            if getattr(self, guard)():
                return actions + self._go(target, reason, effect)
        return actions

    # ------------------------------------------------------------------ bookkeeping
    def wants_gripper(self, action):
        """True if the current state still wants gripper `action` ('open' / 'close').
        The node asks this before re-sending a request the gripper manager refused."""
        return GRIPPER_WANTED.get(self.state) == action

    def success_rate(self):
        """HOLD entries / approaches started (0 before the first approach)."""
        return self.successes / self.approaches if self.approaches else 0.0

    def stats_text(self):
        return (f'success rate {self.successes}/{self.approaches} = {100.0 * self.success_rate():.0f}% '
                f'(misses {self.misses}, retry_count {self.retry_count})')

    def time_in_state(self):
        return self._t - self.entered

    def _go(self, target, reason, effect):
        """Take one transition: apply its effect, run entry actions, report it."""
        source = self.state
        if effect == MISS:
            self.retry_count += 1
            self.misses += 1
        self._release = (effect == RELEASE)
        if effect == WAIT:
            self.waiting_for_operator = True
        if target == APPROACH:
            self.approaches += 1
        if target == HOLD:
            self.successes += 1
            self.retry_count = 0
        if target == SEARCH:
            self._search_good_since = None
        if target == INIT:
            self._start_requested = False
            self.waiting_for_operator = False

        self.state = target
        self.entered = self._t
        actions = []
        if source == SAFE_STOP and target == INIT:
            # Ask the safety filter to unlatch; until it confirms, an old 'latched' is ignored.
            actions.append(('stop_reset',))
            self._reset_t = self._t
            self._ok_since_reset = False
        actions.append(('transition', source, target, reason))
        actions.extend(self._entry_actions(target))
        if target == HOLD or effect == MISS:
            actions.append(('info', self.stats_text()))
        return actions

    def _entry_actions(self, state):
        actions = list(ENTRY_ACTIONS.get(state, []))
        # TRACK: make sure the jaws are open before the next approach. Normally they already are
        # (RETREAT waits for 'open'), but RETREAT can end on its timeout.
        if state == TRACK and self._in.gripper_state != 'open':
            actions.append(('gripper', 'open'))
        return actions

    def _handle_operator(self, commands: Sequence[str]):
        """Collect this step's operator commands; latch the ones that must survive."""
        self._ops = set()
        actions = []
        for cmd in commands:
            cmd = cmd.strip()
            if cmd not in OPERATOR_COMMANDS:
                actions.append(('info', f"ignored unknown operator command '{cmd}'"))
                continue
            self._ops.add(cmd)
            if cmd == OP_GO:
                if self.state == INIT:
                    self._start_requested = True
                    self.retry_count = 0
                elif self.state == SEARCH:
                    if self.waiting_for_operator:
                        actions.append(('info', "operator 'g': resuming search"))
                    self.waiting_for_operator = False
                    self.retry_count = 0
                else:
                    actions.append(('info', f"ignored 'g' in {self.state}"))
            elif cmd == OP_RELEASE and self.state != HOLD:
                actions.append(('info', f"ignored 'r' in {self.state} (only in HOLD)"))
            elif cmd == OP_RESET and self.state != SAFE_STOP:
                actions.append(('info', f"ignored 'reset' in {self.state} (only in SAFE_STOP)"))
        return actions

    # ------------------------------------------------------------------ safety
    def _update_safety_reset_watch(self):
        i = self._in
        if (not self._ok_since_reset and i.safety_rx is not None and i.safety_rx > self._reset_t
                and i.safety_status not in self.p.fault_statuses):
            self._ok_since_reset = True

    def _safety_fault(self):
        """Fault status from the safety filter. Right after an operator reset the filter may still
        report 'latched' for a moment (the unlatch call is async), so a fault is ignored until the
        filter has said something else OR safety_reset_grace has passed (a failed reset then
        sends us straight back to SAFE_STOP)."""
        i = self._in
        if i.safety_rx is None or i.safety_status not in self.p.fault_statuses:
            return False
        if not self._ok_since_reset and self._t - self._reset_t < self.p.safety_reset_grace:
            return False
        return True

    # ------------------------------------------------------------------ input helpers
    def _age(self, rx):
        return math.inf if rx is None else self._t - rx

    def _rocket_lost(self, timeout):
        """Lost = estimator says invalid, or its last accepted measurement is older than timeout.
        measurement_age was computed at publish time, so add the time since we received it."""
        i = self._in
        if i.rocket_rx is None or not i.rocket_valid:
            return True
        return i.rocket_measurement_age + self._age(i.rocket_rx) > timeout

    def _reference_fresh_for(self, state):
        """The latest GripperReference is recent AND was computed for `state`
        (right after a transition the reference still carries the previous mode)."""
        i = self._in
        return self._age(i.reference_rx) <= self.p.stale_timeout and i.reference_mode == state

    def _update_search_streak(self):
        i = self._in
        good = (not self.waiting_for_operator
                and not self._rocket_lost(self.p.lost_timeout)
                and i.rocket_detection_rate >= self.p.search_min_detection)
        if not good:
            self._search_good_since = None
        elif self._search_good_since is None:
            self._search_good_since = self._t

    # ------------------------------------------------------------------ guards (see TRANSITIONS)
    def _g_start(self):
        return self._in.gripper_state == 'open' and (self._start_requested or self.p.auto_start)

    def _g_rocket_confirmed(self):
        return (self._search_good_since is not None
                and self._t - self._search_good_since >= self.p.search_confirm_time)

    def _g_stale(self):
        i = self._in
        return max(self._age(i.readiness_rx), self._age(i.rocket_rx),
                   self._age(i.reference_rx)) > self.p.stale_timeout

    def _g_rocket_lost(self):
        return self._rocket_lost(self.p.lost_timeout)

    def _blind(self):
        """APPROACH reference standoff below blind_standoff: the gripper housing hides the rocket.
        The attempt is committed: readiness_monitor only aborts on a target jump / bad pose there,
        and a lost rocket does not send us back to SEARCH (stale inputs and SAFE_STOP still do)."""
        i = self._in
        return (self._reference_fresh_for(APPROACH) and math.isfinite(i.standoff)
                and i.standoff < self.p.blind_standoff)

    def _g_rocket_lost_approach(self):
        return not self._blind() and self._rocket_lost(self.p.lost_timeout_approach)

    def _g_ready(self):
        # Never start an approach with closed jaws.
        return self._in.ready and self._in.gripper_state == 'open'

    def _g_abort(self):
        return self._in.abort

    def _g_standoff_closed(self):
        return self._reference_fresh_for(APPROACH) and self._in.standoff <= self.p.standoff_eps

    def _g_gripper_closed(self):
        # The gripper manager may go closing -> closed -> holding faster than one tick, so any
        # "after closing" state ends CLAMP; VERIFY then reads holding/missed on its first tick.
        return self._in.gripper_state in ('closed', 'holding', 'missed', 'slipped')

    def _g_clamp_timeout(self):
        return self.time_in_state() >= self.p.clamp_timeout

    def _g_holding(self):
        return self._in.gripper_state == 'holding'

    def _g_grasp_failed(self):
        return self._in.gripper_state in ('missed', 'slipped')

    def _g_verify_timeout(self):
        return self.time_in_state() >= self.p.verify_timeout

    def _g_slipped(self):
        return self._in.gripper_state == 'slipped'

    def _g_brake_done(self):
        i = self._in
        if self.time_in_state() < self.p.brake_min_time or not self._reference_fresh_for(BRAKE):
            return False
        speed = feedforward_point_speed(i.reference_v_ff, i.reference_w_ff, i.reference_position)
        return speed < self.p.brake_done_speed

    def _g_release(self):
        return OP_RELEASE in self._ops

    def _retreat_done(self):
        """Backed off to (almost) the tracking standoff with open jaws, or out of time."""
        if self.time_in_state() >= self.p.retreat_timeout:
            return True
        return (self._reference_fresh_for(RETREAT)
                and self._in.standoff >= self.p.retreat_done_standoff
                and self._in.gripper_state == 'open')

    def _g_retreat_done_release(self):
        return self._release and self._retreat_done()

    def _g_retreat_done_give_up(self):
        return self.retry_count >= self.p.max_retries and self._retreat_done()

    def _g_retreat_done(self):
        return self._retreat_done()

    def _g_reset(self):
        return OP_RESET in self._ops
