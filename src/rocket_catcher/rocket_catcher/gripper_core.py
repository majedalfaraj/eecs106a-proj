"""Gripper bookkeeping for the Rocket Catcher (module 8). Pure Python + numpy, no ROS.

The course gripper is driven by ONE service, /toggle_gripper (std_srvs/Trigger, see Lab 5
planning/main.py). It only flips the jaws and its response is just (success, message):
there is no topic that tells us where the fingers are. So this module keeps its own model
of the jaws and times the motion:

    GripperStateMachine   open / opening / closing / closed (+ holding / missed / slipped),
                          decides when a toggle is needed and rolls back on a failed toggle.
    GraspChecker          after the jaws close (supervisor mode VERIFY): is the rocket really
                          between the fingers? 3D check in the grasp_tcp frame, 2D pixel
                          fallback when the camera is too close for depth.
    SlipWatch             while braking / holding: did the rocket get pulled out (a "yank")?

Frames (course notation): g_ab is the pose of frame b in frame a, so a point maps as
p_a = g_ab p_b (homogeneous coordinates) and p_b = g_ab^-1 p_a.
Time is always passed in as a float (seconds) so the tests can drive the clock.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# States a closed gripper can be in (the jaws are shut in all of them).
CLOSED_STATES = ('closed', 'holding', 'missed', 'slipped')
INITIAL_STATES = ('open', 'closed', 'unknown')


# ----------------------------------------------------------------------------- state machine
class GripperStateMachine:
    """Remembers what the jaws are doing, because /toggle_gripper only flips them.

    request_open(t) / request_close(t) return True when a toggle must be sent (the node then
    calls /toggle_gripper asynchronously and reports the answer with on_toggle_result).
    The moving states are timed: 'closing' becomes 'closed' after close_time, 'opening'
    becomes 'open' after open_time (we have no finger feedback, so time is all we have).

    Every toggle in flight remembers the state before it, so a failed toggle can be undone:
      * the failed toggle is the newest one in flight -> go back to its previous state;
      * a NEWER toggle was already sent after it   -> the real jaws got one flip fewer than we
        counted, so we no longer know which way they are: state becomes 'unknown'.
    """

    def __init__(self, initial_state='open', close_time=0.6, open_time=0.6):
        if initial_state not in INITIAL_STATES:
            raise ValueError(f'initial_state must be one of {INITIAL_STATES}, got {initial_state!r}')
        self.state = initial_state
        self.close_time = float(close_time)
        self.open_time = float(open_time)
        self._t_motion = None          # when the current opening/closing started
        self._pending = deque()        # toggles in flight: (id, prev_state, prev_t_motion), oldest first
        self._next_id = 0
        self.last_toggle_id = None     # id of the toggle the last request asked for
        self.assumed_from_unknown = False   # last open request started from 'unknown' (node logs a warning)

    # -- requests -------------------------------------------------------------------------
    def request_open(self, t):
        """Returns True if a toggle is needed. No-op (False) if already open or opening.
        From 'unknown' we toggle and ASSUME the jaws end up open (cannot know: no feedback)."""
        if self.state in ('open', 'opening'):
            return False
        self.assumed_from_unknown = self.state == 'unknown'
        self._start_motion('opening', t)
        return True

    def request_close(self, t):
        """Returns True if a toggle is needed. No-op (False) if already closing or closed
        (including holding / missed / slipped). From 'unknown' it also returns False and does
        nothing: closing blind could open the jaws instead, so open first (see handle_request)."""
        if self.state == 'unknown' or self.state == 'closing' or self.state in CLOSED_STATES:
            return False
        self._start_motion('closing', t)
        return True

    def handle_request(self, kind, t):
        """Service-level wrapper used by the node: kind is 'open' or 'close'.
        Returns (needs_toggle, success, message) for the std_srvs/Trigger response."""
        if kind == 'open':
            if self.request_open(t):
                msg = 'toggle requested'
                if self.assumed_from_unknown:
                    msg += ' (state was unknown: assuming the jaws end up open)'
                return True, True, msg
            return False, True, f'already {self.state}'
        if kind == 'close':
            if self.state == 'unknown':
                return False, False, 'gripper state unknown: call open first'
            if self.request_close(t):
                return True, True, 'toggle requested'
            return False, True, f'already {self.state}'
        raise ValueError(f'unknown request kind {kind!r}')

    def _start_motion(self, new_state, t):
        self._pending.append((self._next_id, self.state, self._t_motion))
        self.last_toggle_id = self._next_id
        self._next_id += 1
        self.state = new_state
        self._t_motion = float(t)

    # -- toggle results -------------------------------------------------------------------
    @property
    def toggles_in_flight(self):
        return len(self._pending)

    def on_toggle_result(self, ok, t, toggle_id=None):
        """Report the answer of one /toggle_gripper call (toggle_id=None means the oldest one
        in flight). Returns True if the state changed (the node then publishes it)."""
        if not self._pending:
            return False
        idx = 0
        if toggle_id is not None:
            ids = [p[0] for p in self._pending]
            if toggle_id not in ids:
                return False            # already resolved (e.g. timed out, then answered late)
            idx = ids.index(toggle_id)
        _, prev_state, prev_t = self._pending[idx]
        del self._pending[idx]
        if ok:
            return False
        if idx < len(self._pending):    # newer toggles were sent after this one: parity lost
            self._pending.clear()
            self.state = 'unknown'
            self._t_motion = None
        else:
            self.state = prev_state
            self._t_motion = prev_t
        return True

    # -- time -----------------------------------------------------------------------------
    def tick(self, t):
        """Finish timed motions. Returns True if the state changed."""
        # (+1e-9: float rounding, e.g. 10.6 - 10.0 = 0.59999...)
        if self.state == 'closing' and t - self._t_motion + 1e-9 >= self.close_time:
            self.state = 'closed'
            self._t_motion = None
            return True
        if self.state == 'opening' and t - self._t_motion + 1e-9 >= self.open_time:
            self.state = 'open'
            self._t_motion = None
            return True
        return False

    def set_grasp_result(self, result):
        """Record 'holding' / 'missed' / 'slipped' (only while the jaws are closed).
        Returns True if the state changed."""
        if result not in ('holding', 'missed', 'slipped'):
            raise ValueError(f'not a grasp result: {result!r}')
        if self.state not in CLOSED_STATES or self.state == result:
            return False
        self.state = result
        return True


# ----------------------------------------------------------------------------- geometry
_AXES = {'x': 0, 'y': 1, 'z': 2}


def axis_vector(name):
    """'x', 'y', 'z', '-x', '-y', '-z' -> unit 3-vector in the grasp_tcp frame."""
    name = str(name).strip()
    sign = -1.0 if name.startswith('-') else 1.0
    key = name.lstrip('+-')
    if key not in _AXES:
        raise ValueError(f'bad axis name {name!r}')
    v = np.zeros(3)
    v[_AXES[key]] = sign
    return v


def expected_centroid_tcp(approach_axis, closing_axis, grasp_offset, R_base_tcp=None):
    """Where the rocket centroid should be, in the grasp_tcp frame, when the rocket is held.

    The fingertip center (tcp origin) sits on the grasp point. The rocket body is perpendicular
    to both the approach direction and the jaw closing direction, so its axis in the tcp
    frame is n = +-(approach x closing). The grasp point is p_grasp = c + grasp_offset * a
    (a = unit axis tail -> nose), hence with p_grasp = 0:   c_tcp = -grasp_offset * a_tcp.
    The sign of a is picked so the axis points UP in base_link (rocket hangs nose-up):
    (R_base_tcp a_tcp)_z >= 0. Without R_base_tcp the +(approach x closing) sign is used.
    """
    a = axis_vector(approach_axis)
    c = axis_vector(closing_axis)
    if abs(float(a @ c)) > 1e-9:
        raise ValueError('approach_axis and closing_axis must be perpendicular')
    n = np.cross(a, c)
    if R_base_tcp is not None and (np.asarray(R_base_tcp) @ n)[2] < 0.0:
        n = -n
    return -float(grasp_offset) * n


def to_tcp(g_base_tcp, p_base):
    """p_tcp = g_base_tcp^-1 p_base, using the SE(3) inverse [R^T, -R^T p]."""
    g = np.asarray(g_base_tcp, dtype=float)
    R, p = g[:3, :3], g[:3, 3]
    return R.T @ (np.asarray(p_base, dtype=float) - p)


def project_point(K, p_cam):
    """Pinhole projection of a point in the camera optical frame: [u, v] = (K p) / z.
    Returns None if the point is behind the camera."""
    p = np.asarray(p_cam, dtype=float)
    if p[2] <= 1e-6:
        return None
    uvw = np.asarray(K, dtype=float) @ p
    return uvw[:2] / uvw[2]


# ----------------------------------------------------------------------------- grasp check
@dataclass
class GraspResult:
    result: str                 # 'holding' or 'missed'
    method: str                 # '3d', '2d' or 'none'
    error: float = float('nan')     # 3d: mean |p_tcp - c_tcp| (m); 2d: mean pixel error (px)
    spread: float = float('nan')    # 3d: RMS scatter of p_tcp around its mean (m); 2d: share of good frames
    samples: int = 0
    reason: str = ''
    held_p_tcp: np.ndarray = field(default=None)   # 3d: mean rocket centroid in tcp (slip reference)
    held_uv: np.ndarray = field(default=None)      # mean blob centroid [u, v] in the window (image slip reference)
    held_area: float = None                        # median blob area in the window (px)


class GraspChecker:
    """Decides 'holding' vs 'missed' over a short window after the jaws close.

    3D check: every valid RocketState gives the centroid in the tcp frame p_i = g_base_tcp^-1 p_rocket.
    If the rocket is clamped it moves WITH the gripper, so p_i sits still near the expected
    centroid c_tcp:   holding  <=>  mean_i |p_i - c_tcp| < hold_tol  and  RMS spread < spread_tol.

    2D fallback (depth is often gone this close: RocketState invalid, or most detections in the
    window have depth_valid=false): project c_tcp into the image with the pinhole model
    [u v 1]^T ~ K (g_cam_tcp c_tcp) and require the blob centroid within pixel_tol of it and
    blob area >= min_hold_area_px in at least min_good_fraction of the detected frames.

    No rocket data at all in the window -> 'missed' (fail safe: the supervisor retries).
    """

    def __init__(self, verify_window=0.3, hold_tol=0.025, spread_tol=0.01, pixel_tol=40.0,
                 min_hold_area_px=1500.0, min_samples=3, min_good_fraction=0.8,
                 depth_valid_min_fraction=0.5):
        self.verify_window = float(verify_window)
        self.hold_tol = float(hold_tol)
        self.spread_tol = float(spread_tol)
        self.pixel_tol = float(pixel_tol)
        self.min_hold_area_px = float(min_hold_area_px)
        self.min_samples = int(min_samples)
        self.min_good_fraction = float(min_good_fraction)
        self.depth_valid_min_fraction = float(depth_valid_min_fraction)
        self.running = False
        self.t0 = None
        self.c_tcp = None
        self.g_cam_tcp = None
        self.K = None
        self._states = []          # p_tcp (3,) or None for an invalid RocketState
        self._meas = []            # (detected, depth_valid, u, v, area)

    def start(self, t, c_tcp, g_cam_tcp=None, K=None):
        """Begin a check window at time t. g_cam_tcp (4x4) and K (3x3) enable the 2D fallback."""
        self.running = True
        self.t0 = float(t)
        self.c_tcp = np.asarray(c_tcp, dtype=float)
        self.g_cam_tcp = None if g_cam_tcp is None else np.asarray(g_cam_tcp, dtype=float)
        self.K = None if K is None else np.asarray(K, dtype=float)
        self._states = []
        self._meas = []

    def cancel(self):
        self.running = False

    def add_state(self, t, p_tcp):
        """One RocketState, already expressed in the tcp frame (None if RocketState.valid is false)."""
        if self.running and t >= self.t0:
            self._states.append(None if p_tcp is None else np.asarray(p_tcp, dtype=float))

    def add_measurement(self, t, detected, depth_valid, u, v, area):
        """One RocketMeasurement (pixel centroid and blob area from the detector)."""
        if self.running and t >= self.t0:
            self._meas.append((bool(detected), bool(depth_valid), float(u), float(v), float(area)))

    def update(self, t):
        """Call periodically. Returns a GraspResult once the window is over (and stops), else None."""
        if not self.running or t - self.t0 < self.verify_window:
            return None
        self.running = False
        return self.evaluate()

    def evaluate(self):
        valid = [p for p in self._states if p is not None]
        dets = [m for m in self._meas if m[0]]
        if not valid and not dets:
            return GraspResult('missed', 'none', reason='no rocket data in the window')

        depth_frac = np.mean([m[1] for m in dets]) if dets else 1.0
        state_ok = (len(valid) >= self.min_samples and len(valid) >= 0.5 * len(self._states))
        if state_ok and depth_frac >= self.depth_valid_min_fraction:
            res = self._check_3d(valid)
        else:
            res = self._check_2d(dets)
        if dets:   # where the blob sat while clamped: the reference for the image-plane slip watch
            res.held_uv = np.mean([[m[2], m[3]] for m in dets], axis=0)
            res.held_area = float(np.median([m[4] for m in dets]))
        return res

    def _check_3d(self, valid):
        P = np.array(valid)
        dist = np.linalg.norm(P - self.c_tcp, axis=1)
        mean_p = P.mean(axis=0)
        spread = float(np.sqrt(np.mean(np.sum((P - mean_p) ** 2, axis=1))))
        err = float(dist.mean())
        ok = err < self.hold_tol and spread < self.spread_tol
        reason = '' if ok else (f'mean error {err:.3f} m (tol {self.hold_tol})' if err >= self.hold_tol
                                else f'spread {spread:.3f} m (tol {self.spread_tol})')
        return GraspResult('holding' if ok else 'missed', '3d', err, spread, len(valid), reason, mean_p)

    def _check_2d(self, dets):
        if self.K is None or self.g_cam_tcp is None:
            return GraspResult('missed', '2d', samples=len(dets),
                               reason='no depth and no camera model (camera_info / TF) for the 2D check')
        if len(dets) < self.min_samples:
            return GraspResult('missed', '2d', samples=len(dets), reason='too few detections in the window')
        p_cam = (self.g_cam_tcp @ np.append(self.c_tcp, 1.0))[:3]
        uv0 = project_point(self.K, p_cam)
        if uv0 is None:
            return GraspResult('missed', '2d', samples=len(dets), reason='expected point is behind the camera')
        errs = np.array([np.hypot(m[2] - uv0[0], m[3] - uv0[1]) for m in dets])
        areas = np.array([m[4] for m in dets])
        good = (errs <= self.pixel_tol) & (areas >= self.min_hold_area_px)
        frac = float(good.mean())
        ok = frac >= self.min_good_fraction
        reason = '' if ok else (f'only {frac:.0%} of frames within {self.pixel_tol:.0f} px '
                                f'with area >= {self.min_hold_area_px:.0f} px')
        return GraspResult('holding' if ok else 'missed', '2d', float(errs.mean()), frac, len(dets), reason)


# ----------------------------------------------------------------------------- slip watch
class SlipWatch:
    """Detects the rocket being pulled out of the jaws while BRAKE / HOLD.

    Two drift checks, both debounced by slip_time (the drift must last LONGER than slip_time;
    any in-tolerance sample resets that check's timer, so one noisy frame does not count):

      3D, only for samples taken while depth is valid:
          |p_tcp - p_held| > slip_tol        (a clamped rocket sits still in the tcp frame)
      image plane, used when depth is NOT valid (normal in BRAKE / HOLD: the held rocket is
      closer to the wrist camera than its minimum depth, so 3D positions are only guesses):
          |[u, v] - [u, v]_held| > pixel_tol   or   area < area_frac * area_held
          (the camera is rigid on the wrist, so a held rocket's blob stays put; a yank moves it
          or shrinks it as the rocket leaves the jaws)

    plus: no rocket data at all for longer than lost_time -> slipped (a held rocket sits right in
    front of the wrist camera; if it vanished it was most likely yanked away -> fail safe).

    References: p_held / uv_held / area_held come from the grasp check window; any that are
    missing are taken from the first matching sample after start, so a biased depth guess does
    not look like a slip.
    """

    def __init__(self, slip_tol=0.05, slip_time=0.2, lost_time=0.5, pixel_tol=60.0, area_frac=0.4):
        self.slip_tol = float(slip_tol)
        self.slip_time = float(slip_time)
        self.lost_time = float(lost_time)
        self.pixel_tol = float(pixel_tol)
        self.area_frac = float(area_frac)
        self.p_held = None
        self.uv_held = None
        self.area_held = None
        self.drift = 0.0          # m, last 3D drift
        self.drift_px = 0.0       # px, last image drift
        self.area_ratio = 1.0     # last area / area_held
        self.reason = ''
        self._t_over = None       # 3D drift above tolerance since
        self._t_over_px = None    # image drift above tolerance since
        self._t_seen = None

    def start(self, t, p_held=None, uv_held=None, area_held=None):
        self.p_held = None if p_held is None else np.asarray(p_held, dtype=float)
        self.uv_held = None if uv_held is None else np.asarray(uv_held, dtype=float)
        self.area_held = None if area_held is None or area_held <= 0.0 else float(area_held)
        self.resume(t)

    def resume(self, t):
        """Restart the timers (e.g. on entering BRAKE / HOLD) without changing the references."""
        self._t_over = None
        self._t_over_px = None
        self._t_seen = float(t)
        self.reason = ''

    def update_position(self, t, p_tcp, depth_valid=True):
        """A rocket centroid in the tcp frame. Only used for the 3D check when depth_valid;
        a depth-less guess just counts as 'seen' and clears the 3D timer."""
        self._t_seen = float(t)
        if not depth_valid:
            self._t_over = None
            return
        p = np.asarray(p_tcp, dtype=float)
        if self.p_held is None:
            self.p_held = p.copy()
        self.drift = float(np.linalg.norm(p - self.p_held))
        if self.drift > self.slip_tol:
            if self._t_over is None:
                self._t_over = float(t)
        else:
            self._t_over = None

    def update_pixel(self, t, u, v, area, depth_valid=False):
        """A blob in the color image (centroid pixel, area). Checked only when depth is NOT valid;
        with valid depth the 3D check is in charge and this just counts as 'seen'."""
        self._t_seen = float(t)
        uv = np.array([u, v], dtype=float)
        if self.uv_held is None:
            self.uv_held = uv
        if self.area_held is None and area > 0.0:
            self.area_held = float(area)
        if depth_valid:
            self._t_over_px = None
            return
        self.drift_px = float(np.linalg.norm(uv - self.uv_held))
        self.area_ratio = float(area) / self.area_held if self.area_held else 1.0
        if self.drift_px > self.pixel_tol or self.area_ratio < self.area_frac:
            if self._t_over_px is None:
                self._t_over_px = float(t)
        else:
            self._t_over_px = None

    def update_seen(self, t):
        """The detector saw the rocket (even without a usable position)."""
        self._t_seen = float(t)

    def check(self, t):
        """True if the rocket slipped (reason in self.reason)."""
        if self._t_over is not None and t - self._t_over > self.slip_time:
            self.reason = f'drifted {self.drift:.3f} m (> {self.slip_tol}) for > {self.slip_time} s'
            return True
        if self._t_over_px is not None and t - self._t_over_px > self.slip_time:
            self.reason = (f'blob moved {self.drift_px:.0f} px (tol {self.pixel_tol:.0f}) / area at '
                           f'{self.area_ratio:.0%} of held (min {self.area_frac:.0%}) for > {self.slip_time} s')
            return True
        if self._t_seen is not None and t - self._t_seen > self.lost_time:
            self.reason = f'no rocket data for > {self.lost_time} s'
            return True
        return False
