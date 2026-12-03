"""Gripper bookkeeping for the Rocket Catcher (module 8). Pure Python + numpy, no ROS.

The course gripper is driven by ONE service, /toggle_gripper (std_srvs/Trigger, see Lab 5
planning/main.py). It only flips the jaws and its response is just (success, message):
there is no topic that tells us where the fingers are. So this module keeps its own model
of the jaws and times the motion:

    GripperStateMachine   open / opening / closing / closed (+ holding / missed / slipped),
                          decides when a toggle is needed and rolls back on a failed toggle.
    JawRegion             where the centroid of a rocket that goes through the jaw gap can be
                          (tcp frame and wrist-camera image), shared by the two checks below.
    GraspChecker          after the jaws close (supervisor mode VERIFY): is the rocket really
                          between the fingers? 3D check in the grasp_tcp frame, 2D image-plane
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


def held_axis_tcp(approach_axis, closing_axis, R_base_tcp=None):
    """Unit rocket axis n (tail -> nose) in the grasp_tcp frame while the rocket is held.

    The rocket body is perpendicular to both the approach direction and the jaw closing direction,
    so n = +-(approach x closing). The sign is picked so the axis points UP in base_link (the rocket
    hangs nose-up): (R_base_tcp n)_z >= 0. Without R_base_tcp the +(approach x closing) sign is used.
    """
    a = axis_vector(approach_axis)
    c = axis_vector(closing_axis)
    if abs(float(a @ c)) > 1e-9:
        raise ValueError('approach_axis and closing_axis must be perpendicular')
    n = np.cross(a, c)
    if R_base_tcp is not None and (np.asarray(R_base_tcp) @ n)[2] < 0.0:
        n = -n
    return n


def expected_centroid_tcp(approach_axis, closing_axis, grasp_offset, R_base_tcp=None):
    """Where the rocket centroid should be, in the grasp_tcp frame, when the rocket is held as planned.

    The fingertip center (tcp origin) sits on the grasp point p_grasp = c + grasp_offset * n
    (n = held_axis_tcp, tail -> nose, pointing up), hence with p_grasp = 0:   c_tcp = -grasp_offset * n.
    """
    return -float(grasp_offset) * held_axis_tcp(approach_axis, closing_axis, R_base_tcp)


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


# ----------------------------------------------------------------------------- jaw region
class JawRegion:
    """Where the rocket centroid can be while the rocket is between the jaws (geometry only: every
    test takes its own tolerance, so the grasp check and the slip watch can share one region).

    Why a region and not a point: a held rocket goes THROUGH the jaw gap, but
      * it may be grasped anywhere along its body (the grasp point is not exactly where we aimed),
      * it can pivot in the jaws (two pads hold a cylinder by friction only), and
      * the gripper housing and the image border hide part of it, so the centroid of the VISIBLE
        pixels slides along the body (with the tilted wrist camera that is 45-220 px in the image).
    What does not change: the body still passes through the grasp point. So the centroid lies in a
    double cone with its apex at the grasp point, its axis along n (held_axis_tcp), half-angle max_tilt,
    cut at |s| <= rocket_length (the centroid and the grasp point are both on the body).

    3D, in the tcp frame:   s = n . (p - apex)          (along the body)
                            d = |(p - apex) - s n|      (perpendicular to it)
        inside  <=>  |s| <= L + tol   and   d <= tol + min(|s|, L) tan(max_tilt)
    Image: the same test after the pinhole projection [u v 1]^T ~ K (g_cam_tcp p): apex a0 = pi(apex),
    ends a+ / a- = pi(apex +- L n), unit direction e = (a+ - a-) / |a+ - a-|, then
        along = (uv - a0) . e,   perp = |(uv - a0) x e|,   same inequality in pixels.
    A rocket that missed sits in front of / beside the jaws: far from the axis line, so outside.

    Without an axis (axis_tcp=None) the region shrinks to a ball / disc of radius tol around center_tcp
    (the old fixed-point check).
    """

    def __init__(self, center_tcp, axis_tcp=None, rocket_length=0.15, max_tilt_deg=20.0, g_cam_tcp=None, K=None):
        self.center = np.asarray(center_tcp, dtype=float)
        self.length = float(rocket_length)
        self.tan_tilt = float(np.tan(np.radians(max_tilt_deg)))
        if axis_tcp is None or np.linalg.norm(axis_tcp) < 1e-9:
            self.n = None
            self.apex = self.center.copy()
        else:
            self.n = np.asarray(axis_tcp, dtype=float) / np.linalg.norm(axis_tcp)
            # the point of the axis line through center_tcp that is closest to the tcp origin = the grasp point
            self.apex = self.center - (self.center @ self.n) * self.n
        # image-plane version (needs the camera model)
        self.a0 = self.e = None
        self.along_lo = self.along_hi = 0.0
        if g_cam_tcp is not None and K is not None:
            g = np.asarray(g_cam_tcp, dtype=float)
            K = np.asarray(K, dtype=float)
            cam = lambda p: (g @ np.append(p, 1.0))[:3]   # noqa: E731  p_cam = g_cam_tcp p_tcp
            self.a0 = project_point(K, cam(self.apex))
            if self.a0 is not None and self.n is not None:
                ends = [project_point(K, cam(self.apex + s * self.length * self.n)) for s in (1.0, -1.0)]
                ends = [self.a0 if a is None else a for a in ends]   # an end behind the camera: stop at the apex
                d = ends[0] - ends[1]
                if np.linalg.norm(d) > 1e-6:
                    self.e = d / np.linalg.norm(d)
                    self.along_hi = float((ends[0] - self.a0) @ self.e)
                    self.along_lo = float((ends[1] - self.a0) @ self.e)

    @property
    def has_image(self):
        return self.a0 is not None

    def coords_3d(self, p_tcp):
        """(s, d): along / perpendicular distance (m) of a tcp-frame point from the held axis."""
        r = np.asarray(p_tcp, dtype=float) - self.apex
        if self.n is None:
            return 0.0, float(np.linalg.norm(r))
        s = float(r @ self.n)
        return s, float(np.linalg.norm(r - s * self.n))

    def inside_3d(self, p_tcp, tol):
        """True if a centroid at p_tcp (tcp frame) can belong to a rocket between the jaws."""
        s, d = self.coords_3d(p_tcp)
        if abs(s) > self.length + tol:
            return False
        return d <= tol + min(abs(s), self.length) * self.tan_tilt

    def coords_px(self, uv):
        """(along, perp) in pixels of an image point from the projected held axis (needs has_image)."""
        r = np.asarray(uv, dtype=float) - self.a0
        if self.e is None:
            return 0.0, float(np.linalg.norm(r))
        along = float(r @ self.e)
        return along, float(abs(r[0] * self.e[1] - r[1] * self.e[0]))

    def inside_px(self, uv, tol):
        """True if a blob centroid at uv (pixels) can belong to a rocket between the jaws."""
        along, perp = self.coords_px(uv)
        if along < self.along_lo - tol or along > self.along_hi + tol:
            return False
        reach = max(abs(self.along_lo), abs(self.along_hi))
        return perp <= tol + min(abs(along), reach) * self.tan_tilt


# ----------------------------------------------------------------------------- grasp check
@dataclass
class GraspResult:
    result: str                 # 'holding' or 'missed'
    method: str                 # '3d', '2d' or 'none'
    error: float = float('nan')     # 3d: distance of the mean centroid from the held axis (m); 2d: mean px from it
    spread: float = float('nan')    # 3d: RMS scatter of p_tcp around its mean (m); 2d: RMS scatter of the blob (px)
    samples: int = 0
    reason: str = ''
    held_p_tcp: np.ndarray = field(default=None)   # 3d: mean rocket centroid in tcp (slip reference)
    held_uv: np.ndarray = field(default=None)      # mean blob centroid [u, v] in the window (image slip reference)
    held_area: float = None                        # median blob area in the window (px)
    good_fraction: float = float('nan')            # 2d: share of frames inside the jaw region with enough area
    region: 'JawRegion' = None                     # the jaw region used (the slip watch reuses it)


class GraspChecker:
    """Decides 'holding' vs 'missed' over a short window after the jaws close.

    Both checks ask the same question: is the rocket centroid inside the JawRegion (see there), i.e. could
    it belong to a rocket whose body passes through the jaw gap? And is it sitting still? (A clamped
    rocket moves WITH the gripper, so it is fixed in the tcp frame and in the wrist-camera image.)

    3D check: every valid RocketState gives the centroid in the tcp frame p_i = g_base_tcp^-1 p_rocket.
        holding  <=>  mean_i p_i inside the jaw region (tolerance hold_tol)  and  RMS spread < spread_tol

    2D fallback (depth is often gone this close: RocketState invalid, or most detections in the
    window have depth_valid=false), with the blob centroid [u v] of each detected frame:
        a frame is good  <=>  [u v] inside the projected jaw region (tolerance pixel_tol)
                              and blob area >= min_hold_area_px
        holding  <=>  >= min_good_fraction of the frames are good
                      and the RMS scatter of [u v] around its mean <= pixel_spread_tol
    The region (not the projected expected centroid) is what makes this work when the gripper housing
    hides part of the held rocket: the visible centroid moves ALONG the body, not away from it.

    No rocket data at all in the window -> 'missed' (fail safe: the supervisor retries).
    """

    def __init__(self, verify_window=0.3, hold_tol=0.025, spread_tol=0.01, pixel_tol=40.0,
                 min_hold_area_px=1500.0, min_samples=3, min_good_fraction=0.8,
                 depth_valid_min_fraction=0.5, max_tilt_deg=20.0, pixel_spread_tol=15.0, rocket_length=0.15):
        self.verify_window = float(verify_window)
        self.hold_tol = float(hold_tol)
        self.spread_tol = float(spread_tol)
        self.pixel_tol = float(pixel_tol)
        self.min_hold_area_px = float(min_hold_area_px)
        self.min_samples = int(min_samples)
        self.min_good_fraction = float(min_good_fraction)
        self.depth_valid_min_fraction = float(depth_valid_min_fraction)
        self.max_tilt_deg = float(max_tilt_deg)
        self.pixel_spread_tol = float(pixel_spread_tol)
        self.rocket_length = float(rocket_length)
        self.running = False
        self.t0 = None
        self.c_tcp = None
        self.g_cam_tcp = None
        self.K = None
        self.region = None
        self._states = []          # p_tcp (3,) or None for an invalid RocketState
        self._meas = []            # (detected, depth_valid, u, v, area)

    def start(self, t, c_tcp, g_cam_tcp=None, K=None, axis_tcp=None):
        """Begin a check window at time t. c_tcp: expected centroid (expected_centroid_tcp); axis_tcp: held
        rocket axis n (held_axis_tcp; None = old fixed-point check around c_tcp). g_cam_tcp (4x4) and
        K (3x3) enable the 2D fallback."""
        self.running = True
        self.t0 = float(t)
        self.c_tcp = np.asarray(c_tcp, dtype=float)
        self.g_cam_tcp = None if g_cam_tcp is None else np.asarray(g_cam_tcp, dtype=float)
        self.K = None if K is None else np.asarray(K, dtype=float)
        self.region = JawRegion(self.c_tcp, axis_tcp, self.rocket_length, self.max_tilt_deg, self.g_cam_tcp, self.K)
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
            return GraspResult('missed', 'none', reason='no rocket data in the window', region=self.region)

        depth_frac = np.mean([m[1] for m in dets]) if dets else 1.0
        state_ok = (len(valid) >= self.min_samples and len(valid) >= 0.5 * len(self._states))
        if state_ok and depth_frac >= self.depth_valid_min_fraction:
            res = self._check_3d(valid)
        else:
            res = self._check_2d(dets)
        if dets:   # where the blob sat while clamped: the reference for the image-plane slip watch
            res.held_uv = np.mean([[m[2], m[3]] for m in dets], axis=0)
            res.held_area = float(np.median([m[4] for m in dets]))
        res.region = self.region
        return res

    def _check_3d(self, valid):
        P = np.array(valid)
        mean_p = P.mean(axis=0)
        spread = float(np.sqrt(np.mean(np.sum((P - mean_p) ** 2, axis=1))))
        s, err = self.region.coords_3d(mean_p)
        inside = self.region.inside_3d(mean_p, self.hold_tol)
        ok = inside and spread < self.spread_tol
        reason = '' if ok else (f'centroid {err:.3f} m off the jaw axis / {s:+.3f} m along it '
                                f'(tol {self.hold_tol}, tilt {self.max_tilt_deg:.0f} deg)' if not inside
                                else f'spread {spread:.3f} m (tol {self.spread_tol})')
        return GraspResult('holding' if ok else 'missed', '3d', err, spread, len(valid), reason, mean_p)

    def _check_2d(self, dets):
        if not self.region.has_image:
            return GraspResult('missed', '2d', samples=len(dets),
                               reason='no depth and no camera model (camera_info / TF) for the 2D check')
        if len(dets) < self.min_samples:
            return GraspResult('missed', '2d', samples=len(dets), reason='too few detections in the window')
        uv = np.array([[m[2], m[3]] for m in dets])
        areas = np.array([m[4] for m in dets])
        perp = np.array([self.region.coords_px(x)[1] for x in uv])
        inside = np.array([self.region.inside_px(x, self.pixel_tol) for x in uv])
        good = inside & (areas >= self.min_hold_area_px)
        frac = float(good.mean())
        spread = float(np.sqrt(np.mean(np.sum((uv - uv.mean(axis=0)) ** 2, axis=1))))
        ok = frac >= self.min_good_fraction and spread <= self.pixel_spread_tol
        if frac < self.min_good_fraction:
            reason = (f'only {frac:.0%} of frames inside the jaw region (tol {self.pixel_tol:.0f} px, '
                      f'tilt {self.max_tilt_deg:.0f} deg) with area >= {self.min_hold_area_px:.0f} px')
        elif not ok:
            reason = f'blob not still: RMS scatter {spread:.1f} px (tol {self.pixel_spread_tol:.0f})'
        else:
            reason = ''
        return GraspResult('holding' if ok else 'missed', '2d', float(perp.mean()), spread, len(dets), reason,
                           good_fraction=frac)


# ----------------------------------------------------------------------------- slip watch
class SlipWatch:
    """Detects the rocket being pulled out of the jaws while BRAKE / HOLD.

    Two position checks, both debounced by slip_time (the condition must last LONGER than slip_time;
    any in-tolerance sample resets that check's timer, so one noisy frame does not count):

      3D, only for samples taken while depth is valid:
          the centroid p_tcp has left the jaw region (tolerance slip_tol)
      image plane, used when depth is NOT valid (normal in BRAKE / HOLD: the held rocket is
      closer to the wrist camera than its minimum depth, so 3D positions are only guesses):
          the blob centroid has left the projected jaw region (tolerance pixel_tol)
          or   area < area_frac * area_held  (the rocket leaves the near field of the camera)

    The jaw region (see JawRegion, built by the grasp check) is where the centroid of a rocket that goes
    through the jaw gap can be. It is used instead of "the blob must stay where it was at grasp time"
    because a held rocket does not sit perfectly still in the image: it pivots in the jaws and parts
    of it appear / disappear behind the housing, which moves the visible centroid ~100 px ALONG the
    body while the rocket is still held. A rocket that really left ends up beside / in front of the jaws
    (outside the region), far from the camera (small area), or out of view (lost).
    Without a region (start(..., region=None)) both checks fall back to the drift from the grasp-time
    reference: |p_tcp - p_held| > slip_tol, |[u v] - [u v]_held| > pixel_tol.

    plus: no rocket data at all for longer than lost_time -> slipped (a held rocket sits right in
    front of the wrist camera; if it vanished it was most likely yanked away -> fail safe).

    References: area_held (and p_held / uv_held in the fallback) come from the grasp check window;
    any that are missing are taken from the first matching sample after start.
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
        self.region = None
        self.drift = 0.0          # m, last 3D distance (region: from the held axis; fallback: from p_held)
        self.drift_px = 0.0       # px, last image distance (region: from the projected axis; fallback: from uv_held)
        self.out_px = False       # last blob centroid outside the projected jaw region / pixel tolerance
        self.area_ratio = 1.0     # last area / area_held
        self.reason = ''
        self._t_over = None       # 3D drift above tolerance since
        self._t_over_px = None    # image drift above tolerance since
        self._t_seen = None

    def start(self, t, p_held=None, uv_held=None, area_held=None, region=None):
        self.p_held = None if p_held is None else np.asarray(p_held, dtype=float)
        self.uv_held = None if uv_held is None else np.asarray(uv_held, dtype=float)
        self.area_held = None if area_held is None or area_held <= 0.0 else float(area_held)
        self.region = region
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
        if self.region is not None:
            self.drift = self.region.coords_3d(p)[1]
            out = not self.region.inside_3d(p, self.slip_tol)
        else:
            if self.p_held is None:
                self.p_held = p.copy()
            self.drift = float(np.linalg.norm(p - self.p_held))
            out = self.drift > self.slip_tol
        if out:
            if self._t_over is None:
                self._t_over = float(t)
        else:
            self._t_over = None

    def update_pixel(self, t, u, v, area, depth_valid=False):
        """A blob in the color image (centroid pixel, area). The area check always runs (it needs no depth);
        the centroid check only when depth is NOT valid (with valid depth the 3D check is in charge)."""
        self._t_seen = float(t)
        uv = np.array([u, v], dtype=float)
        if self.uv_held is None:
            self.uv_held = uv
        if self.area_held is None and area > 0.0:
            self.area_held = float(area)
        self.area_ratio = float(area) / self.area_held if self.area_held else 1.0
        self.out_px = False
        if not depth_valid:
            if self.region is not None and self.region.has_image:
                self.drift_px = self.region.coords_px(uv)[1]
                self.out_px = not self.region.inside_px(uv, self.pixel_tol)
            else:
                self.drift_px = float(np.linalg.norm(uv - self.uv_held))
                self.out_px = self.drift_px > self.pixel_tol
        if self.out_px or self.area_ratio < self.area_frac:
            if self._t_over_px is None:
                self._t_over_px = float(t)
        else:
            self._t_over_px = None

    def update_seen(self, t):
        """The detector saw the rocket (even without a usable position)."""
        self._t_seen = float(t)

    def check(self, t):
        """True if the rocket slipped (reason in self.reason)."""
        where = 'off the jaw axis' if self.region is not None else 'from the held position'
        if self._t_over is not None and t - self._t_over > self.slip_time:
            self.reason = f'drifted {self.drift:.3f} m {where} (tol {self.slip_tol}) for > {self.slip_time} s'
            return True
        if self._t_over_px is not None and t - self._t_over_px > self.slip_time:
            what = (f'blob {self.drift_px:.0f} px {where}' + (' (outside)' if self.out_px else '')
                    if self.region is not None and self.region.has_image
                    else f'blob moved {self.drift_px:.0f} px')
            self.reason = (f'{what} (tol {self.pixel_tol:.0f}) / area at {self.area_ratio:.0%} of held '
                           f'(min {self.area_frac:.0%}) for > {self.slip_time} s')
            return True
        if self._t_seen is not None and t - self._t_seen > self.lost_time:
            self.reason = f'no rocket data for > {self.lost_time} s'
            return True
        return False
