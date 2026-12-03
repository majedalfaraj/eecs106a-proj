"""Synthetic tests for hsv_core: a rocket drawn as a solid rotated rectangle."""
import math

import cv2
import numpy as np
import pytest

from rocket_catcher.hsv_core import (
    HSVProfile, blob_stats, find_profile_path, find_rocket_blob, largest_blob, load_profile,
    make_mask, patch_hsv, profile_to_param_commands, save_profile, seed_from_pixel, threshold_hsv)

W, H = 640, 480


def hsv_to_bgr(h, s, v):
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


ORANGE = hsv_to_bgr(12, 230, 230)
RED_A = hsv_to_bgr(176, 230, 220)   # red just below 180
RED_B = hsv_to_bgr(3, 230, 220)     # red just above 0
CYAN = hsv_to_bgr(90, 230, 220)
BLUE = hsv_to_bgr(115, 230, 200)


def draw_rect(img, center, size, angle_deg, color):
    """Filled rotated rectangle; angle measured like cv2.boxPoints (degrees)."""
    pts = cv2.boxPoints((center, size, angle_deg)).astype(np.int32)
    cv2.fillPoly(img, [pts], color)


def scene(rocket_color=ORANGE, angle=20.0, distractor=True):
    img = np.full((H, W, 3), (60, 110, 60), np.uint8)              # green-gray background
    cv2.rectangle(img, (20, 20), (140, 200), BLUE, -1)              # big blue distractor
    if distractor:
        cv2.circle(img, (560, 400), 12, ORANGE, -1)                 # small same-color distractor
    draw_rect(img, (320, 240), (30, 160), angle, rocket_color)     # rocket: 30 x 160 px
    return img


def test_mask_and_largest_blob_pick_the_rocket():
    angle = 20.0
    blob_mask, mask = find_rocket_blob(scene(angle=angle), HSVProfile())
    assert blob_mask is not None
    assert mask[400, 560] > 0          # distractor passes the color test ...
    assert blob_mask[400, 560] == 0    # ... but is not the largest blob
    assert mask[100, 80] == 0          # blue rejected
    b = blob_stats(blob_mask)
    assert abs(b.u - 320) < 1.5 and abs(b.v - 240) < 1.5
    assert b.area_px == pytest.approx(30 * 160, rel=0.06)
    # box of size (w=30, h=160) rotated by +20 deg: long side along (-sin, cos)(20 deg) in (u, v)
    expected = np.array([-math.sin(math.radians(angle)), math.cos(math.radians(angle))])
    assert abs(abs(float(b.axis_uv @ expected)) - 1.0) < 1e-3
    assert b.axis_uv[1] <= 0           # points image-up
    assert b.elongation > 4.0
    assert b.half_length == pytest.approx(80, rel=0.05)


def test_min_area_rejects_small_blobs():
    img = np.full((H, W, 3), (60, 110, 60), np.uint8)
    cv2.circle(img, (300, 300), 6, ORANGE, -1)       # ~113 px
    blob, mask = find_rocket_blob(img, HSVProfile(min_area_px=150))
    assert mask.any() and blob is None
    assert largest_blob(np.zeros((10, 10), np.uint8), 1) is None


def test_morphology_removes_speckles():
    img = scene(distractor=False)
    rng = np.random.default_rng(0)
    ys, xs = rng.integers(0, H, 400), rng.integers(0, W, 400)
    img[ys, xs] = ORANGE                             # salt noise in the rocket color
    raw = threshold_hsv(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), HSVProfile())
    clean = make_mask(img, HSVProfile(morph_kernel=5))
    far = np.ones((H, W), bool)
    far[140:340, 220:420] = False                    # away from the rocket
    assert raw[far].sum() > 0 and clean[far].sum() == 0
    b = blob_stats(largest_blob(clean, 150))
    assert abs(b.u - 320) < 1.5 and abs(b.v - 240) < 1.5


def test_red_hue_wrap_around():
    img = np.full((H, W, 3), (60, 110, 60), np.uint8)
    cv2.rectangle(img, (300, 160), (340, 240), RED_A, -1)   # top half hue 176
    cv2.rectangle(img, (300, 241), (340, 320), RED_B, -1)   # bottom half hue 3
    cv2.rectangle(img, (500, 100), (600, 400), CYAN, -1)    # hue 90: inside [8, 170], must stay out
    wrap = HSVProfile(h_min=170, h_max=8, s_min=100, v_min=80, morph_kernel=3)
    assert wrap.wraps
    m = make_mask(img, wrap)
    assert m[200, 320] and m[280, 320] and not m[250, 550]
    b = blob_stats(largest_blob(m, 100))
    assert abs(b.v - 240) < 1.5 and b.area_px == pytest.approx(41 * 161, rel=0.03)
    # a non-wrapping range only gets the bottom half
    half = make_mask(img, HSVProfile(h_min=0, h_max=8, s_min=100, v_min=80, morph_kernel=3))
    assert half[280, 320] and not half[200, 320]


def test_seed_from_pixel():
    p = seed_from_pixel([3, 200, 230], margins=(10, 50, 50))
    assert (p.h_min, p.h_max) == (173, 13) and p.wraps
    assert (p.s_min, p.s_max, p.v_min, p.v_max) == (150, 250, 180, 255)
    p = seed_from_pixel([12, 30, 100], margins=(6, 50, 50), base=HSVProfile(name='x', min_area_px=7))
    assert (p.h_min, p.h_max, p.s_min, p.name, p.min_area_px) == (6, 18, 0, 'x', 7)
    assert seed_from_pixel([50, 100, 100], margins=(90, 10, 10)).h_max == 179


def test_click_seed_segments_red_rocket():
    img = np.full((H, W, 3), (60, 110, 60), np.uint8)
    cv2.rectangle(img, (300, 160), (340, 240), RED_A, -1)
    cv2.rectangle(img, (300, 241), (340, 320), RED_B, -1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pix = patch_hsv(hsv, 320, 241, radius=3)         # straddles 176 / 3 -> circular mean near 0
    assert pix[0] < 5 or pix[0] > 174
    prof = seed_from_pixel(pix, margins=(10, 60, 60))
    b = blob_stats(find_rocket_blob(img, prof)[0])
    assert b.area_px == pytest.approx(41 * 161, rel=0.03)


def test_profile_yaml_roundtrip_and_search(tmp_path):
    prof = HSVProfile(name='red', h_min=172, h_max=6, s_min=90, s_max=250, v_min=70, v_max=240,
                      morph_kernel=7, min_area_px=300)
    path = save_profile(prof, str(tmp_path / 'sub' / 'red.yaml'))
    assert load_profile(path) == prof
    other = tmp_path / 'share'
    other.mkdir()
    save_profile(HSVProfile(name='red', h_min=1), str(other / 'red.yaml'))
    # first directory wins
    assert find_profile_path('red', [str(tmp_path / 'sub'), str(other)]) == path
    assert find_profile_path('red', [str(tmp_path / 'nope'), str(other)]) == str(other / 'red.yaml')
    assert find_profile_path('blue', [str(other)]) is None
    cmds = profile_to_param_commands(prof)
    assert 'ros2 param set /rocket_detector h_min 172' in cmds and len(cmds) == 8


def test_shipped_orange_profile_loads():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    prof = load_profile(os.path.join(here, '..', 'config', 'rockets', 'orange.yaml'))
    assert prof == HSVProfile()       # yaml placeholder == dataclass defaults == node defaults


# ----------------------------------------------------------------------------- split blob (gripper finger)
GRAY = (128, 128, 128)


def split_scene(finger_u, distractor_at=None):
    """Horizontal rocket 300 x 40 px at v = 240 (u 170..470), a gray finger 30 px wide crossing it at finger_u."""
    img = np.full((H, W, 3), (60, 110, 60), np.uint8)
    cv2.rectangle(img, (170, 220), (469, 259), ORANGE, -1)
    cv2.rectangle(img, (finger_u - 15, 150), (finger_u + 14, 330), GRAY, -1)
    if distractor_at is not None:
        cv2.circle(img, distractor_at, 25, ORANGE, -1)
    return img


def test_largest_only_flips_between_the_pieces_of_a_split_rocket():
    """The finger moves a few px: 'largest component only' jumps from one piece to the other."""
    b1 = blob_stats(find_rocket_blob(split_scene(310), HSVProfile())[0])   # left piece bigger
    b2 = blob_stats(find_rocket_blob(split_scene(330), HSVProfile())[0])   # right piece bigger
    assert abs(b1.u - b2.u) > 100


def test_fragment_merge_gives_a_stable_centroid():
    for finger_u in (300, 310, 320, 330, 340):
        blob, _ = find_rocket_blob(split_scene(finger_u), HSVProfile(), merge_fraction=0.1, merge_max_gap_px=150)
        b = blob_stats(blob)
        assert abs(b.v - 239.5) < 1.0
        assert abs(b.u - 319.5) < 12.0, finger_u        # the finger hides 30 of 300 px, both pieces kept
        assert b.area_px == pytest.approx(270 * 40, rel=0.05)


def test_fragment_merge_ignores_small_or_far_pieces():
    # a same-color disc (area ~1960 px, > 10 % of a piece) 100+ px below the rocket
    img = split_scene(320, distractor_at=(320, 420))
    blob, _ = find_rocket_blob(img, HSVProfile(), merge_fraction=0.1, merge_max_gap_px=100)
    assert blob[420, 320] == 0 and blob[240, 200] > 0 and blob[240, 440] > 0
    # no gap limit: it would be merged ...
    blob, _ = find_rocket_blob(img, HSVProfile(), merge_fraction=0.1, merge_max_gap_px=0)
    assert blob[420, 320] > 0
    # ... unless it is too small relative to the largest piece
    blob, _ = find_rocket_blob(img, HSVProfile(), merge_fraction=0.5, merge_max_gap_px=0)
    assert blob[420, 320] == 0
    # merge_fraction 0 = old behaviour (largest component only)
    blob, _ = find_rocket_blob(img, HSVProfile(), merge_fraction=0.0)
    assert (blob[240, 200] > 0) != (blob[240, 440] > 0)
