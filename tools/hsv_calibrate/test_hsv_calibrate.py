"""Tests for hsv_calibrate.py (no ROS): python3 -m pytest -q tools/hsv_calibrate"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hsv_calibrate as hc  # noqa: E402


def make_scene(rocket_hue, brightness, seed, rocket=True, clutter=True):
    """A 320x240 BGR image: noisy grey/brown background, an optional rocket rectangle with
    shading, and clutter (a desaturated near-hue patch and a bright different-hue patch)."""
    rng = np.random.default_rng(seed)
    hsv = np.zeros((240, 320, 3), np.uint8)
    hsv[..., 0] = rng.integers(90, 130, (240, 320))          # bluish-grey background
    hsv[..., 1] = rng.integers(0, 50, (240, 320))
    hsv[..., 2] = rng.integers(60, 200, (240, 320))
    if clutter:
        hsv[20:80, 200:300] = (rocket_hue + 8) % 180, 70, 150   # skin/wood-like: near hue, low sat
        hsv[150:220, 220:300] = 60, 200, 220                    # green box
    box = None
    if rocket:
        y0, x0, h, w = 60, 80, 120, 40
        hue = (rocket_hue + rng.integers(-4, 5, (h, w))) % 180
        sat = np.clip(rng.normal(215, 15, (h, w)), 0, 255)
        shade = np.linspace(0.6, 1.0, w)[None, :]               # one side in shadow
        val = np.clip(rng.normal(230, 10, (h, w)) * shade * brightness, 0, 255)
        hsv[y0:y0 + h, x0:x0 + w, 0] = hue
        hsv[y0:y0 + h, x0:x0 + w, 1] = sat
        hsv[y0:y0 + h, x0:x0 + w, 2] = val
        box = [x0 - 6, y0 - 6, w + 12, h + 12]                   # loose box, like a person draws
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), box


def write_set(folder, rocket_hue):
    labels = {}
    for i, b in enumerate([1.0, 0.8, 0.6, 0.45]):               # lighting from bright to dim
        img, box = make_scene(rocket_hue, b, i)
        cv2.imwrite(os.path.join(folder, f'shot_{i}.png'), img)
        labels[f'shot_{i}.png'] = [box]
    img, _ = make_scene(rocket_hue, 1.0, 99, rocket=False)       # background-only shot
    cv2.imwrite(os.path.join(folder, 'bg.png'), img)
    labels['bg.png'] = []
    with open(os.path.join(folder, hc.LABELS_FILE), 'w') as f:
        json.dump(labels, f)
    return labels


def test_hue_helpers():
    assert hc.hue_dist(2, 178) == 4
    assert hc.circular_median_hue([176, 178, 1, 3, 2]) in (0, 1, 2, 178, 179)
    assert hc.hue_window(2, 5) == (177, 7)
    hsv = np.array([[178, 200, 200], [5, 200, 200], [20, 200, 200], [2, 10, 200]])
    assert hc.hsv_mask(hsv, 175, 8, 100, 100).tolist() == [True, True, False, False]


def test_fit_orange_across_lighting(tmp_path):
    labels = write_set(str(tmp_path), rocket_hue=12)
    pos, neg, w = hc.collect_samples(str(tmp_path), labels)
    r = hc.fit_range(pos, neg, neg_weight=w, beta=0.5)
    assert r['h_min'] < r['h_max'] and r['h_min'] <= 8 and r['h_max'] >= 16
    assert r['s_min'] >= 40                                    # never trusts washed-out hue
    for name, boxes in labels.items():
        bgr, hsv, s = hc.read_hsv(os.path.join(str(tmp_path), name))
        ev = hc.evaluate_image(hsv, boxes, r)
        if boxes:
            assert ev['recall'] > 0.9, (name, ev['recall'])      # dim shots too
        assert ev['fp_pixels'] < 50, (name, ev['fp_pixels'])     # clutter rejected


def test_fit_red_wraps(tmp_path):
    labels = write_set(str(tmp_path), rocket_hue=1)
    pos, neg, w = hc.collect_samples(str(tmp_path), labels)
    r = hc.fit_range(pos, neg, neg_weight=w)
    assert r['h_min'] > r['h_max']                               # wraps through 0
    assert r['recall'] > 0.9


def test_bad_hand_range_scores_worse(tmp_path):
    labels = write_set(str(tmp_path), rocket_hue=12)
    pos, neg, w = hc.collect_samples(str(tmp_path), labels)
    best = hc.fit_range(pos, neg, neg_weight=w, beta=0.5)
    loose = dict(h_min=0, h_max=30, s_min=40, v_min=40)          # catches the skin-like patch
    bgr, hsv, _ = hc.read_hsv(os.path.join(str(tmp_path), 'shot_0.png'))
    assert hc.evaluate_image(hsv, labels['shot_0.png'], loose)['fp_pixels'] > 1000
    assert hc.evaluate_image(hsv, labels['shot_0.png'], best)['fp_pixels'] < 50


def test_cli_fit_and_check(tmp_path, capsys):
    write_set(str(tmp_path), rocket_hue=12)
    hc.main(['fit', '--images', str(tmp_path), '--color', 'orange'])
    out = tmp_path / 'hsv_calibrate_out'
    assert (out / 'orange.yaml').exists() and (out / 'shot_0_overlay.png').exists()
    text = (out / 'orange.yaml').read_text()
    assert '/**:' in text and 'rocket_h_min' in text
    hc.main(['check', '--images', str(tmp_path), '--profile', str(out / 'orange.yaml')])
    hc.main(['check', '--images', str(tmp_path), '--h_min', '0', '--h_max', '30', '--s_min', '40', '--v_min', '40'])
    assert 'ros2 param set /process_pointcloud rocket_h_min' in capsys.readouterr().out
