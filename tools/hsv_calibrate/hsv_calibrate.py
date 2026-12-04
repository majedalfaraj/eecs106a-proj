#!/usr/bin/env python3
"""Standalone HSV calibration for the rocket. NEW tool: no lab file covers it.

It does not import or change anything in src/rocket_catcher, and the hsv_tuner there is untouched.
It needs only numpy, opencv-python and pyyaml. rclpy is used only by `capture --topic`.

Idea: instead of dragging sliders until the mask "looks right", you draw boxes around the rocket
in photos taken under different lighting. The tool then searches for the HSV range that keeps the
most rocket pixels while letting through the fewest background pixels, across all photos at once.
Photos with no rocket at all (just the background) are useful too: every pixel in them counts
as background.

Steps (run from anywhere):
  1. capture  save frames from the RealSense (or any camera) into a folder
       python3 hsv_calibrate.py capture --out shots/ --topic /camera/camera/color/image_raw   (ROS sourced)
       python3 hsv_calibrate.py capture --out shots/ --camera 0                                (OpenCV device)
     Space saves a frame, q quits. Vary the lighting, distance, rocket angle and background.
  2. label    draw boxes around the rocket in every image (Enter/Space confirms a box, Esc ends
     the image; an image with no box counts as background only). Labels go to shots/labels.json.
       python3 hsv_calibrate.py label --images shots/
  3. fit      search the best range, save overlays, a profile yaml and `ros2 param set` lines
       python3 hsv_calibrate.py fit --images shots/ --color orange
  4. check    score any range (e.g. the one you found by hand) on the same labelled photos
       python3 hsv_calibrate.py check --images shots/ --h_min 5 --h_max 22 --s_min 120 --v_min 80

The range format is the one process_pointcloud uses (OpenCV HSV: hue 0..179, sat/val 0..255;
rocket_h_min > rocket_h_max means the hue range wraps through 0, for red), so the yaml this
writes can be used as config/rockets/<color>.yaml.

ASSUMPTION: photos should come from the RealSense color stream under lab lighting; a phone
camera has different color processing, so its numbers are only a rough starting point.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    sys.exit('hsv_calibrate needs opencv-python: pip install opencv-python')

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
LABELS_FILE = 'labels.json'


# ============================================================================ pure math (tested)
def hue_dist(h, center):
    """Circular distance on OpenCV's 0..179 hue circle."""
    d = np.abs(np.asarray(h, dtype=int) - int(center)) % 180
    return np.minimum(d, 180 - d)


def circular_median_hue(h):
    """Hue (0..179) minimising the summed circular distance to the samples."""
    h = np.asarray(h, dtype=int).ravel()
    if h.size == 0:
        return 0
    counts = np.bincount(h % 180, minlength=180)
    best, best_cost = 0, None
    for c in range(180):
        cost = float(np.sum(counts * hue_dist(np.arange(180), c)))
        if best_cost is None or cost < best_cost:
            best, best_cost = c, cost
    return best


def hue_window(center, half_width):
    """(h_min, h_max) in process_pointcloud's format for center +- half_width (wraps through 0)."""
    half_width = int(min(max(half_width, 0), 89))
    return (int(center) - half_width) % 180, (int(center) + half_width) % 180


def hsv_mask(hsv, h_min, h_max, s_min, v_min):
    """Same rule as process_pointcloud: hue in [h_min, h_max] (wrapping if h_min > h_max),
    sat >= s_min and val >= v_min."""
    hsv = np.asarray(hsv)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if int(h_min) > int(h_max):
        hue_ok = (h >= h_min) | (h <= h_max)
    else:
        hue_ok = (h >= h_min) & (h <= h_max)
    return hue_ok & (s >= s_min) & (v >= v_min)


def object_pixels(hsv_box, min_sat=40, hue_tol=25):
    """Rocket pixels inside a labelled box: boxes always include some background, so keep only the
    pixels near the box's dominant (saturated) hue. Returns an (N, 3) array."""
    px = np.asarray(hsv_box).reshape(-1, 3)
    sat = px[px[:, 1] >= min_sat]
    if len(sat) < 20:
        return px[:0]
    c = circular_median_hue(sat[:, 0])
    return sat[hue_dist(sat[:, 0], c) <= hue_tol]


def box_masks(shape, boxes, margin=8):
    """(inside, outside) boolean masks for a list of (x, y, w, h) boxes. Pixels within `margin`
    of a box are in neither (the box edge is uncertain)."""
    inside = np.zeros(shape[:2], dtype=bool)
    grown = np.zeros(shape[:2], dtype=bool)
    H, W = shape[:2]
    for x, y, w, h in boxes:
        x, y, w, h = int(x), int(y), int(w), int(h)
        inside[max(y, 0):min(y + h, H), max(x, 0):min(x + w, W)] = True
        grown[max(y - margin, 0):min(y + h + margin, H), max(x - margin, 0):min(x + w + margin, W)] = True
    return inside, ~grown


def _suffix_counts(sv, s_edges, v_edges):
    """counts[i, j] = number of samples with s >= s_edges[i] and v >= v_edges[j]."""
    if len(sv) == 0:
        return np.zeros((len(s_edges), len(v_edges)))
    si = np.searchsorted(s_edges, sv[:, 0], side='right') - 1
    vi = np.searchsorted(v_edges, sv[:, 1], side='right') - 1
    hist = np.zeros((len(s_edges), len(v_edges)))
    np.add.at(hist, (si, vi), 1.0)
    return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]


def fit_range(pos, neg, neg_weight=1.0, beta=1.0, step=5, max_half_width=45, center=None,
              min_sat=40, tie_tol=0.01, hue_margin=3):
    """Search the HSV range (process_pointcloud's 4 numbers) with the best F-beta score.

    pos: (N, 3) rocket HSV samples. neg: (M, 3) background samples, each standing for
    `neg_weight` real pixels (when subsampled). beta < 1 favors fewer background pixels.
    min_sat: lowest S threshold considered (hue is noise for washed-out pixels).
    Many ranges usually score (almost) the same. Among those within tie_tol of the best, the hue
    window is the narrowest one plus hue_margin, and S/V are the middle of the plateau, so new
    lighting has margin on both sides
    (ASSUMPTION: a margin heuristic, not from course material).
    Returns a dict with h_min, h_max, s_min, v_min, center, half_width, recall, precision,
    fp_pixels, score."""
    pos = np.asarray(pos, dtype=int).reshape(-1, 3)
    neg = np.asarray(neg, dtype=int).reshape(-1, 3)
    if len(pos) == 0:
        raise ValueError('no rocket pixels: label some boxes first')
    if center is None:
        center = circular_median_hue(pos[:, 0])
    s_edges = np.arange(0, 256, step)
    v_edges = np.arange(0, 256, step)
    pos_hd = hue_dist(pos[:, 0], center)
    neg_hd = hue_dist(neg[:, 0], center) if len(neg) else np.zeros(0, dtype=int)
    b2 = beta * beta
    widths = list(range(2, max_half_width + 1))
    table = []
    for hw in widths:
        P = _suffix_counts(pos[pos_hd <= hw][:, 1:], s_edges, v_edges)
        N = (_suffix_counts(neg[neg_hd <= hw][:, 1:], s_edges, v_edges) * neg_weight
             if len(neg) else np.zeros_like(P))
        recall = P / len(pos)
        precision = np.where(P + N > 0, P / np.maximum(P + N, 1e-9), 0.0)
        score = np.where(precision + recall > 0,
                         (1 + b2) * precision * recall / np.maximum(b2 * precision + recall, 1e-12), 0.0)
        score[s_edges < min_sat, :] = -1.0
        table.append((score, recall, precision, N))
    scores = np.stack([t[0] for t in table])                  # (width, s, v)
    best_score = float(scores.max())
    good = scores >= best_score - tie_tol * max(best_score, 1e-9)
    gk = np.nonzero(good.any(axis=(1, 2)))[0]
    # hue: the narrowest good width plus a small margin (a wide hue window would let in other
    # colors that simply were not in the photos)
    k = int(min(gk[0] + hue_margin, gk[-1]))
    gi = np.nonzero(good[k].any(axis=1))[0]
    i = int(gi[len(gi) // 2])                                  # middle S threshold
    gj = np.nonzero(good[k][i])[0]
    j = int(gj[len(gj) // 2])                                  # middle V threshold
    score, recall, precision, N = table[k]
    h_min, h_max = hue_window(center, widths[k])
    return dict(h_min=h_min, h_max=h_max, s_min=int(s_edges[i]), v_min=int(v_edges[j]),
                center=int(center), half_width=widths[k], recall=float(recall[i, j]),
                precision=float(precision[i, j]), fp_pixels=float(N[i, j]), score=float(score[i, j]))


def evaluate_image(hsv, boxes, rng_, margin=8):
    """Per-image numbers for a range: recall on rocket pixels, background pixels let through,
    and the largest connected background blob (what survives min_points/clustering)."""
    mask = hsv_mask(hsv, rng_['h_min'], rng_['h_max'], rng_['s_min'], rng_['v_min'])
    inside, outside = box_masks(hsv.shape, boxes, margin)
    obj = np.zeros(hsv.shape[:2], dtype=bool)
    for x, y, w, h in boxes:
        sub = hsv[int(y):int(y + h), int(x):int(x + w)]
        if sub.size == 0:
            continue
        keep = object_pixels(sub)
        if len(keep):
            c = circular_median_hue(keep[:, 0])
            region = (hue_dist(sub[..., 0], c) <= 25) & (sub[..., 1] >= 40)
            obj[int(y):int(y + h), int(x):int(x + w)] |= region
    fp = mask & outside
    n_obj = int(obj.sum())
    largest = 0
    if fp.any():
        n, _, stats, _ = cv2.connectedComponentsWithStats(fp.astype(np.uint8), connectivity=8)
        if n > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return dict(recall=float((mask & obj).sum() / n_obj) if n_obj else None,
                fp_pixels=int(fp.sum()), fp_frac=float(fp.sum() / max(outside.sum(), 1)),
                largest_fp_blob=largest, mask=mask, obj=obj, fp=fp)


def profile_yaml(r, color='', note=''):
    """config/rockets/<color>.yaml text, same format as the package's rocket profiles."""
    lines = [
        f'# Rocket HSV profile{(" for " + color) if color else ""}, written by tools/hsv_calibrate/hsv_calibrate.py.',
        '# OpenCV HSV: hue 0..179, sat/val 0..255. rocket_h_min > rocket_h_max = the hue range wraps through 0 (red).',
    ]
    if note:
        lines.append(f'# {note}')
    lines += ['/**:', '  ros__parameters:',
              f'    rocket_h_min: {int(r["h_min"])}', f'    rocket_h_max: {int(r["h_max"])}',
              f'    rocket_s_min: {int(r["s_min"])}', f'    rocket_v_min: {int(r["v_min"])}']
    return '\n'.join(lines) + '\n'


def param_set_lines(r, node='/process_pointcloud'):
    return [f'ros2 param set {node} rocket_{k} {int(r[k])}' for k in ('h_min', 'h_max', 's_min', 'v_min')]


# ============================================================================ files
def list_images(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, '*')) if p.lower().endswith(IMAGE_EXTS))


def load_labels(folder):
    path = os.path.join(folder, LABELS_FILE)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_labels(folder, labels):
    with open(os.path.join(folder, LABELS_FILE), 'w') as f:
        json.dump(labels, f, indent=1)


def read_hsv(path, max_width=960):
    """BGR image (downscaled to max_width for speed) and its HSV."""
    bgr = cv2.imread(path)
    if bgr is None:
        return None, None, 1.0
    scale = 1.0
    if bgr.shape[1] > max_width:
        scale = max_width / bgr.shape[1]
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), scale


def scaled_boxes(boxes, scale):
    return [[int(round(c * scale)) for c in b] for b in boxes]


def collect_samples(folder, labels, max_neg_per_image=20000, seed=0):
    """Rocket and background HSV samples from all labelled images. Returns pos, neg, neg_weight."""
    rng = np.random.default_rng(seed)
    pos, neg, real_neg = [], [], 0
    for path in list_images(folder):
        name = os.path.basename(path)
        if name not in labels:
            continue
        bgr, hsv, scale = read_hsv(path)
        if hsv is None:
            continue
        boxes = scaled_boxes(labels[name], scale)
        for x, y, w, h in boxes:
            pos.append(object_pixels(hsv[y:y + h, x:x + w]))
        _, outside = box_masks(hsv.shape, boxes)
        bg = hsv[outside]
        real_neg += len(bg)
        if len(bg) > max_neg_per_image:
            bg = bg[rng.choice(len(bg), max_neg_per_image, replace=False)]
        neg.append(bg)
    pos = np.concatenate(pos) if pos else np.zeros((0, 3), int)
    neg = np.concatenate(neg) if neg else np.zeros((0, 3), int)
    return pos, neg, (real_neg / len(neg)) if len(neg) else 1.0


def write_report(folder, labels, r, out_dir, title):
    """Overlays (green = rocket kept, blue = rocket missed, red = background let through) and a table."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for path in list_images(folder):
        name = os.path.basename(path)
        if name not in labels:
            continue
        bgr, hsv, scale = read_hsv(path)
        if hsv is None:
            continue
        ev = evaluate_image(hsv, scaled_boxes(labels[name], scale), r)
        over = bgr.copy()
        over[ev['mask'] & ev['obj']] = (0, 200, 0)
        over[~ev['mask'] & ev['obj']] = (255, 80, 0)
        over[ev['fp']] = (0, 0, 255)
        view = np.hstack([bgr, cv2.addWeighted(bgr, 0.35, over, 0.65, 0)])
        cv2.putText(view, f'{title}  H[{r["h_min"]},{r["h_max"]}] S>={r["s_min"]} V>={r["v_min"]}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, os.path.splitext(name)[0] + '_overlay.png'), view)
        rows.append((name, ev['recall'], ev['fp_frac'], ev['largest_fp_blob']))
    print(f'\n{"image":32s} {"rocket kept":>11s} {"bg let through":>15s} {"largest bg blob":>16s}')
    for name, rec, fpf, blob in rows:
        rec_s = '   (no rocket)' if rec is None else f'{100 * rec:10.1f}%'
        print(f'{name[:32]:32s} {rec_s:>11s} {100 * fpf:14.3f}% {blob:13d} px')
    print(f'\noverlays: {out_dir}  (green = rocket kept, blue = rocket missed, red = background let through)')
    return rows


# ============================================================================ commands
def cmd_capture(args):
    os.makedirs(args.out, exist_ok=True)
    grab = None
    if args.topic:
        try:
            import rclpy
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image
        except ImportError:
            sys.exit('capture --topic needs a sourced ROS 2 workspace (rclpy, cv_bridge)')
        rclpy.init()
        node = rclpy.create_node('hsv_calibrate_capture')
        bridge, latest = CvBridge(), {}
        node.create_subscription(Image, args.topic,
                                 lambda m: latest.__setitem__('img', bridge.imgmsg_to_cv2(m, 'bgr8')), 1)

        def grab():
            rclpy.spin_once(node, timeout_sec=0.01)
            return latest.get('img')
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            sys.exit(f'could not open camera {args.camera}')

        def grab():
            ok, img = cap.read()
            return img if ok else None
    n = len(list_images(args.out))
    print('space = save frame, q = quit')
    while True:
        img = grab()
        if img is not None:
            cv2.imshow('capture', img)
        key = cv2.waitKey(10) & 0xFF
        if key == ord(' ') and img is not None:
            path = os.path.join(args.out, f'shot_{n:03d}.png')
            cv2.imwrite(path, img)
            n += 1
            print('saved', path)
        elif key == ord('q'):
            break
    cv2.destroyAllWindows()


def cmd_label(args):
    labels = load_labels(args.images)
    images = list_images(args.images)
    if not images:
        sys.exit(f'no images in {args.images}')
    for path in images:
        name = os.path.basename(path)
        if name in labels and not args.relabel:
            continue
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        print(f'{name}: drag a box around the rocket, Enter/Space to confirm each box, Esc when done '
              '(no box = background-only image)')
        boxes = cv2.selectROIs('label (Esc = next image)', bgr, showCrosshair=False)
        labels[name] = [list(map(int, b)) for b in boxes] if len(boxes) else []
        save_labels(args.images, labels)
    cv2.destroyAllWindows()
    print(f'labels saved to {os.path.join(args.images, LABELS_FILE)}')


def cmd_fit(args):
    labels = load_labels(args.images)
    if not labels:
        sys.exit('no labels yet: run the label step first')
    pos, neg, w = collect_samples(args.images, labels)
    print(f'{len(pos)} rocket pixels, {len(neg)} background samples (x{w:.1f}) '
          f'from {sum(1 for v in labels.values() if v)} rocket / {sum(1 for v in labels.values() if not v)} '
          f'background-only images')
    r = fit_range(pos, neg, neg_weight=w, beta=args.beta, center=args.center, min_sat=args.min_sat)
    print(f'\nbest range: H [{r["h_min"]}, {r["h_max"]}] (center {r["center"]} +- {r["half_width"]}'
          f'{", wraps through 0" if r["h_min"] > r["h_max"] else ""}), S >= {r["s_min"]}, V >= {r["v_min"]}')
    print(f'keeps {100 * r["recall"]:.1f}% of rocket pixels; {100 * (1 - r["precision"]):.1f}% of kept pixels are background')
    out = args.out or os.path.join(args.images, 'hsv_calibrate_out')
    write_report(args.images, labels, r, out, 'fit')
    path = os.path.join(out, f'{args.color}.yaml')
    with open(path, 'w') as f:
        f.write(profile_yaml(r, args.color, f'fitted on {len(labels)} labelled images, beta={args.beta}'))
    print(f'\nprofile: {path}  (copy to src/rocket_catcher/config/rockets/{args.color}.yaml to make it the default)')
    print('apply live:')
    for line in param_set_lines(r):
        print('  ' + line)


def cmd_check(args):
    labels = load_labels(args.images)
    if not labels:
        sys.exit('no labels yet: run the label step first')
    r = dict(h_min=args.h_min, h_max=args.h_max, s_min=args.s_min, v_min=args.v_min)
    if args.profile:
        import yaml
        with open(args.profile) as f:
            data = yaml.safe_load(f)
        params = next(v['ros__parameters'] for v in data.values() if isinstance(v, dict) and 'ros__parameters' in v)
        r = {k: int(params[f'rocket_{k}']) for k in ('h_min', 'h_max', 's_min', 'v_min')}
    if None in r.values():
        sys.exit('give --profile or all of --h_min --h_max --s_min --v_min')
    write_report(args.images, labels, r, args.out or os.path.join(args.images, 'hsv_check_out'), 'check')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('capture', help='save frames from a camera or ROS image topic')
    c.add_argument('--out', required=True)
    c.add_argument('--topic', default=None, help='ROS image topic, e.g. /camera/camera/color/image_raw')
    c.add_argument('--camera', type=int, default=0, help='OpenCV camera index (when no --topic)')
    l = sub.add_parser('label', help='draw boxes around the rocket in each image')
    l.add_argument('--images', required=True)
    l.add_argument('--relabel', action='store_true', help='label images that already have labels again')
    f = sub.add_parser('fit', help='find the best HSV range for the labelled images')
    f.add_argument('--images', required=True)
    f.add_argument('--color', default='orange')
    f.add_argument('--beta', type=float, default=0.5,
                   help='< 1 favors fewer background pixels, > 1 favors keeping more rocket (default 0.5)')
    f.add_argument('--center', type=int, default=None, help='force the hue center (0..179)')
    f.add_argument('--min_sat', type=int, default=40, help='lowest S threshold considered (default 40)')
    f.add_argument('--out', default=None)
    k = sub.add_parser('check', help='score a given HSV range on the labelled images')
    k.add_argument('--images', required=True)
    k.add_argument('--profile', default=None, help='a rocket profile yaml instead of the four numbers')
    for name in ('h_min', 'h_max', 's_min', 'v_min'):
        k.add_argument(f'--{name}', type=int, default=None)
    k.add_argument('--out', default=None)
    args = p.parse_args(argv)
    {'capture': cmd_capture, 'label': cmd_label, 'fit': cmd_fit, 'check': cmd_check}[args.cmd](args)


if __name__ == '__main__':
    main()
