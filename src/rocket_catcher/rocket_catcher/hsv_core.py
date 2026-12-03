"""HSV color segmentation for the rocket (pure Python + numpy + cv2, no ROS).

Used by both the hsv_tuner node (interactive tuning) and the rocket_detector node.

Pipeline (same idea as Lab 5's tape filter, made more robust):
  1. BGR -> HSV. OpenCV hue is 0..179 (degrees / 2), saturation and value are 0..255.
  2. Threshold each channel to [min, max]. HUE WRAPS AROUND: red sits at both ends of the
     hue circle (~170..179 and 0..10), so a profile with h_min > h_max means
     hue in [h_min, 179] OR hue in [0, h_max].
  3. Morphology with an elliptical kernel: OPEN (erode then dilate) deletes speckle noise,
     CLOSE (dilate then erode) fills small holes (glare, the printed logo on the rocket).
  4. Keep the LARGEST connected blob, and only if its area >= min_area_px. A small
     distractor of the same color (someone's orange shirt far away) is ignored this way.
     Optional fragment merge (merge_fraction > 0): something thin in front of the rocket (a gripper
     finger close to the camera) cuts the rocket into two pieces of similar size, and "largest only"
     then flips between the fin piece and the nose piece from frame to frame (5-9 cm jumps in 3D).
     Every other component that is big enough (area >= max(min_area_px, merge_fraction * largest))
     AND close to the largest one (pixel gap <= merge_max_gap_px) is merged into the blob, so both
     pieces give one stable centroid. A distractor far away in the image is still ignored.
  5. 2D blob statistics: centroid = mean pixel, principal axis = largest eigenvector of the
     2x2 pixel covariance (2D PCA, i.e. the least-squares line fit through the blob).
"""
import dataclasses
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np
import yaml

HUE_MAX = 179   # OpenCV 8-bit HSV hue range is 0..179
SV_MAX = 255

PROFILE_INT_FIELDS = ('h_min', 'h_max', 's_min', 's_max', 'v_min', 'v_max', 'morph_kernel', 'min_area_px')


@dataclass
class HSVProfile:
    """One color profile = everything needed to segment one rocket.

    Defaults are the placeholder orange profile (config/rockets/orange.yaml); re-tune them
    with `ros2 run rocket_catcher hsv_tuner` under the lab lighting.
    """
    name: str = 'orange'
    h_min: int = 5          # starting value
    h_max: int = 22         # starting value (h_min > h_max means the range wraps through 0, for red)
    s_min: int = 120        # starting value
    s_max: int = 255        # starting value
    v_min: int = 80         # starting value
    v_max: int = 255        # starting value
    morph_kernel: int = 5   # starting value, px diameter of the open/close kernel (<= 1 disables)
    min_area_px: int = 150  # starting value, smallest blob accepted as the rocket

    @property
    def wraps(self):
        """True when the hue interval goes through 179 -> 0 (red rockets)."""
        return self.h_min > self.h_max

    def clipped(self):
        """Copy with every field forced into its legal range (and integer)."""
        return dataclasses.replace(
            self,
            h_min=int(np.clip(self.h_min, 0, HUE_MAX)), h_max=int(np.clip(self.h_max, 0, HUE_MAX)),
            s_min=int(np.clip(self.s_min, 0, SV_MAX)), s_max=int(np.clip(self.s_max, 0, SV_MAX)),
            v_min=int(np.clip(self.v_min, 0, SV_MAX)), v_max=int(np.clip(self.v_max, 0, SV_MAX)),
            morph_kernel=max(0, int(self.morph_kernel)), min_area_px=max(0, int(self.min_area_px)))

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d, name=None):
        """Build from a dict (e.g. a loaded YAML). Unknown keys are ignored, missing keys keep defaults."""
        d = dict(d or {})
        kwargs = {f: int(d[f]) for f in PROFILE_INT_FIELDS if f in d}
        if name is not None:
            kwargs['name'] = str(name)
        elif 'name' in d:
            kwargs['name'] = str(d['name'])
        return cls(**kwargs).clipped()


# ----------------------------------------------------------------------------- YAML I/O

def load_profile(path):
    """Read a profile YAML (flat mapping of the HSVProfile fields)."""
    with open(os.path.expanduser(path), 'r') as f:
        data = yaml.safe_load(f) or {}
    default_name = os.path.splitext(os.path.basename(path))[0]
    return HSVProfile.from_dict(data, name=data.get('name', default_name))


def save_profile(profile, path):
    """Write a profile YAML, creating the folder if needed. Returns the absolute path."""
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('# Rocket HSV profile, written by `ros2 run rocket_catcher hsv_tuner`.\n')
        f.write('# OpenCV HSV: hue 0..179, sat/val 0..255. h_min > h_max = hue range wraps through 0 (red).\n')
        yaml.safe_dump(profile.clipped().to_dict(), f, sort_keys=False)
    return path


def find_profile_path(name, search_dirs):
    """First existing <dir>/<name>.yaml in search_dirs (~ is expanded), or None."""
    for d in search_dirs:
        if not d:
            continue
        p = os.path.join(os.path.expanduser(d), name + '.yaml')
        if os.path.isfile(p):
            return p
    return None


def package_rocket_dir():
    """<share>/rocket_catcher/config/rockets of the installed package, or None (e.g. in pytest).
    ament_index_python is imported lazily so this module still imports without ROS."""
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    except ImportError:
        return None
    try:
        return os.path.join(get_package_share_directory('rocket_catcher'), 'config', 'rockets')
    except PackageNotFoundError:
        return None


def profile_to_param_commands(profile, node='/rocket_detector'):
    """The `ros2 param set` lines that push this profile into a running detector."""
    p = profile.clipped()
    return [f'ros2 param set {node} {f} {getattr(p, f)}' for f in PROFILE_INT_FIELDS]


# ----------------------------------------------------------------------------- masks

def threshold_hsv(hsv, profile):
    """Raw 0/255 mask of pixels inside the profile's HSV box (with hue wrap-around)."""
    p = profile.clipped()
    if not p.wraps:
        return cv2.inRange(hsv, np.array([p.h_min, p.s_min, p.v_min], np.uint8),
                           np.array([p.h_max, p.s_max, p.v_max], np.uint8))
    # Wrap: [h_min, 179] U [0, h_max]
    upper = cv2.inRange(hsv, np.array([p.h_min, p.s_min, p.v_min], np.uint8),
                        np.array([HUE_MAX, p.s_max, p.v_max], np.uint8))
    lower = cv2.inRange(hsv, np.array([0, p.s_min, p.v_min], np.uint8),
                        np.array([p.h_max, p.s_max, p.v_max], np.uint8))
    return cv2.bitwise_or(upper, lower)


def clean_mask(mask, kernel_px):
    """Morphological open (remove specks smaller than the kernel) then close (fill small holes)."""
    k = int(kernel_px)
    if k <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)


def make_mask(bgr, profile):
    """BGR image -> cleaned 0/255 mask (threshold with hue wrap + open/close). Not yet one blob."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return clean_mask(threshold_hsv(hsv, profile), profile.morph_kernel)


def largest_blob(mask, min_area_px, merge_fraction=0.0, merge_max_gap_px=0.0):
    """0/255 mask of the largest 8-connected component with area >= min_area_px, or None.

    merge_fraction > 0 also merges the fragments of a split rocket (see the module docstring):
    every other component with area >= max(min_area_px, merge_fraction * largest area) whose
    closest pixel is at most merge_max_gap_px from the largest component joins the blob.
    merge_max_gap_px <= 0 means no gap limit. The gap is read from a distance transform of the
    largest component (distance of every pixel to its nearest largest-component pixel).
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:            # label 0 is the background
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas))
    if areas[best] < max(1, int(min_area_px)):
        return None
    blob = labels == best + 1
    if merge_fraction > 0.0 and n > 2:
        min_piece = max(max(1, int(min_area_px)), float(merge_fraction) * float(areas[best]))
        cands = [i for i in range(len(areas)) if i != best and areas[i] >= min_piece]
        if cands:
            gap = None
            if merge_max_gap_px > 0.0:
                # distance (px) from every pixel to the nearest pixel of the largest component
                gap = cv2.distanceTransform(np.where(blob, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
            for i in cands:
                piece = labels == i + 1
                if gap is None or float(gap[piece].min()) <= merge_max_gap_px:
                    blob = blob | piece
    return np.where(blob, 255, 0).astype(np.uint8)


def find_rocket_blob(bgr, profile, merge_fraction=0.0, merge_max_gap_px=0.0):
    """Full 2D pipeline. Returns (blob_mask or None, cleaned_mask).
    merge_fraction / merge_max_gap_px: fragment merge of largest_blob (0 = largest component only)."""
    mask = make_mask(bgr, profile)
    return largest_blob(mask, profile.min_area_px, merge_fraction, merge_max_gap_px), mask


# ----------------------------------------------------------------------------- blob statistics

@dataclass
class Blob2D:
    """2D statistics of one blob, in pixel coordinates (u = column, v = row)."""
    u: float
    v: float
    area_px: float
    axis_uv: np.ndarray     # unit 2-vector along the blob (largest principal direction), chosen to point image-up (dv <= 0)
    lambda1: float          # pixel variance along axis_uv
    lambda2: float          # pixel variance across it
    elongation: float       # sqrt(lambda1 / lambda2): ~1 for a disc, ~L/W for a stick

    @property
    def half_length(self):
        """Half length of a uniform bar with this variance: var = L^2 / 12 -> L/2 = sqrt(3 var)."""
        return math.sqrt(3.0 * max(self.lambda1, 0.0))


def blob_stats(blob_mask):
    """Centroid, area and 2D principal axis of the nonzero pixels (2D PCA = least-squares line fit)."""
    if blob_mask is None:
        return None
    vs, us = np.nonzero(blob_mask)
    if us.size == 0:
        return None
    uv = np.stack([us, vs], axis=1).astype(float)
    mean = uv.mean(axis=0)
    d = uv - mean
    cov = d.T @ d / uv.shape[0]
    evals, evecs = np.linalg.eigh(cov)          # ascending
    l1, l2 = float(evals[1]), float(max(evals[0], 0.0))
    axis = evecs[:, 1]
    if axis[1] > 0:                              # point image-up (v decreases upward)
        axis = -axis
    elong = math.sqrt(l1 / l2) if l2 > 1e-9 else float('inf')
    return Blob2D(u=float(mean[0]), v=float(mean[1]), area_px=float(us.size), axis_uv=axis,
                  lambda1=l1, lambda2=l2, elongation=elong)


# ----------------------------------------------------------------------------- click-to-seed

def patch_hsv(hsv_img, u, v, radius=3):
    """Representative HSV of the (2r+1)^2 patch around pixel (u, v).
    Hue is averaged on the circle (so 178 and 2 average to 0, not 90); S and V use the median."""
    h, w = hsv_img.shape[:2]
    u0, u1 = max(0, int(u) - radius), min(w, int(u) + radius + 1)
    v0, v1 = max(0, int(v) - radius), min(h, int(v) + radius + 1)
    patch = hsv_img[v0:v1, u0:u1].reshape(-1, 3).astype(float)
    ang = patch[:, 0] * (2.0 * math.pi / 180.0)
    mean_ang = math.atan2(np.sin(ang).mean(), np.cos(ang).mean())
    hue = int(round(mean_ang * 180.0 / (2.0 * math.pi))) % 180
    return np.array([hue, int(np.median(patch[:, 1])), int(np.median(patch[:, 2]))], dtype=int)


def seed_from_pixel(hsv_pixel, margins=(10, 60, 60), base=None):
    """Profile centered on one HSV value: hue +- mh (wrapping mod 180), S and V +- margin clipped to 0..255.
    Keeps morph_kernel / min_area_px / name from `base` (default HSVProfile())."""
    base = base if base is not None else HSVProfile()
    h, s, v = (int(x) for x in hsv_pixel[:3])
    mh, ms, mv = (int(x) for x in margins)
    if mh >= 90:                    # the whole hue circle
        h_min, h_max = 0, HUE_MAX
    else:
        h_min, h_max = (h - mh) % 180, (h + mh) % 180   # h_min > h_max here means wrap-around
    return dataclasses.replace(
        base, h_min=h_min, h_max=h_max,
        s_min=max(0, s - ms), s_max=min(SV_MAX, s + ms),
        v_min=max(0, v - mv), v_max=min(SV_MAX, v + mv)).clipped()


# ----------------------------------------------------------------------------- drawing

def draw_blob(bgr, blob, color=(0, 255, 0), label=None, blob_mask=None):
    """Copy of bgr with the blob outline, centroid and fitted 2D axis drawn on it."""
    out = bgr.copy()
    if blob_mask is not None:
        contours, _ = cv2.findContours((blob_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    if blob is not None:
        c = np.array([blob.u, blob.v])
        half = blob.half_length * blob.axis_uv
        p0 = tuple(int(round(x)) for x in c - half)
        p1 = tuple(int(round(x)) for x in c + half)
        cv2.line(out, p0, p1, color, 2)
        cv2.circle(out, p1, 4, (0, 0, 255), -1)            # "nose" end (image-up)
        cv2.circle(out, tuple(int(round(x)) for x in c), 4, color, -1)
    if label:
        cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out
