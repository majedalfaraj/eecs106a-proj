"""Smooth time profiles."""
import numpy as np


def min_jerk(s):
    """Minimum-jerk blend 10s^3 - 15s^4 + 6s^5, clamped to s in [0, 1]. Goes 0 -> 1."""
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def min_jerk_rate(s, T):
    """d/dt of min_jerk(t / T) at s = t / T (units 1/s). Zero outside [0, 1]."""
    if T <= 0 or s <= 0.0 or s >= 1.0:
        return 0.0
    return (30 * s**2 - 60 * s**3 + 30 * s**4) / T
