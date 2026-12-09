"""score_predictors: offline comparison of the motion models (no ROS)."""
import math

import numpy as np

from rocket_catcher.catcher_core import DEBUG_FIELDS
from rocket_catcher.score_predictors import debug_columns, model_variants, score_model
from rocket_catcher.kf_tracker import TrackerParams


def test_pendulum_scores_better_on_a_recorded_swing():
    rng = np.random.default_rng(5)
    w = math.sqrt(9.81 / 0.84)
    t = np.arange(0, 8, 1 / 30.0)
    P = np.column_stack([0.1 + 0.1 * np.sin(w * t), 0.55 + 0.03 * np.cos(w * t), 0.4 + 0 * t])
    P = P + rng.normal(0, 0.012, P.shape)
    cv = score_model(t, P, TrackerParams(motion_model='cv'))
    pe = score_model(t, P, TrackerParams(motion_model='pendulum'))
    assert pe[0.4]['p95'] < cv[0.4]['p95'] and pe[0.4]['n'] > 100
    assert len(model_variants()) == 4


def test_debug_columns():
    row = list(range(len(DEBUG_FIELDS)))
    cols = debug_columns([row, row, row[:-1]])
    assert len(cols['t']) == 2 and cols['scaling'][0] == len(DEBUG_FIELDS) - 1
