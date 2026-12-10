"""Dec 9 C306A3 fixes: back-off timed from the limits, lost back-off after it, joint ramp, singular slow-down."""
import numpy as np

from rocket_catcher.catch_plan import QUINTIC_PEAK_A, QUINTIC_PEAK_V
from rocket_catcher.catcher_core import CatcherCore, CoreParams
from rocket_catcher.controller_v5 import CartesianController


def test_back_off_respects_the_limits():
    core = CatcherCore(CoreParams())
    v, a = core._v_base, core._a_base
    for d_now in (-0.08, -0.04, 0.0, 0.10):
        dd = abs(d_now - core.cp.standoff)
        T = core._back_duration(d_now)
        assert T >= core.cp.back_time
        assert QUINTIC_PEAK_V * dd / T <= core.cp.back_margin * v + 1e-9
        assert QUINTIC_PEAK_A * dd / T ** 2 <= core.cp.back_margin * a + 1e-9
    assert core._back_duration(core.cp.standoff) < 0.01
    # the lab case: 24 cm took 0.6 s (0.75 m/s peak); now about 1.4 s at the lab's 0.4 m/s, 1.2 m/s^2
    lab = CatcherCore(CoreParams(), controller=CartesianController(v_max=0.4, a_max=1.2))
    assert 1.3 < lab._back_duration(-0.04) < 1.5


def _main_helpers():
    import importlib.util, sys, types, pathlib
    # main.py imports rclpy; load only its two pure helpers from the source text
    src = pathlib.Path(__file__).resolve().parents[1] / 'rocket_catcher' / 'main.py'
    text = src.read_text()
    start = text.index('JOINT_ACC_SHARE =')
    end = text.index('def stamp_s')
    ns = {'np': np}
    exec(text[start:end], ns)
    return ns


def test_ramp_never_exceeds_0_048_per_command_even_on_a_late_tick():
    ns = _main_helpers()
    q = np.zeros(6)
    target = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
    for dt in (0.004, 0.012, 0.016, 0.03, 0.2):
        nxt = ns['ramp_step'](q, target, 3.0, dt)
        assert np.max(np.abs(nxt - q)) <= 3.0 * 0.016 + 1e-9
        assert np.max(np.abs((nxt - q)[:3])) <= 0.8 * 3.0 * min(max(dt, 0.002), 0.016) + 1e-9
    # direction kept (whole vector scaled)
    nxt = ns['ramp_step'](q, target, 3.0, 0.016)
    assert np.allclose(nxt / np.max(np.abs(nxt)), target)
    # small steps pass unchanged
    small = np.full(6, 0.01)
    assert np.allclose(ns['ramp_step'](q, small, 3.0, 0.016), small)


def test_singular_scale():
    ns = _main_helpers()
    f = ns['singular_scale']
    assert f(0.21) == 1.0 and f(0.15) == 1.0
    assert abs(f(0.06) - 0.4) < 1e-9 and f(0.01) == 0.4
    assert 0.4 < f(0.12) < 1.0
