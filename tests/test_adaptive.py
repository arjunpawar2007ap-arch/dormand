import numpy as np
import pytest
from scipy.integrate import solve_ivp

from dormand import dopri5_step, solve_adaptive


def decay(t, y):
    return -y


def test_dopri5_local_error_is_order_6():
    hs = np.array([0.4, 0.2, 0.1, 0.05])
    errs = []
    for h in hs:
        y0 = np.array([1.0])
        y1, _, _ = dopri5_step(decay, 0.0, y0, h, decay(0.0, y0))
        errs.append(abs(y1[0] - np.exp(-h)))
    assert np.polyfit(np.log(hs), np.log(errs), 1)[0] == pytest.approx(6, abs=0.3)


@pytest.mark.parametrize("rtol", [1e-3, 1e-6, 1e-9])
def test_error_respects_tolerance(rtol):
    sol = solve_adaptive(decay, (0, 5), [1.0], rtol=rtol, atol=1e-12)
    assert sol.success
    assert abs(sol.y[-1, 0] - np.exp(-5)) < 100 * rtol


def test_harmonic_oscillator_and_scipy():
    def osc(t, y):
        return np.array([y[1], -y[0]])

    sol = solve_adaptive(osc, (0, 20), [1.0, 0.0], rtol=1e-8, atol=1e-10)
    assert sol.t[-1] == 20
    assert abs(sol.y[-1, 0] - np.cos(20)) < 1e-6
    ref = solve_ivp(osc, (0, 20), [1.0, 0.0], method="RK45", rtol=1e-8, atol=1e-10)
    assert abs(sol.y[-1, 0] - ref.y[0, -1]) < 1e-6


def test_max_steps_reports_failure():
    sol = solve_adaptive(decay, (0, 100), [1.0], max_steps=3)
    assert not sol.success and "max_steps" in sol.message


def test_bad_interval():
    with pytest.raises(ValueError):
        solve_adaptive(decay, (1, 0), [1.0])