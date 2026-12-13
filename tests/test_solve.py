import numpy as np
import pytest

import dormand
from dormand import solve

EXACT = np.exp(-1.0)


@pytest.mark.parametrize("method, tol", [
    ("rk45", 1e-5), ("stiff", 1e-3),
])
def test_adaptive_methods(method, tol):
    sol = solve(lambda t, y: -y, (0, 1), [1.0], method=method, rtol=1e-6, atol=1e-9)
    assert sol.success
    assert abs(sol.y[-1, 0] - EXACT) < tol


@pytest.mark.parametrize("method, tol", [
    ("euler", 1e-2), ("midpoint", 1e-4), ("rk4", 1e-8),
    ("implicit_euler", 1e-2), ("trapezoid", 1e-4), ("bdf2", 1e-3),
])
def test_fixed_methods(method, tol):
    sol = solve(lambda t, y: -y, (0, 1), [1.0], method=method, h=0.01)
    assert abs(sol.y[-1, 0] - EXACT) < tol
    assert sol.nfev > 0 and sol.t[-1] == 1.0


def test_every_advertised_method_is_tested():
    assert set(dormand.METHODS) == {
        "euler", "midpoint", "rk4", "implicit_euler", "trapezoid", "bdf2",
        "rk45", "stiff"}


def test_errors():
    with pytest.raises(ValueError, match="unknown method"):
        solve(lambda t, y: -y, (0, 1), [1.0], method="nope")
    with pytest.raises(ValueError, match="pass the step size"):
        solve(lambda t, y: -y, (0, 1), [1.0], method="rk4")


def test_f_may_return_a_list_and_y0_a_scalar():
    sol = solve(lambda t, y: [y[1], -y[0]], (0, 1), [1.0, 0.0], method="rk45")
    assert sol.y.shape[1] == 2
    sol = solve(lambda t, y: -y, (0, 1), 1.0, method="rk45")
    assert sol.y.shape[1] == 1


def test_dense_output_is_accurate():
    sol = solve(lambda t, y: -y, (0, 5), [1.0], rtol=1e-8, atol=1e-10)
    tq = np.linspace(0, 5, 101)
    err = np.max(np.abs(sol(tq)[:, 0] - np.exp(-tq)))
    assert err < 1e-5
    assert sol.interpolate(2.5).shape == (1,)
    with pytest.raises(ValueError):
        sol(6.0)


def test_interpolation_without_slopes_falls_back_to_linear():
    sol = solve(lambda t, y: -y, (0, 1), [1.0], method="rk4", h=0.01)
    assert abs(sol(0.5)[0] - np.exp(-0.5)) < 1e-4