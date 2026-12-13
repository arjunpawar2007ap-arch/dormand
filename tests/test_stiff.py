import numpy as np
import pytest
from scipy.integrate import solve_ivp

from dormand import solve, solve_implicit


def robertson(t, y):
    return np.array([
        -0.04 * y[0] + 1e4 * y[1] * y[2],
        0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
        3e7 * y[1] ** 2,
    ])


def robertson_jac(t, y):
    return np.array([
        [-0.04, 1e4 * y[2], 1e4 * y[1]],
        [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]],
        [0.0, 6e7 * y[1], 0.0],
    ])


ATOL = [1e-8, 1e-12, 1e-8]
REF = solve_ivp(robertson, (0, 40), [1, 0, 0], method="Radau",
                rtol=1e-10, atol=1e-14).y[:, -1]


def test_robertson_matches_scipy_and_conserves_mass():
    sol = solve(robertson, (0, 40), [1, 0, 0], method="stiff", rtol=1e-4, atol=ATOL)
    assert sol.success
    assert sol.y[-1] == pytest.approx(REF, rel=1e-3, abs=1e-8)
    assert np.allclose(sol.y.sum(axis=1), 1.0, atol=1e-6)


def test_user_jacobian_gives_same_answer_with_fewer_evaluations():
    a = solve(robertson, (0, 40), [1, 0, 0], method="stiff", rtol=1e-4, atol=ATOL)
    b = solve(robertson, (0, 40), [1, 0, 0], method="stiff", rtol=1e-4, atol=ATOL,
              jac=robertson_jac)
    assert b.y[-1] == pytest.approx(a.y[-1], rel=1e-4, abs=1e-9)
    assert b.nfev < a.nfev


def test_rk45_needs_far_more_work_on_robertson():
    stiff = solve(robertson, (0, 40), [1, 0, 0], method="stiff", rtol=1e-4, atol=ATOL)
    rk = solve(robertson, (0, 40), [1, 0, 0], method="rk45", rtol=1e-4, atol=1e-10,
               max_steps=10**6)
    assert rk.success
    assert rk.nfev > 20 * stiff.nfev


def test_rk45_gives_up_when_budget_is_small():
    rk = solve(robertson, (0, 40), [1, 0, 0], method="rk45", rtol=1e-4, atol=1e-10,
               max_steps=5000)
    assert not rk.success


def test_l_stability_explicit_euler_blows_up_implicit_does_not():
    lam = -1.0e4
    f = lambda t, y: lam * (y - np.cos(t))
    imp = solve_implicit(f, (0, 1), [0.0], h=0.05, method="implicit_euler")
    exp = solve(f, (0, 1), [0.0], method="euler", h=0.05)
    assert np.all(np.abs(imp.y) < 2)
    assert np.abs(exp.y[-1, 0]) > 1e10


@pytest.mark.parametrize("method, order", [("implicit_euler", 1), ("trapezoid", 2), ("bdf2", 2)])
def test_implicit_convergence_orders(method, order):
    f = lambda t, y: np.array([y[1], -y[0]])          
    hs = np.array([0.04, 0.02, 0.01, 0.005])
    errs = []
    for h in hs:
        s = solve_implicit(f, (0, 1), [1.0, 0.0], h, method=method)
        errs.append(abs(s.y[-1, 0] - np.cos(1.0)))
    assert np.polyfit(np.log(hs), np.log(errs), 1)[0] == pytest.approx(order, abs=0.2)


def test_nonlinear_newton_convergence():
    f = lambda t, y: y * (1 - y)
    s = solve_implicit(f, (0, 5), [0.1], h=0.005, method="trapezoid")
    assert s.y[-1, 0] == pytest.approx(1 / (1 + 9 * np.exp(-5)), abs=1e-5)