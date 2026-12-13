import numpy as np
import pytest

from dormand import pde, solve


def grid(n, L=1.0, periodic=False):
    dx = L / n if periodic else L / (n - 1)
    return np.arange(n) * dx, dx


@pytest.mark.parametrize("bc", ["dirichlet", "neumann", "periodic"])
def test_laplacian_is_second_order(bc):
    errs, dxs = [], []
    for n in (20, 40, 80, 160):
        x, dx = grid(n, periodic=(bc == "periodic"))
        u = np.cos(2 * np.pi * x)           
        exact = -(2 * np.pi) ** 2 * u
        lap = pde.laplacian_1d(u, dx, bc)
        sl = slice(1, -1)                    
        errs.append(np.max(np.abs(lap[sl] - exact[sl])))
        dxs.append(dx)
    assert np.polyfit(np.log(dxs), np.log(errs), 1)[0] == pytest.approx(2, abs=0.15)


@pytest.mark.parametrize("bc", ["dirichlet", "neumann", "periodic"])
def test_matrix_matches_operator(bc):
    n = 25
    dx = 0.1
    u = np.random.default_rng(0).normal(size=n)
    L = pde.laplacian_matrix_1d(n, dx, bc)
    ref = pde.laplacian_1d(u, dx, bc)
    if bc == "dirichlet":                    
        assert np.allclose(L @ u, ref)
    else:
        assert np.allclose(L @ u, ref)


def test_heat_equation_dirichlet_matches_analytic_solution():
    n, alpha, T = 101, 0.1, 1.0
    x, dx = grid(n)
    u0 = np.sin(np.pi * x)
    sol = pde.solve_pde(pde.heat_rhs(alpha, dx), u0, (0, T), rtol=1e-8, atol=1e-10)
    exact = np.exp(-alpha * np.pi**2 * T) * np.sin(np.pi * x)
    assert sol.y.shape[1:] == (n,)
    assert np.max(np.abs(sol.y[-1] - exact)) < 1e-4


def test_heat_equation_neumann_conserves_heat():
    n = 81
    x, dx = grid(n)
    u0 = np.exp(-100 * (x - 0.3) ** 2)
    sol = pde.solve_pde(pde.heat_rhs(0.05, dx, "neumann"), u0, (0, 0.5), rtol=1e-8, atol=1e-10)
    mass = lambda u: dx * (u.sum() - 0.5 * (u[0] + u[-1]))     
    assert mass(sol.y[-1]) == pytest.approx(mass(u0), rel=1e-6)


def test_advection_translates_a_wave():
    n, c = 200, 1.0
    x, dx = grid(n, periodic=True)
    u0 = np.sin(2 * np.pi * x)
    sol = pde.solve_pde(pde.advection_rhs(c, dx, "central"), u0, (0, 0.25),
                        rtol=1e-8, atol=1e-10)
    assert np.max(np.abs(sol.y[-1] - np.sin(2 * np.pi * (x - c * 0.25)))) < 2e-3


def test_burgers_conserves_mean():
    n = 128
    x, dx = grid(n, periodic=True)
    u0 = 1 + 0.5 * np.sin(2 * np.pi * x)
    sol = pde.solve_pde(pde.burgers_rhs(0.02, dx), u0, (0, 0.3), rtol=1e-7, atol=1e-9)
    assert sol.success
    assert sol.y[-1].mean() == pytest.approx(u0.mean(), abs=1e-6)


def test_gray_scott_rest_state_is_a_fixed_point():
    state = np.stack([np.ones((16, 16)), np.zeros((16, 16))])
    rhs = pde.gray_scott_rhs(0.16, 0.08, 0.035, 0.065, 1.0)
    assert np.allclose(rhs(0.0, state), 0.0)


def test_2d_laplacian_of_plane_wave():
    n = 64
    dx = 1.0 / n
    xx, yy = np.meshgrid(np.arange(n) * dx, np.arange(n) * dx)
    u = np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy)
    exact = -2 * (2 * np.pi) ** 2 * u
    assert np.max(np.abs(pde.laplacian_2d(u, dx) - exact)) < 0.02 * np.max(np.abs(exact))


def test_stiff_solver_beats_rk45_on_fine_heat_grid():
    n, alpha = 80, 1.0
    x, dx = grid(n)
    u0 = np.sin(np.pi * x)
    L = pde.laplacian_matrix_1d(n, dx)
    L[0, :] = L[-1, :] = 0                     
    rhs = pde.heat_rhs(alpha, dx)
    rk = pde.solve_pde(rhs, u0, (0, 0.05), rtol=1e-4, atol=1e-8, max_steps=10**6)
    st = pde.solve_pde(rhs, u0, (0, 0.05), method="stiff", rtol=1e-4, atol=1e-8,
                       jac=alpha * L)
    exact = np.exp(-alpha * np.pi**2 * 0.05) * np.sin(np.pi * x)
    assert np.max(np.abs(st.y[-1] - exact)) < 1e-3
    assert st.nfev < rk.nfev / 5