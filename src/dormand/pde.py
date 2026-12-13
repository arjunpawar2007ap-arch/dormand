import numpy as np

from .ode.solve import solve

def laplacian_1d(u, dx, bc="dirichlet"):
    out = np.zeros_like(u)
    if bc == "periodic":
        return (np.roll(u, 1) - 2 * u + np.roll(u, -1)) / dx**2
    out[1:-1] = (u[:-2] - 2 * u[1:-1] + u[2:]) / dx**2
    if bc == "neumann":
        out[0] = 2 * (u[1] - u[0]) / dx**2
        out[-1] = 2 * (u[-2] - u[-1]) / dx**2
    elif bc != "dirichlet":
        raise ValueError("bc must be 'dirichlet', 'neumann' or 'periodic'")
    return out


def laplacian_matrix_1d(n, dx, bc="dirichlet"):
    L = np.zeros((n, n))
    for i in range(1, n - 1):
        L[i, i - 1], L[i, i], L[i, i + 1] = 1, -2, 1
    if bc == "periodic":
        L[0, [-1, 0, 1]] = 1, -2, 1
        L[-1, [-2, -1, 0]] = 1, -2, 1
    elif bc == "neumann":
        L[0, 0], L[0, 1] = -2, 2
        L[-1, -1], L[-1, -2] = -2, 2
    elif bc != "dirichlet":
        raise ValueError("bc must be 'dirichlet', 'neumann' or 'periodic'")
    return L / dx**2


def ddx_periodic(u, dx, scheme="central", c=1.0):
    if scheme == "central":
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    if scheme == "upwind":
        if c >= 0:
            return (u - np.roll(u, 1)) / dx
        return (np.roll(u, -1) - u) / dx
    raise ValueError("scheme must be 'central' or 'upwind'")

def laplacian_2d(u, dx, bc="periodic"):
    if bc == "periodic":
        return (np.roll(u, 1, -1) + np.roll(u, -1, -1)
                + np.roll(u, 1, -2) + np.roll(u, -1, -2) - 4 * u) / dx**2
    if bc == "neumann":
        pad = [(0, 0)] * (u.ndim - 2) + [(1, 1), (1, 1)]
        p = np.pad(u, pad, mode="reflect")
        return (p[..., 1:-1, :-2] + p[..., 1:-1, 2:]
                + p[..., :-2, 1:-1] + p[..., 2:, 1:-1] - 4 * u) / dx**2
    raise ValueError("bc must be 'periodic' or 'neumann'")

def solve_pde(rhs, u0, t_span, method="rk45", **kwargs):
    u0 = np.asarray(u0, dtype=float)
    shape = u0.shape

    def flat_rhs(t, y):
        return np.asarray(rhs(t, y.reshape(shape)), dtype=float).ravel()

    sol = solve(flat_rhs, t_span, u0.ravel(), method=method, **kwargs)
    sol.y = sol.y.reshape((-1,) + shape)
    if sol.dydt is not None:
        sol.dydt = sol.dydt.reshape((-1,) + shape)
    return sol

def heat_rhs(alpha, dx, bc="dirichlet"):
    return lambda t, u: alpha * laplacian_1d(u, dx, bc)


def advection_rhs(c, dx, scheme="upwind"):
    return lambda t, u: -c * ddx_periodic(u, dx, scheme, c)


def burgers_rhs(nu, dx):
    return lambda t, u: -ddx_periodic(0.5 * u**2, dx) + nu * laplacian_1d(u, dx, "periodic")


def gray_scott_rhs(Du, Dv, F, k, dx):
    def rhs(t, state):
        u, v = state
        uvv = u * v * v
        du = Du * laplacian_2d(u, dx) - uvv + F * (1 - u)
        dv = Dv * laplacian_2d(v, dx) + uvv - (F + k) * v
        return np.stack([du, dv])
    return rhs