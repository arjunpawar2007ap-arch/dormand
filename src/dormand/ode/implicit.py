import numpy as np

from ..result import Solution


class Problem:

    def __init__(self, f, jac=None):
        self._f = f
        self._jac = jac
        self.nfev = 0
        self.njev = 0

    def f(self, t, y):
        self.nfev += 1
        return np.asarray(self._f(t, y), dtype=float)

    def jac(self, t, y, f0=None):
        self.njev += 1
        if self._jac is not None:
            J = self._jac(t, y) if callable(self._jac) else self._jac
            return np.atleast_2d(np.asarray(J, dtype=float))
        if f0 is None:
            f0 = self.f(t, y)
        n = y.size
        J = np.empty((n, n))
        d = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(y))
        for j in range(n):
            yj = y.copy()
            yj[j] += d[j]
            J[:, j] = (self.f(t, yj) - f0) / d[j]
        return J


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def newton_solve(prob, t1, z0, const, gh, J, scale, tol, max_iter):
    M = np.eye(z0.size) - gh * J
    z = z0.copy()
    for _ in range(max_iter):
        residual = z - const - gh * prob.f(t1, z)
        try:
            dz = np.linalg.solve(M, -residual)
        except np.linalg.LinAlgError:
            return z, False
        z = z + dz
        if not np.all(np.isfinite(z)):
            return z, False
        if rms(dz / scale) <= tol:
            return z, True
    return z, False


IMPLICIT_METHODS = ("implicit_euler", "trapezoid", "bdf2")


def solve_implicit(f, t_span, y0, h, method="implicit_euler", jac=None):
    if method not in IMPLICIT_METHODS:
        raise ValueError(f"method must be one of {IMPLICIT_METHODS}")
    t0, t_end = float(t_span[0]), float(t_span[1])
    n_steps = int(round((t_end - t0) / h))
    if n_steps < 1:
        raise ValueError("h is larger than the integration interval")
    h = (t_end - t0) / n_steps

    prob = Problem(f, jac)
    y = np.atleast_1d(np.asarray(y0, dtype=float)).copy()
    ts = t0 + h * np.arange(n_steps + 1)
    ts[-1] = t_end                
    ys = np.empty((n_steps + 1, y.size))
    ys[0] = y
    y_prev = None
    atol, rtol = 1e-12, 1e-10

    for i in range(n_steps):
        t = ts[i]
        t1 = ts[i + 1]
        f0 = prob.f(t, y)
        J = prob.jac(t, y, f0)
        if method == "implicit_euler" or (method == "bdf2" and y_prev is None):
            const, gh = y, h
        elif method == "trapezoid":
            const, gh = y + 0.5 * h * f0, 0.5 * h
        else: 
            const, gh = (4 * y - y_prev) / 3, 2 * h / 3
        scale = atol + rtol * np.abs(y)
        z, ok = newton_solve(prob, t1, y, const, gh, J, scale, 1.0, 30)
        if not ok:
            return Solution(t=ts[: i + 1], y=ys[: i + 1], nfev=prob.nfev,
                            success=False, njev=prob.njev,
                            message=f"Newton iteration failed at t={t1:.6g}")
        y_prev, y = y, z
        ys[i + 1] = y

    return Solution(t=ts, y=ys, nfev=prob.nfev, njev=prob.njev,
                    n_accepted=n_steps, message="reached end of interval")