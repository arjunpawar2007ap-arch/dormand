import numpy as np


def euler_step(f, t, y, h):
    return y + h * f(t, y)


def midpoint_step(f, t, y, h):
    k1 = f(t, y)
    return y + h * f(t + h / 2, y + h / 2 * k1)


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


STEPPERS = {"euler": euler_step, "midpoint": midpoint_step, "rk4": rk4_step}
STAGES = {"euler": 1, "midpoint": 2, "rk4": 4}   


def solve_fixed(f, t_span, y0, h, method="rk4"):
    """Integrate with a constant step. Returns (t, y); y has shape (n+1, n_eq)."""
    step = STEPPERS[method]
    t0, t_end = t_span

    def fun(t, y):
        return np.asarray(f(t, y), dtype=float)

    n = int(round((t_end - t0) / h))
    if n < 1:
        raise ValueError("h is larger than the integration interval")
    h = (t_end - t0) / n      
    t = t0 + h * np.arange(n + 1)
    t[-1] = t_end                 
    y = np.empty((n + 1, np.size(y0)))
    y[0] = y0
    for i in range(n):
        y[i + 1] = step(fun, t[i], y[i], h)
    return t, y