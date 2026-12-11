import numpy as np

def euler_step(f, t, y, h):
    return y + h * f(t, y)

def midpoint_step(f, t, y, h):
    k1 = f(t, y)
    return y + h * f(t + h/2, y + h/2 * k1)

def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h/2, y + h/2 * k1)
    k3 = f(t + h/2, y + h/2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

STEPPERS = {"euler": euler_step, "midpoint": midpoint_step, "rk4": rk4_step}

def solve_fixed(f, t_span, y0, h, method="rk4"):
    step = STEPPERS[method]
    t0, t_end = t_span
    n = int(round((t_end - t0) / h))
    h = (t_end - t0) / n
    t = np.empty(n + 1)
    y = np.empty((n + 1, np.size(y0)))
    t[0], y[0] = t0, y0
    for i in range(n):
        y[i + 1] = step(f, t[i], y[i], h)
        t[i + 1] = t[i] + h
    return t, y