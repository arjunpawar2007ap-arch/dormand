from dataclasses import dataclass
import numpy as np

C = [0, 1/5, 3/10, 4/5, 8/9, 1, 1]
A = [
    [],
    [1/5],
    [3/40, 9/40],
    [44/45, -56/15, 32/9],
    [19372/6561, -25360/2187, 64448/6561, -212/729],
    [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
    [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84], 
]
# E = (5th-order weights) - (4th-order weights): multiplying the stages by E gives the error estimate
E = [71/57600, 0, -71/16695, 71/1920, -17253/339200, 22/525, -1/40]


@dataclass
class Solution:
    t: np.ndarray
    y: np.ndarray          
    nfev: int
    n_accepted: int
    n_rejected: int
    success: bool


def dopri5_step(f, t, y, h, k1):
    K = [k1]
    for i in range(1, 6):
        yi = y + h * sum(a * k for a, k in zip(A[i], K))
        K.append(f(t + C[i] * h, yi))
    y_new = y + h * sum(a * k for a, k in zip(A[6], K))   
    k7 = f(t + h, y_new)
    K.append(k7)
    err = h * sum(e * k for e, k in zip(E, K))
    return y_new, err, k7


def _rms(x):
    return np.sqrt(np.mean(np.square(x)))


def _initial_step(f, t0, y0, f0, rtol, atol):
    scale = atol + rtol * np.abs(y0)
    d0, d1 = _rms(y0 / scale), _rms(f0 / scale)
    h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    f1 = f(t0 + h0, y0 + h0 * f0)
    d2 = _rms((f1 - f0) / scale) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1 / 5)
    return min(100 * h0, h1)


def solve_adaptive(f, t_span, y0, rtol=1e-6, atol=1e-9, h0=None, max_steps=100_000):
    t0, tf = t_span
    t = float(t0)
    y = np.atleast_1d(np.asarray(y0, dtype=float))
    k1 = np.asarray(f(t, y), dtype=float)
    nfev = 1
    if h0 is None:
        h = _initial_step(f, t, y, k1, rtol, atol)
        nfev += 1
    else:
        h = h0

    ts, ys = [t], [y]
    n_acc = n_rej = 0

    while t < tf:
        if n_acc + n_rej >= max_steps:
            return Solution(np.array(ts), np.array(ys), nfev, n_acc, n_rej, False)

        last = h >= tf - t
        if last:
            h = tf - t

        y_new, err, k7 = dopri5_step(f, t, y, h, k1)
        nfev += 6

        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = _rms(err / scale)

        if err_norm <= 1.0:                       
            t = tf if last else t + h
            y, k1 = y_new, k7                    
            ts.append(t)
            ys.append(y)
            n_acc += 1
            factor = 5.0 if err_norm == 0 else min(5.0, 0.9 * err_norm ** (-1 / 5))
            h *= factor
        else:                                     
            n_rej += 1
            h *= max(0.2, 0.9 * err_norm ** (-1 / 5))

    return Solution(np.array(ts), np.array(ys), nfev, n_acc, n_rej, True)