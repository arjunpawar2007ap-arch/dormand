import numpy as np

from ..result import Solution
from .events import locate, prepare

C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1]
A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],  
]
E = [71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40]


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


def initial_step(f, t0, y0, f0, rtol, atol):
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


def solve_adaptive(f, t_span, y0, rtol=1e-6, atol=1e-9, h0=None,
                   max_step=np.inf, max_steps=100_000, events=None):
    t0, tf = float(t_span[0]), float(t_span[1])
    if tf <= t0:
        raise ValueError("t_span must satisfy t_span[0] < t_span[1]")

    def fun(t, y):
        return np.asarray(f(t, y), dtype=float)

    t = t0
    y = np.atleast_1d(np.asarray(y0, dtype=float)).copy()
    k1 = fun(t, y)
    nfev = 1
    if h0 is None:
        h = initial_step(fun, t, y, k1, rtol, atol)
        nfev += 1
    else:
        h = float(h0)

    evs = prepare(events)
    g_old = [float(e(t, y)) for e in evs]
    t_hits = [[] for _ in evs]
    y_hits = [[] for _ in evs]

    ts, ys, fs = [t], [y], [k1]
    n_acc = n_rej = 0

    def finish(success, message):
        return Solution(
            t=np.array(ts), y=np.array(ys), nfev=nfev, success=success,
            message=message, n_accepted=n_acc, n_rejected=n_rej,
            dydt=np.array(fs),
            t_events=[np.array(v) for v in t_hits],
            y_events=[np.array(v).reshape(-1, y.size) for v in y_hits],
        )

    while t < tf:
        if n_acc + n_rej >= max_steps:
            return finish(False, f"max_steps ({max_steps}) reached at t={t:.6g}")

        h = min(h, max_step)
        last = h >= tf - t
        if last:
            h = tf - t

        y_new, err, k7 = dopri5_step(fun, t, y, h, k1)
        nfev += 6

        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = _rms(err / scale)

        if not np.isfinite(err_norm):         
            n_rej += 1
            h *= 0.2
            continue

        if err_norm <= 1.0:                    
            t_new = tf if last else t + h

            if evs:
                g_new = [float(e(t_new, y_new)) for e in evs]
                hits = locate(evs, t, y, k1, t_new, y_new, k7, g_old, g_new)
                stop = None
                for t_ev, y_ev, i, terminal in hits:
                    t_hits[i].append(t_ev)
                    y_hits[i].append(y_ev)
                    if terminal:
                        stop = (t_ev, y_ev)
                        break
                if stop is not None:
                    t_ev, y_ev = stop
                    ts.append(t_ev)
                    ys.append(y_ev)
                    fs.append(fun(t_ev, y_ev))
                    nfev += 1
                    n_acc += 1
                    return finish(True, "terminated by event")
                g_old = g_new

            t, y, k1 = t_new, y_new, k7        
            ts.append(t)
            ys.append(y)
            fs.append(k1)
            n_acc += 1
            h *= 5.0 if err_norm == 0 else min(5.0, 0.9 * err_norm ** (-1 / 5))
        else:                                 
            n_rej += 1
            h *= max(0.2, 0.9 * err_norm ** (-1 / 5))

    return finish(True, "reached end of interval")