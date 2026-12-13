import numpy as np

from ..result import Solution
from .implicit import Problem, newton_solve, rms


def solve_stiff(f, t_span, y0, rtol=1e-4, atol=1e-8, jac=None, h0=None,
                max_step=np.inf, max_steps=200_000):
    t0, tf = float(t_span[0]), float(t_span[1])
    if tf <= t0:
        raise ValueError("t_span must satisfy t_span[0] < t_span[1]")

    prob = Problem(f, jac)
    t = t0
    y = np.atleast_1d(np.asarray(y0, dtype=float)).copy()
    atol = np.asarray(atol, dtype=float)
    f0 = prob.f(t, y)

    if h0 is None:
        sc = atol + rtol * np.abs(y)
        d0, d1 = rms(y / sc), rms(f0 / sc)
        h = 1e-6 * (tf - t0) if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
        h = min(max(h, 1e-12), tf - t0)
    else:
        h = float(h0)

    ts, ys = [t], [y]
    n_acc = n_rej = 0

    def finish(success, message):
        return Solution(t=np.array(ts), y=np.array(ys), nfev=prob.nfev,
                        njev=prob.njev, success=success, message=message,
                        n_accepted=n_acc, n_rejected=n_rej)

    while t < tf:
        if n_acc + n_rej >= max_steps:
            return finish(False, f"max_steps ({max_steps}) reached at t={t:.6g}")

        h = min(h, max_step)
        last = h >= tf - t
        if last:
            h = tf - t

        f0 = prob.f(t, y)
        J = prob.jac(t, y, f0)
        scale = atol + rtol * np.abs(y)

        y_full, ok1 = newton_solve(prob, t + h, y, y, h, J, scale, 0.01, 12)
        y_mid, ok2 = newton_solve(prob, t + h / 2, y, y, h / 2, J, scale, 0.01, 12)
        if ok1 and ok2:
            y_half, ok3 = newton_solve(prob, t + h, y_mid, y_mid, h / 2, J, scale, 0.01, 12)
        else:
            ok3 = False
        if not (ok1 and ok2 and ok3):         
            n_rej += 1
            h *= 0.25
            if h < 1e-14 * max(1.0, abs(t)):
                return finish(False, f"step size underflow at t={t:.6g}")
            continue

        err = y_half - y_full               
        y_new = 2 * y_half - y_full           
        sc = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = rms(err / sc)

        if err_norm <= 1.0:
            t = tf if last else t + h
            y = y_new
            ts.append(t)
            ys.append(y)
            n_acc += 1
            h *= 5.0 if err_norm == 0 else min(5.0, 0.9 * err_norm ** -0.5)
        else:
            n_rej += 1
            h *= max(0.2, 0.9 * err_norm ** -0.5)

    return finish(True, "reached end of interval")