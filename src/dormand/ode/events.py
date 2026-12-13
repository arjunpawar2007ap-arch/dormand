import numpy as np

from ..result import hermite


def prepare(events):
    if events is None:
        return []
    if callable(events):
        return [events]
    return list(events)


def locate(events, t0, y0, f0, t1, y1, f1, g_old, g_new):
    found = []
    ts = np.array([t0, t1])
    ys = np.array([y0, y1])
    fs = np.array([f0, f1])
    for i, ev in enumerate(events):
        terminal = bool(getattr(ev, "terminal", False))
        direction = int(getattr(ev, "direction", 0))
        a, b = g_old[i], g_new[i]
        up = a < 0 <= b
        down = a > 0 >= b
        if not ((up and direction >= 0) or (down and direction <= 0)):
            continue
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            ym = hermite(ts, ys, fs, t0 + mid * (t1 - t0))
            gm = float(ev(t0 + mid * (t1 - t0), ym))
            same_as_start = (gm < 0) if a < 0 else (gm > 0)
            if same_as_start:
                lo = mid
            else:
                hi = mid
        t_ev = t0 + hi * (t1 - t0)
        found.append((t_ev, hermite(ts, ys, fs, t_ev), i, terminal))
    found.sort(key=lambda r: r[0])
    return found