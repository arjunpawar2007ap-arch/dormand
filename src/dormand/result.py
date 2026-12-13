from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np


def hermite(ts, ys, fs, tq):
    ts = np.asarray(ts, dtype=float)
    scalar = np.ndim(tq) == 0
    tq = np.atleast_1d(np.asarray(tq, dtype=float))
    idx = np.clip(np.searchsorted(ts, tq, side="right") - 1, 0, len(ts) - 2)
    h = (ts[idx + 1] - ts[idx])[:, None]
    s = ((tq - ts[idx])[:, None]) / h
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    out = (h00 * ys[idx] + h10 * h * fs[idx]
           + h01 * ys[idx + 1] + h11 * h * fs[idx + 1])
    return out[0] if scalar else out


@dataclass
class Solution:
    t: np.ndarray
    y: np.ndarray
    nfev: int
    success: bool = True
    message: str = ""
    n_accepted: int = 0
    n_rejected: int = 0
    njev: int = 0
    dydt: Optional[np.ndarray] = None
    t_events: List[np.ndarray] = field(default_factory=list)
    y_events: List[np.ndarray] = field(default_factory=list)

    def interpolate(self, tq):
        tq_arr = np.asarray(tq, dtype=float)
        if tq_arr.size and (tq_arr.min() < self.t[0] - 1e-12 or tq_arr.max() > self.t[-1] + 1e-12):
            raise ValueError("query times outside the solved interval")
        if self.dydt is not None:
            return hermite(self.t, self.y, self.dydt, tq)
        cols = [np.interp(np.atleast_1d(tq_arr), self.t, self.y[:, j])
                for j in range(self.y.shape[1])]
        out = np.stack(cols, axis=1)
        return out[0] if np.ndim(tq) == 0 else out

    __call__ = interpolate