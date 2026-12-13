import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dormand import solve


def robertson(t, y):
    return np.array([
        -0.04 * y[0] + 1e4 * y[1] * y[2],
        0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
        3e7 * y[1] ** 2,
    ])


atol = [1e-8, 1e-12, 1e-8]
T = 40.0
runs = {}
for name, kw in [("rk45", dict(rtol=1e-4, atol=1e-10, max_steps=10**6)),
                 ("stiff", dict(rtol=1e-4, atol=atol))]:
    t0 = time.perf_counter()
    s = solve(robertson, (0, T), [1.0, 0.0, 0.0], method=name, **kw)
    runs[name] = (s, time.perf_counter() - t0)
    print(f"{name:6s}: {s.n_accepted:6d} steps, {s.nfev:7d} f-evals, "
          f"{runs[name][1]:.2f} s, y(T)={s.y[-1]}")

long = solve(robertson, (0, 1e5), [1.0, 0.0, 0.0], method="stiff", rtol=1e-4, atol=atol)
print(f"stiff to t=1e5: {long.n_accepted} steps, {long.nfev} f-evals")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
a.semilogx(long.t[1:], long.y[1:, 0], label="y1")
a.semilogx(long.t[1:], long.y[1:, 1] * 1e4, label="y2 x 1e4")
a.semilogx(long.t[1:], long.y[1:, 2], label="y3")
a.set_xlabel("t"); a.set_title("Robertson problem (solved with method='stiff')")
a.grid(alpha=0.3, which="both"); a.legend()

names = list(runs)
b.bar(names, [runs[n][0].nfev for n in names], color=["C3", "C0"])
b.set_yscale("log"); b.set_ylabel("function evaluations (log)")
b.set_title(f"Cost to reach t = {T:g} at rtol = 1e-4")
for i, n in enumerate(names):
    b.text(i, runs[n][0].nfev, f"{runs[n][0].nfev:,}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig("docs/robertson.png", dpi=150)