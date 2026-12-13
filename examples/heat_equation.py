import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dormand import pde

n, alpha = 100, 1.0
x = np.linspace(0, 1, n)
dx = x[1] - x[0]
u0 = np.sin(np.pi * x) + 0.5 * np.sin(5 * np.pi * x)
rhs = pde.heat_rhs(alpha, dx)

def exact(t):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x) \
        + 0.5 * np.exp(-alpha * 25 * np.pi**2 * t) * np.sin(5 * np.pi * x)

L = alpha * pde.laplacian_matrix_1d(n, dx)
L[0, :] = L[-1, :] = 0                         
T = 0.05
t0 = time.perf_counter()
rk = pde.solve_pde(rhs, u0, (0, T), rtol=1e-6, atol=1e-9, max_steps=10**6)
t_rk = time.perf_counter() - t0
t0 = time.perf_counter()
st = pde.solve_pde(rhs, u0, (0, T), method="stiff", rtol=1e-6, atol=1e-9, jac=L)
t_st = time.perf_counter() - t0
print(f"rk45 : {rk.n_accepted} steps, {rk.nfev} f-evals, {t_rk:.2f}s, max err {np.max(np.abs(rk.y[-1]-exact(T))):.2e}")
print(f"stiff: {st.n_accepted} steps, {st.nfev} f-evals, {t_st:.2f}s, max err {np.max(np.abs(st.y[-1]-exact(T))):.2e}")

fig, ax = plt.subplots(figsize=(7, 4.2))
for t in [0, 0.002, 0.01, 0.05]:
    line, = ax.plot(x, rk.interpolate(t), lw=2, label=f"t = {t}")
    ax.plot(x[::6], exact(t)[::6], "k.", ms=4)
ax.plot([], [], "k.", label="exact")
ax.set_xlabel("x"); ax.set_ylabel("u"); ax.grid(alpha=0.3); ax.legend()
ax.set_title("Heat equation: the fast mode dies first")
fig.tight_layout()
fig.savefig("docs/heat.png", dpi=150)