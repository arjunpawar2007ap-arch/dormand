import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dormand import solve

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))

osc = lambda t, y: np.array([y[1], -y[0]])
energy = lambda y: 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)
T = 200
rk4 = solve(osc, (0, T), [1.0, 0.0], method="rk4", h=0.1)
rk45 = solve(osc, (0, T), [1.0, 0.0], rtol=1e-6, atol=1e-9)
a.semilogy(rk4.t, np.abs(energy(rk4.y) - 0.5) + 1e-17, label=f"rk4, h=0.1 ({rk4.nfev} f-evals)")
a.semilogy(rk45.t, np.abs(energy(rk45.y) - 0.5) + 1e-17, label=f"rk45, rtol=1e-6 ({rk45.nfev} f-evals)")
a.set_ylim(1e-9, 1e-3)
a.set_xlabel("t"); a.set_ylabel("|energy error|")
a.set_title("Harmonic oscillator: energy drift")
a.grid(True, which="both", alpha=0.3); a.legend()

lv = lambda t, z: np.array([1.5 * z[0] - z[0] * z[1], -3.0 * z[1] + z[0] * z[1]])
for x0 in [(2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0)]:
    s = solve(lv, (0, 10), list(x0), rtol=1e-8, atol=1e-10)
    line, = b.plot(s.y[:, 0], s.y[:, 1], lw=1.2)
    b.plot(s.y[:, 0], s.y[:, 1], ".", ms=3, color=line.get_color())
b.set_xlabel("prey"); b.set_ylabel("predators")
b.set_title("Lotka-Volterra phase portrait (dots = adaptive steps)")
b.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("docs/oscillator_lv.png", dpi=150)
print("rk4 final energy error", abs(energy(rk4.y)[-1] - 0.5), "| rk45", abs(energy(rk45.y)[-1] - 0.5))