import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dormand import solve

f = lambda t, y: np.array([y[1], -y[0]])      
hs = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
exact = np.cos(1.0)

fig, ax = plt.subplots(figsize=(7, 5))
for method in ["euler", "implicit_euler", "midpoint", "trapezoid", "bdf2", "rk4"]:
    errs = [abs(solve(f, (0, 1), [1.0, 0.0], method=method, h=h).y[-1, 0] - exact) for h in hs]
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    ax.loglog(hs, errs, "o-", label=f"{method} (slope {slope:.2f})")
ax.set_xlabel("step size h")
ax.set_ylabel("error at t = 1")
ax.set_title("Observed convergence order of the fixed-step methods")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("docs/convergence.png", dpi=150)
print("saved docs/convergence.png")