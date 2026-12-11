import numpy as np
import matplotlib.pyplot as plt
from dormand import solve_fixed

def f(t, y):
    return -y

hs = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
exact = np.exp(-1)

fig, ax = plt.subplots(figsize=(6, 4.5))
for method, order in [("euler", 1), ("midpoint", 2), ("rk4", 4)]:
    errs = []
    for h in hs:
        t, y = solve_fixed(f, (0, 1), [1.0], h, method)
        errs.append(abs(y[-1, 0] - exact))
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    ax.loglog(hs, errs, "o-", label=f"{method} (slope {slope:.2f})")

ax.set_xlabel("step size h")
ax.set_ylabel("error at t = 1")
ax.set_title("Convergence of fixed-step methods on y' = -y")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("docs/convergence.png", dpi=150)
print("saved docs/convergence.png")