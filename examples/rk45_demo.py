import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dormand import solve


def lorenz(t, u, s=10.0, r=28.0, b=8 / 3):
    x, y, z = u
    return np.array([s * (y - x), x * (r - z) - y, x * y - b * z])


sol = solve(lorenz, (0, 40), [1.0, 1.0, 1.0], rtol=1e-8, atol=1e-10)
print(f"steps: {sol.n_accepted} accepted, {sol.n_rejected} rejected, {sol.nfev} f-evals")

ax = plt.figure(figsize=(7, 6)).add_subplot(projection="3d")
ax.plot(sol.y[:, 0], sol.y[:, 1], sol.y[:, 2], lw=0.5)
ax.set_title("Lorenz attractor solved with dormand RK45")
plt.savefig("docs/lorenz.png", dpi=150)