import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dormand import solve


def fall(t, y):
    return [y[1], -9.81]


def ground(t, y):
    return y[0]
ground.terminal, ground.direction = True, -1

t, y, bounces = 0.0, [10.0, 0.0], []
ts, hs = [], []
while t < 8 and len(bounces) < 40:
    s = solve(fall, (t, 8), y, events=ground, rtol=1e-9, atol=1e-12)
    tq = np.linspace(s.t[0], s.t[-1], 80)          
    ts.append(tq); hs.append(s.interpolate(tq)[:, 0])
    if s.message != "terminated by event":
        break
    t = s.t[-1]
    bounces.append(t)
    y = [0.0, -0.8 * s.y[-1, 1]]           
    if abs(y[1]) < 1e-3:
        break

plt.figure(figsize=(7, 3.6))
tt, hh = np.concatenate(ts), np.concatenate(hs)
plt.plot(tt, hh, lw=1.5)
plt.plot(bounces, np.zeros(len(bounces)), "o", ms=4, color="C1", label="detected bounces")
plt.xlabel("t"); plt.ylabel("height"); plt.title("Bouncing ball via terminal events")
plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("docs/bouncing_ball.png", dpi=150)
print(f"{len(bounces)} bounces; first at t={bounces[0]:.6f} (exact {np.sqrt(2*10/9.81):.6f})")