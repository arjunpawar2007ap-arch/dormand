import matplotlib
import numpy as np
from PIL import Image

from dormand import pde
from dormand.ode.fixed import rk4_step

N, dx, dt = 128, 1.0, 1.0
Du, Dv, F, k = 0.16, 0.08, 0.037, 0.06       
steps, every = 3200, 80

rng = np.random.default_rng(1)
u = np.ones((N, N))
v = np.zeros((N, N))
for _ in range(6):                             
    i, j = rng.integers(10, N - 20, 2)
    u[i:i + 10, j:j + 10] = 0.5
    v[i:i + 10, j:j + 10] = 0.25
v += 0.01 * rng.random((N, N))
state = np.stack([u, v])

rhs = pde.gray_scott_rhs(Du, Dv, F, k, dx)
cmap = matplotlib.colormaps["magma"]
frames = []
for step in range(steps + 1):
    if step % every == 0:
        img = (cmap(1 - np.clip(state[0], 0, 1))[..., :3] * 255).astype(np.uint8)
        frames.append(Image.fromarray(img).resize((320, 320), Image.NEAREST))
    state = rk4_step(rhs, step * dt, state, dt)

frames[0].save("docs/gray_scott.gif", save_all=True, append_images=frames[1:],
               duration=90, loop=0, optimize=True)
print(f"saved docs/gray_scott.gif with {len(frames)} frames")