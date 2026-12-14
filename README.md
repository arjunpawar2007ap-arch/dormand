<p align="center">
  <img src="https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/dormand-logo.svg" width="360" alt="dormand logo">
</p>

[![tests](https://github.com/arjunpawar2007ap-arch/dormand/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/arjunpawar2007ap-arch/dormand/actions)
[![PyPI](https://img.shields.io/pypi/v/dormand?label=pypi&cacheSeconds=300)](https://pypi.org/project/dormand/)

ODE and PDE solvers written from scratch on NumPy, built for **clarity and verifiability**:
Started as a follow-on to a numerical methods course (ME225), and grew from RK4 into adaptive,
stiff and PDE solvers.
Every method ships with its math, and its order of accuracy is checked by an automated test.

Named after Dormand and Prince, whose 1980 embedded Runge-Kutta pair is the backbone of
adaptive ODE solving.

![Convergence of the fixed-step methods](https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/convergence.png)

## Install

    pip install dormand

Only NumPy is required. For development (tests, plots, SciPy comparisons):
`pip install -e ".[dev]"`.

## One function for everything

```python
import numpy as np
from dormand import solve

def lorenz(t, u, s=10.0, r=28.0, b=8/3):
    x, y, z = u
    return [s * (y - x), x * (r - z) - y, x * y - b * z]

sol = solve(lorenz, (0, 40), [1, 1, 1], rtol=1e-8, atol=1e-10)   # adaptive RK45
sol.t, sol.y            # y has one row per time point
sol(np.linspace(0, 40, 2000))   # dense output at any time
```

| `method=` | what it is |
|---|---|
| `"rk45"` (default) | adaptive Dormand-Prince 5(4), dense output, events |
| `"stiff"` | adaptive implicit solver for stiff problems |
| `"euler"`, `"midpoint"`, `"rk4"` | fixed step (`h=`) |
| `"implicit_euler"`, `"trapezoid"`, `"bdf2"` | fixed-step implicit (`h=`) |

![Lorenz attractor](https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/lorenz.png)

## Events

Stop when something happens. Event times are located on the dense-output interpolant, so their
accuracy follows the solver tolerance (about 1e-7 on a sine wave at `rtol=1e-6`; exact for the
parabola below):

```python
def ground(t, y):
    return y[0]
ground.terminal, ground.direction = True, -1       # stop on downward crossing

sol = solve(lambda t, y: [y[1], -9.81], (0, 10), [10.0, 0.0], events=ground)
sol.t_events[0]          # [1.4278...] = sqrt(2 * 10 / 9.81)
```

![Bouncing ball](https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/bouncing_ball.png)

## Stiff problems

On Robertson's chemical kinetics (rtol 1e-4), explicit RK45 needs 34,558 steps to reach t = 40;
`method="stiff"` needs 249, about 70x fewer function evaluations for the same answer. It then
carries on to t = 1e5 with a few hundred more steps:

```python
sol = solve(robertson, (0, 1e5), [1, 0, 0], method="stiff", rtol=1e-4,
            atol=[1e-8, 1e-12, 1e-8], jac=robertson_jac)   # jac optional
```

![Robertson](https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/robertson.png)

## PDEs by the method of lines

```python
from dormand import pde

x = np.linspace(0, 1, 100); dx = x[1] - x[0]
sol = pde.solve_pde(pde.heat_rhs(1.0, dx), np.sin(np.pi * x), (0, 0.05))
sol.y.shape    # (n_times, 100)
```

Included: 1D/2D Laplacians (Dirichlet, Neumann, periodic), heat, advection, Burgers and
Gray-Scott reaction-diffusion.

<p align="center">
  <img src="https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/gray_scott.gif" width="320" alt="Gray-Scott pattern formation">
</p>

## Honest comparison with SciPy

`dormand` is a learning-grade library, not a SciPy replacement.

* On non-stiff problems its RK45 matches SciPy's `RK45` evaluation for evaluation (same algorithm).
* Its stiff solver is far better than explicit RK45 on stiff problems but **clearly less
  efficient** than SciPy's BDF / Radau / LSODA.
* It has no sparse linear algebra, no high-order methods, no DAEs, and no complex-valued systems.

Numbers and caveats: [`docs/benchmarks.md`](docs/benchmarks.md).

## The math

Short derivations, each tied to the test that verifies it:
[Runge-Kutta and order](docs/theory/01-runge-kutta.md) ·
[adaptive Dormand-Prince](docs/theory/02-adaptive-step-size.md) ·
[stiffness and implicit methods](docs/theory/03-stiffness.md) ·
[method of lines](docs/theory/04-method-of-lines.md)

## Examples

Run from the repository root; each writes its figure into `docs/`.

    python examples/convergence.py
    python examples/oscillator_and_lotka_volterra.py
    python examples/bouncing_ball.py
    python examples/stiff_robertson.py
    python examples/heat_equation.py
    python examples/gray_scott.py
    python benchmarks/vs_scipy.py

## Status

- [x] Euler, midpoint, RK4 with convergence-order tests
- [x] Adaptive Dormand-Prince RK45, dense output, event detection
- [x] Implicit Euler, trapezoid, BDF2, adaptive stiff solver
- [x] PDEs via the method of lines (heat, advection, Burgers, Gray-Scott)
- [x] Benchmarks against SciPy and theory notes
- [ ] Variable-order BDF / Radau, sparse Jacobians, high-order explicit methods

## License

MIT
