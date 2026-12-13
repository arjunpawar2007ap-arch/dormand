# Runge-Kutta methods and order of accuracy

We solve the initial value problem `y' = f(t, y)`, `y(t0) = y0`.

## One-step methods

A one-step method advances from `(t_n, y_n)` to `t_{n+1} = t_n + h`:

| method | formula | order |
|---|---|---|
| Euler | `y+ = y + h f(t, y)` | 1 |
| midpoint | `y+ = y + h f(t + h/2, y + h/2 f(t, y))` | 2 |
| RK4 | `y+ = y + h/6 (k1 + 2 k2 + 2 k3 + k4)` | 4 |

where for RK4 `k1 = f(t, y)`, `k2 = f(t + h/2, y + h/2 k1)`, `k3 = f(t + h/2, y + h/2 k2)`,
`k4 = f(t + h, y + h k3)`.

A method has **order p** if its *global* error at a fixed time shrinks like `h^p`
(its *local* error per step like `h^(p+1)`). Halving `h` then cuts the error by `2^p`.

## How dormand checks this

`tests/test_convergence.py` solves `y' = -y` with `h = 0.1, 0.05, ...`, fits a line to
`log(error)` against `log(h)` and asserts the slope equals the theoretical order
(`examples/convergence.py` draws the picture for all six fixed-step methods). A wrong
coefficient lowers the observed order, so this catches typos that "looks plausible" would not.

## Why higher order is not automatically better

RK4 does 4 function evaluations per step against Euler's 1, but at the same `h` it is
orders of magnitude more accurate on smooth problems (see the convergence plot). The advantage disappears when `h` is limited
by something other than accuracy: stability on stiff problems (see `03-stiffness.md`).
