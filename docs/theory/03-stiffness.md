# Stiff problems and implicit methods

## What goes wrong

Take `y' = -lambda y` with `lambda = 10^4`. The solution decays in ~10^-4 seconds, then is
essentially zero. An explicit method must still take `h < ~3.3/lambda` (RK45) to stay
stable, even long after the fast transient is gone, because the stability region of every
explicit Runge-Kutta method is a bounded blob in the complex plane. On Robertson's
chemical kinetics (rate constants 0.04, 10^4, 3*10^7) RK45 needs 34,558 steps to reach
t = 40 where the solution is smooth and only ~250 are needed for accuracy.

## Implicit methods

Implicit Euler `y+ = y + h f(t+h, y+)` has an unbounded stability region (A-stable) and
`R(z) -> 0` as `z -> -infinity` (**L-stable**), so very stiff modes are damped, not just
tolerated. The price: each step solves a nonlinear equation.

| method | order | stability |
|---|---|---|
| implicit Euler | 1 | L-stable |
| trapezoid | 2 | A-stable, **not** L-stable: stiff modes ring instead of decaying |
| BDF2 | 2 | L-stable |

## Newton iteration

Each step solves `G(z) = z - c - g h f(t+h, z) = 0` with the Newton update

```
(I - g h J) dz = -G(z),     J = df/dy
```

dormand uses the *simplified* variant: `J` is evaluated once per step (analytic if you pass
`jac=`, forward finite differences otherwise) and reused for every iteration.
`tests/test_stiff.py` checks that an analytic Jacobian gives the same answer with
fewer function evaluations.

## The adaptive stiff solver (`method="stiff"`)

Per step it computes implicit Euler once with step `h` and twice with `h/2`:

```
y_full   : one step of size h
y_half   : two steps of size h/2
err      = y_half - y_full         # error estimate (first order => ~ h^2)
y_new    = 2 y_half - y_full       # Richardson extrapolation, order 2
```

`R(z) = 2 R_IE(z/2)^2 - R_IE(z)` still tends to 0 as `z -> -infinity`, so the extrapolated
step stays L-stable. This is simple and robust, but it is **not** state of the art:
SciPy's BDF/Radau/LSODA need roughly 10x fewer evaluations on Robertson
(see `../benchmarks.md`). The step controller drives the error of the first-order
estimate, so it is conservative: the real error of the second-order result is usually
well below the requested tolerance.

## Verification

* `test_l_stability_...`: on `lambda = -10^4`, explicit Euler with `h = 0.05` blows up past 1e10
  while implicit Euler stays bounded.
* Convergence orders 1, 2, 2 for implicit Euler, trapezoid, BDF2.
* Robertson against SciPy's Radau at `rtol = 1e-10`, plus conservation `y1 + y2 + y3 = 1`.
