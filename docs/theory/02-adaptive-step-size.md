# Adaptive step size: Dormand-Prince RK5(4)

Fixed steps waste work where the solution is smooth and lose accuracy where it bends.
An **embedded pair** computes two answers of different order from the same stages; their
difference estimates the error of the lower one for free.

## The pair

Dormand and Prince (1980) give seven stages `k1..k7` and two weight vectors `b` (order 5)
and `b*` (order 4):

```
y5 = y + h * sum(b_i  k_i)
y4 = y + h * sum(b*_i k_i)
err = y5 - y4 = h * sum((b_i - b*_i) k_i)        # the vector E in adaptive.py
```

Two design choices made it the standard (`ode45` in MATLAB, `RK45` in SciPy):

1. **Local extrapolation.** The step advances with the *more* accurate `y5`, and `y4` is
   used only to measure error. The coefficients were chosen to make `y5` especially accurate.
2. **FSAL (first same as last).** `k7 = f(t + h, y5)` is exactly the first stage of the next step,
   so an accepted step costs 6 new evaluations, not 7.

## Step-size control

Scale each component of the error by its tolerance and take an RMS norm:

```
scale_i  = atol + rtol * max(|y_i|, |y5_i|)
err_norm = sqrt( mean( (err_i / scale_i)^2 ) )
```

* `err_norm <= 1`: accept the step.
* new step: `h <- h * min(5, max(0.2, 0.9 * err_norm^(-1/5)))`.

The exponent `-1/5` comes from the error behaving like `h^5` for the 4th-order estimator
(`1/(q+1)` with `q = 4`); `0.9` is a safety factor and the `[0.2, 5]` clamp stops wild jumps.

## Dense output and events

The solver stores `f` at every accepted point, so between points `dormand` uses a
**cubic Hermite** interpolant. It is only fourth-order accurate (lower than the step itself),
which is fine for plotting and for **event location**: within a step where an event function
`g(t, y)` changes sign, bisection on the interpolant finds the crossing. The bisection itself is
exact to rounding, so the event-time error is the interpolation error: it follows the solver
tolerance (about 1e-7 for a sine wave at `rtol=1e-6`) and is exact when the trajectory is a
cubic or lower, as for a falling ball. `tests/test_events.py` checks a ball-drop hit time against
`sqrt(2h/g)` and the zeros of `cos(t)`.

## Verifying the tableau

`tests/test_adaptive.py::test_dopri5_local_error_is_order_6` measures the local error of one
step against `exp(-h)` and asserts a slope of 6. Any mistyped coefficient breaks it.

## Reference

J. R. Dormand and P. J. Prince, "A family of embedded Runge-Kutta formulae",
Journal of Computational and Applied Mathematics 6 (1980), 19-26.
E. Hairer, S. P. Norsett, G. Wanner, *Solving Ordinary Differential Equations I*, Section II.4.
