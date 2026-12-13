import numpy as np

from ..result import Solution
from .adaptive import solve_adaptive
from .fixed import STAGES, STEPPERS, solve_fixed
from .implicit import IMPLICIT_METHODS, solve_implicit
from .stiff import solve_stiff

FIXED = tuple(STEPPERS)
ADAPTIVE = ("rk45", "stiff")
METHODS = FIXED + IMPLICIT_METHODS + ADAPTIVE


def solve(f, t_span, y0, method="rk45", *, h=None, rtol=1e-6, atol=1e-9,
          jac=None, events=None, **options):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")

    if method == "rk45":
        return solve_adaptive(f, t_span, y0, rtol=rtol, atol=atol,
                              events=events, **options)
    if method == "stiff":
        if events is not None:
            raise ValueError("events are only supported by method='rk45'")
        return solve_stiff(f, t_span, y0, rtol=rtol, atol=atol, jac=jac, **options)

    if h is None:
        raise ValueError(f"method {method!r} is fixed-step: pass the step size h")
    if events is not None:
        raise ValueError("events are only supported by method='rk45'")

    if method in IMPLICIT_METHODS:
        return solve_implicit(f, t_span, y0, h, method=method, jac=jac)

    t, y = solve_fixed(f, t_span, y0, h, method=method)
    return Solution(t=t, y=y, nfev=STAGES[method] * (len(t) - 1),
                    n_accepted=len(t) - 1, message="reached end of interval")