import numpy as np
import pytest
from dormand import solve_fixed

def f(t, y):
    return -y                     

def observed_order(method):
    hs = [0.1, 0.05, 0.025, 0.0125]
    errs = []
    for h in hs:
        t, y = solve_fixed(f, (0, 1), [1.0], h, method)
        errs.append(abs(y[-1, 0] - np.exp(-1)))
    return np.polyfit(np.log(hs), np.log(errs), 1)[0]

@pytest.mark.parametrize("method, order", [("euler", 1), ("midpoint", 2), ("rk4", 4)])
def test_convergence_order(method, order):
    assert observed_order(method) == pytest.approx(order, abs=0.2)