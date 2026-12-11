# dormand
![tests](https://github.com/arjunpawar2007ap-arch/dormand/actions/workflows/tests.yml/badge.svg)
[![PyPI](https://img.shields.io/pypi/v/dormand)](https://pypi.org/project/dormand/)

From-scratch ODE and PDE solvers in Python and NumPy, with convergence tests for every method.

Named after Dormand and Prince, whose 1980 embedded Runge-Kutta pair is the backbone of adaptive ODE solving.

![Convergence of fixed-step methods](https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/convergence.png)

![Lorenz attractor](https://raw.githubusercontent.com/arjunpawar2007ap-arch/dormand/main/docs/lorenz.png)

## Install

    pip install dormand

## Quick example

    import numpy as np
    from dormand import solve_fixed

    t, y = solve_fixed(lambda t, y: -y, (0, 1), [1.0], h=0.01, method="rk4")

## Status

- [x] Euler, midpoint, RK4 with convergence-order tests
- [x] Adaptive Dormand-Prince RK45
- [ ] Stiff solvers (implicit Euler, BDF)
- [ ] PDEs via method of lines

## License

MIT