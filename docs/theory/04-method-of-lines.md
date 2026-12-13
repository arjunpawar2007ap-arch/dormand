# PDEs by the method of lines

Discretise **space** and leave **time** continuous. For the heat equation `u_t = alpha u_xx`
on a grid `x_i = i dx`, replace `u_xx` by the second difference

```
u_xx(x_i) ~ (u_{i-1} - 2 u_i + u_{i+1}) / dx^2          (error O(dx^2))
```

and the PDE becomes the ODE system `u' = alpha L u`, solvable by any dormand method.
`dormand.pde.solve_pde` flattens the field, calls `solve`, and reshapes the result.

## Boundary conditions

| bc | grid | implementation |
|---|---|---|
| dirichlet | includes both ends, `dx = L/(N-1)` | end values frozen (their time derivative is 0) |
| neumann (zero flux) | same | mirror ghost point: `u_xx(x_0) = 2 (u_1 - u_0) / dx^2`, still second order |
| periodic | excludes the duplicate end, `dx = L/N` | `np.roll` |

`tests/test_pde.py::test_laplacian_is_second_order` checks the `O(dx^2)` rate for all three.

## Why PDEs are stiff

The eigenvalues of `alpha L` range from about `-alpha pi^2` to `-4 alpha / dx^2`. Refining
the grid by 2 makes the fastest mode 4x faster, so an explicit method's step must shrink by 4x
even though the solution is smooth. That is stiffness created by the discretisation itself.
`method="stiff"` removes the stability limit, but with dormand's dense linear algebra it is
only cheaper in *function evaluations*; see the benchmark notes for when it pays off in time.

## Models included

| function | equation |
|---|---|
| `heat_rhs` | `u_t = alpha u_xx` |
| `advection_rhs` | `u_t + c u_x = 0` (central or upwind, periodic) |
| `burgers_rhs` | `u_t + (u^2/2)_x = nu u_xx` (periodic) |
| `gray_scott_rhs` | `u_t = Du lap(u) - u v^2 + F (1-u)`, `v_t = Dv lap(v) + u v^2 - (F+k) v` |

Central differences for advection are non-dissipative but oscillate near discontinuities;
upwind is monotone but smears them. Use smooth data to see the design accuracy.

## Verification

Heat equation against `exp(-alpha pi^2 t) sin(pi x)`; zero-flux heat conserves total heat;
advection translates a sine; Burgers conserves the mean; Gray-Scott's rest state `(1, 0)` is a
fixed point.
