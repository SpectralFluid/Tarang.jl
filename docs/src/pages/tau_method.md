# The Tau Method for Boundary Conditions

Suppose you want a temperature field that solves a diffusion equation and takes
a prescribed value at each wall. In Tarang you supply **two wall equations**
with `add_bc!` and **two extra unknowns** called tau fields. The solver finds
the temperature and both tau amplitudes together. Neither tau belongs to a
particular wall.

Each Julia block on this page is a complete serial CPU example. Run it in a
fresh Julia session with [Tarang installed](../getting_started/installation.md).
Start with the interval, then add a periodic direction, a velocity field and
finally a time-dependent boundary value.

## Why Do We Need the Tau Method?

Consider steady diffusion on ``[0,1]`` with zero temperature at both ends.

```math
u''(z)=-2,\qquad u(0)=u(1)=0.
```

Integrating twice gives ``u=-z^2+C_1z+C_0``. The differential equation leaves
two constants undetermined. The walls fix them, giving ``u=z(1-z)``.

In a spectral solve, we approximate the temperature by a polynomial ``u_N``
with ``N`` Chebyshev coefficients. Its degree is at most ``N-1``, so its
second derivative has degree at most ``N-3``. If we also represent the
forcing ``f_N`` with ``N`` coefficients, ``u_N''`` cannot match any nonzero
contribution in the two highest modes.

The **residual** is the mismatch ``u_N''-f_N``. Here we allow a residual
only in those two highest modes. Each `lift` adds a polynomial with an
unknown amplitude to the left side of the differential equation to cancel
one of those mismatches. We now have ``N+2`` unknowns and ``N+2`` equations
once we include the two wall conditions. For the constant forcing above,
we can check the whole calculation by hand.

## Quick-Start Example

Use four Chebyshev modes. Each end of a one-dimensional interval is a point,
so a wall tau has no spatial basis. In Julia, `()` is an empty tuple and
`(zb,)` is a tuple containing one basis.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=4, bounds=(0.0, 1.0))
u = ScalarField(Domain(dist, (zb,)), "u")

# There is no coordinate along a point boundary, so each tau is a scalar.
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
solve!(BoundaryValueSolver(problem))

z, = local_grids(dist, zb)
values_u = grid_data!(u)
solution_error = maximum(abs.(values_u .- z .* (1 .- z)))
wall_error = max(abs(first(values_u)), abs(last(values_u)))
@show solution_error wall_error
@assert solution_error < 1e-12
@assert wall_error < 1e-12
close(dist)
```

Both errors should be below `1e-12`. `grid_data!` brings
the field into physical space. The Chebyshev–Lobatto grid includes both ends
and runs from the lower to the upper bound.

## Boundary Conditions as Algebraic Constraint Rows

To see what the code solved, map the physical interval to the Chebyshev
coordinate ``\xi=2z-1``. The bottom wall is **`z=0` in the code** and
``\xi=-1`` in the polynomials. The first two Chebyshev polynomials are
``T_0=1`` and ``T_1=\xi``, so our approximation is

```math
u_4(z)=a_0+a_1\xi+a_2T_2(\xi)+a_3T_3(\xi).
```

Use ``T_2=2\xi^2-1``, ``T_3=4\xi^3-3\xi`` and ``d/dz=2\,d/d\xi``.
The second derivatives of ``T_2`` and ``T_3`` with respect to ``z``
are then ``16T_0`` and ``96T_1``. At the walls,
``T_n(-1)=(-1)^n`` and ``T_n(1)=1``. Ordering the four coefficient equations
first and the two wall equations last gives

```math
\begin{bmatrix}
0&0&16&0&0&0\\
0&0&0&96&0&0\\
0&0&0&0&0&1\\
0&0&0&0&1&0\\
1&-1&1&-1&0&0\\
1&1&1&1&0&0
\end{bmatrix}
\begin{bmatrix}a_0\\a_1\\a_2\\a_3\\\tau_1\\\tau_2\end{bmatrix}
=
\begin{bmatrix}-2\\0\\0\\0\\0\\0\end{bmatrix}.
```

- **Rows 1 and 2** give ``a_2=-1/8`` and ``a_3=0``.
- **Rows 3 and 4** give ``\tau_2=\tau_1=0``. The constant forcing has no
  component in either high mode.
- **Rows 5 and 6** impose the two wall values. Together they give
  ``a_0=1/8`` and ``a_1=0``.

Substituting back gives ``(T_0-T_2)/8=z(1-z)``. To check the four coefficients
in Julia, evaluate `coeff_data!(u)` before `close(dist)`. You should see
`[0.125, 0.0, -0.125, 0.0]` up to roundoff.

For a nonzero correction,
imagine adding ``T_2(\xi)`` to the forcing. Row 3 would have a right-hand side
of one, so ``\tau_2=1``. Four modes can still satisfy both walls, but the
polynomial now leaves a residual in the original differential equation.

## The `lift` Operator

A lift gives a tau field a shape in the direction it lacks. In the example,
`lift(tau1, lb, -1)` puts the first amplitude in the last coefficient row,
which explains the order of the last two columns above.

| Argument of `lift(tau, basis, n)` | How to choose it |
|---|---|
| `tau` | Keep the coordinates along the wall and omit the bounded coordinate. |
| `basis` | Use `derivative_basis(zb, 2)` for a direct Laplacian or `derivative_basis(zb, 1)` for a gradient correction. |
| `n` | `0` selects the first mode. `-1` selects the last and `-2` the next to last. |

Use the explicit three-argument form. The two-argument form relies on cached
layout information and can fail to infer the missing basis. Register the
resulting operators with `add_parameters!` so the equation string can use
their names. The unknowns in `LinearBoundaryValueProblem` are the fields
`u`, `tau1` and `tau2`. The names `l1` and `l2` refer to expressions involving
those fields.

### What `lift(tau, basis, n)` actually computes (solver view)

For the Chebyshev subproblems here, a scalar lift contributes an
``N\times 1`` unit column. A vector lift contributes one column per component.
A negative index ``n`` selects Julia row ``N+n+1``. A derivative acting on
a lift also differentiates its polynomial, which can spread the correction
over several coefficient rows.

!!! note "Why pass a derivative basis?"
    The basis describes the intended polynomial space of the correction.
    For example, a derivative of a Chebyshev-T polynomial can be expressed in
    Chebyshev-U polynomials. Tarang's current `subproblem_matrix` for `Lift`
    uses the coupled basis size and the index. It produces the same unit
    column at a fixed index for the state and derivative bases. Standalone
    `evaluate_lift` uses the supplied basis to construct its output field.

## Number of Tau Terms

For a regular scalar boundary value problem on an interval, count the
independent boundary conditions in the bounded direction.

| Differential order | Example | Scalar wall conditions | Scalar tau unknowns |
|---|---|---:|---:|
| First | ``u'=f`` with one endpoint value | 1 | 1 |
| Second | ``u''=f`` with two endpoint values | 2 | 2 |
| Fourth | ``u^{(4)}=f`` with a value and slope at each end | 4 | 4 |

Count each prescribed vector component separately. A two-component velocity
fixed at both walls contributes four scalar constraints. Two vector tau fields
supply the four amplitudes. A periodic direction needs no wall conditions.
For coupled systems, also check for a free constant or another nullspace
that needs a separate constraint.

## From an interval to a Fourier–Chebyshev strip

Now let ``x`` be periodic on ``[0,2\pi)`` and keep ``z\in[0,1]``. Prescribe
``u(x,0)=\sin x`` and ``u(x,1)=0``. Each wall is a line, so each tau is a
function of ``x``. The field uses `(xb, zb)` and each tau uses `(xb,)`.
Every Fourier mode gets its own pair of tau amplitudes.

For ``\Delta u=-2`` we can add a harmonic function to the interval solution
to fit the new bottom value,

```math
u(x,z)=z(1-z)+\sin x\,\frac{\sinh(1-z)}{\sinh 1}.
```

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=8, bounds=(0.0, 2π))
zb = ChebyshevT(coords["z"]; size=16, bounds=(0.0, 1.0))
u = ScalarField(Domain(dist, (xb, zb)), "u")
tau1 = ScalarField(dist, "tau1", (xb,), Float64)
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
lb = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0) = sin(x)")
add_bc!(problem, "u(z=1) = 0")
solve!(BoundaryValueSolver(problem))

x, z = local_grids(dist, xb, zb)
exact = z' .* (1 .- z') .+ sin.(x) .* sinh.(1 .- z') ./ sinh(1.0)
values_u = grid_data!(u)
@show maximum(abs.(values_u .- exact))
@assert maximum(abs.(values_u .- exact)) < 1e-11
@assert maximum(abs.(values_u[:, 1] .- sin.(x))) < 1e-12
@assert maximum(abs, values_u[:, end]) < 1e-12
close(dist)
```

The first array index runs along ``x``. Transposing the coordinate vector with
`z'` makes it a row, so broadcasting combines every ``x`` with every ``z``.
The two wall slices are `[:, 1]` and `[:, end]`. The assertions check each
wall separately as well as the full solution.

## First-Order Formulation (Recommended)

For a scalar Poisson problem, two direct lifts are convenient. For coupled
flow equations, it helps to use the same corrected gradient everywhere the
gradient appears. Take the temperature ``T`` as an example. Let ``P(z)`` be
the polynomial selected by a lift into the last mode and define

```math
\begin{gathered}
G_T = \nabla T + \mathbf e_z\,\tau_{T1}(x)P(z),\\
\nabla\cdot G_T = \Delta T + \tau_{T1}(x)P'(z),\\
\partial_t T-\nabla\cdot G_T+\tau_{T2}(x)P(z)
  = -\mathbf u\cdot\nabla T.
\end{gathered}
```

The first tau enters the gradient. Taking the divergence differentiates
its polynomial. The second tau enters the temperature equation directly.
**Both lifts can use `-1`** because their contributions to the equation
involve different polynomials, ``P'`` and ``P``.

| Choice | Direct second derivative | First-order substitution |
|---|---|---|
| Diffusion operator | `Δ(T)` | `div(grad_T)` |
| Lift basis | Second derivative | First derivative |
| Two lift locations | Modes `-1` and `-2` in the same equation | Mode `-1` in the gradient and mode `-1` in the equation |
| Fields to solve for | Temperature and two taus | Temperature and two taus |

Here `grad_T` is an expression. It needs no initial data or extra equation.
For velocity, use two **vector** taus. The same corrected velocity gradient
`grad_u` enters both the continuity equation via `trace(grad_u)` and the
momentum equation via `div(grad_u)`.

## Pressure Gauge and Valid-Mode Filtering

Adding a constant to the pressure leaves its gradient unchanged. To make
the pressure unique, impose `integ(p) = 0`. This choice of reference is
called a **gauge**.

There is a corresponding redundancy in continuity. With periodic sides and
impermeable walls, the integral of the velocity divergence is already zero
by the divergence theorem. Add a spatially constant scalar `tau_p` to
continuity, `trace(grad_u) + tau_p = 0`, to accommodate the extra gauge
equation. Give `tau_p` empty bases `()` and put it directly in the equation.
Only the wall taus need a lift.

Only the horizontal mean (the zero Fourier mode) can contribute to the
pressure integral. Each nonzero Fourier mode integrates to zero in ``x``,
so the solver removes the redundant gauge row and its paired column there.
For the two-dimensional example below, the count per mode is

| Condition | Matching fields | Zero mode | Each nonzero mode |
|---|---|---:|---:|
| Temperature at both walls | `tau_T1`, `tau_T2` | 2 | 2 |
| Both velocity components at both walls | `tau_u1`, `tau_u2` | 4 | 4 |
| Mean pressure | `tau_p` | 1 | 0 |
| **Scalar constraints and matching tau amplitudes** | | **7** | **6** |

## Worked Example: 2D Rayleigh–Bénard Convection

Heat a periodic layer from below and hold the fluid at rest at both walls.
The temperature falls from one at the bottom to zero at the top. In thermal
diffusion units the thermal diffusivity is one, the viscosity is the Prandtl
number `Pr`, and the buoyancy coefficient is `Ra*Pr`, with `Ra` the Rayleigh
number.

A horizontally uniform temperature can stay horizontally uniform throughout
the run. Start with the conduction profile ``1-h``, where ``h=z/L_z``, and
add a small horizontal disturbance. Multiplying it by ``h(1-h)`` preserves
both wall temperatures at the initial time.

```julia
using Tarang

Lx, Lz = 4.0, 1.0
Ra, Pr = 2e4, 1.0
coords = CartesianCoordinates("x", "z")
dist = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=17, bounds=(0.0, Lx), dealias=3/2)
zb = ChebyshevT(coords["z"]; size=16, bounds=(0.0, Lz), dealias=3/2)
domain = Domain(dist, (xb, zb))
p = ScalarField(domain, "p")
T = ScalarField(domain, "T")
u = VectorField(domain, "u")

# Wall corrections vary along x. The pressure correction is constant.
tau_T1 = ScalarField(dist, "tau_T1", (xb,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (xb,), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xb,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xb,), Float64)
tau_p = ScalarField(dist, "tau_p", (), Float64)

_, ez = unit_vector_fields(coords, dist)
lb = derivative_basis(zb, 1)
wall_lift = A -> lift(A, lb, -1)
grad_T = grad(T) + ez * wall_lift(tau_T1)
grad_u = grad(u) + ez * wall_lift(tau_u1)

problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])
add_parameters!(problem; nu=Pr, buoy=Ra*Pr, ez, grad_T, grad_u, wall_lift)
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(T) - div(grad_T) + wall_lift(tau_T2) = -u⋅∇(T)")
add_equation!(problem,
    "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + wall_lift(tau_u2) = -u⋅∇(u)")
add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=$Lz) = 0")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=$Lz) = 0")
add_bc!(problem, "integ(p) = 0")

solver = InitialValueSolver(problem, RK222(); dt=1e-4)
x, z = local_grids(dist, xb, zb)
h = z' ./ Lz
grid_data!(T) .= (1 .- h) .+ 1e-3 .* cos.(2π .* x ./ Lx) .* h .* (1 .- h)
run!(solver; stop_iteration=10, progress=false)

temperature = grid_data!(T)
@assert maximum(abs.(temperature[:, 1] .- 1)) < 1e-10
@assert maximum(abs, temperature[:, end]) < 1e-10
for component in u.components
    @assert maximum(abs, grid_data!(component)[:, [1, end]]) < 1e-10
end
vertical_speed = maximum(abs, grid_data!(u.components[2]))
@show solver.sim_time vertical_speed
@assert vertical_speed > 1e-8
close(dist)
```

After ten steps the simulation time is about `0.001` and the maximum vertical
speed is about `9.4e-4`. This short run checks the onset of motion and the wall
values. To follow the development of convection, see the
[full convection tutorial](../tutorials/ivp_2d_rbc.md) and
`examples/ivp/rayleigh_benard_2d.jl`.

!!! note "Reading velocity at a wall"
    In this example `u` is a vector field. Use `grid_data!(u.components[2])[:, 1]`
    for the vertical velocity at the bottom wall. The two Poisson examples
    use a scalar `u`, so `grid_data!(u)` gives the whole grid there.

## Time- and Space-Dependent BCs

For a changing wall value, choose **one** expression for the bottom boundary.
The following alternatives assume a periodic interval of length four.

| Bottom value | Equation string for `add_bc!` |
|---|---|
| Fixed horizontal pattern | `"q(z=0) = 1 + 0.1*sin(2*pi*x/4.0)"` |
| Spatially uniform oscillation | `"q(z=0) = sin(t)"` |
| Oscillating horizontal pattern | `"q(z=0) = sin(2*pi*x/4.0) * cos(2*pi*t)"` |

Tarang supplies coordinate labels such as `x` and `z` and the time variable
`t`. To use a Julia variable for a wall position, interpolate it as in
`"T(z=$Lz) = 0"` or register it with `add_parameters!(problem; Lz=Lz)`
before using `"T(z=Lz) = 0"`.

!!! warning "Check names on both sides of a wall equation"
    An unregistered position such as `Lz` in the convection example can
    cause an `ArgumentError` when the solver builds the matrix expressions.
    An unrecognized right-hand side such as `wallTemp` can instead produce
    a warning and a zero boundary value. Check the measured wall value
    against the function you intended to prescribe.

## Inspecting BC Satisfaction

This example solves ``\partial_t q-\Delta q=\sin(7z)`` with the third bottom
value above and a zero top value. It starts from a linear interpolation
between the walls. A callback compares both walls with their targets at
**the current simulation time** after each step.

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=8, bounds=(0.0, 4.0))
zb = ChebyshevT(coords["z"]; size=16, bounds=(0.0, 1.0))
domain = Domain(dist, (xb, zb))
q = ScalarField(domain, "q")
forcing = ScalarField(domain, "forcing")
tau1 = ScalarField(dist, "tau1", (xb,), Float64)
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
lb = derivative_basis(zb, 2)

problem = InitialValueProblem([q, tau1, tau2])
add_parameters!(problem; forcing, l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "∂t(q) - Δ(q) + l1 + l2 = forcing")
add_bc!(problem, "q(z=0) = sin(2*pi*x/4.0) * cos(2*pi*t)")
add_bc!(problem, "q(z=1) = 0")

x, z = local_grids(dist, xb, zb)
target(x, t) = sin(2π*x/4.0) * cos(2π*t)
grid_data!(forcing) .= sin.(7 .* z')
grid_data!(q) .= target.(x, 0.0) .* (1 .- z')
solver = InitialValueSolver(problem, RK222(); dt=0.01)

check_walls = on_interval(1) do s
    values_q = grid_data!(q)
    bottom_error = maximum(abs.(values_q[:, 1] .- target.(x, s.sim_time)))
    top_error = maximum(abs, values_q[:, end])
    @show s.sim_time bottom_error top_error
    @assert max(bottom_error, top_error) < 1e-11
end
run!(solver; stop_iteration=5, callbacks=[check_walls], progress=false)
@show maximum(abs, coeff_data!(tau1)) maximum(abs, coeff_data!(tau2))
close(dist)
```

At `t = 0.05` the bottom profile should be ``\sin(\pi x/2)\cos(0.1\pi)``.
The callback checks all eight horizontal nodes. Comparing just one node at
``x=0`` would miss a frozen boundary value because the target is always
zero there.

The last line before `close` reads the Fourier coefficients of the two wall
taus returned by `RK222`. In this example their largest magnitudes are about
`3.0e-4` and `6.6e-4` even though the wall errors are near roundoff. Tau
amplitudes depend on basis normalization, equation scaling, resolution and
the time discretization. For accuracy, check the physical equation residual
and the boundary errors as you refine the grid and timestep. The availability
of final tau values depends on the stepper and storage. In particular, the
solver can keep bases-free scalars in internal storage.

## How the solver enforces the constraints

### The augmented system

For a linear operator ``\mathcal L``, choose correction polynomials
``\phi_k`` and solve

```math
\mathcal L[u_N]+\sum_k\tau_k\phi_k=f_N,\qquad B u_N=g.
```

Here ``f_N`` is the discrete forcing and ``B`` evaluates the constraints with
targets ``g``. In coefficient space the unknown field coefficients ``a`` and
tau amplitudes ``\tau`` satisfy

```math
\begin{bmatrix} L & P \\ B & 0 \end{bmatrix}
\begin{bmatrix} a \\ \tau \end{bmatrix}
= \begin{bmatrix} f \\ g \end{bmatrix}.
```

The matrix ``P`` contains the coefficient columns of the corrections.
The first example has ``N=4`` and two columns in ``P``. When each column
selects a different coefficient row, eliminating the taus is equivalent
to replacing those differential equation rows with the boundary equations.

The residual in the original equation is
``\mathcal L[u_N]-f_N=-\sum_k\tau_k\phi_k``. The polynomials extend across
the interval. Satisfying the walls exactly can therefore coexist with
a large interior error on a coarse grid.

### Tau constraints by problem type

| Problem | How the constraints enter |
|---|---|
| [Linear boundary value problem](../problems/linear_boundary_value.md) | Solve for the fields and taus together in the augmented linear system. |
| [Nonlinear boundary value problem](../problems/nonlinear_boundary_value.md) | Include the constraints and taus in the residual and Newton corrections. |
| [Initial value problem](../problems/initial_value.md) | Enforce the algebraic constraints alongside the evolution equations during stepping. |
| [Eigenvalue problem](../problems/eigenvalue.md) | Homogeneous perturbation constraints have zero mass rows in the generalized eigenproblem. |

### Algebraic rows in time stepping

A boundary condition has no time derivative, so its row in the mass matrix
``M`` is zero. For an implicit Runge–Kutta stage with ``a_{ii}\ne 0``,

```math
\begin{gathered}
(M+\Delta t\,a_{ii} L)X_i=R_i,\\
R_{i,\mathrm{wall}}=\Delta t\,a_{ii}\,g(t_i).
\end{gathered}
```

The same factor multiplies both sides of the wall equation, giving
``B X_i=g(t_i)``. Tarang refreshes moving wall values at the stage time
and applies the solve coefficient through `apply_bc_override!`. Multistep
schemes use their corresponding coefficient. Some weighted Runge–Kutta
updates also need a final constraint projection.

Two internal row lists answer different questions.

- `sp.bc_rows` identifies the smaller equation blocks used in the block
  solver. For ``N_z>1``, positive multiples of ``N_z`` are classified as
  bulk blocks. A full continuity equation belongs to the bulk.
- `sp.constraint_rows` identifies the algebraic rows for the implicit
  stage. For an initial value subproblem, Tarang finds the zero rows of
  the compressed mass matrix. This includes continuity as well as the
  wall and gauge equations.

For example, at ``N_z=16`` the convection example has 7 wall and gauge rows
at the zero Fourier mode. Its 16 continuity rows bring the algebraic total
to 23. Each nonzero mode has 6 wall rows and 22 algebraic rows.

### Filtering and boundary data

Before filtering, a bases-free scalar contributes a candidate column in
each Fourier subproblem. For a row that vanishes in both ``L`` and ``M``,
`build_matrices!` pairs it with an unused single-degree-of-freedom column
with the smallest combined absolute column sum. In the convection example
this removes the nonzero-mode gauge pair. The selection is numerical,
so the problem still needs independent constraints and a valid gauge.

Steady boundary value solvers evaluate spatial data at `t=0`. The wall
position supplies the normal coordinate. Tarang evaluates the tangential
coordinates on the global boundary grid and projects the values onto the
Fourier modes. The real examples above use an unnormalized real FFT. Fields
that need both signs of the first wavenumber use a full FFT. Each rank in
an MPI run can compute this projection locally from the global wall data.
The serial field layouts and indexing used in the examples assume a single
process. See [running with MPI](../getting_started/running_with_mpi.md)
before choosing a distributed layout.

## Common Pitfalls

| Symptom | What to check |
|:---|:---|
| More equations than variables | Check for two alternative values prescribed at the same wall. Count each scalar condition and its matching unknown. |
| Singular system despite matching counts | Check that each tau appears in the implicit operator and gives an independent column. Two identical direct lifts give dependent columns. |
| Too many unknowns per Fourier mode | For a state on `(xb, zb)`, use `(xb,)` for wall taus and `()` for the pressure correction. |
| Singular mean pressure mode | Include `tau_p` in continuity and impose `integ(p) = 0`. |
| A wall stays at zero unexpectedly | Check warnings for unknown names and compare the wall with its target at several points and times. |
| Wall values are correct but the solution is inaccurate | Check the interior residual and repeat with more modes or a smaller timestep. |
| No motion in the convection example | Check that the initial temperature varies in `x` and that the perturbation vanishes at both walls. |

## See Also

- [Boundary conditions tutorial](../tutorials/boundary_conditions.md) covers Dirichlet, Neumann, Robin and vector conditions.
- [Bases](bases.md) explains the grid and coefficient conventions.
- [Solvers](solvers.md) and the [problem API](../api/problems.md) describe the solver and equation interfaces.
- [2D Rayleigh–Bénard tutorial](../tutorials/ivp_2d_rbc.md) develops the full simulation.

## References

Cornelius Lanczos introduced the tau method in 1938. For the generalized
formulation used in modern spectral solvers, see the Dedalus guides to the
[generalized tau method](https://dedalus-project.readthedocs.io/en/latest/pages/tau_method.html)
and [pressure gauges](https://dedalus-project.readthedocs.io/en/latest/pages/gauge_conditions.html).

### Textbooks

- Canuto, C., Hussaini, M. Y., Quarteroni, A., & Zang, T. A. (2006). *Spectral Methods: Fundamentals in Single Domains*. Springer.
- Boyd, J. P. (2001). *Chebyshev and Fourier Spectral Methods* (2nd ed.). Dover.
- Trefethen, L. N. (2000). *Spectral Methods in MATLAB*. SIAM.
- Peyret, R. (2002). *Spectral Methods for Incompressible Viscous Flow*. Springer.

### Key papers

- Lanczos, C. (1938). Trigonometric interpolation of empirical and analytical functions. *Journal of Mathematics and Physics*, 17, 123–199.
- Burns, K. J., Vasil, G. M., Oishi, J. S., Lecoanet, D., & Brown, B. P. (2020). [Dedalus: A flexible framework for numerical simulations with spectral methods](https://doi.org/10.1103/PhysRevResearch.2.023068). *Physical Review Research*, 2, 023068.
- Orszag, S. A. (1971). Accurate solution of the Orr–Sommerfeld stability equation. *Journal of Fluid Mechanics*, 50, 689–703.
