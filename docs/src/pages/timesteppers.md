# Time Steppers

Choose a timestepper by the terms you treat implicitly and the backend that
will run the solve. The execution table below lists supported combinations.

| Family | Type | Best For |
|--------|------|----------|
| RK | IMEX Runge-Kutta | General problems |
| CNAB | Multistep IMEX | Moderately stiff |
| SBDF | Multistep IMEX | Stiff problems |
| ETD | Exponential Time Differencing | Very stiff linear terms |

## IMEX Runge-Kutta

Additive Runge–Kutta methods treat the linear left-hand side implicitly and
the right-hand side explicitly. The explicit terms still limit the timestep.

### RK111

First-order IMEX method (Backward Euler / Forward Euler), the Ascher–Ruuth–Spiteri
(1,1,1) pair in two-row form: an explicit first stage and one
implicit solve, `(M + Δt·L) X_{n+1} = M X_n + Δt·F(X_n, t)`.

```julia
timestepper = RK111()
```

The explicit first stage evaluates the old-time forcing. The implicit solve
then enforces the boundary conditions on the accepted state.

### RK222

Second-order IMEX Runge-Kutta using a three-stage matched ARS tableau (an explicit first stage followed by two diagonally implicit stages).

```julia
timestepper = RK222()
```

The diagonal coefficient is `γ = 1 - 1/√2` and the stage times are `[0, γ, 1]`.
The implicit scheme is L-stable.

### RK443

Third-order IMEX Runge-Kutta using the Ascher-Ruuth-Spiteri (4,4,3) pair.
The tableau has five rows including the initial stage, with four implicit solves
and common stage times `c = [0, 1/2, 2/3, 1/2, 1]`.

```julia
timestepper = RK443()
```

The four implicit stages use `γ = 1/2` and are L-stable.

`RK443_IMEX` is a compatibility alias for `RK443` on all backends.

### RKSMR

The Spalart–Moser–Rogers semi-implicit scheme, stored as an equivalent four-stage additive Runge-Kutta tableau.

```julia
timestepper = RKSMR()
```

- **Explicit part**: third-order treatment of nonlinear/advection terms
- **Implicit part**: second-order treatment of the linear term
- **Runtime path**: the same generic IMEX driver used by `RK222` and `RK443`
- **Use case**: incompressible spectral DNS where the classic SMR accuracy profile is desired

## Multistep IMEX Methods

### CNAB (Crank-Nicolson Adams-Bashforth)

```julia
CNAB1()  # 1st order
CNAB2()  # 2nd order (recommended)
```

- **Linear terms**: Crank-Nicolson (implicit)
- **Nonlinear terms**: Adams-Bashforth (explicit)
- **Use case**: Diffusion-dominated flows

### SBDF (Semi-implicit BDF)

```julia
SBDF1()  # 1st order
SBDF2()  # 2nd order (recommended)
SBDF3()  # 3rd order
SBDF4()  # 4th order
```

- **Linear terms**: BDF (implicit)
- **Nonlinear terms**: Extrapolation (explicit)
- **Use case**: Stiff problems, high Re flows

### MCNAB2 and CNLF2

Two further two-step schemes use qualified names: `Tarang.MCNAB2()` (three-level
modified CNAB2) and `Tarang.CNLF2()` (Crank-Nicolson leapfrog). MCNAB2 has fixed-step
implicit weights `(9/16, 6/16, 1/16)` and variable-step corrections; there is no
theta option. Both use per-mode subproblems when available. On explicit GPU/MPI
problems, their implicit terms vanish and they use the matrix-free field path.

## Where each scheme runs

An unsupported operator or backend raises an error. Field and diagonal paths
have additional mass and constraint requirements below.

| Configuration | Supported | Unsupported |
|---|---|---|
| Serial CPU, pure Fourier | every scheme (global-matrix path); an attached `SpectralLinearOperator` is applied per mode by RK111/222/443, RKSMR, RKGFY, SBDF2 | an attached operator with any other scheme (`ArgumentError` naming the six) |
| Serial CPU, any Chebyshev/Jacobi axis | every IMEX RK and multistep scheme through per-mode tau subproblems | ETD (singular mass matrix of a tau/DAE system); an attached `SpectralLinearOperator` (`ArgumentError`) |
| MPI, pure Fourier, implicit operator on the LHS | RK111/222/443, RKSMR, RKGFY, SBDF2, ETD_* — all as per-mode *distributed diagonal IMEX/ETD* | CNAB1/2, SBDF1/3/4, MCNAB2, CNLF2 (`ArgumentError`: no distributed diagonal implementation) |
| MPI, pure Fourier, no implicit operator | every RK and multistep scheme on the matrix-free field path at nominal order | — |
| MPI, Chebyshev axis | the per-mode subproblem path (Chebyshev axis first) | — |
| Single GPU, pure Fourier, implicit operator | `RK111`, `RK222`, `RK443`, `RKSMR`, `RKGFY`, `SBDF2` only, per-mode on device (from the equation's `L`, or an attached `SpectralLinearOperator`) | the remaining schemes (`ErrorException` naming supported schemes or "move the term to the RHS"; `ArgumentError` for an attached operator) |
| Single GPU, pure Fourier, no implicit operator | explicit RK, CNAB/SBDF/MCNAB2/CNLF2, and all three ETD schemes operate directly on fields | — |
| Single GPU, Chebyshev axis | IMEX RK and multistep through per-mode subproblems. CUDA and ROCm can batch modes. Metal uses single-precision LU for each mode. | rank-deficient stage systems (e.g. duplicate tau lifts, see below); ETD |

The field and diagonal paths in this table require identity mass; see
[Mass operators on field and diagonal paths](@ref).

With zero linear operator, `ETD_RK222` uses Heun's predictor and corrector.
`ETD_CNAB2` and `ETD_SBDF2` on a single GPU use that startup once and then apply
variable-step Adams–Bashforth with the previous accepted right-hand side.
The Fourier diagonal IMEX solvers reject a step if any mode has a zero or
nonfinite implicit denominator. Under MPI this rejection applies to every rank.

For `RK222`, `RK443`, and `SBDF2`, MPI CPU solvers with only spatial Fourier
fields build rank-local multipliers and skip global sparse assembly. Mixed
bases and states with zero-dimensional fields use the usual assembly path.

## How Boundary Conditions Are Enforced During Time Stepping

Boundary rows in `M·dX/dt + L·X = F` have zero mass. The implicit stage must
therefore impose `L_row·X = F_BC` directly. For example, using the evolution
formula unchanged in RK222 would multiply the wall value by `1/γ ≈ 3.414`.

### Algebraic rows in an implicit stage

`apply_bc_override!` replaces the selected entries of the stage right-hand side.

```
# (pseudo-code — internal stepper logic, not user API)

# After the normal accumulation:
rhs = M*X_n + dt * Σ (A^E[i,j]*F_j − A^I[i,j]*L*X_j)

# Override BC rows with the correct direct-enforcement value:
for r in sp.constraint_rows
    rhs[r] = dt * a_ii * F_BC[r]
end
```

Each implicit stage solves `(M + dt·a_ii·L)·X = rhs`. On the selected rows
this gives `L_row·X = F_BC`. The final update also enforces the constraints
at the end of the step.

The subproblem solver identifies algebraic rows from zero rows in the mass
matrix. This includes wall conditions, gauge constraints, and full-field
equations such as `q = f`, where `f` can be a constant or a spatially varying
parameter field.

CNAB and SBDF use the multistep solve coefficient `b[0]` for the same override.

### Time- and space-dependent BCs

For wall data that vary in time, such as `T(z=0) = sin(t)`, the stepper
refreshes the boundary values at the implicit stage times. Spatial wall
profiles that stay fixed in time can reuse values computed during setup.

1. `update_time_dependent_bcs!(bc_manager, t + c[i]·dt)` — evaluates the BC expression string at the stage time.
2. `_apply_bc_values_to_equations!(solver, stage_time)` — writes the fresh value into `equation_data[eq_idx]["F"]` (as `ConstantOperator` for scalar values or `ArrayOperator` for spatially-varying ones).
3. `gather_alg_F!` picks up the new F on the next read.

Refreshing moving data at each stage avoids freezing the wall value at the
end of the step. Check temporal convergence for the particular PDE.

### Multistep constraints

CNAB and SBDF enforce constraints in the per-mode solve. Global-matrix IMEX
steppers can project numeric algebraic targets such as `v - u = 2`. Use
per-mode subproblems for field-valued, inhomogeneous tau boundary data.

!!! warning "Independent tau lifts"
    Two direct lifts in one equation need separate modes, e.g. `-1` and `-2`.
    A lift inside a derivative gives a different column and may share a mode
    with a direct lift. Duplicate columns are rejected during parsing. For a
    rank-deficient CPU stage, sparse QR checks consistency to roundoff. An
    inconsistent stage restores the last accepted field values.

## Exponential Time Differencing (ETD)

ETD propagates the linear part with a matrix exponential and evaluates the
nonlinear terms explicitly.

### How ETD Works

For the semi-linear ODE:

```math
\frac{du}{dt} = Lu + N(u)
```

where L is the linear operator and N(u) is the nonlinear term, ETD methods use the variation of constants formula:

```math
u(t_{n+1}) = e^{h L} u(t_n) + \int_0^h e^{(h-\tau)L} N(u(t_n + \tau)) d\tau
```

### ETD vs IMEX

| Aspect | IMEX | ETD |
|--------|------|-----|
| Linear terms | Implicit (approximate) | Exponential (exact) |
| Linear solve | Yes, every step | No (but needs exp(hL)) |
| Stiffness | Limited by approximation | No limit from L |
| Best for | General stiff problems | Diagonal L (Fourier) |

### ETD_RK222

Second-order exponential Runge-Kutta method (Cox-Matthews 2002).

```julia
timestepper = ETD_RK222()
```

**Algorithm** (Cox-Matthews 2002, eq. 22):
```
Stage 1 (predictor): a_n = exp(hL) * u_n
                     c   = a_n + h * phi_1(hL) * N(u_n)
Stage 2 (corrector): u_{n+1} = c + h * phi_2(hL) * (N(c) - N(u_n))
```

where phi_1(z) = (exp(z) - 1) / z and phi_2(z) = (exp(z) - 1 - z) / z².

Weight the nonlinear difference `N(c) − N(u_n)` by `phi_2` to retain second order.

### ETD_CNAB2

Second-order exponential Adams-Bashforth method.

```julia
timestepper = ETD_CNAB2()
```

**Algorithm:**
```
w = h_n / h_{n-1}          (timestep ratio; w = 1 for constant dt)
u_{n+1} = exp(hL) * u_n
          + h * phi_1(hL) * N(u_n)
          + h * w * phi_2(hL) * (N(u_n) - N(u_{n-1}))
```

After an `ETD_RK222` startup step, exponential Adams–Bashforth uses `phi_2` to
weight the forcing history. This preserves second order for stiff linear terms.

### ETD_SBDF2

`ETD_SBDF2` uses the same second-order exponential Adams–Bashforth update
and `ETD_RK222` startup as `ETD_CNAB2`.

```julia
timestepper = ETD_SBDF2()
```

### Phi Functions

ETD methods use phi functions defined as:

```math
\phi_0(z) = e^z
```
```math
\phi_1(z) = \frac{e^z - 1}{z}
```
```math
\phi_2(z) = \frac{e^z - 1 - z}{z^2}
```

Scalar arguments use a Taylor expansion for `|z| < 0.01` to avoid cancellation
near zero. For a global matrix, `phi_functions_matrix(L, dt)` computes all three
functions together by scaling and squaring. The cache is reused for the same
operator and timestep.

### Linear operator setup

`InitialValueSolver` assembles the mass and linear operators in its state
ordering. Put the terms to propagate exponentially on the left. For example,
`"∂t(T) - nu*lap(T) = 0"` propagates diffusion with `exp(hL)`.

### Size limit (serial)

Global matrix functions use O(n²) storage. Above 4096 coefficients the serial
CPU solver warns and selects an implicit method before allocating the dense
matrices. With deterministic forcing, `ETD_RK222` and `ETD_CNAB2` use CNAB2,
and `ETD_SBDF2` uses SBDF2 after startup. With registered white noise,
`ETD_RK222` uses one-step IMEX RK222 so each draw contributes to exactly one
timestep. An error in a forcing callback or RHS evaluation propagates to the
caller and rejects the attempted step.

ETD requires an invertible mass matrix to form `-M⁻¹L`. Use an IMEX scheme
for tau constraints or other zero-mass rows.

### Mass operators on field and diagonal paths

The MPI/GPU field updates and diagonal implicit updates require identity mass:
each evolution equation must contain an unscaled first time derivative of its
own field. For example, `2*dt(u) = -u` raises `ArgumentError` on these paths
before advancing. Reformulate it as `dt(u) = -0.5*u`, or use a global-matrix or
per-subproblem solver that applies the mass operator. Equivalent identity forms
such as `0.5*dt(u) + 0.5*dt(u)` are accepted. Algebraic constraint rows are
imposed by the constraint refresh described in
[Algebraic constraints on field and diagonal paths](@ref).

### Algebraic constraints on field and diagonal paths

Pure-Fourier GPU, matrix-free MPI, and diagonal or explicit field steppers
refresh algebraic rows (equations without `dt`) before each RHS evaluation
and after each step. They solve one unknown per row and Fourier mode in
dependency order.

- A scalar row can combine constant multiples of `v`, its derivatives,
  `lap(v)`, `fraclap(v, α)`, and nested Laplacians. It can also contain other
  fields, their diagonal derivatives, and constants.
- With a 0-D tau, add a gauge such as `integ(v) = 0` to fix the mean.
  Without a tau, a mode where the operator vanishes is set to zero.
- For a vector, supply a substitution such as `u - skew(grad(psi)) = 0`.

Coupled algebraic unknowns, unsupported singular operators, and rows that
only restrict stepped fields (such as `div(u) = 0`) raise `ArgumentError`.
GPU and matrix-free MPI solvers check at construction, other field paths at
the first step. CPU matrix and subproblem solvers impose constraints in the
stage solve. They refresh exactly solvable rows before evaluating an initial
or manually edited state.

Diagonal implicit operators compose nested self-Laplacians, including
`lap(lap(u))`, with their full Fourier multiplier. A term such as `lap(v)` in
the equation for `u` is cross-field coupling and raises an error on a diagonal
path. Use a coupled matrix solve or place the coupling on the explicit RHS.

### Under MPI (pure-Fourier)

Distributed pure-Fourier ETD applies a scalar exponential to each mode.
The serial dense-matrix size limit does not apply.

`ETD_RK222` evaluates a predictor and corrector on each step. `ETD_CNAB2` and
`ETD_SBDF2` take one ETD-RK2 startup step, then retain the most recent accepted
nonlinear term on each rank. Subsequent steps use exponential Adams–Bashforth
with the current-to-previous timestep ratio and one new RHS evaluation.

### Example: 1D Heat Equation with ETD

For pure linear diffusion the exponential update is exact to roundoff, even
at `dt = 0.1`, beyond the explicit diffusive stability limit in this example.

```julia
using Tarang

# Fourier domain (L is diagonal)
coords  = CartesianCoordinates("x")
dist    = Distributor(coords; dtype=Float64, device=CPU())
x_basis = RealFourier(coords["x"]; size=64, bounds=(0.0, 2*pi))
domain  = Domain(dist, (x_basis,))

T = ScalarField(domain, "T")

problem = InitialValueProblem([T])
add_parameters!(problem, nu=1.0)
add_equation!(problem, "∂t(T) - nu*lap(T) = 0")     # L is built from this line

x, = local_grids(dist, x_basis)
ensure_layout!(T, :g)
get_grid_data(T) .= sin.(x)
ensure_layout!(T, :c)

# ETD solver - no stability limit from diffusion!
solver = InitialValueSolver(problem, ETD_RK222(); dt=0.1)

for _ in 1:10          # t = 1.0
    step!(solver)
end

ensure_layout!(T, :g)
maximum(abs, get_grid_data(T))      # 0.36787944 == exp(-nu*1.0), to 8 digits
```

### References

- Cox, S. M., & Matthews, P. C. (2002). "Exponential Time Differencing for Stiff Systems". J. Comput. Phys. 176, 430-455.
- Hochbruck, M., & Ostermann, A. (2010). "Exponential integrators". Acta Numerica 19, 209-286.
- Kassam, A.-K., & Trefethen, L. N. (2005). "Fourth-Order Time Stepping for Stiff PDEs". SIAM J. Sci. Comput. 26(4), 1214-1233.

## Choosing a Timestepper

### By Problem Stiffness

| Stiffness | Indicator | Recommended |
|-----------|-----------|-------------|
| Mild | Explicit CFL dominates | RK222 |
| Moderate linear stiffness | Implicit linear solve permits a larger step | RK443, CNAB2, SBDF2, RKSMR |
| Smooth solution needing higher temporal order | Fixed/slowly varying step and adequate startup history | RK443, SBDF3, SBDF4 |
| Very stiff, manageable global matrix | Dense exponential is affordable | ETD_RK222, ETD_CNAB2, ETD_SBDF2 |
| Pure-Fourier diagonal linear operator | Per-mode implicit division is available | `RK222`, `RK443`, `SBDF2` |

### By Physics

| Problem Type | Recommended |
|--------------|-------------|
| General purpose | RK222, RK443 |
| Diffusion-dominated | CNAB2, SBDF2 |
| High Rayleigh number | RK222, RK443, or SBDF2 with CFL control |
| Turbulence | RK443, RKSMR, or SBDF2 with CFL control |
| Reaction-diffusion (Fourier) | ETD_RK222 |
| Very stiff diffusion (Fourier) | ETD_SBDF2 |

## Stability Analysis

### CFL Condition (Explicit)

For explicit methods, the timestep is limited by:

```math
\Delta t < \frac{C \cdot \Delta x}{u_{max}}
```

where C is the CFL number (typically 0.5-1.0).

### Diffusive Stability (IMEX)

IMEX methods allow larger timesteps by treating diffusion implicitly:

```math
\Delta t < \frac{C \cdot \Delta x}{u_{max}}
```

!!! warning "Explicit diffusion limits the step"
    A spatially varying diffusivity, such as an LES eddy viscosity, enters
    the explicit RHS. Its stability bound is

    ```math
    \Delta t \le \frac{2}{\nu_{max} \sum_i \rho_i}
    ```

    where Fourier axes use `ρᵢ = max(abs2, wavenumbers(basisᵢ))` and non-Fourier
    axes use the conservative spacing estimate `ρᵢ = 4/Δxᵢ²`. For an even-sized
    isotropic Fourier grid, the bound is `2 Δx²/(d ν π²)`. The `CFL`
    controller does **not** enforce this unless you register the coefficient with
    `add_diffusivity!(cfl, get_eddy_viscosity(model))`.

## Adaptive Time Stepping

### With CFL

Construct `CFL` from the solver and register velocity fields with
`add_velocity!`. Passing `cfl=cfl` to `run!` updates `solver.dt` every `cadence` iterations.

```julia
solver = InitialValueSolver(problem, RK222(); dt=1e-3)

cfl = CFL(solver; initial_dt=1e-3, cadence=5, safety=0.4, max_dt=0.01)
add_velocity!(cfl, u)                      # u must be a VectorField

run!(solver; stop_iteration=10, cfl=cfl, progress=false)
solver.dt                                  # updated by the controller
```

If you drive the loop yourself, call `compute_timestep` and pass the result to `step!`:

```julia
while solver.sim_time < t_end
    dt = compute_timestep(cfl)
    step!(solver, dt)
end
```

The remaining knobs are `threshold`, `max_change` and `min_change` (all *ratios* limiting how
fast `dt` may change between recomputations). There is no `min_dt` field; the current step is
`cfl.current_dt`.

Registering velocities alone gives an **advection-only** step. Add
`add_diffusivity!(cfl, ν)` for anything diffusive you integrate explicitly — see
[Diffusive Limit](solvers.md#Diffusive-Limit-for-Explicit-Diffusion).

### Manual Adjustment

```julia
# Reduce timestep if solver becomes unstable
if any(isnan, get_grid_data(field))
    solver.dt *= 0.5
    error("NaN detected, reduce timestep")
end
```

## Multi-Step Methods

SBDF and CNAB methods require previous time level data:

```julia
# First step uses lower order
# SBDF2 uses SBDF1 for first step
# Automatic in Tarang

solver = InitialValueSolver(problem, SBDF2(); dt=0.001)
# First step: SBDF1
# Subsequent steps: SBDF2
```

CNAB2 starts with CNAB1. SBDF methods build history using SBDF1, then SBDF2,
then SBDF3 as needed. This startup is identical across architectures and can limit
SBDF3/4 convergence from a single initial state to order two. There is no RK startup
option.

## Performance Comparison

The last explicit RHS has zero weight in the built-in additive tableaux.
Each method evaluates one fewer RHS than it has tableau rows.

| Method | Tableau rows | RHS evaluations/step | Implicit/exponential work | Memory |
|--------|--------------|----------------------|---------------------------|--------|
| RK111 | 2 | 1 | 1 implicit stage solve | Medium |
| RK222 | 3 | 2 | 2 implicit stage solves (the first stage is explicit) | Medium |
| RK443 | 5 | 4 | 4 implicit stage solves | Higher |
| RKSMR | 4 | 3 | 3 implicit stage solves | Higher |
| RKGFY | 3 | 2 | 2 implicit stage solves | Medium |
| CNAB2 | — | 1 | 1 implicit solve after startup | Medium |
| SBDF2 | — | 1 | 1 implicit solve after startup | Medium |
| ETD_RK222 | — | 2 | cached `exp(hL)`, `phi_1`, and `phi_2` actions | Dense n×n (serial) |
| ETD_CNAB2 / ETD_SBDF2 | — | 1 | cached exponential/φ actions after ETD-RK2 startup | Dense n×n (serial) |

Fixed `dt` and a fixed operator allow reuse of the implicit factorization.
The CFL `threshold` suppresses small timestep changes that would require
refactorization. Serial ETD likewise reuses its dense exponential, which costs
`O(n³)` to compute and `O(n²)` to store.

## Example Usage

Compare schemes on the same 2D advection–diffusion problem by changing the
timestepper constructor.

```julia
using Tarang

coords = CartesianCoordinates("x", "y")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb     = RealFourier(coords["x"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
yb     = RealFourier(coords["y"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
domain = Domain(dist, (xb, yb))

s = ScalarField(domain, "s")
u = VectorField(domain, "u")

problem = InitialValueProblem([s, u])
add_parameters!(problem, nu=0.05)
add_equation!(problem, "∂t(s) - nu*lap(s) = -u⋅∇(s)")   # LHS implicit, RHS explicit
add_equation!(problem, "∂t(u) - nu*lap(u) = 0")

set!(s, (x, y) -> sin(x) * cos(y))
set!(u.components[1], (x, y) -> 0.5)

# Pick one:
#   RK443()      -- IMEX Runge-Kutta, stiff diffusion handled implicitly
#   SBDF2()      -- multistep IMEX, one RHS evaluation per step
#   ETD_RK222()  -- exponential, no stability limit from the linear term
solver = InitialValueSolver(problem, RK443(); dt=1e-3)

t_end = 0.005
while solver.sim_time < t_end
    step!(solver)
end
```

After five steps, `RK443()`, `SBDF2()`, and `ETD_RK222()` give `max|s| = 0.999497`
to six digits.

## Stochastic Forcing

Register the forcing against its target field before constructing the solver.
One random draw is held fixed across the stages of each accepted step.
[Stochastic forcing](stochastic_forcing.md)

```julia
s = ScalarField(domain, "s")                      # starts at zero

problem = InitialValueProblem([s])
add_parameters!(problem, nu=0.01)
add_equation!(problem, "∂t(s) - nu*lap(s) = 0")   # no explicit source term

forcing = StochasticForcing(
    field_size   = (16, 16),        # grid shape of the forced field
    domain_size  = (2pi, 2pi),
    forcing_rate = 0.1,
    k_forcing    = 4.0,
    dk_forcing   = 1.0,
    dt           = 1e-3,
)
add_stochastic_forcing!(problem, :s, forcing)     # :s is the variable's name

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
run!(solver; stop_iteration=20, progress=false)   # forcing drives s off zero (max|s| ~ 4e-3)
```

The magnitude varies from run to run — the forcing is white in time. Pass an explicit `rng=` to
`StochasticForcing` if you need a reproducible realization.

## See Also

- [Solvers](solvers.md): Using time steppers with solvers
- [CFL and Analysis](analysis.md): Adaptive time stepping
- [Stochastic Forcing](stochastic_forcing.md): External forcing for turbulence
- [API: Timesteppers](../api/timesteppers.md): Complete reference
