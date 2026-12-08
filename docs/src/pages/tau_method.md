# The Tau Method for Boundary Conditions

The tau method enforces boundary conditions on a bounded spectral basis. Add
tau fields to the unknowns and lift them into the equations. The solver then
determines the physical fields and tau corrections together.

## Tau constraints by problem type

| Problem | How the constraints enter |
|---|---|
| [Initial value problem](../problems/initial_value.md) | Algebraic rows accompany the evolution equations and must hold during stepping. |
| [Linear BVP](../problems/linear_boundary_value.md) | Solve the augmented linear system for fields and taus together. |
| [Nonlinear BVP](../problems/nonlinear_boundary_value.md) | Include the constraints and taus in the nonlinear residual and Newton corrections. |
| [Eigenvalue problem](../problems/eigenvalue.md) | Homogeneous perturbation constraints have zero mass rows in the generalized eigenproblem. |

## Why Do We Need the Tau Method?

Consider the steady diffusion problem:

```math
\frac{d^2 u}{dz^2} = f(z), \quad z \in [-1, 1], \quad u(-1) = u(+1) = 0.
```

In a Chebyshev spectral method, `u` is expanded as

```math
u(z) = \sum_{n=0}^{N-1} a_n\, T_n(z),
```

The second derivative has a two-dimensional nullspace (constant and linear
polynomials), so the interior equations alone do not determine all coefficients.
They also cannot represent an arbitrary degree-``N-1`` forcing: ``u_N''`` has
degree at most ``N-3``. A tau formulation adds two unknown residual amplitudes:

```math
\mathcal{L}[u_N] + \tau_1\phi_1(z) + \tau_2\phi_2(z) = f_N(z),
\qquad B u_N = g.
```

Here ``f_N`` is the discrete forcing, ``B`` evaluates the boundary constraints,
and the chosen polynomials ``\phi_k`` supply the extra columns. In coefficient
form the augmented system is

```math
\begin{pmatrix} L & P \\ B & 0 \end{pmatrix}
\begin{pmatrix} a \\ \tau \end{pmatrix}
= \begin{pmatrix} f \\ g \end{pmatrix}.
```

The augmented system has ``N+2`` rows and columns. Invertibility also requires
independent boundary constraints and tau columns.

The interior residual is ``\mathcal{L}[u_N]-f_N=-\sum_k\tau_k\phi_k``.
The correction polynomials extend throughout the domain. Check that the residual
decreases under refinement.

When ``P`` selects particular coefficient rows, eliminating the tau unknowns
is equivalent to omitting those PDE rows and imposing the BCs instead. Explicit
tau variables and row replacement are two algebraic representations of that
formulation. See the [generalized tau-method reference](https://dedalus-project.readthedocs.io/en/latest/pages/tau_method.html).

## Quick-Start Example

Solve `Δu = -2` on a Fourier–Chebyshev strip with `u = 0` at both `z` walls.
The exact solution is `u = z(Lz - z)`.

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())

xb = RealFourier(coords["x"]; size=4,  bounds=(0.0, 2π))    # periodic (separable)
zb = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))   # bounded  (coupled)
dom = Domain(dist, (xb, zb))

# State field
u = ScalarField(dom, "u")

# Tau fields — one per boundary condition. Each lives on the COMPLEMENT of the
# state's bases: the coupled (Chebyshev) z axis is dropped, leaving (xb,).
tau1 = ScalarField(dist, "tau1", (xb,), Float64)
tau2 = ScalarField(dist, "tau2", (xb,), Float64)

# The lift basis. This equation is written as a DIRECT second-order operator
# (`Δ(u)`), so the second-derivative basis is the matching one. The first-order
# `grad_u`/`grad_T` formulation further down uses `derivative_basis(zb, 1)`.
lb2 = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])

# Register the lifts as named parameters, then reference them in the equation.
# lift(tau, lb2, -k) places tau at the k-th-from-last Chebyshev coefficient
# slot (-1 = last, -2 = second-to-last).
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")

add_bc!(problem, "u(z=0)   = 0")
add_bc!(problem, "u(z=1.0) = 0")

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(u, :g)
x, z = local_grids(dist, xb, zb)
@assert maximum(abs.(get_grid_data(u) .- z' .* (1 .- z'))) < 1e-12
@assert maximum(abs, get_grid_data(u)[:, [1, end]]) < 1e-12
```

Each Fourier mode gives one square system for `u`, `tau1`, and `tau2`. The
assertions check the analytic solution and both wall values.

For a 1D Chebyshev interval, omit `x` and give the taus empty bases `()`.
The solver builds one coupled subproblem.

## The `lift` Operator

Specify the tau, the derivative basis of the target space, and the coefficient
index in the coupled direction.

```julia
lift(tau, derivative_basis(basis, order), -k)   # explicit lift basis
```

- `tau` is a scalar or vector field with the coupled direction omitted.
- Use `derivative_basis(basis, 1)` for an augmented gradient or order `2` for a direct Laplacian. Reuse the basis across lifts.
- Index `0` selects the first mode. Negative indices count back from the end (`-1` selects the last). Two direct corrections typically use `-1` and `-2`.

### Specifying the lift basis

Use `lift(tau, basis, n)`. The two-argument form relies on cached layout keys
and can fail to infer the basis. Register the explicit lift with `add_parameters!`
to reference it from an equation string.

### What `lift(tau, basis, n)` actually computes (solver view)

For a scalar tau, `subproblem_matrix(op::Lift, sp)` builds an ``N\times1``
sparse column with a unit entry at the selected coefficient row. Vector taus
produce one such column per component. A direct lift adds to one row per
component; composing it with a derivative, as in `div(grad_u)`, also differentiates
the lift column and can couple it to additional rows.

```math
\operatorname{Lift}(\tau,\cdot,n) \longrightarrow e_j\tau,
\qquad j=N+n+1\quad(n<0)
```

Here ``j`` is a Julia array index, so `-1` selects row `N`.

!!! note "Current matrix representation"
    The subproblem matrix uses the coupled basis size and mode index. At a fixed
    mode it produces the same column for the state or derivative basis.
    Standalone `evaluate_lift` uses `op.basis` to construct the output field.

### Why still pass the derivative basis?

The derivative basis identifies the polynomial space of the residual. For
example, a Chebyshev-T derivative can be represented in Chebyshev-U. Changing
the tau polynomial can change the discretization. The current subproblem
matrix does not perform that conversion.

## Boundary Conditions as Algebraic Constraint Rows

A wall condition such as

```julia
add_bc!(problem, "u(z=-1) = 0")
```

adds a row of the form

```math
\sum_{n=0}^{N-1} a_n\, T_n(-1) \;=\; 0,
```

The boundary rows constrain linear combinations of the field coefficients
and have zero entries in the mass matrix. Tau unknowns add columns. Match
each scalar constraint, including vector components and gauges, to a scalar
tau degree of freedom. A square matrix can still be singular.

### DAE-style handling in InitialValueProblem steppers

Boundary constraints have zero rows in the mass matrix ``M``, making the
semidiscrete system a differential-algebraic equation. For an implicit RK stage
with nonzero diagonal coefficient ``a_{ii}``, the boundary part of
``(M+\Delta t\,a_{ii}L)X_i=R_i`` must use
``R_{i,BC}=\Delta t\,a_{ii}F_{BC}(t_i)`` to impose ``B X_i=g(t_i)``.
Tarang applies this through `apply_bc_override!`; multistep schemes use their
corresponding solve coefficient. Final-state constraint handling depends on the
scheme, including projection for weighted RK updates.

`sp.bc_rows` is a structural classification, not a scan for all zero mass rows.
For `Nz > 1`, `_is_bulk_eqn_size` classifies positive multiples of `Nz` as bulk;
other equation blocks are constraints. A full-size algebraic equation such as
continuity remains in the bulk. This is not a general detector for arbitrary
DAE constraints, and the size rule alone does not prove correct treatment of
inhomogeneous bulk algebraic equations.

## First-Order Formulation (Recommended)

In channel-flow examples the augmented gradient is an expression. Applying
divergence differentiates both the field gradient and its tau correction.

```julia
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)

grad_u = grad(u) + ez * τ_lift(tau_u1)
```

Register the expressions so equation strings can name them.

```julia
add_parameters!(problem, nu=nu, grad_u=grad_u, τ_lift=τ_lift)
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) + τ_lift(tau_u2) = -u⋅∇(u)")
```

| Aspect | 2nd-order (`Δ(u)`) | First-order (`div(grad_u)`) |
|---|---|---|
| Tau DOFs for two scalar wall constraints | 2 lift terms in the second-order equation (modes `-1`, `-2`) | 2 tau fields: one in the gradient substitution and one in the evolution equation |
| Operator representation | Second derivative assembled directly | Composition of first-order gradient and divergence operators |
| Boundary enforcement | Two high-mode lift columns in the bulk equation | Split between the gradient substitution and the evolution equation |
| Recommended use | Compact scalar BVPs and small prototypes | Coupled IVPs and production flow problems |

Both velocity taus are vector fields on the tangential bases. The wall
conditions determine them jointly.

## Worked Example: 2D Rayleigh–Bénard Convection

In `examples/ivp/rayleigh_benard_2d.jl`, temperature and velocity each have
two wall conditions. Pressure needs one gauge.

```julia
using Tarang

# Domain and physical parameters
Lx, Lz = 4.0, 1.0
Nx, Nz = 256, 64
Rayleigh, Prandtl = 2e6, 1.0
nu   = Prandtl                 # viscous coefficient (diffusive-time scaling)
buoy = Rayleigh * Prandtl      # buoyancy forcing Ra·Pr

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
zbasis = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, Lz), dealias=3/2)

domain = Domain(dist, (xbasis, zbasis))

# State variables: pressure, temperature, velocity
p = ScalarField(domain, "p")
T = ScalarField(domain, "T")
u = VectorField(domain, "u")

# Boundary tau fields retain `(xbasis,)` and drop the coupled z direction.
# The pressure-gauge tau is spatially constant instead.
#
# tau_p:  scalar, no bases — gauge for the pressure constraint
# tau_T1: gradient-substitution correction for T
# tau_T2: evolution-equation correction for T
# tau_u1, tau_u2: ditto for each velocity component (so they are VectorFields)
tau_p  = ScalarField(dist, "tau_p",  (),         Float64)
tau_T1 = ScalarField(dist, "tau_T1", (xbasis,),  Float64)
tau_T2 = ScalarField(dist, "tau_T2", (xbasis,),  Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xbasis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xbasis,), Float64)

# First-order substitutions — FIRST-derivative lift basis
ex, ez = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A) = lift(A, lift_basis, -1)

grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_T = grad(T) + ez * τ_lift(tau_T1)

# Problem declaration includes ALL tau fields as state
problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])

add_parameters!(problem,
    nu=nu, buoy=buoy, ez=ez,
    grad_u=grad_u, grad_T=grad_T, τ_lift=τ_lift)

# Equations
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(T) - div(grad_T) + τ_lift(tau_T2) = -u⋅∇(T)")
add_equation!(problem,
    "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + τ_lift(tau_u2) = -u⋅∇(u)")

# Boundary conditions.
# NOTE the `$Lz` interpolation: a BC string is parsed by Tarang, not by Julia,
# so it cannot see the Julia binding `Lz`. Writing "T(z=Lz) = 0" drops the BC
# and the first solve fails with a DimensionMismatch. Interpolate, or write the
# number literally.
add_bc!(problem, "T(z=0) = 1")        # hot bottom wall
add_bc!(problem, "T(z=$Lz) = 0")      # cold top wall
add_bc!(problem, "u(z=0) = 0")        # no-slip
add_bc!(problem, "u(z=$Lz) = 0")      # no-slip
add_bc!(problem, "integ(p) = 0")      # pressure gauge

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
```

At the zero Fourier mode, the five boundary calls supply seven scalar rows:
two temperature values, four velocity components, and one pressure gauge.
The matching taus provide seven unknowns. Other modes omit the gauge pair.

## Pressure Gauge and Valid-Mode Filtering

Pressure is defined up to a global constant. The condition `integ(p) = 0` fixes
that constant at the all-zero (DC) Fourier mode. At other Fourier modes the
integral vanishes identically and supplies no independent equation.

The spatially constant `tau_p` enters continuity directly:

```julia
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_bc!(problem, "integ(p) = 0")
```

The gauge equation fixes the mean pressure; `tau_p` supplies the extra unknown
needed to accommodate the compatibility constraint in continuity. It is not a
boundary lift. Declare it on `()`, while the wall taus retain the tangential
Fourier bases. See the [gauge-condition reference](https://dedalus-project.readthedocs.io/en/latest/pages/gauge_conditions.html).

In the raw subproblem matrices, a bases-free scalar contributes one candidate
column per Fourier mode. `build_matrices!` in
`src/core/subsystems/subproblem_matrix_build.jl` removes rows that are zero in
both `L` and `M`, pairing each with an unused one-DOF variable column selected by
the smallest combined column norm. This numerical heuristic is not an explicit
identification of a pressure-gauge variable. In the intended channel formulation,
filtering removes the redundant non-DC gauge row and its tau column; it does not
replace the need to specify independent BCs and a pressure gauge at DC.

## Number of Tau Terms

Count scalar components and include gauge conditions. For a bounded interval,
the differential order determines the number of independent wall data.

| Scalar differential order on an interval | Independent BCs | Tau DOFs |
|---|---|---|
| 1st (∂u/∂z) | 1 | 1 |
| 2nd (∂²u/∂z², via first-order form) | 2 | 2 (one in grad, one in evolution) |
| 4th (biharmonic) | 4 | 4 |

In a Fourier–Chebyshev strip only the bounded axis needs wall taus. A
two-component velocity requires a two-component tau for each vector condition.

## Time- and Space-Dependent BCs

- **Time-dependent BCs** (e.g. `T(z=0) = sin(t)`): the RK stepper re-evaluates the BC value at each stage time `t + c[i]*dt` to supply stage-consistent boundary data. This alone does not guarantee the
  method's formal convergence order for a constrained or stiff PDE; check timestep
  convergence for the problem being solved.
- **Space-dependent BCs** (e.g. `T(z=0) = sin(2*pi*x/4.0)`): at solver-build time the BC expression is evaluated on the **global** coordinate grid, and the resulting array is projected onto the Fourier modes via an unnormalized `FFTW.rfft`. Each subproblem picks its own mode from the cached coefficient array.
- **Space+time BCs** (e.g. `T(z=0) = sin(2*pi*x/4.0) * cos(2*pi*t)`): combined — re-projected on every stage.

BC strings can use coordinate labels (`x`, `y`, `z`) from Fourier or Chebyshev bases.

```julia
add_bc!(problem, "T(z=0) = 1 + 0.1*sin(2*pi*x/4.0)")   # Lx = 4.0, written literally
add_bc!(problem, "T(z=0) = sin(t)")                     # time-dependent
```

Both are enforced to machine precision — measured `max|T(z=0) − target|` of `2.2e-16`
(space) and `2.3e-16` (time) after 5 RK222 steps of a diffusion problem.

!!! warning "Names in boundary expressions"
    Interpolate Julia values, write literals, or register names with
    `add_parameters!`. An unknown value can be enforced as zero after a
    warning. This also applies to wall locations. Write `"T(z=$Lz) = 0"`
    or register `Lz` before using `"T(z=Lz) = 0"`.

`BoundaryValueSolver` prepares spatial BC expressions for both linear and
nonlinear boundary-value problems at construction, using `t = 0`. Initial-value
solvers additionally refresh moving boundary values during time stepping.
References to the boundary's normal coordinate use the wall position; tangential
coordinates use the global grid.

Under MPI, every rank evaluates the BC expression on the full (global) grid and computes a local FFT — no inter-rank communication is needed because all ranks produce identical coefficient arrays.

## Inspecting BC Satisfaction

Read the grid values at both walls after solving.

```julia
# After solve!()
ensure_layout!(u, :g)
u_data = get_grid_data(u)

# For Chebyshev-T, the Gauss-Lobatto grid includes the endpoints, and the grid
# runs from z_min to z_max.
# u_data[:, 1]    is the solution at z = z_min (first Cheb grid point)
# u_data[:, end]  is the solution at z = z_max (last Cheb grid point)
@assert maximum(abs.(u_data[:, 1]))   < 1e-10  "Bottom BC not satisfied"
@assert maximum(abs.(u_data[:, end])) < 1e-10  "Top BC not satisfied"
```

For a vector field, index a component: `get_grid_data(u.components[2])[:, 1]`.

Taus with coefficient storage can expose the computed corrections. The RK222
example below returns Fourier-dependent taus to their fields. Bases-free scalars
may use solver-owned storage, and the available final values depend on the stepper.

Use the quick-start domain to inspect nonzero taus after one forced diffusion step.

```julia
forcing = ScalarField(dom, "forcing")
ensure_layout!(forcing, :g)
get_grid_data(forcing) .= sin.(7 .* z')
ensure_layout!(u, :g)
get_grid_data(u) .= 0

ivp = InitialValueProblem([u, tau1, tau2])
add_parameters!(ivp; forcing,
                l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(ivp, "∂t(u) - Δ(u) + l1 + l2 = forcing")
add_bc!(ivp, "u(z=0) = 0")
add_bc!(ivp, "u(z=1) = 0")
ivp_solver = InitialValueSolver(ivp, RK222(); dt=0.01)
step!(ivp_solver)

@info "Tau magnitudes" tau1=maximum(abs, get_coeff_data(tau1)) tau2=maximum(abs, get_coeff_data(tau2))
ensure_layout!(u, :g)
@assert maximum(abs, get_grid_data(u)[:, [1, end]]) < 1e-12
```

Tau amplitudes depend on polynomial normalization, equation scaling, resolution,
and (for IVPs) the time discretization. They are not standalone error estimates.
Check the physical PDE residual, boundary residuals, and convergence under
refinement. For vector taus, inspect the appropriate field component.

For time-dependent problems, check BC satisfaction inside a callback:

```julia
run!(solver;
     stop_iteration=30,
     callbacks=[on_interval(10) do s
         ensure_layout!(T, :g)
         T_data = get_grid_data(T)
         @info "T(z=0) residual: $(maximum(abs.(T_data[:, 1] .- 1.0)))"
     end])
```

## Common Pitfalls

| Symptom | What to check |
|:---|:---|
| Non-square system | Count scalar wall and gauge rows, including each vector component. Two walls on a second-order interval need two tau degrees of freedom. |
| Zero or dependent tau column | Include every tau in the implicit equations. Lift boundary taus into independent columns. Add the pressure-gauge tau directly to continuity. |
| Too many columns per Fourier mode | Boundary taus retain only tangential bases, e.g. `(xbasis,)`. The pressure-gauge tau uses `()`. |
| Singular zero mode | Supply an independent constraint for each nullspace. For incompressible pressure use `integ(p) = 0` with `tau_p` in continuity. |
| Unexpected lift output | Pass the intended derivative basis explicitly. Standalone evaluation uses it to construct the output field. |
| Fixed wall value decays to zero or reaches `2 + √2` with RK222 | Check the BC target in `equation_data` and the algebraic row scaling in `apply_bc_override!`. |

## Historical Note

Lanczos introduced the tau method in 1938. The symbol τ denotes residual
corrections to the truncated polynomial expansion.

## References

### Textbooks

1. **Canuto, C., Hussaini, M. Y., Quarteroni, A., & Zang, T. A.** (2006). *Spectral Methods: Fundamentals in Single Domains*. Springer. — Rigorous treatment of tau and Galerkin methods.

2. **Boyd, J. P.** (2001). *Chebyshev and Fourier Spectral Methods* (2nd ed.). Dover. — Very readable; freely available online.

3. **Trefethen, L. N.** (2000). *Spectral Methods in MATLAB*. SIAM. — Practical, code-oriented.

4. **Peyret, R.** (2002). *Spectral Methods for Incompressible Viscous Flow*. Springer. — Detailed treatment of Navier–Stokes with spectral methods.

### Key papers

5. **Lanczos, C.** (1938). "Trigonometric interpolation of empirical and analytical functions." *Journal of Mathematics and Physics*, 17(1–4), 123–199. — Original tau method paper.

6. **Burns, K. J., Vasil, G. M., Oishi, J. S., Lecoanet, D., & Brown, B. P.** (2020). *Physical Review Research*, 2, 023068. — Modern lift-based tau methods.

7. **Orszag, S. A.** (1971). "Accurate solution of the Orr-Sommerfeld stability equation." *Journal of Fluid Mechanics*, 50(4), 689–703. — Classic application to hydrodynamic stability.

## See Also

- [Boundary Conditions Tutorial](../tutorials/boundary_conditions.md): step-by-step BC examples
- [Bases](bases.md): spectral bases (Chebyshev, Fourier, Legendre, Jacobi)
- [Solvers](solvers.md): using InitialValueProblem / LinearBoundaryValueProblem / NonlinearBoundaryValueProblem solvers
- [API: Problems](../api/problems.md): programmatic API for adding equations and BCs
- [2D RBC Tutorial](../tutorials/ivp_2d_rbc.md): complete Rayleigh–Bénard convection walkthrough
