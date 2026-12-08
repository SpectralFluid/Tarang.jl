# Problems API

Use the full constructor names below from `Tarang` or `Tarang.Problems`.
The [problem guides](../pages/problems.md#Problem-Types) give a worked example for each.

| Removed name | Replacement |
| --- | --- |
| `IVP` | `InitialValueProblem` |
| `LBVP` | `LinearBoundaryValueProblem` |
| `NLBVP` | `NonlinearBoundaryValueProblem` |
| `EVP` | `EigenvalueProblem` |

## Problem Types

### Initial Value Problems (InitialValueProblem)

Evolve fields from an initial state.

**Constructor**:
```julia
InitialValueProblem(variables::Vector{<:Operand})
```

**Arguments**:
- `variables`: Vector of the unknowns — `ScalarField`s, `VectorField`s, and any `tau` variables required by the boundary conditions

**Example** (2D advection-diffusion on a doubly-periodic domain):

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
zb = RealFourier(coords["z"]; size=16, bounds=(0.0, 2π))
dom = Domain(dist, (xb, zb))

T = ScalarField(dom, "T")
u = VectorField(dom, "u")

problem = InitialValueProblem([T, u])
add_parameters!(problem, kappa=0.05, nu=0.05)
add_equation!(problem, "∂t(T) - kappa*Δ(T) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*Δ(u) = 0")

set!(T, (x, z) -> sin(x) * cos(z))
set!(u.components[1], (x, z) -> 0.5)

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
run!(solver; stop_iteration=20, progress=false)
```

---

### Linear Boundary Value Problems (LinearBoundaryValueProblem)

Steady-state linear problems with boundary conditions.

**Constructor**:
```julia
LinearBoundaryValueProblem(variables::Vector{<:Operand})
```

**Arguments**:
- `variables`: Vector of unknowns (fields plus the `tau` variables)

For a bounded axis, add independent tau unknowns to the state, lift them into
the equations, and prescribe wall constraints with `add_bc!`.

**Example** (2D Poisson `Δu = -2`, `u = 0` on both `z` walls; solution
`u = z(Lz - z)`, verified to machine precision):

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=4,  bounds=(0.0, 2π))   # periodic (separable)
zb = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))  # bounded  (coupled)
dom = Domain(dist, (xb, zb))

u    = ScalarField(dom, "u")
tau1 = ScalarField(dist, "tau1", (xb,), Float64)           # one tau per BC
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
lb2  = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0)   = 0")
add_bc!(problem, "u(z=1.0) = 0")

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(u, :g)            # scatter writes coefficients; switch to grid
```

In a 1D Chebyshev BVP, use `()` for the tau bases. The solve has one coupled subproblem.

---

### Nonlinear Boundary Value Problems (NonlinearBoundaryValueProblem)

Steady-state nonlinear problems with boundary conditions.

**Constructor**:
```julia
NonlinearBoundaryValueProblem(variables::Vector{<:Operand})
```

**Arguments**:
- `variables`: Vector of unknowns (fields plus the `tau` variables)

Same tau-method boundary handling as the LinearBoundaryValueProblem (tau variables + `lift` + `add_bc!`).
The nonlinear terms go on the right-hand side; the solver linearizes them with a
symbolic Frechet derivative and runs a per-Fourier-mode Newton iteration (the
Jacobian `dF = ∂(LHS − RHS)/∂u` is rebuilt each iteration with the current state).

**Example** (manufactured quadratic nonlinearity `Δu = u² + g`, with
`g = -2 - u_exact²` so `u_exact = z(Lz - z)`; verified to ~1e-12):

```julia
# domain / fields / taus as in the LinearBoundaryValueProblem example above (u, tau1, tau2, lb2)
g = ScalarField(dom, "g"); ensure_layout!(g, :g)
zg = create_meshgrid(dom; on_device=false)["z"]
get_grid_data(g) .= -2 .- (zg .* (1.0 .- zg)).^2

problem = NonlinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2), g=g)
add_equation!(problem, "Δ(u) + l1 + l2 = u*u + g")   # nonlinearity on the RHS
add_bc!(problem, "u(z=0)   = 0")
add_bc!(problem, "u(z=1.0) = 0")

solver = BoundaryValueSolver(problem)
solver.tolerance = 1e-10
ensure_layout!(u, :g); get_grid_data(u) .= 0.0       # initial guess
solve!(solver)
ensure_layout!(u, :g)
```

**Solution method**: per-Fourier-mode Newton iteration with a symbolic (Frechet)
Jacobian.

---

### Eigenvalue Problems (EigenvalueProblem)

Linear eigenvalue problems for stability analysis and normal modes.

**Constructor**:
```julia
EigenvalueProblem(variables::Vector{<:Operand}; eigenvalue::Symbol)
```

**Arguments**:
- `variables`: Vector of unknowns (plus the `tau` variables for BCs)
- `eigenvalue`: Symbol naming the eigenvalue (declarative; e.g. `:σ`, `:λ`)

Keep `dt(u)` in a linearized equation to assemble its mass matrix. For
`M ∂t X + L X = 0` and `X ∝ exp(σt)`, the solver returns growth rates satisfying
`σ M X + L X = 0`. Use homogeneous tau boundary constraints on bounded axes.

**Example** (1D diffusion eigenproblem `λu = Δu`, Dirichlet; eigenvalues are the
Dirichlet-Laplacian values `λ_n = -(nπ/Lz)²`, verified to ~1e-13):

```julia
coords = CartesianCoordinates("z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
zb     = ChebyshevT(coords["z"]; size=32, bounds=(0.0, 1.0))
dom    = Domain(dist, (zb,))

u    = ScalarField(dom, "u")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb2  = derivative_basis(zb, 2)

problem = EigenvalueProblem([u, tau1, tau2]; eigenvalue=:σ)
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "dt(u) - Δ(u) - l1 - l2 = 0")   # dt(u) → λu marks M
add_bc!(problem, "u(z=0)   = 0")
add_bc!(problem, "u(z=1.0) = 0")

solver = EigenvalueSolver(problem; nev=5, which=:SM)   # 5 smallest-magnitude
eigenvalues, eigenvectors = solve!(solver)
# |eigenvalues| ≈ (nπ)² = 9.8696, 39.4784, 88.8264, ...
```

The solver filters nonfinite constraint modes. Select eigenvalues with `which`
(`:LM`, `:SM`, `:LR`, `:SR`, `:LI`, `:SI`) or specify a `target`.

---

## Adding Equations

### add_equation!

Add a PDE to the problem.

**Syntax**:
```julia
add_equation!(problem, equation_string::String)
```

**Arguments**:
- `problem`: Problem object (InitialValueProblem, LinearBoundaryValueProblem, NonlinearBoundaryValueProblem, or EigenvalueProblem)
- `equation_string`: String equation using symbolic syntax

Equation strings resolve problem variables, [registered parameters](#Parameters),
coordinate names, `t`, and built-in operators. Resolve any `Unknown variable`
warning before building the solver.

In an IMEX IVP, put implicit linear terms on the left and explicit terms on
the right. A linear term on the right is stepped explicitly and triggers a warning.

Initial-value equation compilation rejects nonlinear LHS terms and time
derivatives on the RHS with an `ArgumentError`, on both CPU and GPU. Equations
are not rearranged automatically. Write time derivatives as separate LHS
addends: use `2*dt(u) + 2*u = 0`, not `2*(dt(u) + u) = 0`.

**Examples**:

#### Simple equations

```julia
# Diffusion (InitialValueProblem)
add_equation!(problem, "∂t(T) - kappa*Δ(T) = 0")

# Poisson (LinearBoundaryValueProblem; `l1`, `l2` are the lifted tau terms)
add_equation!(problem, "Δ(phi) + l1 + l2 = rho")
```

!!! warning "Only first-order time derivatives"
    `∂t(u)` is the only time derivative the mass matrix understands. A
    second-order form such as `"∂t(∂t(u)) - c^2*Δ(u) = 0"` is rejected during
    initial-value equation compilation. Reduce it to a first-order system instead:

    ```julia
    problem = InitialValueProblem([u, v])
    add_parameters!(problem, c2=1.0)
    add_equation!(problem, "∂t(u) - v = 0")
    add_equation!(problem, "∂t(v) - c2*Δ(u) = 0")
    ```

At `t = 1`, the 32-mode RK222 solution with `dt = 1e-3` matches `cos(x)cos(t)` to `3e-8`.

#### Coupled equations

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb  = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
zb  = RealFourier(coords["z"]; size=16, bounds=(0.0, 2π))
dom = Domain(dist, (xb, zb))

u = ScalarField(dom, "u")   # x-velocity
w = ScalarField(dom, "w")   # z-velocity
T = ScalarField(dom, "T")

problem = InitialValueProblem([u, w, T])
add_parameters!(problem, nu=0.01, kappa=0.01, Ra=100.0, Pr=1.0)

# Momentum: buoyancy is linear in T, so it belongs on the LHS with the diffusion
add_equation!(problem, "∂t(u) - nu*Δ(u) = -u*∂x(u) - w*∂z(u)")
add_equation!(problem, "∂t(w) - nu*Δ(w) - Ra*Pr*T = -u*∂x(w) - w*∂z(w)")
# Energy
add_equation!(problem, "∂t(T) - kappa*Δ(T) = -u*∂x(T) - w*∂z(T)")

solver = InitialValueSolver(problem, RK222(); dt=1e-4)
```

Vector notation works too, and is preferred when the unknown is a `VectorField`
— one equation then contributes one row block per component:

```julia
T = ScalarField(dom, "T")
u = VectorField(dom, "u")

problem = InitialValueProblem([T, u])
add_parameters!(problem, nu=0.01, kappa=0.01)
add_equation!(problem, "∂t(T) - kappa*Δ(T) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*Δ(u) = -u⋅∇(u)")
```

The incompressible form (`∇(p)` in the momentum equation plus `div(u) = 0`) needs
the tau machinery and a pressure gauge — see the
[Rayleigh-Bénard example](#2D-Rayleigh-Bénard-convection) at the end of this page.

---

## Parameters

### Setting parameters

Register coefficients, fields, and substitutions with `add_parameters!`
before using them in equation or boundary strings.

```julia
problem = InitialValueProblem([u, w, T])

# Dimensionless numbers
add_parameters!(problem, Re=1000.0, Pr=0.7, Ra=1e6)

# Physical parameters
add_parameters!(problem, nu=1e-3, kappa=1e-3, g=9.81)
```

Values may be numbers, fields, operator expressions, or plain Julia functions —
anything the parser can splice into the expression tree. (They are stored in
`problem.namespace`, which is a `Dict{String, Any}`; `problem.namespace["nu"] =
1e-3` is equivalent to `add_parameters!(problem, nu=1e-3)`, but `add_parameters!`
is the supported spelling.)

### Using parameters in equations

```julia
add_equation!(problem, "∂t(u) - nu*Δ(u) = -u*∂x(u)")
add_equation!(problem, "∂t(T) - kappa*Δ(T) = -u*∂x(T)")

# Dimensionless formulation
add_equation!(problem, "∂t(u) - (1/Re)*Δ(u) = -u*∂x(u)")
add_equation!(problem, "∂t(T) - (1/(Re*Pr))*Δ(T) - Ra*Pr*w = -u*∂x(T)")
```

### Accessing and modifying parameters

Parameters are read back from the namespace, and re-registering a name overwrites
it. Values are baked into the matrices when the solver is built, so change them
*before* constructing the solver.

```julia
Ra = problem.namespace["Ra"]          # read
add_parameters!(problem, Ra=1e7)      # overwrite (before InitialValueSolver)
```

!!! note
    `problem.namespace` is not a list of your parameters: it is pre-populated
    with the operator registry, the coordinate names, and the time variable
    (~60 entries before you add anything). Iterating it prints all of that. The
    `problem.parameters` field is a separate, unused dict — it stays empty.

---

## Boundary Conditions

Use `add_bc!` for walls and integral constraints.

### `add_bc!`

```julia
add_bc!(problem::Problem, bc::String)
```

Common boundary forms include

- A prescribed value, e.g. `"T(z=0) = 1"`.
- A coordinate derivative, e.g. `"∂z(T)(z=0) = 0"`.
- A Robin combination of value and coordinate derivative.
- An integral constraint, e.g. `"integ(p) = 0"`.

The solver includes each constraint in its equations. The boundary manager
also registers wall data for time and space updates. Integral constraints
enter as algebraic rows.

### Dirichlet (fixed value)

```julia
# Constant value
add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")

# No-slip velocity (vector BC — applies to all components)
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
```

A **constant** BC value may be a literal, or a name registered with
`add_parameters!`. A bare Julia global is **not** visible to the parser — it warns
`Unknown variable: Tbot` and silently applies `0`:

```julia
add_parameters!(problem, Tbot=3.0)
add_bc!(problem, "T(z=0) = Tbot")     # 3.0, exactly
```

### Time-dependent BC

```julia
add_bc!(problem, "T(z=0) = 1.0 + 0.1*cos(2*pi*t)")
```

RK steppers evaluate moving data at each stage time `t + c[i]·dt`.

### Space-dependent BC

```julia
add_bc!(problem, "T(z=0) = 1.0 + 0.1*sin(2*pi*x/4)")
```

At setup the solver transforms the global wall profile into Fourier
coefficients. Each subproblem uses its own mode.

### Space + time dependent BC

```julia
add_bc!(problem, "T(z=0) = 1.0 + 0.1*sin(2*pi*x/4)*cos(2*pi*t)")
```

A space- and time-dependent profile is projected at each stage. Register
parameters used in the expression, or interpolate their Julia values into the string.

```julia
add_parameters!(problem, Lx=4.0)
add_bc!(problem, "T(z=0) = 1.0 + 0.1*sin(2*pi*x/Lx)*cos(2*pi*t)")
```

### Neumann (fixed derivative)

```julia
# Insulating boundary
add_bc!(problem, "∂z(T)(z=0) = 0")

# Fixed flux
add_bc!(problem, "∂z(T)(z=1) = -1")

# Time-dependent flux
add_bc!(problem, "∂z(T)(z=1) = sin(2*pi*t)")
```

Neumann BCs detect space/time dependency in exactly the same way as Dirichlet. The `∂coord(field)` prefix is what tells `_register_string_bc!` to route through `parse_neumann_bc_string`.

### Robin (mixed)

A Robin condition combines the field and its derivative in the positive
coordinate direction. At the lower wall, reverse the derivative sign when
converting an outward-normal flux.

```julia
add_bc!(problem, "u(z=1.0) + 2*∂z(u)(z=1.0) = -2")
```

For `Δu = -2` on `[0,1]` with `u(0) = 0`, this condition gives `u = z(1-z)`.

Robin strings and `robin_bc` support spatial and moving right-hand sides.
The coefficients on the left must remain constant.

### Stress-free / free-slip

```julia
add_bc!(problem, "w(z=0) = 0")
add_bc!(problem, "∂z(u)(z=0) = 0")
add_bc!(problem, "w(z=1) = 0")
add_bc!(problem, "∂z(u)(z=1) = 0")
```

### No-slip

All velocity components vanish at the wall. On a `VectorField` a single BC covers
every component:

```julia
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
```

Component-by-component (scalar velocity fields) it is one BC per component:

```julia
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "w(z=0) = 0")
```

There are also named helpers for the common cases, which build the BC object
directly: `no_slip!(problem, "u", "z", 0.0)`, `fixed_value!(problem, "T", "z", 0.0, 1.0)`,
`free_slip!(problem, "u", "z", 0.0)`, `insulating!(problem, "T", "z", 1.0)`.

### Pressure gauge

For incompressible flow, pressure is defined only up to a constant. Fix the gauge with an integral constraint:

```julia
tau_p = ScalarField(dist, "tau_p", (), Float64)   # add tau_p to the InitialValueProblem variables
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_bc!(problem, "integ(p) = 0")
```

Only the zero Fourier mode retains the integral row that fixes mean pressure.

### Custom boundary conditions

Any linear combination of interpolated fields and interpolated derivatives works,
including combinations that couple two fields at a wall — **provided both fields are
problem variables and every field term is on the left-hand side**. Each interpolated
field term becomes a column of the BC row, so it has to be an unknown:

```julia
# T and S are both unknowns; S is pinned to 1, and T is tied to it at the wall
problem = LinearBoundaryValueProblem([T, S, tau_T1, tau_T2, tau_S1, tau_S2])
add_parameters!(problem; lT1=lift(tau_T1, lb2, -1), lT2=lift(tau_T2, lb2, -2),
                         lS1=lift(tau_S1, lb2, -1), lS2=lift(tau_S2, lb2, -2))
add_equation!(problem, "Δ(T) + lT1 + lT2 = 0")
add_equation!(problem, "Δ(S) + lS1 + lS2 = 0")
add_bc!(problem, "S(z=0) = 1")
add_bc!(problem, "S(z=1) = 1")               # ⇒ S ≡ 1
add_bc!(problem, "T(z=0) - 2*S(z=0) = 0")    # coupled BC: T(z=0) = 2·S(z=0)
add_bc!(problem, "T(z=1) = 0")
```

(RUN: recovers `S ≡ 1` exactly and `T = 2(1-z)` to 2e-16.)

!!! warning "A coupled BC only sees the problem's variables"
    If `S` is a *known* field handed to the problem through `add_parameters!` rather
    than declared as a variable, the `S(z=0)` term has no column to land in: it is
    dropped without a warning and the condition silently degrades to `T(z=0) = 0`
    (measured `T ≡ 0` instead of `2(1-z)`). For a known field, evaluate it yourself
    and write the resulting number on the right — `add_bc!(problem, "T(z=0) = 2")`.

!!! warning "Field terms on the RHS of a BC are dropped"
    The right-hand side of a BC must be a constant, a compound constant, or a
    coordinate/time expression — never a field. Writing the same coupling as
    `"T(z=0) = 2*S(z=0)"` still builds and solves, but the solver warns
    *"Boundary condition right-hand side … is not supported and is being enforced as
    ZERO"* and discards the term — measured `T ≡ 0` instead of `2(1-z)`. Keep every
    field reference on the left of the `=`.

### Legacy: `add_equation!` for BCs

`add_equation!(problem, "T(z=0) = 1")` still works — the equation parser detects the `field(coord=value)` syntax and converts it internally. However, this path **does not** register the BC in `bc_manager.conditions`, so time- and space-dependent BC refresh is disabled. For constant BCs it's equivalent to `add_bc!`; for anything else, prefer `add_bc!`.

---

## Problem Properties

### Accessing variables

```julia
# The unknowns, as declared
vars = problem.variables

for v in problem.variables
    println(v.name)
end

# Scalar names, flattening VectorField components ("u_x", "u_z", ...)
get_variable_names(problem)
get_variable_count(problem)
```

### Accessing equations

```julia
# Get equations
equations = problem.equations

# Number of equations
n_eqs = length(problem.equations)

# Print equations
for (i, eq) in enumerate(problem.equations)
    println("Equation $i: $eq")
end
```

### Accessing boundary conditions

`problem.boundary_conditions` is a `Vector{String}` — the raw strings you passed
to `add_bc!`. The structured objects (with `field` / `coordinate` / `position` /
`value`) live in `problem.bc_manager.conditions`:

```julia
# Raw strings
for bc in problem.boundary_conditions
    println(bc)
end

# Parsed BC objects (DirichletBC / NeumannBC)
for bc in problem.bc_manager.conditions
    println("$(bc.field) at $(bc.coordinate)=$(bc.position): $(bc.value)")
end
```

Inspect registered wall conditions through `bc_manager.conditions`.
Integral gauges enter the assembled equations directly.

---

## Problem Validation

### validate_problem

A coarse pre-flight check on the problem's bookkeeping.

**Syntax**:
```julia
validate_problem(problem)   # returns true, or throws ArgumentError
```

**Checks**:
- There is at least one variable and at least one equation
- InitialValueProblem/EigenvalueProblem: `length(problem.equations) == length(problem.variables)`
- LinearBoundaryValueProblem/NonlinearBoundaryValueProblem: `length(problem.equations) >= length(problem.variables)`, and at least one boundary condition exists
- Any BC objects registered in `bc_manager` are self-consistent

**Example**:

```julia
T = ScalarField(dom, "T")
u = VectorField(dom, "u")

problem = InitialValueProblem([T, u])                                  # 2 declared variables
add_parameters!(problem, kappa=0.05, nu=0.05)
add_equation!(problem, "∂t(T) - kappa*Δ(T) = -u⋅∇(T)") # 2 equations
add_equation!(problem, "∂t(u) - nu*Δ(u) = 0")

validate_problem(problem)   # true
```

!!! warning "It counts declared operands, not degrees of freedom"
    A `VectorField` counts as **one** variable, and boundary conditions added
    with `add_bc!` are **not** counted as equations. A well-posed tau-method
    problem therefore trips the count check — e.g. `LinearBoundaryValueProblem([u, tau1, tau2])` with
    one bulk equation and two `add_bc!` calls throws
    *"Number of equations (1) is less than number of variables (3)"*. The BCs are
    merged into `problem.equations` when the solver is built, so the very same call
    passes afterwards. Build the solver instead: `BoundaryValueSolver` /
    `InitialValueSolver` do the real structural checks.

---

## Problem Substitutions

Give a name to an operator expression and reuse it in equations. Substitutions
are **operator objects**, not strings:

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb  = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
zb  = RealFourier(coords["z"]; size=16, bounds=(0.0, 2π))
dom = Domain(dist, (xb, zb))

u = ScalarField(dom, "u")
w = ScalarField(dom, "w")

# Vorticity ω = ∂x(w) - ∂z(u), built once as an operator
omega = d(w, coords["x"], 1) - d(u, coords["z"], 1)

problem = InitialValueProblem([u, w])
add_parameters!(problem, nu=0.01, omega=omega)
add_equation!(problem, "∂t(u) - nu*Δ(u) = 0")
add_equation!(problem, "∂t(w) - nu*Δ(w) = omega")
```

The same mechanism carries the tau-lift and first-order-reduction expressions of
the tau method (`grad_u = grad(u) + ez*lift(tau_u1, lift_basis, -1)`), and a plain
Julia function may be registered and called from an equation string
(`add_parameters!(problem, τ_lift=A -> lift(A, lift_basis, -1))`, then
`"… + τ_lift(tau_T2) = …"`).

!!! warning "A substitution given as a String evaluates to zero"
    `add_parameters!(problem, omega="∂x(w) - ∂z(u)")` is accepted, but the string
    is never parsed: the lazy RHS refuses to compile the equation, the solver
    falls back to the interpreted evaluator, warns
    *"Unsupported expression type in evaluate_solver_expression: String"* on every
    stage, and the term contributes **zero** (measured from the same initial
    condition after 10 steps: `max|w| = 0.0` for the string, `1.0e-2` for the
    operator object). Always pass the operator object.

---

## Advanced Features

### Tau method for boundary conditions

On a bounded axis, include the boundary taus among the unknowns and lift
them into the implicit equations.

```julia
tau1 = ScalarField(dist, "tau1", (xb,), Float64)   # per-Fourier-mode tau (serial)
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
lb2  = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
```

### Constraints

There is no `add_constraint!`. Integral constraints are boundary conditions: use
`add_bc!(problem, "integ(p) = 0")` (see [Pressure gauge](#Pressure-gauge) above).

---

## Complete Examples

### 2D Rayleigh-Bénard convection

The full tau-method skeleton: first-order reduction, per-mode tau variables,
`add_bc!` boundary conditions, and a pressure gauge. (RUN: 16×12, 20 steps of
RK222; BCs satisfied to 2e-16.)

```julia
using Tarang

Lx, Lz = 4.0, 1.0
Nx, Nz = 16, 12
Rayleigh, Prandtl = 2e4, 1.0

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
zbasis = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, Lz), dealias=3/2)
domain = Domain(dist, (xbasis, zbasis))       # serial: Fourier first, Chebyshev last

p = ScalarField(domain, "p")
T = ScalarField(domain, "T")
u = VectorField(domain, "u")

# tau variables: rank-reduced fields carrying the Fourier basis (one tau per x-mode)
tau_p  = ScalarField(dist, "tau_p",  (), Float64)          # scalar gauge unknown
tau_T1 = ScalarField(dist, "tau_T1", (xbasis,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (xbasis,), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xbasis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xbasis,), Float64)

# first-order reduction: grad_X = ∇X + ẑ·lift(τ)
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_T = grad(T) + ez * τ_lift(tau_T1)

problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])
add_parameters!(problem, nu=Prandtl, buoy=Rayleigh*Prandtl, ez=ez,
                grad_u=grad_u, grad_T=grad_T, τ_lift=τ_lift)

add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(T) - div(grad_T) + τ_lift(tau_T2) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + τ_lift(tau_u2) = -u⋅∇(u)")

add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
add_bc!(problem, "integ(p) = 0")      # pressure gauge

solver = InitialValueSolver(problem, RK222(); dt=1e-4)

# initial condition: conduction profile + damped noise
x, z = local_grids(dist, xbasis, zbasis)
fill_random!(T, "g"; seed=42, distribution="normal", scale=1e-3)
get_grid_data(T) .*= z' .* (1.0 .- z')
get_grid_data(T) .+= 1.0 .- z'
ensure_layout!(T, :c)

run!(solver; stop_iteration=20, progress=false)
```

!!! note "Running this example"
    Use one rank for the Fourier-first grid above. A distributed 2-D channel
    needs a Chebyshev-first grid. The default MPI RHS compiler rejects explicit
    wall-normal derivatives at solver construction. See [compiled RHS](@ref rhs-compilation)
    for the supported CPU/MPI compatibility path and [Running with MPI](../getting_started/running_with_mpi.md)
    for distributed grid layouts.

---

## See Also

- [Solvers](solvers.md): Solving problems with different algorithms
- [Operators](operators.md): Mathematical operators for equations
- [Fields](fields.md): Field types used in problems
- [Timesteppers](timesteppers.md): Time integration schemes
