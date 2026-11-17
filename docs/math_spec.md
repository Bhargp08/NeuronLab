# FitzHugh–Nagumo Math Spec

**Spec ID:** NL-FHN-1.0 · **Draft:** Opus 5.5 · **Status:** normative for `NeuronLab` model code

This document defines the mathematical model, parameter conventions, numerical
contract and acceptance criteria for the FitzHugh–Nagumo (FHN) neuron in
NeuronLab. Anything that simulates, exposes or analyses an FHN neuron must
conform to the definitions below; where the document is silent, the reference
implementation in this repository decides.

---

## 1. Purpose and scope

In scope:

- the two-variable FHN system (fast membrane potential, slow recovery),
- parameter meanings, admissible ranges and the default parameter set,
- phase-plane analysis: nullclines, equilibria, linear stability, the Hopf
  threshold,
- the numerical integration contract (scheme, step size, event detection),
- reference values that implementations must reproduce.

Out of scope: spatial propagation (cable/PDE form), stochastic channel noise,
multi-compartment morphology, and fitting to experimental traces.

## 2. Notation and units

The model is written in **dimensionless** form. All quantities are real numbers;
time `t` is measured in units of the membrane time constant and is therefore also
dimensionless.

| Symbol | Meaning | Units | Default |
| --- | --- | --- | --- |
| `t` | time | dimensionless | — |
| `v` | fast variable, membrane potential | dimensionless | state |
| `w` | slow variable, recovery / refractoriness | dimensionless | state |
| `I` | applied (stimulus) current | dimensionless | `0.5` |
| `ε` | time-scale separation, `0 < ε ≪ 1` | dimensionless | `0.08` |
| `a` | excitability offset of the `w` nullcline | dimensionless | `0.7` |
| `b` | slope of the `w` nullcline | dimensionless | `0.8` |
| `dt` | integration step | dimensionless | `1e-3` |
| `v_th` | spike threshold used for event detection | dimensionless | `0.0` |

Sign conventions: `v` increases with depolarisation; positive `I` is
depolarising (excitatory). There is no resting-potential offset — `v = 0` is the
arbitrary reference used by the model, *not* a physical resting potential.

## 3. Model equations

### 3.1 Fast form (canonical)

```
dv/dt = v - v³/3 - w + I
dw/dt = ε · (v + a - b·w)
```

with state `(v, w) ∈ ℝ²`, `ε > 0`.

### 3.2 Explicit slow-time form

Equivalent, and used when `ε` is interpreted as a time constant `τ = 1/ε`:

```
dv/dt = v - v³/3 - w + I
τ · dw/dt = v + a - b·w
```

Both forms are identical under `t → t/ε` up to rescaling of the nullclines'
parametrisation; **all numbers in this document use the fast form of §3.1.**

### 3.3 Interpretation

- `v - v³/3` is the cubic fast nullcline: negative slope (regenerative,
  Na-like) near the origin, saturating at large `|v|`.
- `-w` is the slow hyperpolarising feedback (K-like) that terminates the spike
  and produces refractoriness.
- `I` shifts the cubic vertically, i.e. it moves the working point along the
  `v` axis.
- `ε` sets how slowly `w` responds relative to `v`; small `ε` produces the
  relaxation (square-wave) limit cycle characteristic of spiking.

### 3.4 Model assumptions

1. Two-dimensional, autonomous, deterministic, no spatial extent.
2. The cubic term is the lowest-order odd polynomial that supports a
   regenerative upstroke and a stable upper branch; no gating variables are
   resolved.
3. `w` relaxes linearly towards `(v + a)/b` with rate `ε·b`.
4. Parameters `a`, `b`, `ε` are constant during a run; `I` may be piecewise
   constant (see §7).

## 4. Parameter set

| Parameter | Admissible range | Default | Effect of increasing |
| --- | --- | --- | --- |
| `ε` | `0 < ε ≤ 0.5` | `0.08` | faster recovery, shorter period, less stiff |
| `a` | `0 < a < 1` | `0.7` | shifts `w` nullcline up → more excitable/oscillatory |
| `b` | `0 < b ≤ 1.5` | `0.8` | shallower `w` nullcline → slower recovery |
| `I` | `-1 ≤ I ≤ 2` | `0.5` | depolarisation; crosses the Hopf threshold (§6.3) |

Validation rules for implementations:

- reject `ε ≤ 0`, `b ≤ 0`, and any non-finite parameter;
- reject `dt ≤ 0`;
- reject `I` outside `[-1, 2]` and `ε` outside `(0, 0.5]` with a
  `422`-class validation error rather than clamping silently.

## 5. Nullclines and equilibria

### 5.1 Nullclines

- `v` nullcline: `w = v - v³/3 + I` (cubic, N-shaped).
- `w` nullcline: `w = (v + a)/b` (straight line, slope `1/b > 0`).

### 5.2 Equilibria

Equilibria satisfy both nullclines simultaneously. Substituting the `w`
nullcline into the `v` nullcline gives the scalar equation `φ(v*) = 0` with

```
φ(v) = v - v³/3 - (v + a)/b + I
```

Multiplying by `3b` and collecting powers yields the **depressed cubic**

```
v³ + p·v + q = 0,     p = 3(1 - b)/b,     q = 3(a - b·I)/b
```

and then `w* = (v* + a)/b`.

Consequences (all used by the implementation):

- **Cardano discriminant** `Δ = -4p³ - 27q²`. Three distinct real roots exist iff
  `Δ > 0`, which requires `p < 0`, i.e. `b > 1`.
- Therefore for `b ≤ 1` (which includes the default `b = 0.8`) the equilibrium is
  **unique for every `I`**: `p ≥ 0` forces `v³ + p·v` to be strictly increasing,
  so `φ` has exactly one real zero. No saddle-node bifurcation exists in this
  regime.
- For `b > 1` three equilibria may coexist when `4p³ + 27q² < 0`; the middle one
  is always a saddle. Implementations that support `b > 1` must therefore return
  a *set* of equilibria, ordered by `v*`.

With the defaults (`a = 0.7`, `b = 0.8`, `I = 0.5`) the unique equilibrium is

```
v* ≈ -0.80485,   w* ≈ -0.13106
```

## 6. Linear stability

### 6.1 Jacobian

Writing `f(v, w) = v - v³/3 - w + I` and `g(v, w) = ε(v + a - b·w)`:

```
J(v, w) = ⎡ (1 - v²)/ε    -1/ε ⎤
          ⎣     ε         -ε·b ⎦
```

### 6.2 Trace, determinant and classification

```
T = (1 - v*²)/ε - ε·b
D = 1 - b + b·v*²
λ± = (T ± √(T² - 4D)) / 2
```

Note `D` is independent of `ε`. Classification at an equilibrium:

| Condition | Type |
| --- | --- |
| `D < 0` | saddle (unstable) |
| `D > 0`, `T < 0`, `T² ≥ 4D` | stable node |
| `D > 0`, `T < 0`, `T² < 4D` | stable focus (damped oscillation) |
| `D > 0`, `T > 0`, `T² ≥ 4D` | unstable node |
| `D > 0`, `T > 0`, `T² < 4D` | unstable focus (self-sustained oscillation) |

### 6.3 Hopf threshold

The equilibrium loses stability when `T = 0` while `D > 0`:

```
1 - v*² = ε²·b      ⇒      v_H = -√(1 - ε²·b)      (requires ε²·b ≤ 1)
```

Substituting `v_H` into the cubic gives the critical current

```
I_H = a/b + v_H³/3 + (1 - b)·v_H/b
```

For the default set (`a = 0.7`, `b = 0.8`, `ε = 0.08`):

```
v_H ≈ -0.99744,    I_H ≈ 0.29486,    D(v_H) ≈ 0.99590 > 0
```

So the default configuration is **oscillatory**: the resting state is unstable
and trajectories settle onto a limit cycle (see §8). Implementations must expose
`I_H` for arbitrary parameters rather than hard-coding `0.29486`, and must
report "no Hopf bifurcation" when `ε²·b > 1` or when no equilibrium is unstable.

## 7. Stimulus protocol

- `I` is piecewise constant on `[t_on, t_off]` (a current pulse), or constant for
  the whole run when `t_on = 0` and `t_off = T_end`.
- Initial condition defaults to `(v₀, w₀) = (0, 0)`; callers may override.
- Durations and onset times are dimensionless with the same unit as `t`.

## 8. Numerical integration contract

### 8.1 Scheme

- Reference scheme: **classical Runge–Kutta 4** with fixed step `dt`.
- Default `dt = 1e-3`, which reproduces the reference periods in §9 to the digits
  shown.
- Forward Euler is permitted only for `dt ≤ 2 / max|λ_fast|` with
  `|λ_fast| ≈ |1 - v²|/ε + ε·b`. Along the reference limit cycle at `I = 0.5`
  this bound is `max|λ_fast| ≈ 36.1`, i.e. **`dt < 0.055`** for numerical
  stability — and that is only a stability bound, not an accuracy bound.
  Prefer RK4 or an adaptive integrator; never use an Euler step larger than
  `0.055` with the default parameters.

### 8.2 Step update (RK4)

```
k₁ = F(x)
k₂ = F(x + dt/2 · k₁)
k₃ = F(x + dt/2 · k₂)
k₄ = F(x + dt · k₃)
x ← x + dt/6 · (k₁ + 2k₂ + 2k₃ + k₄)
```

with `F = (f, g)` from §3.1 and `x = (v, w)`. Trajectories are deterministic:
identical parameters, initial condition and `dt` must produce bit-identical
floating-point output on the same platform.

### 8.3 Spike (event) detection

A **spike** is an upward crossing of `v_th`:

```
v(t_k) ≤ v_th < v(t_{k+1})
```

The spike time is reported as `t_{k+1}` (the first sample above threshold), not
linearly interpolated, and a refractory window of `1.0` time unit suppresses
re-detections of the same upstroke. Sampling coarser than `v_th` crossing
resolution will under-count spikes — event detection is only valid when `dt` is
small enough that consecutive samples straddle threshold once per upstroke.

### 8.4 Output

Time series are emitted as parallel arrays of equal length:
`t[i]`, `v[i]`, `w[i]`, with `t[0] = 0` and `t[-1] ≤ T_end`. No downsampling
inside the solver; any decimation happens at the presentation layer.

## 9. Reference values and acceptance criteria

All values below were produced with RK4, `dt = 1e-3`, from `(v₀, w₀) = (0, 0)`,
with `a = 0.7`, `b = 0.8`, `ε = 0.08`. Equilibrium data (`v*`, `w*`, `T`, `D`,
`λ`) are analytic; cycle data are the late-time (after `t = 200`) limit cycle.

Equilibria and local stability:

| `I` | `v*` | `w*` | `T` | `D` | `λ±` | type |
| --- | --- | --- | --- | --- | --- | --- |
| `0.0` | `-1.19941` | `-0.62426` | `-5.5462` | `1.3509` | `-0.2553`, `-5.2909` | stable node (rest) |
| `0.1` | — | — | `-2.94` | `1.20` | complex, `Re < 0` | stable focus |
| `0.2` | `-1.06939` | `-0.46174` | `-1.8590` | `1.1149` | `-0.9295 ± 0.5009i` | stable focus |
| `0.2949` | `-0.99741` | `-0.37176` | `≈ 0` | `0.9959` | `≈ ±0.9979i` | Hopf point |
| `0.5` | `-0.80485` | `-0.13106` | `4.3388` | `0.7182` | `4.1664`, `0.1724` | unstable node |
| `0.8` | `-0.27290` | `0.53387` | `11.5051` | `0.2596` | `11.4825`, `0.0226` | unstable node |

Limit cycles (period, envelope, mean recovery):

| `I` | period | `v_max` | `v_min` | mean `w` |
| --- | --- | --- | --- | --- |
| `0.35` | `45.61` | `1.790` | `-1.987` | `0.194` |
| `0.5` | `39.47` | `1.852` | `-1.970` | `0.436` |
| `0.8` | `36.52` | `1.911` | `-1.933` | `0.771` |
| `1.0` | `36.70` | `1.940` | `-1.903` | `1.026` |

Note the characteristic FHN behaviour: as `I` rises past `I_H` the period
*shortens* while the envelope saturates (fast upstroke, slow recovery plateau).

Acceptance tests for any implementation:

1. `equilibrium(a=0.7, b=0.8, I=0.5)` returns `v* = -0.80485 ± 1e-4`.
2. `hopf_current(a=0.7, b=0.8, ε=0.08)` returns `I_H = 0.29486 ± 1e-4`.
3. `Trace/Det` at that equilibrium match the table to `1e-3`.
4. Simulating `I = 0.5` for `T = 400` with `dt = 1e-3` gives a mean limit-cycle
   period of `39.47 ± 0.05` and `v_max = 1.852 ± 0.005`.
5. Simulating `I = 0.0` from `(0, 0)` converges to `(-1.19941, -0.62426)`
   without oscillating (stable node) and produces zero spikes.
6. Reproducibility: two runs with identical inputs return identical series.

## 10. Implementation contract (NeuronLab API)

The backend skeleton in `apps/api` is expected to expose the model through the
following contract. Field names are normative; units are dimensionless.

`POST /simulate`

```json
{
  "model": "fitzhugh-nagumo",
  "params": {"a": 0.7, "b": 0.8, "epsilon": 0.08},
  "initial": {"v": 0.0, "w": 0.0},
  "current": {"amplitude": 0.5, "t_on": 0.0, "t_off": 400.0},
  "t_end": 400.0,
  "dt": 0.001,
  "solver": "rk4"
}
```

Response:

```json
{
  "t": [0.0, 0.001, "..."],
  "v": [0.0, 0.0005, "..."],
  "w": [0.0, 0.0001, "..."],
  "spikes": [12.34, 51.81, "..."],
  "meta": {"period_estimate": 39.47, "solver": "rk4", "dt": 0.001}
}
```

Rules:

- `params`/`t_end`/`dt` are validated per §4; invalid input → HTTP `422`.
- `t_end / dt ≤ 10_000_000` unless the request asks for a coarser `dt`
  (resource guard); violations → HTTP `422`.
- `spikes` follows §8.3. `period_estimate` is the mean inter-spike interval over
  the last three spikes, or `null` for fewer than three spikes.
- The endpoint is pure: same request ⇒ same response, no server-side state.

`GET /health` reports `{"status": "ok", "version": "<package version>"}`, which
is what the dummy test in `apps/api/tests/test_health.py` asserts.

## 11. References

1. R. FitzHugh (1961). *Impulses and physiological states in theoretical models
   of nerve membrane.* Biophysical Journal 1(6), 445–466.
2. J. Nagumo, S. Arimoto, S. Yoshizawa (1962). *An active pulse transmission line
   simulating nerve axon.* Proceedings of the IRE 50(10), 2061–2070.
3. E. M. Izhikevich (2007). *Dynamical Systems in Neuroscience: The Geometry of
   Excitability and Bursting.* MIT Press — chapters 4 and 7 for the phase-plane
   and relaxation-oscillation treatment.
4. C. K. R. T. Jones (1995). *Geometric singular perturbation theory.* Lecture
   Notes in Mathematics 1609 — canard/slow-manifold structure behind `ε → 0`.
