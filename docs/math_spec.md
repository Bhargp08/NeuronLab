# FitzHugh–Nagumo Math Spec

**Spec ID:** NL-FHN-1.1 · **Draft:** Opus 5.5 · **Revision:** Sonnet 5.5, per the NL-00 audit and the architect's PR #3 review (`docs/status/AUDIT.md` §6) · **Status:** normative for `NeuronLab` model code once re-verified by the architect (Opus)

**Changes from NL-FHN-1.0:** the linear-stability layer (§6) is corrected to the
Jacobian of §3.1 (the Hopf current is `I_H = 0.331281`, not `0.29486`); Cardano
root formulas (§5.3) and the first Lyapunov coefficient (§6.4, the default Hopf
is **subcritical**) are added, together with the upper Hopf point `I_H⁺`; the §8.1 Euler bound, the §8.3 spike rule and the
§9 stability table and acceptance tests are corrected; mean `w` is defined.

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

Both forms are algebraically identical with `τ = 1/ε` (no time rescaling is
involved); **all numbers in this document use the fast form of §3.1.**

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
| `a` | `0 < a < 1` | `0.7` | shifts the `w` nullcline up; the equilibrium moves left and `I_H` rises (`∂I_H/∂a = 1/b > 0`), so a larger `I` is needed to oscillate |
| `b` | `0 < b ≤ 1.5` | `0.8` | shallower `w` nullcline → slower recovery |
| `I` | `-1 ≤ I ≤ 2` | `0.5` | depolarisation; crosses the Hopf threshold `I_H` (§6.3) |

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

### 5.3 Root formulas

Let `p`, `q` be as in §5.2. For `b ≤ 1` (`p ≥ 0`, unique real root) use the
hyperbolic form below. It is numerically stable and avoids the cancellation that
the raw Cardano expression `cbrt(-q/2 + s) + cbrt(-q/2 - s)` suffers:

```
p > 0:                 v* = -2·√(p/3) · sinh( (1/3) · asinh( (3q / (2p)) · √(3/p) ) )
p = 0:                 v* = -cbrt(q)
p < 0, Δ > 0 (three roots):
                       v_k = 2·√(-p/3) · cos( (1/3)·acos( (3q/(2p))·√(-3/p) ) - 2πk/3 ),  k = 0, 1, 2
p < 0, Δ < 0 (one root):
                       v* = -2·sign(q)·√(-p/3) · cosh( (1/3)·acosh( (-3|q|/(2p))·√(-3/p) ) )
w* = (v* + a)/b
```

Check at the defaults: `√(p/3) = 0.5`, the `asinh` argument is `4.5`, giving
`v* = -0.804847747`. The `Δ = 0` (double-root) boundary must be classified with a
tolerance, not exact equality. The `p > 0` branch is the one the default
parameters use; implementations may alternatively return all real roots of the
cubic as long as they agree with these formulas to `1e-12`.

## 6. Linear stability

### 6.1 Jacobian

Writing `f(v, w) = v - v³/3 - w + I` and `g(v, w) = ε(v + a - b·w)`:

```
J(v, w) = ⎡ 1 - v²    -1  ⎤
          ⎣   ε      -ε·b ⎦
```

### 6.2 Trace, determinant and classification

```
T = 1 - v*² - ε·b
D = ε·(1 - b + b·v*²)
λ± = (T ± √(T² - 4D)) / 2
```

Note that `D` scales with `ε`. Classification at an equilibrium:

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
1 - v_H² = ε·b      ⇒      v_H^∓ = ∓√(1 - ε·b)
```

There are **two** Hopf points, one on each side of the cubic's fold. `v_H^∓` is
real iff `ε·b < 1`, and `D > 0` at `T = 0` requires `ε·b² < 1`; for `b ≤ 1`,
`ε·b² ≤ ε·b`, so the first condition implies the second. Substituting each `v_H`
into the cubic gives the critical currents

```
I_H^∓ = a/b + (v_H^∓)³/3 + (1 - b)·v_H^∓/b          (I_H ≡ I_H⁻ below)
```

At the Hopf point `ω² = D = ε·(1 - ε·b²)` and the transversality condition
holds (`d Re λ / dI = +0.815743` at `I_H⁻` and `-0.815743` at `I_H⁺` for the
defaults). For the default set
(`a = 0.7`, `b = 0.8`, `ε = 0.08`):

```
v_H⁻ ≈ -0.967471,    w_H⁻ ≈ -0.334339,    I_H⁻ ≈ 0.331281
v_H⁺ ≈ +0.967471,                          I_H⁺ ≈ 1.418719
D(v_H) = ω² ≈ 0.075904,    ω ≈ 0.275507      (both points)
```

For the defaults the resting state is therefore an unstable focus only for
`I_H⁻ < I < I_H⁺`; it is a stable focus (or node) for `I < I_H⁻` **and** for
`I > I_H⁺` (depolarisation block). Spiking from `(0, 0)` also occurs in two
narrow hysteresis windows outside that band (see §6.4): just below `I_H⁻`
(lower edge between `0.320` and `0.325`) and just above `I_H⁺` (upper edge
between `1.425` and `1.430`). The default `I = 0.5` lies in this range and is
**oscillatory**: trajectories settle onto a limit cycle (see §9). `I_H⁺` lies
inside the admissible range `I ≤ 2` of §4, so it must not be ignored.
Implementations must expose **both** `I_H⁻` and `I_H⁺` for arbitrary parameters
(`hopf_current` returns the pair) rather than hard-coding `0.331281`/`1.418719`,
and must report "no Hopf bifurcation" when `ε·b² ≥ 1` or when no equilibrium is
unstable.

### 6.4 Hopf criticality: first Lyapunov coefficient

Shift `v = v_H + x`. The only nonlinearity is `-v_H·x² - x³/3` in the `v`
equation. With `α := 1 - v_H² = ε·b` and `ω² = ε - α²`, take the right
eigenvector `q = (1, α - iω)` and normalise the left one by `⟨p, q⟩ = 1`.
Kuznetsov's formula then reduces exactly to

```
l₁ = ε·(2b - 1 - ε·b²) / (2·ω³)        (for this q; × 1/|q|² scaling otherwise)
```

- **Sign (normalisation-invariant):** the Hopf is **subcritical** iff
  `2b - 1 - ε·b² > 0` and supercritical iff it is `< 0`.
- **Defaults:** `2b - 1 - ε·b² = 0.5488 > 0`. `l₁ = 1.049729` for the `q` above
  and `0.971971` with `|q| = 1`. The default Hopf is therefore **subcritical**.

**Hysteresis window.** Because the Hopf is subcritical, the onset of oscillation
is abrupt (a relaxation cycle born in a canard explosion), not a small-amplitude
`√(I - I_H)` branch. With the default parameters (RK4, `dt = 1e-3`) the audit
observed:

| `I` | start on the large cycle | start near the equilibrium |
| --- | --- | --- |
| `0.30` | converges to rest | converges to rest |
| `0.32` | converges to rest | converges to rest |
| `0.325` | keeps spiking | converges to rest |
| `0.33` | keeps spiking | converges to rest |

So there is a **bistability (hysteresis) window** with its lower edge (the fold of
limit cycles) in `(0.320, 0.325)` and its upper edge at `I_H = 0.331281`.
Consequently:

- `I_H` is the current at which the **resting state loses stability**. It is
  **not** the minimum current for sustained spiking, and the interval below `I_H`
  contains sustained spiking from suitable initial conditions.
- Results with `I` up to about `0.011` below `I_H⁻` depend on the initial condition,
  and the cycle born at the lower edge is not captured by the linear analysis.

**Upper Hopf point.** The same analysis at `v_H⁺ = +0.967471` gives
`I_H⁺ = 1.418719`; this Hopf is also subcritical (same `l₁ = 0.971971`), so a
second hysteresis window lies just above `I_H⁺`. Observed (RK4, `dt = 1e-3`,
from `(0, 0)`): at `I = 1.40`, `1.42` and `1.425` the neuron keeps spiking; at
`I = 1.43` it settles to rest, and at `I = 1.45` it rests at `v ≈ 0.993`
(depolarisation block). The upper edge of the window therefore lies in
`(1.425, 1.430)`, and results with `I` between `I_H⁺` and about `1.43` depend on
the initial condition.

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
- Forward Euler is **not** a supported reference scheme. If an implementation
  offers it, cap `dt ≤ 0.01`. The heuristic stability bound `dt < 2/ρ`, with `ρ`
  the spectral radius of the Jacobian of §6.1 along the trajectory, gives
  `ρ_max ≈ 2.854` along the `I = 0.5` limit cycle, i.e. `dt < 0.70`; that is only
  a stability bound, not an accuracy bound, and must not be published as a
  recommended step. Prefer RK4 or an adaptive integrator.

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
v(t_k) < v_th ≤ v(t_{k+1})
```

The strict inequality on `v(t_k)` means a trajectory that starts exactly at
threshold (the default `v₀ = 0 = v_th`) does not report a spurious spike at
`t₁`. The spike time is reported as `t_{k+1}` (the first sample at or above
threshold), not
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
`λ`) are analytic (fast form of §3.1, Jacobian of §6.1); cycle data are the
late-time (after `t = 200`) limit cycle. Cycle values were reproduced
independently at `dt = 5e-4` with no change to any printed digit.

Equilibria and local stability:

| `I` | `v*` | `w*` | `T` | `D` | `λ±` | type |
| --- | --- | --- | --- | --- | --- | --- |
| `0.0` | `-1.19941` | `-0.62426` | `-0.502580` | `0.108069` | `-0.251290 ± 0.211949i` | stable focus |
| `0.1` | `-1.13751` | `-0.54689` | `-0.357934` | `0.0988118` | `-0.178967 ± 0.258423i` | stable focus |
| `0.2` | `-1.06939` | `-0.46174` | `-0.207599` | `0.0891904` | `-0.103800 ± 0.280029i` | stable focus |
| `0.2949` | `-0.99741` | `-0.37176` | `-0.0588226` | `0.0796686` | `-0.029411 ± 0.280720i` | stable focus (not Hopf) |
| `0.331281` | `-0.96747` | `-0.33434` | `0` | `0.075904` | `±0.275507i` | Hopf (subcritical) |
| `0.5` | `-0.80485` | `-0.13106` | `0.288220` | `0.0574579` | `0.144110 ± 0.191547i` | unstable focus |
| `0.8` | `-0.27290` | `0.53387` | `0.861525` | `0.0207664` | `0.836706`, `0.0248192` | unstable node |

Limit cycles (period, envelope, mean recovery):

| `I` | period | `v_max` | `v_min` | mean `w` |
| --- | --- | --- | --- | --- |
| `0.35` | `45.61` | `1.790` | `-1.987` | `0.194` |
| `0.5` | `39.47` | `1.852` | `-1.970` | `0.436` |
| `0.8` | `36.52` | `1.911` | `-1.933` | `0.771` |
| `1.0` | `36.70` | `1.940` | `-1.903` | `1.026` |

**Mean `w` definition:** the sample average of `w` over the output samples with
`t ∈ (200, 400]` in a `T_end = 400` run. This is not a whole number of cycles; a
whole-cycle average differs by up to `0.024` (e.g. `0.218` rather than `0.194` at
`I = 0.35`), so implementations must use this definition when comparing.

Note the characteristic FHN behaviour: as `I` rises past `I_H⁻` the period
*shortens* while the envelope saturates (fast upstroke, slow recovery plateau).
`I = 0.35` sits just above `I_H⁻`, inside the canard/relaxation regime; its period
is well defined but sensitive to `I`.

Acceptance tests for any implementation:

1. `equilibrium(a=0.7, b=0.8, I=0.5)` returns `v* = -0.80485 ± 1e-4`.
2. `hopf_current(a=0.7, b=0.8, ε=0.08)` returns `(I_H⁻, I_H⁺) = (0.331281, 1.418719)`, each `± 1e-4`.
3. `Trace/Det` at the `I = 0.5` equilibrium are `T = 0.288220`, `D = 0.0574579`,
   and match the stability table above to `1e-3` at every listed `I`.
4. Simulating `I = 0.5` for `T = 400` with `dt = 1e-3` gives a mean limit-cycle
   period of `39.47 ± 0.05` and `v_max = 1.852 ± 0.005`.
5. Simulating `I = 0.0` from `(0, 0)` converges to `(-1.19941, -0.62426)` as a
   stable focus (damped oscillation, `λ = -0.25129 ± 0.21195i`) and produces zero
   spikes. `v` overshoots `v*` several times (7 in the audit run) before settling.
6. Reproducibility: two runs with identical inputs return identical series.
7. `first_lyapunov(a=0.7, b=0.8, ε=0.08)` is positive (subcritical Hopf) and
   equals `0.97197 ± 1e-4` with the eigenvector normalised to `|q| = 1`.
8. Hysteresis: with the defaults and `I = 0.33` (below `I_H⁻`), a run started at
   `(0, 0)` keeps spiking, while a run started at `(v* + 0.01, w*)`, with
   `v*`, `w*` the equilibrium at that `I`, returns to rest with zero spikes.
   (A start exactly at the equilibrium proves nothing: it stays there whether or
   not the equilibrium is stable.)
9. Spike rule: a run starting at `(0, 0)` with `v_th = 0` does not report a spike
   at `t = dt`.
10. Upper Hopf and depolarisation block: with the defaults and `I = 1.5` (above
    `I_H⁺`), a run from `(0, 0)` converges to rest with zero spikes; at `I = 1.40`
    it keeps spiking.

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
  the last three spikes (i.e. two intervals), or `null` for fewer than three spikes.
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
