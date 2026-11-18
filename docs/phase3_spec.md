# NeuronLab Phase 3: Circuits & Memory (engine requirements)

**Repo location:** `docs/phase3_spec.md` · **Status:** Draft v1, Nov 17, 2026 (PT) · **Owner:** Bharg Patel
**Scope:** The simulation engine only. Phase 3 has **no FastAPI, frontend, or database work**. Every requirement, test, and acceptance criterion below is about the Python engine package. Backend needs are listed only as notes in Section 7, "Future API hooks".

**Depends on (must be merged first):**
- Phase 2: the `.neuron` DSL (`neuron.lark`, LALR(1)) and the AST parser (PR #1).
- Current sprint: the core solvers (NumPy/Numba codegen + Euler, RK4, RK45) with analytic tests passing (exponential decay, harmonic oscillator).

**How to use this doc with AI tools:** Each part (A, B, C) has its own requirements (`REQ-…`), a test table (`T-…`), and acceptance criteria. Paste one part at a time, using the role blocks marked **Prompt: Freebuff** and **Prompt: Cursor**. Freebuff always writes the failing tests first; Cursor implements until they pass. Don't paste the whole document into one prompt.

---

## 0. Sanity checks on the Phase 1 math spec (do before Phase 3)

`docs/math_spec.md` gives an Euler stability bound **dt < 0.055** and a Hopf current **I_H ≈ 0.29486**. Both numbers depend on (1) which FHN form is used and (2) the values of a, b, ε. I haven't shown either number is wrong. But I couldn't reproduce them with the textbook parameters, so check them before any solver test hard-codes them.

**What I checked (Python, Nov 17, 2026):**

| Form | Equations | a, b, ε | Result |
|---|---|---|---|
| A (FitzHugh "slow w") | v' = v − v³/3 − w + I, w' = ε(v + a − b·w) | 0.7, 0.8, 0.08 | Lower Hopf at I ≈ **0.3313** (where trace J = 0, i.e. 1 − v*² = εb, v* ≈ −0.9675). Euler limit at the resting fixed point (I = 0): dt < **4.65** |
| B (time-scaled "fast v") | v' = (v − v³/3 − w + I)/ε, w' = v + a − b·w | 0.7, 0.8, 0.08 | Euler limit at the rest point (I = 0): dt < **0.372**. On the limit cycle the bound is set by the local stiffness: dt < 2ε/(v_max² − 1). Simulated, \|v\| peaks at 1.97–1.99 for I = 0.35–1.0, giving dt < **0.054–0.058** (0.0555 at I = 0.5) |

**Likely explanation (please confirm against math_spec.md):** dt < 0.055 matches the form-B stiffness bound on the limit cycle (0.0555 at I = 0.5), not a bound at the fixed point. If so, it's correct, but it only applies to the time-scaled form, and it shifts with I. I_H ≈ 0.29486 doesn't match form A with (0.7, 0.8, 0.08), so the spec probably uses different a, b, ε or a different form. Pin down which.

**How to verify (add as `tests/engine/test_fhn_math_spec.py`):**
1. Write the exact form and the (a, b, ε) values from `math_spec.md` into a fixture.
2. **Fixed point:** solve the cubic v − v³/3 − (v + a)/b + I = 0 with `numpy.roots`. Take the real root(s). Then w* = (v* + a)/b.
3. **Hopf current:** find the I where trace J(v*(I)) = 0 and det J > 0, using `scipy.optimize.brentq` on trace(I). Check that the complex eigenvalue pair crosses Re λ = 0 there. Assert agreement with the stated I_H to 1e−4.
4. **Euler bound (linear):** for each eigenvalue λ, the bound is |1 + dt·λ| < 1 ⇔ dt < −2·Re λ / |λ|². Compute it at the fixed point. If the spec's bound is meant to hold on the limit cycle, use max over the cycle of the Jacobian's spectral radius instead.
5. **Empirical check:** run forward Euler at dt = 0.9·bound and at 1.1·bound for 10⁴ steps. Assert that the first stays bounded or matches RK45 (rtol 1e−6) to within 1e−2, and that the second diverges or shows large error. This turns the claim into a regression test.
6. Fix `math_spec.md` if needed, and note which form it uses.

---

## 1. Course mapping (from the Page's P1 NeuronLab row)

| Part | UCSD courses exercised | What you actually practice |
|---|---|---|
| A. Event-driven synapses | CSE 100 (Advanced Data Structures), CSE 101 (Algorithms), CSE 160 (Parallel Computing), MATH 170C (Numerical ODEs), MATH 20E/MATH 18 (exact matrix-exponential propagators), MATH 180B (Poisson inputs), COGS 17 / COGS 107A / BIPN 146 (synaptic transmission, delays), CSE 130/131 (extending the DSL grammar and codegen) | Binary heaps and ring buffers, O(log n) analysis, determinism, exact integration of linear ODEs between events, conduction delays |
| B. STDP | BIPN 164 (Computational Models & Theories), BIPN 147 (Computational Systems Neurobiology), COGS 101B (Learning, Memory & Attention), COGS 107B (Systems Neuroscience), MATH 180B (Poisson spike-train statistics), MATH 20B (integrals of the STDP window) | Hebbian/anti-Hebbian timing rules, synaptic traces, competition, stability of the weight distribution |
| C. Hopfield networks | BIPN 164, COGS 101B (associative memory), MATH 18 / MATH 170A (outer products, symmetric matrices), MATH 180B and COGS 3/COGS 18 (Monte-Carlo experiments and plotting), CSE 101 (complexity) | Attractor dynamics, Lyapunov/energy functions, capacity and phase transitions, finite-size effects |

---

## 2. Shared engine design

### 2.1 Suggested file layout (adapt to the current uv monorepo paths)

```
packages/engine/neuronlab/
  circuits/
    __init__.py
    events.py          # SpikeEvent, EventQueue (heap), RingBuffer
    network.py         # Network, Population, Projection (connectivity + delays)
    synapses.py        # exponential / alpha / conductance synapse kernels + exact propagators
    scheduler.py       # Clock-driven, event-driven, and hybrid run loops
    monitors.py        # SpikeMonitor, StateMonitor, WeightMonitor
  plasticity/
    __init__.py
    stdp.py            # PairSTDP (additive / multiplicative; all-to-all / nearest)
    triplet.py         # TripletSTDP (stretch)
  memory/
    __init__.py
    hopfield.py        # ClassicHopfield (Hebbian storage, energy, async/sync)
    capacity.py        # capacity-curve experiment runner
    modern.py          # ModernHopfield (stretch)
  dsl/                 # existing: neuron.lark, parser, AST
    grammar_ext/       # synapse/connect/plasticity blocks (Phase 3 grammar additions)
tests/engine/
  circuits/test_events.py, test_ring_buffer.py, test_exact_integration.py, test_delays.py, test_determinism.py
  plasticity/test_pair_stdp.py, test_stdp_traces.py, test_stdp_poisson_drift.py, test_triplet.py
  memory/test_hopfield_basic.py, test_hopfield_energy.py, test_hopfield_capacity.py (marked slow), test_modern_hopfield.py
  test_fhn_math_spec.py
benchmarks/
  bench_event_queue.py, bench_10k_network.py
```

### 2.2 Units and conventions (binding)
- Time in **ms**, voltage in **mV**, rates in **Hz** at the API boundary (internally, per-ms is fine, but convert in one place only).
- **Δt = t_post − t_pre** throughout. Positive means pre-before-post, which potentiates. Note that Song, Miller & Abbott (2000) define Δt the other way (t_pre − t_post). Our tests use the sign convention here.
- All randomness goes through a passed-in `numpy.random.Generator`. No global RNG.
- Floating point is float64. Optional Numba paths must match NumPy reference paths to `rtol=1e-12` on the deterministic tests.

---

## 3. Part A: Event-driven synaptic transmission with a priority queue

### 3.1 Background (what the design is based on)
- **Clock-driven** simulation updates every neuron every step dt. It's simple and vectorizes well, but spike times snap to the grid, and cost is O(N·T/dt) no matter how active the network is.
- **Event-driven** simulation advances state analytically from one event to the next. It's exact for models with closed-form solutions between events, and cost scales with the number of events. But it needs a priority queue and is awkward for nonlinear neurons. Brette et al. (2007) review both and the tradeoffs.
- **Hybrid** (what NEST and Brian2 effectively do): neurons are clock-driven, while spike *delivery* uses delay-aware buffers. NEST stores incoming input in per-neuron **ring buffers**, indexed by arrival step modulo buffer length. The minimum delay across the network sets the communication interval, so spikes created within one min-delay window can't affect each other inside it (Morrison et al., 2005). Brian2 schedules delayed synaptic events with a per-pathway spike queue, a circular structure over time steps (Stimberg, Brette & Goodman, 2019).
- **Exact integration** of linear subthreshold dynamics: for dx/dt = A·x + input, the step update is x(t+h) = e^{Ah}·x(t). This holds for any h, so it works between events or across a whole step (Rotter & Diesmann, 1999). The propagator e^{Ah} can be computed once per h.

### 3.2 Requirements
- **REQ-A1 EventQueue.** A binary min-heap (`heapq`) of `(t_deliver, seq, target_id, synapse_id, weight)`. `seq` is a strictly increasing global counter assigned at *push* time. It makes ordering deterministic when delivery times tie. Required operations: `push` O(log n), `pop` O(log n), `peek` O(1), `pop_until(t)` returns all events with t_deliver ≤ t in deterministic order.
- **REQ-A2 Tie-breaking.** Events with equal `t_deliver` come out in push order (FIFO). Within one time step, processing order is fixed: (1) deliver all due synaptic events, (2) integrate state, (3) detect threshold crossings, (4) apply resets, (5) apply plasticity updates, (6) push new spikes. Document this order in `scheduler.py`. Changing it is a breaking change.
- **REQ-A3 RingBuffer.** For clock-driven mode: per-target accumulators of length L = ceil(d_max/dt) + 1. A spike emitted at step k with delay d adds weight to slot (k + round(d/dt)) mod L. Delays must be ≥ dt. Raise `ValueError` otherwise, since a zero delay breaks causality inside one step.
- **REQ-A4 Delays.** Delays are given per projection (a scalar or an array). Delays that aren't multiples of dt are rounded to the grid in clock-driven mode, with a warning. Event-driven mode keeps them exact.
- **REQ-A5 Synapse kernels.** Current-based exponential (τ_s · dI/dt = −I; I ← I + w on arrival), alpha (two linear states), and conductance-based exponential (g decays the same way; the current g·(E − V) makes this nonlinear, so it's clock-driven only). For linear kernels with a LIF membrane, provide an exact propagator (closed form or `scipy.linalg.expm`).
- **REQ-A6 Three run modes.** Same `Network` object, `run(T, mode="clock"|"event"|"hybrid")`.
  - `clock`: ring buffers plus the existing solvers (Euler/RK4) at fixed dt.
  - `event`: heap plus exact propagators, linear models only. Nonlinear models (HH, Izhikevich, FHN) must raise `NotImplementedError` in this mode.
  - `hybrid`: neurons on the solver clock, spikes through the heap. Spike times get linear interpolation of the threshold crossing within a step (optional flag `precise_spikes=True`; see Hanuschkin et al., 2010).
- **REQ-A7 DSL integration.** Add grammar rules (in `grammar_ext/`, which must stay LALR(1); the existing 72 tests must still pass) for:
  ```
  synapse ExpSyn { tau_s = 5 ms; kind = current; }
  connect A -> B { synapse = ExpSyn; w = 0.5; delay = 1.5 ms; p = 0.1; }
  plasticity on A -> B { rule = stdp_pair; A_plus = 0.005; ... }
  ```
  These parse to new AST nodes `SynapseDecl`, `ConnectDecl`, and `PlasticityDecl`. Codegen emits a `Network` built from the existing neuron codegen.
- **REQ-A8 Monitors.** `SpikeMonitor` returns `(times[], ids[])` as NumPy arrays. `StateMonitor` records chosen variables at a stride. Both work in all three modes.
- **REQ-A9 Determinism.** The same seed and inputs give bit-identical spike rasters across runs and across NumPy vs Numba paths.
- **REQ-A10 Performance (a target, not a correctness gate).** 10,000 LIF neurons, 10% connectivity or fixed in-degree 1,000, 5 Hz average rate, 1 s of simulated time, clock mode, dt = 0.1 ms: under 60 s wall-clock on a laptop with the Numba path. Record the number in `benchmarks/`.

### 3.3 Required tests (write these first)

Reference model for analytic tests: LIF τ_m · dV/dt = −V + I_syn, τ_s · dI_syn/dt = −I_syn, with I_syn jumping by w at spike arrival. No threshold, V(0) = 0, τ_m = 20 ms, τ_s = 5 ms, w = 1. Closed form: **V(t) = w·τ_s/(τ_m − τ_s)·(e^{−t/τ_m} − e^{−t/τ_s})**.

| ID | Test | Expected outcome |
|---|---|---|
| T-A1 | Push events with times [3.0, 1.0, 2.0, 1.0] (the last two pushed in that order) | Pop order: t = 1.0 (first pushed), 1.0 (second pushed), 2.0, 3.0. `seq` decides ties |
| T-A2 | Push 10⁵ random-time events, pop all | Times are non-decreasing; the count is preserved |
| T-A3 | `pop_until(2.0)` on [1.0, 2.0, 2.0000001, 5.0] | Returns exactly 2 events |
| T-A4 | Ring buffer, dt = 0.1 ms, spike at step 10 (t = 1.0 ms), delay 1.5 ms | Weight shows up at step 25 (t = 2.5 ms) and nowhere else. The slot is cleared after it's read |
| T-A5 | Ring buffer with delay 0 or delay < dt | `ValueError` |
| T-A6 | Exact PSP: one input spike at t = 0, event mode | V(10 ms) = **0.1570651** (abs tol 1e−9). Peak time t* = τ_mτ_s/(τ_m − τ_s)·ln(τ_m/τ_s) = **9.241962 ms**; V(t*) = **0.1574901** |
| T-A7 | Same as T-A6, clock mode with RK4 at dt = 0.01 ms | Within 1e−6 of the closed form at t = 10 ms. Euler at dt = 0.01 ms: error under 1e−3, and it shrinks about 10× when dt drops 10× (first order) |
| T-A8 | Linearity: two spikes at t = 0 and t = 3 ms | V(t) = sum of shifted single-spike responses (tol 1e−9, event mode) |
| T-A9 | Two-neuron chain A → B, delay 2.0 ms, w large enough to make B fire once | B's first spike comes after A's spike plus 2.0 ms plus the analytic latency (compute from the closed form in the test). Event mode is exact to 1e−9. Clock mode at dt = 0.1 is within one dt |
| T-A10 | Determinism: 1,000-neuron random network with Poisson drive, seed 42, run twice; then Numba vs NumPy | Identical spike rasters, compared with `np.array_equal` |
| T-A11 | Poisson input generator at rate 20 Hz for 100 s | Mean ISI 50 ms ± 2%; ISI coefficient of variation 1.0 ± 0.03; KS test against an exponential distribution, p > 0.01 (MATH 180B tie-in) |
| T-A12 | Mode guard | `run(mode="event")` with an Izhikevich or HH neuron raises `NotImplementedError` |
| T-A13 | Grammar regression | The existing 72 Phase 2 tests pass. New snippets for `synapse`, `connect`, and `plasticity` parse to the expected AST; a malformed `connect` raises a parse error naming the line |

### 3.4 Acceptance criteria (Part A)
- T-A1 to T-A13 pass in CI (GitHub Actions). The benchmark from REQ-A10 is recorded, even if it misses the target.
- `docs/engine/events.md` explains the three modes, the within-step processing order, and the complexity: heap O(E log Q) for E events with queue size Q, versus ring buffer O(1) per delivery and O(L) memory per target.
- One example `.neuron` file (`examples/chain.neuron`) runs in all valid modes. A plot compares event vs clock V(t).

### 3.5 AI tool roles (Part A)
- **Freebuff:** write T-A1 to T-A13 as failing pytest files, plus fixtures and the CI marker `@pytest.mark.slow` for the benchmark.
  *Prompt: Freebuff* — "Using docs/phase3_spec.md Section 3.3, create failing pytest tests in tests/engine/circuits/. Use the exact expected numbers and tolerances in the table. Don't implement engine code."
- **Cursor:** implement `events.py`, `synapses.py`, `scheduler.py`, the grammar extension, and codegen; then the Numba kernels.
  *Prompt: Cursor* — "Implement REQ-A1 to REQ-A9 from docs/phase3_spec.md so the tests in tests/engine/circuits pass. Keep the processing order in REQ-A2 exactly. Don't edit the tests."
- **Claude (Sonnet):** review the LALR(1) grammar extension for conflicts and derive the exact propagator matrix for the alpha synapse.
- **Gemini Pro:** cross-check the closed-form PSP numbers and read the NEST and Brian2 docs on delays to confirm REQ-A3 and REQ-A6 behave the same way.
- **Grok (manager):** tracks the Party issues, sets the merge order (A → B → C), reviews the benchmark.

---

## 4. Part B: Spike-timing-dependent plasticity (STDP)

### 4.1 Equations
**Pair-based exponential window** (Bi & Poo, 1998 measured the window; Song, Miller & Abbott, 2000 gave the model), with Δt = t_post − t_pre:

- Δw = +A₊ · e^{−Δt/τ₊} if Δt > 0 (potentiation)
- Δw = −A₋ · e^{+Δt/τ₋} if Δt < 0 (depression)
- Δt = 0 is no change by convention (document this choice).

**Canonical parameters (Song, Miller & Abbott, 2000):** τ₊ = τ₋ = 20 ms; A₊ = 0.005; A₋/A₊ = 1.05, so A₋ = 0.00525. Amplitudes are fractions of g_max, so each change is Δg = g_max · F(Δt). Weights are hard-clipped to [0, g_max], with g_max = 0.015 (in units of the leak conductance) in most of their simulations. They require A₋τ₋ > A₊τ₊ (the window's integral is negative) so that uncorrelated activity weakens synapses overall. Bi & Poo (1998) report potentiation for pre-before-post and depression for post-before-pre within a window of about ±20 ms in cultured hippocampal neurons.

**Weight dependence**
- *Additive (hard bounds):* Δw = g_max·F(Δt), then clip to [0, g_max]. Weights end up bimodal at the bounds (Song et al., 2000).
- *Multiplicative (soft bounds):* Δw₊ = A₊(w_max − w)·e^{−Δt/τ₊}; Δw₋ = −A₋·w·e^{Δt/τ₋}. Weights end up unimodal (van Rossum, Bi & Turrigiano, 2000).
- *Interpolating (optional):* Δw₊ = A₊(1 − w)^μ·…, Δw₋ = −A₋·w^μ·… on normalized w ∈ [0, 1]. μ = 0 is additive, μ = 1 is multiplicative (Gütig et al., 2003).

**Trace implementation** (online, O(1) per spike; Morrison, Diesmann & Gerstner, 2008):
- Pre trace x: dx/dt = −x/τ₊. Post trace y: dy/dt = −y/τ₋. Decay traces analytically between events: x ← x·e^{−Δ/τ}.
- On a **pre spike** (at the synapse, meaning after the axonal delay if `delay_at="axon"`): w ← w − A₋·y, then the x update.
- On a **post spike**: w ← w + A₊·x, then the y update.
- **All-to-all:** x ← x + 1 (contributions add up, so every pair counts).
- **Nearest-neighbor (symmetric):** x ← 1 (reset, so only the most recent spike counts).
- Delay convention: the default is "dendritic delay 0, axonal delay = connection delay", so the pre spike reaches the synapse at t_pre + d. State this in the docstring.

**Triplet rule (stretch; Pfister & Gerstner, 2006).** Traces r₁ (τ₊), r₂ (τ_x) on the pre side, o₁ (τ₋), o₂ (τ_y) on the post side.
- On a post spike: w ← w + r₁·(A₂⁺ + A₃⁺·o₂(t⁻)), then o₁, o₂ update.
- On a pre spike: w ← w − o₁·(A₂⁻ + A₃⁻·r₂(t⁻)), then r₁, r₂ update.
- Parameters (Table 3, visual cortex, all-to-all, full model): τ₊ = 16.8 ms, τ₋ = 33.7 ms (both fixed from Bi & Poo, 2001), A₂⁺ = 5×10⁻¹⁰, A₃⁺ = 6.2×10⁻³, A₂⁻ = 7×10⁻³, A₃⁻ = 2.3×10⁻⁴, τ_x = 101 ms (the paper puts this in parentheses because the fit is insensitive to it), τ_y = 125 ms. Minimal visual-cortex all-to-all model: A₂⁺ = 0, A₃⁺ = 6.5×10⁻³, A₂⁻ = 7.1×10⁻³, A₃⁻ = 0, τ_y = 114 ms. Table 4 has a hippocampal set (A₂⁺ = 6.1×10⁻³, A₃⁺ = 6.7×10⁻³, A₂⁻ = 1.6×10⁻³, A₃⁻ = 1.4×10⁻³, τ_x = 946 ms, τ_y = 27 ms). Never mix rows: amplitudes and time constants were fitted together. These values match NEST's `stdp_triplet_synapse` defaults (checked against the NEST source).

### 4.2 Requirements
- **REQ-B1** `PairSTDP(A_plus, A_minus, tau_plus, tau_minus, w_min, w_max, weight_dependence="additive"|"multiplicative", interaction="all_to_all"|"nearest")`. The defaults are Song et al. (2000).
- **REQ-B2** Uses the event/trace machinery from Part A. Weights update only at spike events, never every step. This works in all three run modes.
- **REQ-B3** Bounds are always enforced after every update. Additive uses hard clipping; multiplicative stays in bounds by construction (assert it).
- **REQ-B4** Plasticity can be switched on or off per projection with a `plastic` flag, and through the DSL `plasticity` block (REQ-A7).
- **REQ-B5** `WeightMonitor` records chosen synapses' w(t) at events or at a stride.
- **REQ-B6 (stretch)** `TripletSTDP` with the four named parameter sets above as constructors (`visual_cortex_full`, `visual_cortex_minimal`, `hippocampal_full`, …).
- **REQ-B7 Demo experiment:** Song et al. (2000)-style competition. One LIF neuron with N = 1,000 excitatory Poisson inputs (rates set so the output neuron fires), additive STDP. After long enough runs, the weight histogram is bimodal at 0 and g_max. Correlated-input groups win. This is a qualitative acceptance test; there's no exact number to match.

### 4.3 Required tests

All tests use A₊ = 0.005, A₋ = 0.00525, τ = 20 ms, w_max = 1 (so the numbers below are fractions of w_max), and w₀ = 0.5 unless stated.

| ID | Test | Expected outcome |
|---|---|---|
| T-B1 | Single pair, Δt = +10 ms, additive | Δw = 0.005·e^{−0.5} = **0.0030327** (tol 1e−7) |
| T-B2 | Single pair, Δt = −10 ms, additive | Δw = −0.00525·e^{−0.5} = **−0.0031843** |
| T-B3 | Single pair, Δt = +20 ms | Δw = 0.005·e^{−1} = **0.0018394** |
| T-B4 | Window integral A₊τ₊ − A₋τ₋ (numerical quadrature of F) | **−0.005 ms** (tol 1e−6). Negative, as Song et al. require |
| T-B5 | All-to-all: pre at 0 and 5 ms, post at 10 ms | Δw = 0.005·(e^{−0.5} + e^{−0.25}) = **0.0069267** |
| T-B6 | Nearest-neighbor, same spikes as T-B5 | Δw = 0.005·e^{−0.25} = **0.0038940** |
| T-B7 | Multiplicative, w₀ = 0.5, Δt = +10 ms | Δw = 0.005·(1 − 0.5)·e^{−0.5} = **0.0015163**. For Δt = −10 ms: −0.00525·0.5·e^{−0.5} = **−0.0015921** |
| T-B8 | Additive hard bound: w₀ = 0.999, 10 pre→post pairs at Δt = +1 ms | w ends at exactly 1.0, never above |
| T-B9 | Lower bound: w₀ = 0.001, 10 post→pre pairs | w ends at exactly 0.0, never below |
| T-B10 | Trace vs brute force: random pre/post trains (seed 0, 10 Hz each, 10 s), all-to-all | The trace result equals an O(n²) sum over all pairs of F(t_post − t_pre), within 1e−10 |
| T-B11 | Poisson drift (marked slow): independent 10 Hz pre and post trains, all-to-all, no bounds, T = 2,000 s, 5 seeds | Mean dw/dt ≈ ρ_pre·ρ_post·(A₊τ₊ − A₋τ₋) = 100 Hz²·(−5×10⁻⁶ s) = **−5.0×10⁻⁴ per s**. Assert that the 5-seed mean is within ±1.5×10⁻⁴. (A prototype check got −5.2×10⁻⁴, SD 1.6×10⁻⁴ across seeds.) |
| T-B12 | Axonal delay 3 ms: pre emitted at 0, post at 10 | Effective Δt = 10 − 3 = 7 ms, so Δw = 0.005·e^{−0.35} = **0.0035234** |
| T-B13 (stretch) | Triplet, visual-cortex full: pre at 0, post at 10 and 20 ms | Δw at post 1 = e^{−10/16.8}·5×10⁻¹⁰ ≈ 2.76×10⁻¹⁰. Δw at post 2 = e^{−20/16.8}·(5×10⁻¹⁰ + 6.2×10⁻³·e^{−10/125}) = **1.74033×10⁻³**. Total **1.74033×10⁻³** (rtol 1e−5). With A₃⁺ = 0 the total collapses to about 4.3×10⁻¹⁰ (shows the triplet term does the work) |
| T-B14 (stretch) | Triplet, post at 0, pre at 10 and 20 ms | Total Δw = −e^{−10/33.7}·7×10⁻³ − e^{−20/33.7}·(7×10⁻³ + 2.3×10⁻⁴·e^{−10/101}) = **−9.1846×10⁻³** |
| T-B15 (stretch) | BCM mapping, minimal triplet, Poisson ρ_pre = 10 Hz, ρ_post ∈ {5, 10, 20, 40} Hz | Mean drift ≈ ρ_pre·ρ_post·(−A₂⁻τ₋ + A₃⁺τ₊τ_y·ρ_post) (Pfister & Gerstner, 2006). Sign flips from negative to positive at ρ_post = A₂⁻τ₋/(A₃⁺τ₊τ_y); assert the simulated crossing is within 20% of that |

### 4.4 Acceptance criteria (Part B)
- T-B1 to T-B12 pass; T-B13 to T-B15 pass if the stretch is done.
- The REQ-B7 notebook (`notebooks/phase3_stdp_competition.ipynb`) shows the weight histogram over time: bimodal for additive, unimodal for multiplicative. It's saved as a figure in `docs/figures/`.
- The docstrings state the Δt sign convention and the delay convention.

### 4.5 AI tool roles (Part B)
- **Freebuff:** T-B1 to T-B15 as failing tests, plus the brute-force reference function for T-B10.
- **Cursor:** `stdp.py`, `triplet.py`, and wiring into the scheduler's step 5 (REQ-A2); then the Numba kernel for the trace updates.
- **Claude (Opus):** derive the Poisson-drift and BCM formulas used in T-B11 and T-B15 step by step, and check the sign conventions against the papers.
- **Gemini Pro:** read Song et al. (2000) and Pfister & Gerstner (2006) in full and confirm every parameter in Section 4.1 against the PDFs, then sign off in the PR.
- **Grok:** reviews the competition notebook and decides whether the stretch is worth doing this phase.

---

## 5. Part C: Hopfield networks (associative memory)

### 5.1 Equations
- Binary states s_i ∈ {−1, +1}, i = 1…N. Patterns ξ^μ, μ = 1…p, with independent random ±1 entries.
- **Hebbian storage** (Hopfield, 1982): W_ij = (1/N)·Σ_μ ξ_i^μ ξ_j^μ, W_ii = 0, W symmetric.
- **Energy:** E(s) = −½·Σ_{i≠j} W_ij s_i s_j (add −Σ θ_i s_i if thresholds are used; default θ = 0).
- **Asynchronous update:** pick i (random permutation each sweep), h_i = Σ_j W_ij s_j, s_i ← sign(h_i), with the tie rule sign(0) = +1. Document it, or keep s_i on ties; choose one and test it. Because W is symmetric with a zero diagonal, each flip can only lower E or leave it the same, so dynamics reach a fixed point (Hopfield, 1982).
- **Synchronous update:** s ← sign(W·s). Energy is not guaranteed to decrease, and 2-cycles are possible.
- **Overlap:** m^μ = (1/N)·Σ_i ξ_i^μ s_i.
- **Capacity:** with p = αN random patterns, retrieval states exist for α < α_c ≈ **0.138** (replica-symmetric, T = 0; Amit, Gutfreund & Sompolinsky, 1985). At α_c the retrieval overlap is about m ≈ 0.967 (about 1.5% wrong bits). The states become global minima only for α < 0.05. A one-step replica-symmetry-breaking analysis moves α_c to about 0.144 (Crisanti, Amit & Gutfreund, 1986). For **error-free** recall of every bit, the much smaller scaling p ≲ N/(2 ln N) applies (McEliece et al., 1987); that's about 72 patterns at N = 1,000.
- **Spurious states:** symmetric mixtures such as sign(ξ¹ + ξ² + ξ³) are also stable at low load; their overlap with each component is about 0.5. So are sign-reversed patterns −ξ^μ (E is symmetric under s → −s) and, at high load, spin-glass states (Amit, Gutfreund & Sompolinsky, 1985).

### 5.2 Requirements
- **REQ-C1** `ClassicHopfield(N)` with `store(patterns)` (Hebbian rule; the diagonal is forced to zero), `energy(s)`, `update_async(s, rng, max_sweeps)`, `update_sync(s, max_steps)`, `overlap(s, patterns)`. Async stops when a full sweep makes no flips.
- **REQ-C2** Vectorized storage W = XᵀX/N in O(pN²) time and O(N²) memory. Async updates maintain the local field h incrementally (on a flip of s_i, h += 2·s_i·W[:, i]), so a sweep costs O(N²) rather than O(N³). Provide a Numba path.
- **REQ-C3** `capacity.py`: `run_capacity_curve(N_list, alpha_list, trials, flip_frac=0.0, rng)`. For each (N, α), store p = round(αN) patterns, start from pattern 1 (optionally with a fraction of bits flipped), run async to convergence, and record the final |m¹|. It returns a tidy DataFrame (N, α, trial, m, sweeps, converged). Plot mean m vs α for each N, with the theoretical α_c = 0.138 line.
- **REQ-C4** Optional sparse/biased patterns and a stochastic (Glauber, temperature T) update are stretch goals only.
- **REQ-C5 (stretch, modern Hopfield; Ramsauer et al., 2020):** continuous states ξ ∈ ℝ^d, stored patterns as columns of X ∈ ℝ^{d×p}, update **ξ_new = X·softmax(β·Xᵀξ)**, energy E = −lse(β, Xᵀξ) + ½ξᵀξ + β⁻¹·log p + ½M², with M the largest pattern norm. Show one-step retrieval and storage far beyond 0.138·d. Related background: Krotov & Hopfield (2016), "Dense associative memory".

### 5.3 Required tests

| ID | Test | Expected outcome |
|---|---|---|
| T-C1 | `store` on 3 random patterns, N = 100 | W is symmetric, diag(W) = 0, and W = XᵀX/N off-diagonal (tol 1e−12) |
| T-C2 | One stored pattern, start with 20% of bits flipped, async | Converges to ξ or −ξ with \|m\| = 1.0 exactly within 2 sweeps |
| T-C3 | Energy is non-increasing (async), N = 200, p = 20, 20 seeds, random start | E is recorded after every single flip, and every ΔE ≤ 1e−12. A final sweep has no flips |
| T-C4 | Each flip's ΔE matches the formula | For a flip of s_i, ΔE = −(s_i^{new} − s_i^{old})·h_i = 2·s_i^{old}·h_i (≤ 0 when the flip follows sign(h_i)). Checked against the direct energy difference to 1e−10 |
| T-C5 | Synchronous 2-cycle: N = 2, W = [[0,1],[1,0]], s₀ = (+1, −1) | s₁ = (−1, +1), s₂ = (+1, −1). `update_sync` detects the cycle and returns `converged=False, cycle_length=2` |
| T-C6 | Sign symmetry | If s is a fixed point, so is −s, and E(−s) = E(s) |
| T-C7 | Mixture state: N = 2,000, p = 3 (low load), s = sign(ξ¹ + ξ² + ξ³) | Overlap with each pattern is within 0.5 ± 0.05 (a prototype got 0.499, 0.490, 0.500), and s is a fixed point of async updates (allow ≤ 0.5% of bits to flip, since finite N makes it nearly but not exactly stable) |
| T-C8 | Low load recall: N = 1,000, α = 0.05 (p = 50), start at ξ¹, 10 seeds | Mean final m ≥ **0.995** (prototype: 1.000, SD 0.000) |
| T-C9 | Moderate load: N = 1,000, α = 0.10 (p = 100), 10 seeds | Mean final m ≥ **0.98** (prototype: 0.997, SD 0.001) |
| T-C10 | Overload: N = 1,000, α = 0.20 (p = 200), 10 seeds | Mean final m ≤ **0.65** (prototype: 0.449, SD 0.18) |
| T-C11 (slow) | Capacity curve: N ∈ {250, 500, 1000}, α from 0.05 to 0.25 in steps of 0.01, ≥ 20 trials each | (a) Mean m(α) mostly decreases with α. (b) For N = 1,000 the α where mean m first drops below 0.9 is in **[0.12, 0.18]** (prototype: m = 0.933 at α = 0.15 and 0.776 at α = 0.16). (c) The drop gets sharper as N grows, measured as the 0.9→0.5 transition width. Assert only (a) and (b) strictly; (c) is a reported metric |
| T-C12 | Performance | One async sweep at N = 2,000 using the incremental field takes under 0.5 s on the Numba path (benchmark, not a correctness gate) |
| T-C13 (stretch) | Modern Hopfield: d = 64, p = 1,000 random ±1 patterns, β ∈ {0.5, 1.0}, 200 queries each with 6 of 64 bits flipped, one update step | sign(ξ_new) equals the original pattern in ≥ **99%** of queries (prototype: 100% at both β). Note p/d ≈ 15.6, far above the classical 0.138 |
| T-C14 (stretch) | Modern Hopfield with β → 0 | ξ_new → the mean of the stored patterns (tol 1e−3 at β = 1e−6) |

**Prototype source:** the numbers marked "prototype" came from a quick NumPy script (async, random-permutation sweeps, sign(0) = +1, start exactly at ξ¹, up to 20 sweeps). Finite-size results vary by seed, which is why the thresholds above have deliberate slack. Don't tighten them without rerunning with ≥ 50 trials.

### 5.4 Acceptance criteria (Part C)
- T-C1 to T-C12 pass (T-C11 runs under the `slow` marker in a nightly CI job). T-C13 and T-C14 pass if the stretch is done.
- `docs/figures/hopfield_capacity.png`: m vs α for 3 values of N, with lines at α = 0.138 and α = 0.05, and error bars (bootstrap 95% CI).
- `notebooks/phase3_hopfield.ipynb`: storage, recall from noisy cues, energy trace, spurious mixture demo, capacity curve. A short paragraph compares the curve with Amit et al. (1985) and explains the finite-N smoothing.

### 5.5 AI tool roles (Part C)
- **Freebuff:** T-C1 to T-C14 as failing tests, plus the nightly CI job for `slow`.
- **Cursor:** `hopfield.py`, `capacity.py`, `modern.py`, Numba incremental-field kernels.
- **Claude (Opus):** a short derivation for the notebook explaining why async dynamics are a Lyapunov descent and why α_c ≈ 0.138 (a signal-to-noise argument plus the replica result, cited rather than re-derived).
- **Gemini Pro:** look at the capacity plot (image input) and check it against Figure 1 of Amit et al. (1985). Confirm Ramsauer et al.'s update rule and energy against the paper.
- **Grok:** run the larger capacity sweep and review the figures.

---

## 6. Phase 3 definition of done
1. All required tests (non-stretch) pass in CI on `main`. The `slow` tests pass in the nightly run.
2. The Section 0 FHN sanity test is in place, and `math_spec.md` is either confirmed or corrected.
3. Three notebooks/figures exist: event vs clock PSP comparison, STDP weight competition, Hopfield capacity curve.
4. `docs/engine/` has a page for each part (events, plasticity, memory) with references.
5. No FastAPI or frontend changes in Phase 3 PRs. CI fails a Phase 3 PR that touches `apps/api/` or the frontend (optional path filter).
6. Benchmarks recorded for REQ-A10 and T-C12.

## 7. Future API hooks (not in Phase 3 scope; for the backend later)

The engine should expose these as plain Python functions or classes now, so a later FastAPI layer is a thin wrapper:

| Future endpoint (illustrative) | Engine function it wraps | Data contract to keep stable |
|---|---|---|
| `POST /circuits/run` | `Network.from_dsl(src).run(T, mode, seed)` | Input: `.neuron` source text, `T_ms`, `dt_ms`, `mode`, `seed`, monitor spec. Output: run ID, spike arrays (times_ms, ids), sampled state traces, final weights, engine version, wall time |
| `WS /circuits/{id}/spikes` (stream) | A run loop generator, `Network.run_iter(chunk_ms)`, that yields per-chunk spikes | A chunk is `{t_start_ms, t_end_ms, times_ms[], ids[]}`. Chunks are ordered and gap-free, so the engine needs a chunked/iterator run mode (worth designing for now, but not required in Phase 3) |
| `POST /circuits/validate` | DSL parse plus a semantic check only | A list of `{line, col, message}` errors |
| `POST /plasticity/stdp/window` | `PairSTDP.window(dt_array)` | Δt grid in, Δw out, for UI plots |
| `POST /hopfield/train` | `ClassicHopfield.store` / `ModernHopfield` | Patterns as base64-packed ±1 bit arrays or a list of lists, plus N and β. Returns a model ID and summary stats (p/N) |
| `POST /hopfield/recall` | `update_async` / `update_sync` / modern update | Query pattern, noise level, max sweeps, seed. Returns the final state, overlaps, energy trace, converged flag |
| `POST /hopfield/capacity` (async job) | `run_capacity_curve` | Job ID, then the tidy result table and a plot-ready summary |

Engine requirements these imply (already covered above): JSON-serializable result dataclasses, seeds everywhere, no global state, and an engine version string in every result.

## 8. References (checked Nov 17, 2026)
- Amit, D. J., Gutfreund, H., & Sompolinsky, H. (1985). Storing infinite numbers of patterns in a spin-glass model of neural networks. *Physical Review Letters, 55*(14), 1530–1533. https://doi.org/10.1103/PhysRevLett.55.1530
- Bi, G.-Q., & Poo, M.-M. (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type. *Journal of Neuroscience, 18*(24), 10464–10472. https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998
- Brette, R., et al. (2007). Simulation of networks of spiking neurons: a review of tools and strategies. *Journal of Computational Neuroscience, 23*(3), 349–398. https://doi.org/10.1007/s10827-007-0038-6
- Crisanti, A., Amit, D. J., & Gutfreund, H. (1986). Saturation level of the Hopfield model for neural network. *Europhysics Letters, 2*(4), 337–341. https://doi.org/10.1209/0295-5075/2/4/012
- Gütig, R., Aharonov, R., Rotter, S., & Sompolinsky, H. (2003). Learning input correlations through nonlinear temporally asymmetric Hebbian plasticity. *Journal of Neuroscience, 23*(9), 3697–3714.
- Hanuschkin, A., Kunkel, S., Helias, M., Morrison, A., & Diesmann, M. (2010). A general and efficient method for incorporating precise spike times in globally time-driven simulations. *Frontiers in Neuroinformatics, 4*, 113.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS, 79*(8), 2554–2558. https://doi.org/10.1073/pnas.79.8.2554
- Krotov, D., & Hopfield, J. J. (2016). Dense associative memory for pattern recognition. *Advances in Neural Information Processing Systems 29*.
- McEliece, R. J., Posner, E. C., Rodemich, E. R., & Venkatesh, S. S. (1987). The capacity of the Hopfield associative memory. *IEEE Transactions on Information Theory, 33*(4), 461–482.
- Morrison, A., Mehring, C., Geisel, T., Aertsen, A., & Diesmann, M. (2005). Advancing the boundaries of high-connectivity network simulation with distributed computing. *Neural Computation, 17*(8), 1776–1801.
- Morrison, A., Diesmann, M., & Gerstner, W. (2008). Phenomenological models of synaptic plasticity based on spike timing. *Biological Cybernetics, 98*(6), 459–478.
- Pfister, J.-P., & Gerstner, W. (2006). Triplets of spikes in a model of spike timing-dependent plasticity. *Journal of Neuroscience, 26*(38), 9673–9682. https://doi.org/10.1523/JNEUROSCI.1425-06.2006 (parameters in Tables 3–4; cross-checked against NEST `stdp_triplet_synapse` defaults)
- Ramsauer, H., et al. (2020). Hopfield networks is all you need. arXiv:2008.02217 (ICLR 2021).
- Rotter, S., & Diesmann, M. (1999). Exact digital simulation of time-invariant linear systems with applications to neuronal modeling. *Biological Cybernetics, 81*, 381–402.
- Song, S., Miller, K. D., & Abbott, L. F. (2000). Competitive Hebbian learning through spike-timing-dependent synaptic plasticity. *Nature Neuroscience, 3*(9), 919–926. https://doi.org/10.1038/78829
- Stimberg, M., Brette, R., & Goodman, D. F. M. (2019). Brian 2, an intuitive and efficient neural simulator. *eLife, 8*, e47314. https://doi.org/10.7554/eLife.47314
- van Rossum, M. C. W., Bi, G.-Q., & Turrigiano, G. G. (2000). Stable Hebbian learning from spike timing-dependent plasticity. *Journal of Neuroscience, 20*(23), 8812–8821.

**Verification notes:** I checked the Song et al. (2000) parameters against the paper text, Pfister & Gerstner (2006) Tables 3–4 against the journal's table page and the NEST source, and Amit et al. (1985) α_c = 0.138, m = 0.967, and the α < 0.05 ground-state result against the PRL text. Crisanti et al. (1986) gives 0.144. For the rest (Brian2/NEST internals, Rotter & Diesmann, Hanuschkin, Morrison 2005/2008, Gütig, McEliece, Krotov, Ramsauer), the bibliographic details are from memory and standard sources; Gemini Pro should confirm the DOIs and pages in the PR review (Section 4.5).
