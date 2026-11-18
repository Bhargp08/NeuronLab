# NL-00 Phase 0 audit

**Status:** reconciled by the owner (01:16 UTC) on the basis of §6. NL-01 not
started. The spec corrections of §6.6 are applied in a PR (engineer, Sonnet 5.5)
and still need architect (Opus) re-verification before merge.
**Date:** 2026-11-18
**Scope of this document:** repository and engineering audit (§1–§5, §7–§9) and
the architect's (Opus) math verdict (§6). The owner skipped the newer-spec
comparison: this audit supersedes it.

## 1. Provenance and model

| Item | Value |
| --- | --- |
| Repository | `Bhargp08/NeuronLab` (private, default branch `main`) |
| Workspace remote | `origin https://github.com/Bhargp08/NeuronLab` (fetch and push) — matches the assignment |
| Audited commit | `main` = `origin/main` = `1f3fd4e` ("Merge pull request #1 …") |
| Audit branch | `ab/20261118-003624-a4bd1d23` (based on `1f3fd4e`) |
| Engineering auditor | engineer agent, effective model **Opus 5.5** (`claude-opus-5-5`) |
| Model mismatch | The original request asked for engineer **Sonnet**. The owner explicitly approved Opus 5.5 for NL-00 only (00:54 UTC). The engineer must be switched to Sonnet before NL-01. |
| Excluded evidence | `AUDIT-draft.md` from the earlier wrong-repository session is blocked and was **not** used. It is not present in this workspace. |

## 2. Branches, refs and WIP

| Ref | Commit | Notes |
| --- | --- | --- |
| `origin/main` | `1f3fd4e` | Merge of PR #1 on top of `20f6f0b` (scaffold) |
| `origin/ab/20261117-201526-4f610a08` | `73dcb85` | PR #1 head, **merged**; branch still exists (stale) |
| `refs/pull/1/head` | `73dcb85` | PR #1 "Add .neuron model description language grammar", MERGED |
| `refs/skipper/wip/4f610a08-…` | `e8772dd` | WIP checkpoint on top of `73dcb85`; **no file diff vs `main`** |
| `refs/skipper/wip/801a56f4-…` | `356d3f1` | WIP checkpoint on top of the initial commit `5df3826`; empty |
| `refs/skipper/wip/f16ba318-…` | `c76b6f7` | Math spec session checkpoint on top of `5df3826`; **empty commit, no files** |
| `refs/skipper/wip/a4bd1d23-…` | `0db1886` | This session; empty checkpoint before this audit |

History of `main`: `5df3826` Initial commit → `20f6f0b` scaffold (pushed directly
to `main`, no PR) → `1f3fd4e` merge of PR #1. There are no unmerged branches or
WIP refs that carry code or docs that `main` lacks.

## 3. Repository contents (at `1f3fd4e`)

| Area | Files | Findings |
| --- | --- | --- |
| Workspace config | `pyproject.toml`, `uv.lock`, `.python-version` (3.10) | uv workspace; root package `neuronlab` (dep `lark>=1.1`), member `apps/*`. Dev group: `pytest`, `httpx`, `interegular`. |
| API | `apps/api/src/neuronlab_api/{main.py,api/health.py}` | FastAPI app with only `GET /health` → `{"status":"ok","version":"0.1.0"}`. |
| Language | `neuronlab/lang/{neuron.lark,nodes.py,parser.py}` | LALR(1) Lark grammar for `.neuron` files (parameter, state, `dX/dt` equation, `on cond:` events) and a frozen-dataclass AST. Parse only: no semantic checks, evaluation or code generation. |
| Examples | `examples/{fitzhugh_nagumo,hodgkin_huxley,izhikevich}.neuron` | All three parse (see the tests). |
| Tests | `apps/api/tests/test_health.py`, `tests/test_neuron_language.py` | 72 tests: health check and one placeholder `test_dummy`; grammar/AST tests. |
| Docs | `README.md`, `docs/math_spec.md` (NL-FHN-1.0) | The spec is marked "normative". |
| CI | `.github/workflows/ci.yml` | Ubuntu, `setup-uv@v5`, Python 3.10, `uv sync --frozen --all-packages`, `uv run --frozen --all-packages pytest`. Runs on pushes to `main` and on PRs. |

### 3.1 Gaps against `docs/math_spec.md`

The spec describes behaviour that **does not exist in code** yet. This is expected
for Phase 0, but it means none of the spec's acceptance criteria are tested:

- No FHN model code: no equilibrium/Cardano solver, Jacobian or trace/determinant
  classification, `hopf_current`, RK4 integrator, spike detection or
  period estimate (spec §5–§8). A search for `simulate`, `epsilon` or `rk4` in
  `*.py` finds nothing.
- No `POST /simulate` endpoint or the 422 validation rules from §4 and §10.
- The six acceptance tests in §9 are not implemented.
- `.neuron` files are parsed but cannot be simulated. Nothing connects the
  language to a solver.

### 3.2 Engineering observations (non-math)

1. `examples/fitzhugh_nagumo.neuron` starts at `v = -1.2, w = -0.62`. The spec's
   default initial condition is `(0, 0)` (§7, §9), and its parameters are fixed
   at `I = 0.5`. When it is executed later, the example will not reproduce the
   §9 reference rows unless the initial state is overridden. Consistency is for
   the owner to decide; it is not a defect today.
2. `apps/api/tests/test_health.py::test_dummy` is a placeholder (`assert True`).
3. `0.1.0` is defined both in `neuronlab_api.__version__` and in
   `apps/api/pyproject.toml`; `test_health` hard-codes `"0.1.0"`, so a version
   bump touches three places.
4. Test run warning: `StarletteDeprecationWarning: Using httpx with
   starlette.testclient is deprecated; install httpx2 instead` (from the
   locked starlette 1.7.0). It doesn't break anything now, but it's worth
   tracking.
5. Plain `uv sync` / `uv run pytest` (without `--all-packages`) fails during
   collection with `ModuleNotFoundError: No module named 'fastapi'`. The README
   documents this, and CI uses `--all-packages`.
6. The merged branch `ab/20261117-201526-4f610a08` was not deleted.
7. The scaffold commit `20f6f0b` went to `main` without a PR. Branch protection
   status could not be read (`GET …/branches/main/protection` → HTTP 403,
   "Resource not accessible by integration").
8. No linter, type checker or coverage in CI. That's acceptable for Phase 0;
   it's noted so the owner can decide on it for Phase 1.

## 4. Baseline uv commands (exact results)

Environment: uv 0.13.7, CPython 3.10.22 (downloaded by uv),
`UV_CACHE_DIR`/`UV_PYTHON_INSTALL_DIR` under `/var/lib/party`. Locked versions:
lark 1.3.1, fastapi 0.162.5.

| Command | Exit | Result |
| --- | --- | --- |
| `uv lock --check` | 0 | `Resolved 38 packages in 1ms` — lockfile is current |
| `uv sync --frozen --all-packages` | 0 | Environment created; all packages installed |
| `uv run --frozen --all-packages pytest` | 0 | `72 passed, 1 warning in 1.32s` |
| `uv sync --frozen` then `uv run --frozen pytest` | 2 | `ERROR apps/api/tests/test_health.py` — `ModuleNotFoundError: No module named 'fastapi'` (expected, see §3.2.5) |

GitHub Actions (`gh run list`): all three CI runs succeeded —
`44168600240` (scaffold, push to `main`), `44170316862` (PR #1),
`44170818660` (merge of PR #1, push to `main`).

## 5. Inaccessible inputs (not fabricated)

- **Newer FitzHugh–Nagumo math spec (Party session `f16ba318-…`):**
  `party session view f16ba318-c854-4877-913b-4fd7b62ff2fd` returns
  HTTP 403 "Session is not in the same project; access denied". That session's
  only repository checkpoint (`c76b6f7`) is an empty commit on top of the initial
  commit, so the newer spec text is **not available** to this audit.
- **Master handoff:** not found in the repository, the thread or any accessible
  session. Not available.
- **Phase 3 requirements:** not found in the repository, the thread or any
  accessible session. Not available.
- **Replacement-session attachment** the owner mentioned: not included in this
  session and not read.

## 6. Math spec verification — architect (Opus) verdict

**Verifier:** architect agent, effective model **Opus 5.5** (`claude-opus-5-5`).
That satisfies the Opus-only math gate. No Fable involvement.
**Object verified:** committed `docs/math_spec.md` (NL-FHN-1.0) at `963cd87`
(unchanged since `1f3fd4e`).
**Comparison against the newer spec:** **not possible.** `party session view
f16ba318-…` also returns HTTP 403 for the architect ("Session is not in the same
project"), and the `f16ba318` WIP ref is an empty commit (§2). Nothing below
claims to compare against, or reproduce, the newer text. The owner must supply it
for that comparison.

**Verdict: NOT APPROVED as normative.** The model equations (§3.1), the
equilibrium algebra (§5.2) and the limit-cycle period/envelope table (§9) are
correct. However, the **linear-stability layer (§6.1–6.3) does not belong to the
§3.1 equations**: every derived quantity built on it is wrong. That covers the
Jacobian, `T`, `D`, `v_H`, `I_H`, the `λ`/type columns of §9, the Euler bound in
§8.1, and acceptance tests 2, 3 and 5. The first Lyapunov coefficient is absent,
and the default Hopf turns out to be **subcritical**, a fact the spec does not
state.

### 6.1 Method and evidence

- **Analytic quantities:** `mpmath` at 50 significant digits. Equilibria were
  computed twice, by the closed-form Cardano/trigonometric formula and by
  `mpmath.polyroots`; they agree to all printed digits, with `|φ(v*)| < 1e-49`.
- **First Lyapunov coefficient:** derived in closed form by hand (Kuznetsov
  formula), then cross-checked against an independent generic numerical
  evaluation. That evaluation uses `numpy.linalg.eig` eigenvectors with `|q| = 1`
  and `⟨p, q⟩ = 1`. The two agree to 1e-15.
- **Trajectories:** hand-written RK4 exactly as §8.2, run at `dt = 1e-3` and at
  `dt = 5e-4`, from `(0, 0)` with `t_end = 600`. Periods use linearly
  interpolated upward `v = 0` crossings with `t ≥ 200`. Halving `dt` changes no
  reported digit.
- **Environment:** throwaway `uv run --no-project --with numpy --with mpmath`
  outside the repo (numpy 2.5.5, mpmath 1.4.1). No repository code exists to test
  (§3). The scripts are attached to the Party conversation, not committed.

### 6.2 Findings by section

| § | Item | Verdict | Evidence / correct value |
| --- | --- | --- | --- |
| 3.1 | Fast-form equations | Correct | Standard FHN (FitzHugh 1961, Izhikevich 2007 §4) |
| 3.2 | "Identical under `t → t/ε`" | Misleading | With `τ = 1/ε` the two forms are algebraically identical; no time rescaling is involved |
| 4 | Effect of increasing `a`: "more excitable/oscillatory" | Wrong direction | `∂I_H/∂a = 1/b > 0`. Raising `a` moves the equilibrium left and **raises** the oscillation threshold |
| 5.1 | Nullclines | Correct | — |
| 5.2 | Depressed cubic `p = 3(1-b)/b`, `q = 3(a-bI)/b`; `Δ = -4p³-27q²`; uniqueness for `b ≤ 1`; middle root is a saddle for `b > 1` | **Correct** | Saddle proof: `D = -ε·b·φ'(v*)`, and `φ' > 0` at the middle root |
| 5.2 | Cardano root formula | **Missing** | Must be added (see §6.3 below) |
| 5.2 | Default `v* ≈ -0.80485`, `w* ≈ -0.13106` | Correct | `-0.804847747`, `-0.131059684` |
| 6.1 | Jacobian with `(1-v²)/ε`, `-1/ε` in the `v` row | **Wrong** | Jacobian of §3.1 is `[[1-v², -1], [ε, -ε·b]]`. The spec's matrix is not the Jacobian of any form written in §3 |
| 6.2 | `T = (1-v*²)/ε - ε·b` | **Wrong** | `T = 1 - v*² - ε·b` |
| 6.2 | `D = 1 - b + b·v*²`, "independent of `ε`" | **Wrong** | `D = ε·(1 - b + b·v*²)` |
| 6.2 | Classification table (by sign of `T`, `D`, `T²-4D`) | Correct | Only its inputs are wrong |
| 6.3 | `1 - v*² = ε²·b`, `v_H = -√(1-ε²·b)` | **Wrong** | `1 - v_H² = ε·b`, so `v_H = -√(1-ε·b)` |
| 6.3 | `I_H = a/b + v_H³/3 + (1-b)·v_H/b` | Correct formula | Wrong `v_H` input |
| 6.3 | Defaults `v_H ≈ -0.99744`, `I_H ≈ 0.29486`, `D ≈ 0.99590` | **Wrong** | `v_H = -0.967470930`, `I_H = 0.331281337`, `w_H = -0.334338662`, `D = ω² = ε(1-ε·b²) = 0.075904`, `ω = 0.275506806` |
| 6.3 | Existence condition `ε²·b ≤ 1` | **Wrong** | Need `ε·b < 1` (for `v_H` to be real) **and** `ε·b² < 1` (for `D > 0` at `T = 0`). For `b ≤ 1` the second implies the first |
| 6.3 | **Correction (PR #3 review):** existence conditions | Audit text reversed | For `b ≤ 1`, `ε·b² ≤ ε·b`, so `ε·b < 1` implies `ε·b² < 1`, not the reverse. The "no Hopf when `ε·b² ≥ 1`" rule stands |
| 6.3 | **Correction (PR #3 review):** second Hopf point | Omitted from this audit | Stability also flips at `v = +√(1-ε·b)`, giving `I_H⁺ = 1.418719` (inside `I ≤ 2`). Spiking only for `I_H⁻ < I < I_H⁺`; `I = 1.40` spikes, `I = 1.45` rests at `v ≈ 0.993`. Also subcritical |
| 6.3 | Transversality | Not stated | `d Re λ / dI = 0.815743 > 0` at `I_H` (non-degenerate) |
| 6.3 | "Default configuration is oscillatory" | Correct conclusion | Default `I = 0.5 > I_H = 0.3313` |
| — | First Lyapunov coefficient / criticality | **Absent; result: subcritical** | See §6.4 below |
| 8.1 | Euler bound `max|λ_fast| ≈ 36.1`, `dt < 0.055` | **Wrong** | Derived from the wrong `/ε` Jacobian. Using the correct Jacobian, the spectral radius along the `I = 0.5` cycle peaks at `2.854`, so the `2/ρ` heuristic gives `dt < 0.70`. Normative advice: forbid Euler or cap `dt ≤ 0.01`; do not publish 0.055 as a stability bound |
| 8.3 | Spike detection from `v₀ = 0 = v_th` | Defect | With the default `(0, 0)` start, `v(t₀) = 0 ≤ v_th < v(t₁)`, so a **spurious spike at `t = 0.001`** is reported (observed). The rule must exclude `k = 0` or require `v(t_k) < v_th` |
| 9 | `v*`, `w*` columns | Correct | `I = 0`: `-1.199408035`, `-0.624260044`. `I = 0.2`: `-1.069392027`, `-0.461740033`. `I = 0.8`: `-0.272900959`, `0.533873801` |
| 9 | `T`, `D`, `λ`, type columns | **Wrong for every row** | Consistent with the wrong §6.1, not with §3.1. Corrected table in §6.5 |
| 9 | Limit-cycle period, `v_max`, `v_min` | **Reproduced** | Within ≤ 0.001 of every published value (§6.5) |
| 9 | Mean `w` | Reproduced only under an unstated definition | Matches a sample average over `(200, 400]`, which is not a whole number of cycles. A whole-cycle average differs by up to 0.024. The definition must be stated |
| 9 | Acceptance 1 (`v* = -0.80485 ± 1e-4`) | Pass | `-0.804847747` |
| 9 | Acceptance 2 (`I_H = 0.29486 ± 1e-4`) | **Fails against §3.1** | Correct `0.331281` |
| 9 | Acceptance 3 (`T`/`D` table to 1e-3) | **Table wrong** | Correct `T = 0.288220`, `D = 0.0574579` at `I = 0.5` |
| 9 | Acceptance 4 (period `39.47 ± 0.05`, `v_max = 1.852 ± 0.005`) | Pass | Spike-based period estimate from the last three spikes: `39.4745`; `v_max = 1.85212` |
| 9 | Acceptance 5 ("converges without oscillating (stable node)", zero spikes) | **Wrong premise** | The `I = 0` rest state is a **stable focus**, `λ = -0.25129 ± 0.21195i`. From `(0, 0)` it converges with **zero spikes**, but `v` overshoots `v*` 7 times (damped oscillation) |
| 9 | Acceptance 6 (reproducibility) | Sound | — |
| 10 | API contract | Out of math scope | `period_estimate` "over the last three spikes" means 2 ISIs; state that explicitly |

### 6.3 Cardano fixed points (required addition to §5.2)

For `b ≤ 1` (`p ≥ 0`, unique root), use the hyperbolic form. It is numerically
stable and avoids the cancellation that the raw Cardano `cbrt(-q/2 + s) + cbrt(-q/2 - s)` suffers:

```text
p > 0:  v* = -2·√(p/3) · sinh( (1/3) · asinh( (3q / (2p)) · √(3/p) ) )
p = 0:  v* = -cbrt(q)
p < 0, Δ > 0 (three roots):  v_k = 2·√(-p/3) · cos( (1/3)·acos( (3q/(2p))·√(-3/p) ) - 2πk/3 ),  k = 0, 1, 2
p < 0, Δ < 0 (one root):  v* = -2·sign(q)·√(-p/3) · cosh( (1/3)·acosh( (-3|q|/(2p))·√(-3/p) ) )
w* = (v* + a)/b
```

Check: at the defaults, `√(p/3) = 0.5` and the `asinh` argument is `4.5`, giving
`v* = -0.804847747`. This agrees with `polyroots` to 50 digits. The `Δ = 0`
(double-root) boundary must be classified with a tolerance, not exact equality.

### 6.4 Hopf criticality — first Lyapunov coefficient (missing from spec)

The derivation shifts coordinates by `v = v_H + x`. The only nonlinearity is
`-v_H·x² - x³/3` in the `v` equation, so `B(x, y) = (-2v_H·x₁y₁, 0)` and
`C(x, y, z) = (-2x₁y₁z₁, 0)`. At the Hopf point `α := 1 - v_H² = ε·b` and
`ω² = ε - α²`. Take `q = (1, α - iω)` and normalise `p` by `⟨p, q⟩ = 1`.
Kuznetsov's formula then reduces exactly to

```text
l₁ = ε·(2b - 1 - ε·b²) / (2·ω³)
```

- **Sign (normalisation-invariant):** the Hopf is subcritical iff
  `2b - 1 - ε·b² > 0`.
- **Defaults:** `2b - 1 - ε·b² = 0.5488 > 0`, so the Hopf is **subcritical**.
  `l₁ = 1.049729` for this `q`, and `0.971971` with `|q| = 1`. The independent
  numeric evaluation gives `0.9719710819890`.
- **Dynamical confirmation (RK4, `dt = 1e-3`):** at `I = 0.325` and `I = 0.33`,
  both below `I_H = 0.33128`, a start on the large cycle keeps spiking. Over
  `t ∈ [400, 600]` it produced 11 and 12 spikes, with `v ∈ [-1.99, 1.73…1.76]`.
  A start near the equilibrium converges to rest. At `I = 0.32` and `I = 0.30`,
  both starts converge to rest.
- **Correction (2026-11-18, NL-02):** "11 and 12 spikes" were counted over
  `t ∈ [0, 600]`. Over `t ∈ [400, 600]` the same runs have 4 spikes each. The text
  above is kept as the historical record.
- **Consequence:** there is a **bistability/hysteresis window** with a lower edge
  in `(0.320, 0.325)` (the fold of cycles) and an upper edge at `I_H`. The onset
  of oscillation is abrupt (relaxation cycle with canard explosion), not a
  small-amplitude √μ branch.
- **What the spec must state:** that `I_H` is the loss of stability of rest,
  **not** the minimum current for sustained spiking; and that results near
  `I_H` depend on the initial condition.

### 6.5 Corrected §9 stability table (fast form, `a = 0.7`, `b = 0.8`, `ε = 0.08`)

| `I` | `v*` | `w*` | `T` | `D` | `λ±` | type |
| --- | --- | --- | --- | --- | --- | --- |
| `0.0` | `-1.19941` | `-0.62426` | `-0.502580` | `0.108069` | `-0.251290 ± 0.211949i` | stable focus |
| `0.1` | `-1.13751` | `-0.54689` | `-0.357934` | `0.0988118` | `-0.178967 ± 0.258423i` | stable focus |
| `0.2` | `-1.06939` | `-0.46174` | `-0.207599` | `0.0891904` | `-0.103800 ± 0.280029i` | stable focus |
| `0.2949` | `-0.99741` | `-0.37176` | `-0.0588226` | `0.0796686` | `-0.029411 ± 0.280720i` | stable focus (**not** Hopf) |
| `0.331281` | `-0.96747` | `-0.33434` | `0` | `0.075904` | `±0.275507i` | **Hopf (subcritical)** |
| `0.5` | `-0.80485` | `-0.13106` | `0.288220` | `0.0574579` | `0.144110 ± 0.191547i` | unstable focus |
| `0.8` | `-0.27290` | `0.53387` | `0.861525` | `0.0207664` | `0.836706`, `0.0248192` | unstable node |

Limit cycles (RK4, `dt = 1e-3`, identical at `5e-4`, from `(0, 0)`, `t ≥ 200`):

| `I` | period | `v_max` | `v_min` | mean `w`, sample avg over (200, 400] | mean `w`, whole cycles | spec |
| --- | --- | --- | --- | --- | --- | --- |
| `0.35` | `45.6105` | `1.7902` | `-1.9868` | `0.1937` | `0.2180` | `45.61 / 1.790 / -1.987 / 0.194` |
| `0.5` | `39.4744` | `1.8521` | `-1.9704` | `0.4355` | `0.4339` | `39.47 / 1.852 / -1.970 / 0.436` |
| `0.8` | `36.5180` | `1.9111` | `-1.9331` | `0.7706` | `0.7893` | `36.52 / 1.911 / -1.933 / 0.771` |
| `1.0` | `36.6988` | `1.9399` | `-1.9030` | `1.0257` | `1.0181` | `36.70 / 1.940 / -1.903 / 1.026` |

Note: `I = 0.35` sits just above `I_H`, inside the canard/relaxation regime. Its
period is well defined, but it is sensitive to `I`.

### 6.6 Decision and required spec changes (not applied here)

**Decision: the committed NL-FHN-1.0 is not approved as the normative math
contract for NL-01.** The required changes are listed below. Per instruction,
this turn records the verdict only and does **not** edit `docs/math_spec.md`.

1. Fix §6.1–6.3 to the §3.1 Jacobian: `T = 1 - v² - εb`, `D = ε(1 - b + bv²)`,
   `v_H = -√(1 - εb)`, `I_H = 0.331281`, and the existence conditions.
2. Add the §6.3 root formulas and the §6.4 first Lyapunov coefficient and
   criticality statement, including the hysteresis window.
3. Replace the §9 `T`/`D`/`λ`/type columns with §6.5. Fix acceptance tests 2, 3
   and 5:
   - test 2: `I_H = 0.331281 ± 1e-4`;
   - test 5: "converges to the stable focus with zero spikes".
4. Correct the §8.1 Euler bound, and the §8.3 rule that produces a spurious spike
   from a threshold initial condition.
5. Define mean `w`, either as a sample average over `(200, T_end]` or as a
   whole-cycle average.
6. Minor: §3.2 wording, and the direction of the §4 `a` effect.
7. Recommended additional acceptance test: `first_lyapunov(a, b, ε)` sign
   `> 0` at the defaults, with value `0.97197 ± 1e-4` under `|q| = 1`.

**Not done:**

- comparison with the newer spec (inaccessible);
- independent non-Anthropic review (§7);
- any NL-01 work, spec edit or merge.

Stopping for owner reconciliation.

## 7. Independent review

Not done. The request asks for an independent review from a different model
(for example Grok). None of the agents in this session is known to be a non-Anthropic model,
so that needs an owner decision.

## 8. Spend

Measured spend is not visible from this session (no cost meter is available to
the agent), so no figure is reported against the $60 budget. The engineering
audit consisted of read-only inspection, one uv sync and two pytest runs.

## 9. Stop point

The owner approved reconciliation of NL-00 on this basis. The engineer
(Sonnet 5.5) applied the §6.6 corrections to `docs/math_spec.md` (now
NL-FHN-1.1) in a pull request, including a note on the subcritical Hopf and the
hysteresis window. No NL-01 work and no merge until the architect (Opus)
re-verifies the corrected spec. The independent non-Anthropic review (§7) and the
spend figure (§8) remain open.
