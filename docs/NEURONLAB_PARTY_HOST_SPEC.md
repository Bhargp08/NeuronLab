# NeuronLab: Master Handoff Spec for the Party Host

**Project:** NeuronLab (Project 1 of Bharg Patel's 10-project UCSD CogSci ML & Neural Computation portfolio)
**Document version:** v1.0, Nov 17, 2026 (PT) · **Owner/approver:** Bharg Patel
**Audience:** the Party.build Party host (manager agent). This document plus the repo is everything you have. Where something here is marked **[UNVERIFIED]**, confirm it from the repo or ask Bharg; don't assume.
**Companion file:** `docs/phase3_spec.md` (the detailed Phase 3 requirements). Bharg will provide it; if it isn't in the repo yet, session NL-01 commits it.

---

## How to read this document

- Section 1 says what NeuronLab is and what "finished" means.
- Section 2 lists what's already built, according to Bharg. **Audit it first (NL-00)**: it may not match the repo.
- Section 3 has the operating rules you must follow: models, budget, approvals, escalation. Read it before you create any session.
- Section 4 has the repo conventions.
- Section 5 has the phases and sessions (32 sessions: 28 core, 4 optional), each with goal, inputs, tasks, tests first, done criteria, outputs, model, dependencies, approval point and cost estimate.
- Section 6 has the status update template.
- Section 7 is the master checklist.
- Section 8 lists every known conflict and unverified item.

---

## 1. Project overview and goals

### 1.1 Pitch and scientific question
**Pitch:** A browser-based neuron and circuit simulator with its own small model-description language. You type equations, and it compiles them into fast simulation code.
**Scientific question:** How do ion-channel dynamics produce spiking, bursting, and attractor memory? Where do neuron models bifurcate from rest into firing?

### 1.2 Architecture (from the original spec)
A `.neuron` text file goes through a lexer/parser (Lark) to an AST, then codegen to NumPy/Numba kernels. A solver layer (Euler/RK4/adaptive) runs those kernels. A FastAPI backend serves runs to a React front end with live voltage traces, phase-plane plots and bifurcation diagrams.
**Stack:** Python, NumPy, Numba, SciPy, Lark, pytest, FastAPI, React + Plotly, GitHub Pages or Vercel. The repo is a **uv** monorepo with GitHub Actions CI.

### 1.3 Final deliverables (original spec)
1. GitHub repo with CI tests (green).
2. A live web demo. The original spec has a web demo; in this plan it's the final optional phase G (see 3.6).
3. A 6–8 page math + methods write-up (PDF).
4. A 2-minute demo video. Bharg records it; agents only write the script and shot list.
5. Optional, at Bharg's request, not in the original spec: a one-page poster.

**Original "done" definition:** "You can type a new neuron model in the DSL, simulate it in the browser, see its phase plane and bifurcation, and the results match Brian2." Without phase G, the engine-only version of "done" is: the same, but in a Jupyter notebook instead of the browser.

### 1.4 Evaluation metrics (original spec)
- Solver convergence order matches theory (RK4 slope about 4).
- Spike-time agreement with Brian2 on the same model (coincidence factor > 0.9).
- Allen trace fit: spike-time accuracy and subthreshold voltage RMSE.
- Hopfield capacity curve near 0.14N.
- A 10k-neuron network runs faster than real time on a laptop. This conflicts with the Phase 3 spec; see Section 8, C1.

### 1.5 UCSD courses covered (from the Page's P1 row) and what each part exercises
| Course(s) | What NeuronLab does with it | Sessions |
|---|---|---|
| MATH 10A/10B/10C, 20A/20B/20C + Diff Eq | Derive HH, FHN, LIF, Izhikevich; nullclines and phase planes | NL-02, NL-09, NL-11 |
| MATH 18 / 20E / 170A | Jacobian linearization, eigenvalue stability, Hopf bifurcation; gradients of the fitting loss | NL-02, NL-11, NL-23 |
| MATH 170B / 170C | Newton root-finding for fixed points; Euler vs RK4 vs adaptive error and stability | NL-03–NL-05, NL-08, NL-11 |
| MATH 180B | Poisson spike-train inputs; exponential ISI check | NL-15, NL-18 |
| COGS 17 / COGS 107A / BIPN 146 | Channels, AMPA/GABA synapses, two-compartment dendrite | NL-09, NL-12 |
| BIPN 164 / BIPN 147 / COGS 101B / COGS 107B | STDP, Hopfield attractor memory, working-memory bump attractor | NL-16–NL-21 |
| CSE 105 / 130 / 131 | Grammar, lexer, parser, AST, code generator (Phase 2 done; codegen and grammar extensions remain) | NL-06, NL-07, NL-15 |
| CSE 100 / 101 / 160 | Event-driven spike queue (heap); vectorized/parallel 10k-neuron simulation | NL-14, NL-18 |
| COGS 18, COGS 3, CSE 6R/8A/11, BILD 62 | Python engineering, testing, plotting, scientific programming | throughout |

Full list on the Page: MATH 10A, 10B, 10C, 20A, 20B, 20C, 20E, 18, 170A, 170B, 170C, 180B; COGS 17, 107A, 107B, 101B, 18, 3; BIPN 146, 164, 147; BILD 62; CSE 6R, 8A, 11, 100, 101, 105, 130, 131, 160.

### 1.6 Stretch goals (original spec; not scheduled unless Bharg approves)
- Automatic bifurcation diagrams via numerical continuation.
- Compile the DSL to WebAssembly so it runs fully client-side.
- A small cable-equation dendrite (PDE).

### 1.7 Reference sources (original spec)
- Allen Cell Types Database: https://celltypes.brain-map.org/
- Brian2 (reference simulator for validation): https://brian2.readthedocs.io/
- Neuromatch Computational Neuroscience: https://compneuro.neuromatch.io/

---

## 2. Current state (reported by Bharg on Nov 17, 2026; the host must audit it)

| Item | Reported status | Where |
|---|---|---|
| uv monorepo, FastAPI backend scaffold, GitHub Actions CI | Built | repo root, `.github/workflows/` **[paths UNVERIFIED]** |
| Phase 1: FitzHugh-Nagumo math spec (nullclines, Jacobian, Hopf bifurcation). States Euler **dt < 0.055** and **I_H ≈ 0.29486** | Complete | `docs/math_spec.md` |
| Phase 2: `.neuron` DSL, LALR(1) EBNF grammar `neuron.lark` + AST parser, **72 tests passing** | Complete, merged as **PR #1** | grammar/parser package **[path UNVERIFIED]** |
| Canonical HH / Izhikevich / FHN parameters + Allen Cell Types API retrieval script (**specimen 464212183, sweeps 29–31**) | Logged | **Party Issue #26** (not necessarily committed to the repo) |
| Solver TDD suite (exponential decay, harmonic oscillator, log-log convergence plots), written as failing tests by Freebuff | **In progress, outside Party** (Freebuff is Bharg's local CLI) | unknown branch **[UNVERIFIED]** |
| NumPy/Numba codegen + Euler / RK4 / RK45, to be implemented by Cursor after the tests | **Not started / in flight, outside Party** | — |
| Parser fuzz testing (original spec step "Fuzz-test the parser with Freebuff-generated edge cases") | **Unknown** | **[UNVERIFIED]**; check in NL-00 |

### 2.1 Sanity-check findings on `docs/math_spec.md` (must be verified in NL-02)
Grok checked these numerically on Nov 17, 2026 using the classic FitzHugh values a = 0.7, b = 0.8, ε = 0.08. The values actually used in `math_spec.md` are **[UNVERIFIED]**.

- **Form A** (v' = v − v³/3 − w + I, w' = ε(v + a − bw)):
  - Lower Hopf current ≈ **0.3313**: trace J = 0 where 1 − v*² = εb, at v* ≈ −0.9675.
  - Euler linear stability limit at the I = 0 rest point: dt < **4.65**.
- **Form B** (time-scaled: v' = (v − v³/3 − w + I)/ε, w' = v + a − bw):
  - The Hopf current is the same, ≈ 0.3313, since it has the same fixed points and trace condition.
  - Euler limit at rest: dt < **0.372**.
  - On the limit cycle, the stiffness bound dt < 2ε/(v_max² − 1) gives **0.054–0.058** (0.0555 at I = 0.5).
- **Interpretation:**
  - **dt < 0.055 is probably a limit-cycle stiffness bound for form B.** If so, it's correct but form-specific and depends on I.
  - **I_H ≈ 0.29486 does not match either form with these parameters**, so `math_spec.md` probably uses different a, b, ε. It isn't shown to be wrong. It must be checked before any solver test hard-codes it.

---

## 3. Host operating rules (binding)

### 3.1 Models: you cannot change them; you flag
- You **cannot** change a session's model. Bharg sets it manually in the session **Config** tab or through agent defaults. Party's global default model is currently **Composer 2.5 (Cursor)**. So unless Bharg changes it, every session runs on Composer 2.5.
- **Before starting every session**, post this line to Bharg and wait for confirmation that the model is set:
  `Recommended model for <SESSION-ID> (<role>): <model>. Reason: <one line>. Current default is Composer 2.5. Please set it in the session Config tab, then reply "set" (or tell me to proceed on the current model).`
- **Never silently change, assume, or work around a model choice.** If a session ran on a different model than recommended, say so in its status update.
- **Model rubric:**

| Role | Model | Used for |
|---|---|---|
| Host (you) | GPT via Codex, high reasoning | Planning sessions, writing briefs, status updates, audits |
| Planner / verifier / numerical reviewer | **Claude Opus** | Phase plans, math verification, stability/accuracy criteria, reviews of numerical code |
| Implementer | **Claude Sonnet** | Implementation, including numerical solvers, and tests. Opus verifies equations, stability and accuracy before you request approval |
| Docs / chores | **Composer 2.5, or the cheapest available** | Docs, CI config, formatting, plot styling |

- **The reviewer must be a different model than the author.** If Sonnet wrote the code, Opus reviews numerical code and Composer 2.5 or Sonnet reviews the rest (never Sonnet reviewing Sonnet). If Opus wrote it, Sonnet reviews.
- **Escalation:** if the **same task fails CI twice**, stop that session and flag `Model escalation needed: <task> failed CI twice on <model>; recommend <next tier>`. The tiers are Composer 2.5 → Sonnet → Opus. If Opus fails twice, stop and ask Bharg for direction. Don't attempt a third run on the same model without approval.

### 3.2 Budget
- **Project budget: $60 total** across all NeuronLab sessions (yours included).
- Report the **actual spend** (from Party's metering) at each milestone (the end of every phase) and in every status update. The session estimates in Section 5 are **rough guesses [UNVERIFIED]**; replace them with actual figures as you go.
- **At 70% ($42 spent)**, stop starting new sessions, flag Bharg, and propose moving **non-math reviews to Sonnet**. Keep Opus only for math and numerical verification. **Wait for approval** before continuing.
- If any session looks likely to push the total over **$60**, stop and ask. Don't start it.
- Planned allocation: core sessions ≈ $37, optional phase G ≈ $5.5, and the rest (≈ $17.5) is reserve for retries, escalations and reviews.

### 3.3 Approval checkpoints (Bharg must approve; you never skip them)
1. **Each phase plan**, before any session in that phase starts.
2. **Each failing test suite** (the TDD "red" commit), before implementation starts.
3. **Each PR**, before merge. **Never merge without Bharg's explicit approval.** No auto-merge, ever.
Also require approval for any deploy, any new paid service or API key, any change to CI secrets, any deletion of files or branches, and any scope change.

### 3.4 Session planning protocol
1. Read this spec, `docs/phase3_spec.md` (for phase D), the repo, and the latest status.
2. Write a short **phase plan**: the sessions, their order, models, estimated cost, risks and open questions. Post it and wait for approval.
3. For each session, write a **brief** containing: the session ID, goal, exact input files, tasks, the tests to write first, done criteria, the "do not touch" list, the recommended model line, and the reviewer model.
4. **TDD order:** the author writes failing tests → CI shows red for the expected reasons only → approval → implementation → CI green → reviewer pass → PR → approval → merge (by Bharg, or by you only after his explicit "merge").
5. **One session = one branch = one PR**, unless the brief says otherwise.
6. After every session, post a status update (Section 6).

### 3.5 Stop conditions (stop and flag; don't guess)
- **Specs conflict** (this doc vs `phase3_spec.md` vs `math_spec.md` vs the repo vs Party Issue #26): quote both sides, propose options, and wait. Known conflicts are in Section 8.
- A number in a spec can't be reproduced (e.g. Section 2.1).
- CI fails twice on the same task (3.1), or the budget hits 70% (3.2).
- The work would touch out-of-scope areas (3.6).
- Secrets or credentials would be needed in a prompt or file (3.7).
- External data is unavailable (e.g. the Allen API is down). Use cached fixtures and flag it.

### 3.6 Scope
- **NeuronLab only.** No work on the other nine projects.
- **Phase 3 (phase D here) is engine-only.** No FastAPI, React, database or deploy changes.
- FastAPI and web work happens **only in phase G**, the final optional phase that the original spec includes (FastAPI backend + React demo + deploy). It needs a separate approval to start.
- Stretch goals (1.6) are not scheduled. Propose them only after phase H.

### 3.7 Secrets and safety
- Never put API keys, tokens or passwords in prompts, briefs, issues, commits, notebooks or logs. Reference secrets by name only, through Party's secret mechanism. The Allen Cell Types API is public; no key is expected **[UNVERIFIED]**.
- CI must not call the network. Allen data tests use small committed fixtures or cached files.

---

## 4. Repo conventions

> Rule: **existing repo conventions win.** Where the repo already has a convention (layout, branch names, commit style, tool versions), follow it and record it in `docs/status/AUDIT.md`. The items below are **proposed defaults**, used only where the repo has none.

### 4.1 Layout (proposed; reconcile with the actual tree in NL-00)
```
pyproject.toml / uv.lock            # uv workspace
packages/engine/neuronlab/
  dsl/        (existing: neuron.lark, parser, AST)   grammar_ext/ (Phase 3 additions)
  codegen/    numpy_backend.py, numba_backend.py
  solvers/    euler.py, rk4.py, rk45.py, base.py (Solver protocol, Result dataclass)
  models/     library/*.neuron (lif, izhikevich_rs/ib/ch/fs, hh, fhn), params.py
  analysis/   phase_plane.py, fixed_points.py, bifurcation.py
  circuits/   events.py, network.py, synapses.py, scheduler.py, monitors.py
  plasticity/ stdp.py, triplet.py
  memory/     hopfield.py, capacity.py, modern.py, bump.py
  fitting/    allen_data.py, loss.py, fit.py, metrics.py
  viz/        style.py, plots.py
apps/api/                          # FastAPI scaffold (phase G only)
apps/web/                          # React + Plotly (phase G only; may not exist yet)
tests/engine/...                   # mirrors the package layout
tests/fixtures/allen/              # small cached sweep excerpts
benchmarks/  notebooks/  docs/ (math_spec.md, phase3_spec.md, engine/, figures/, status/)
```

### 4.2 Branches, PRs, commits (proposed)
- Branch: `nl/<session-id>-<short-slug>`, e.g. `nl/NL-05-rk45`.
- PR title: `[NL-05] RK45 adaptive solver (Dormand–Prince)`. The PR body has the goal, a link to the brief, tests added, CI status, reviewer model, spend, and open questions.
- Commits: Conventional Commits (`test:`, `feat:`, `fix:`, `docs:`, `ci:`, `refactor:`, `perf:`). The TDD red commit is `test(NL-05): failing tests for RK45`.

### 4.3 Commands (verify against `pyproject.toml` in NL-00)
- Install: `uv sync`
- Tests: `uv run pytest -q`; slow tests: `uv run pytest -m slow`. Register the `slow` marker; slow tests run in a nightly or manual workflow, not on every PR.
- Lint/format: whatever the repo uses (likely ruff). **[UNVERIFIED]**
- **CI must be green** before requesting PR approval. A red CI is never "approved anyway".

### 4.4 Coverage and versions
- Coverage target (proposed): **≥ 85% line coverage on `packages/engine`**, and no PR may lower it by more than 1 point. Set it up in NL-01 if it's absent.
- **NumPy, Numba, Python and Lark versions are not specified in any spec. [UNVERIFIED]** Read them from `pyproject.toml`/`uv.lock` and record them in `docs/status/AUDIT.md`. Don't upgrade without approval. Numba has to support the pinned NumPy version; flag it if it doesn't.
- Units: ms, mV, µA/cm² (HH), Hz at boundaries. float64. All randomness goes through a passed-in `numpy.random.Generator`.

---

## 5. Remaining work: phases and sessions

Cost column: **rough estimate [UNVERIFIED]**, to be replaced by actual metering. Cum. = planned cumulative total.

| Phase | Sessions | Est. | Cum. |
|---|---|---|---|
| 0. Onboarding & audit | NL-00, NL-01 | $1.3 | $1.3 |
| A. Math verification (Section 0) | NL-02 | $2.0 | $3.3 |
| B. Solvers & codegen | NL-03 – NL-08 | $7.8 | $11.1 |
| C. Single-neuron models, validation & analysis | NL-09 – NL-12 | $7.0 | $18.1 |
| D. Phase 3 Circuits & Memory (engine-only) | NL-13 – NL-21 | $11.7 (incl. optional NL-17 $0.8) | $29.8 |
| E. Allen data fitting & validation | NL-22, NL-23 | $3.5 | $33.3 |
| F. Demo notebook & visualization | NL-24, NL-25 | $1.3 | $34.6 |
| H. Write-up, README, video script, poster, release | NL-29 – NL-31 | $3.2 | $37.8 |
| G. (Final, optional) FastAPI + web demo + deploy | NL-26 – NL-28 | $4.7 | $42.5 |

Phase G runs **last**, after H, even though its session numbers are lower. Phase G would cross the $42 (70%) flag, so expect the budget checkpoint there.

---

### Phase 0: Onboarding & audit

#### NL-00: Repo audit and reconciliation
- **Goal:** Find out what's actually committed, what's on branches, and what's only in Party issues or local tools, then reconcile it with Section 2.
- **Inputs:** the repo (all branches, open PRs), Party Issue #26, `docs/math_spec.md`, CI workflow files.
- **Tasks:**
  1. List the tree and package layout.
  2. Run `uv sync` and the full test suite; record the pass count. Expect 72 DSL tests, **[UNVERIFIED]**.
  3. Find the grammar/parser paths and the AST node classes.
  4. Check whether Freebuff's solver tests exist on any branch.
  5. Check for parser fuzz tests.
  6. Confirm the FastAPI scaffold and CI jobs.
  7. Record tool versions (Python, NumPy, Numba, Lark, SciPy, pytest, ruff).
  8. Copy the contents of Issue #26 (parameters, Allen script) into a list of what needs committing.
  9. Diff the findings against Section 2 and Section 4.1.
- **Tests first:** none (read-only). Don't modify code.
- **Done:** `docs/status/AUDIT.md` with a table: item | reported | actual (commit/branch/path) | gap | action. It also covers actual conventions, tool versions, and open questions for Bharg.
- **Outputs:** `docs/status/AUDIT.md` (PR).
- **Model:** Host (GPT via Codex, high). Reviewer: none needed (docs only); Bharg reads it.
- **Depends on:** nothing. **Approval:** Bharg approves the audit **and** the reconciled plan before anything else starts. If Freebuff/Cursor work is in flight outside Party, ask Bharg whether Party should take over NL-03/04 or wait for it.
- **Est.:** $1.0

#### NL-01: Commit specs and baseline CI hygiene
- **Goal:** Put the source-of-truth docs in the repo and make sure CI has a `slow` marker and coverage reporting.
- **Inputs:** this file, `phase3_spec.md` (from Bharg), Issue #26 contents, the audit.
- **Tasks:**
  1. Commit `docs/phase3_spec.md` and this file as `docs/NEURONLAB_PARTY_HOST_SPEC.md`.
  2. Commit the Issue #26 parameters to `packages/engine/neuronlab/models/params.py` (data only, with the source cited in the docstring) and the Allen script to `scripts/allen_fetch.py`. Change no logic.
  3. Register the pytest `slow` marker, and add coverage reporting plus a nightly/manual slow job.
- **Tests first:** `test_params_present.py`. It checks that the parameter dicts exist and have the keys listed in Issue #26 (values are not judged here).
- **Done:** CI green, coverage reported, docs present.
- **Model:** Composer 2.5 (docs/CI). Reviewer: Sonnet.
- **Depends on:** NL-00 approval. **Approval:** PR. **Est.:** $0.3

---

### Phase A: Math verification

#### NL-02: Verify the FHN math spec (`phase3_spec.md` Section 0)
- **Goal:** Confirm or correct the dt bound and I_H in `docs/math_spec.md`, and turn them into regression tests.
- **Inputs:** `docs/math_spec.md`, Section 2.1 of this doc, `phase3_spec.md` Section 0.
- **Tasks:**
  1. Extract the exact FHN form and (a, b, ε) from `math_spec.md`.
  2. Fixed point via `numpy.roots` on v − v³/3 − (v + a)/b + I = 0.
  3. Hopf I via `brentq` on trace J(v*(I)) = 0 with det J > 0, plus a check that the eigenvalues cross Re λ = 0.
  4. Linear Euler bound dt < −2 Re λ/|λ|², both at the fixed point and (if the spec means it) as the maximum stiffness along the limit cycle.
  5. Empirical Euler test: run 10⁴ steps at 0.9× and 1.1× the bound.
  6. Write a reconciliation note in `math_spec.md`: confirmed, or corrected with the reason.
- **Tests first (`tests/engine/test_fhn_math_spec.py`):**
  - The fixture with the classic parameters (0.7, 0.8, 0.08) must give I_H = **0.3313 ± 1e−4** (both forms) and a form A rest-point Euler bound = **4.65 ± 0.01**.
  - In form B, the limit-cycle bound at I = 0.5 must be **0.0555 ± 0.002**.
  - The spec's own parameters must reproduce the spec's stated values to 1e−4, or the test is marked `xfail` with the correction documented, after Bharg approves.
- **Done:**
  - Both numbers are either reproduced, or corrected and documented with Bharg's sign-off.
  - Any solver test that uses an FHN dt bound imports it from one constant, never as a literal.
- **Model:** **Opus** (math verification) authors. Reviewer: Sonnet (code), plus Bharg.
- **Depends on:** NL-01. **Approval:** phase plan, failing tests, PR. **Est.:** $2.0
- **Milestone A:** report spend.

---

### Phase B: Solvers & codegen

> Coordination: if Freebuff (local) has already written the solver tests, NL-03 becomes "import, review and complete" rather than "write". Ask Bharg (from NL-00).

#### NL-03: Solver TDD suite (failing tests)
- **Goal:** Failing tests that define the correctness of Euler, RK4 and RK45.
- **Inputs:** NL-00 audit, any Freebuff branch, `phase3_spec.md` T-A7 (reuses solvers).
- **Tasks:**
  1. A `Solver` protocol test: `solve(f, t_span, y0, dt|rtol/atol) -> Result(t, y, nfev, status)`.
  2. Analytic tests and convergence-order tests (below). The tests generate log-log error vs h data; the plots themselves come in NL-08.
- **Tests first, with expected values:**
  - Exponential decay y' = −y, y(0) = 1, at t = 1: exact **e⁻¹ = 0.36787944117**.
    - Euler at h = 0.1 gives **0.9¹⁰ = 0.3486784401** (error **0.0192010**, tol 1e−10).
    - RK4 at h = 0.1 gives **0.3678797744** (error **3.332e−7**, tol 1e−12).
  - Harmonic oscillator x'' = −x, x(0) = 1, v(0) = 0.
    - Explicit Euler multiplies energy by exactly (1 + h²) each step, so at h = 0.01 and 628 steps, E/E₀ = **1.0001⁶²⁸ = 1.06481** (tol 1e−5).
    - RK4 at h = 0.01 returns x(2π) within 1e−8 of 1.
  - Convergence order: fit the slope of log(error) vs log(h) for h ∈ {0.1, 0.05, 0.025, 0.0125}. Euler **1.0 ± 0.1**, RK4 **4.0 ± 0.2**.
  - RK45 (Dormand–Prince 5(4)) at rtol = 1e−8, atol = 1e−10: error < 1e−7 on both problems, and it agrees with `scipy.integrate.solve_ivp(method="RK45")` to 1e−6. The step count must drop when rtol is loosened from 1e−8 to 1e−4.
  - A stiff guard: y' = −1000y with Euler at h = 0.003 (> 2/1000) must diverge, and below that it must decay (stability region check).
- **Done:** tests fail only with `NotImplementedError` or import errors, never because the tests themselves are wrong. The expected values are written into each test's docstring.
- **Model:** **Sonnet** authors. **Opus** reviews the accuracy and stability criteria before the approval request.
- **Depends on:** NL-02. **Approval:** failing test suite. **Est.:** $1.5

#### NL-04: Euler + RK4 implementation
- **Goal:** Make the NL-03 tests pass for Euler and RK4, both vectorized over state.
- **Tasks:** implement `solvers/euler.py` and `rk4.py`; fixed step; return a `Result`; event hook interface (for resets, used in NL-06).
- **Done:** the NL-03 Euler/RK4 tests pass; coverage ≥ 85% for `solvers/`.
- **Model:** **Sonnet**. Reviewer: **Opus** (numerical review).
- **Depends on:** NL-03 approval. **Approval:** PR. **Est.:** $1.0

#### NL-05: RK45 adaptive (Dormand–Prince)
- **Goal:** An adaptive solver with error control and dense output (or event-time interpolation).
- **Tasks:** Dormand–Prince tableau; error norm; step-size controller (safety factor, min/max factor); rejected-step handling; event location for threshold crossings (bisection or interpolation).
- **Tests:** the NL-03 RK45 tests, plus an event-location test where y' = 1, y(0) = 0 must hit the threshold y = 0.5 at t = 0.5 ± 1e−8.
- **Done:** tests green; `nfev` reported.
- **Model:** **Sonnet**. Reviewer: **Opus**.
- **Depends on:** NL-04. **Approval:** PR. **Est.:** $1.5

#### NL-06: NumPy codegen from the AST
- **Goal:** `.neuron` source → AST (existing) → generated NumPy RHS function + event/reset handlers → runs on any solver.
- **Inputs:** Phase 2 AST classes, grammar (`neuron.lark`), NL-04/05 solvers.
- **Tasks:**
  1. Codegen emits pure functions `rhs(t, y, p)` and `events(t, y, p)` / `reset(y, p)`. Events use the original spec syntax `on v > 30: v = c`.
  2. Parameter binding and state-variable ordering.
  3. Clear errors for undefined symbols.
  4. Don't change the grammar unless needed. If you do, the 72 existing tests must still pass.
- **Tests first:**
  - A DSL exponential-decay model must give the same results as NL-03 (tol 1e−12 vs the hand-written RHS).
  - A DSL harmonic oscillator, likewise.
  - A model with an event reset: a LIF with τ = 20 ms, R·I = 20 mV, threshold 15 mV above rest, reset to rest, t_ref = 2 ms. Its ISI must be **τ·ln(RI/(RI − θ)) + t_ref = 29.726 ms** (rate **33.64 Hz**), within dt with RK4 at dt = 0.01.
  - An unknown symbol raises a codegen error with the line number.
  - Regression: the 72 Phase 2 tests still pass.
- **Done:** tests green.
- **Model:** **Sonnet**. Reviewer: **Opus** (numerics), and Composer 2.5 can't review this one.
- **Depends on:** NL-04 (and NL-05 for the event tests). **Approval:** failing tests, then PR. **Est.:** $2.0

#### NL-07: Numba codegen backend + parity
- **Goal:** An optional Numba-compiled kernel that matches NumPy exactly on deterministic tests.
- **Tasks:** a `numba_backend.py` that emits `@njit` RHS/step loops; falls back to NumPy if Numba is unavailable; caching.
- **Tests first:**
  - Parity with NumPy to **rtol 1e−12** on the NL-06 models.
  - A benchmark (not a gate): LIF population N = 10,000 for 1 s at dt = 0.1 ms, with the timing recorded in `benchmarks/`.
- **Done:** parity green; benchmark recorded.
- **Model:** **Sonnet**. Reviewer: **Opus**.
- **Depends on:** NL-06. **Approval:** PR. **Est.:** $1.5

#### NL-08: Convergence plots and solver docs
- **Goal:** Log-log error-vs-h plots and a solver doc page.
- **Outputs:** `docs/figures/convergence_expdecay.png`, `convergence_harmonic.png` (reference slopes 1 and 4 drawn); `docs/engine/solvers.md`.
- **Tests:** a smoke test that the plotting script runs headless and writes the files.
- **Model:** **Composer 2.5**. Reviewer: Sonnet.
- **Depends on:** NL-05. **Approval:** PR. **Est.:** $0.3
- **Milestone B:** report spend.

---

### Phase C: Single-neuron models, validation & analysis

#### NL-09: Model library via the DSL (LIF, Izhikevich, HH, FHN) end-to-end
- **Goal:** Canonical models as `.neuron` files that run end to end and reproduce the textbook firing patterns (original spec: tonic, bursting, adaptation).
- **Inputs:** `models/params.py` (from Issue #26: **its values are the source of truth**), NL-06/07.
- **Tasks:** write `lif.neuron`, `izhikevich.neuron` (presets), `hh.neuron`, `fhn.neuron`; a `simulate(model, I(t), T, solver)` helper; step-current protocols.
- **Tests first:**
  - **Izhikevich (2003) presets.** Use the Issue #26 values; Izhikevich 2003 defines regular spiking (RS) as a = 0.02, b = 0.2, c = −65, d = 8, intrinsically bursting (IB) as c = −55, d = 4, and chattering (CH) as c = −50, d = 2. If Issue #26 differs, flag it. Expected behavior:
    - RS under a step current (I = 10) fires tonically with ISIs that lengthen (adaptation: last ISI > first ISI).
    - CH fires in bursts (an ISI histogram with ≥ 2 clusters).
  - **HH**, Issue #26 parameters: no spikes at I = 0 for 100 ms; repetitive spiking for a sustained step of 10 µA/cm², with peak V > 0 mV. The exact rheobase and frequency are **not asserted** **[UNVERIFIED]**.
  - **FHN:** a stable fixed point below I_H and a limit cycle above it. Use the NL-02 constant; amplitude > 1 at I_H + 0.05.
  - **LIF:** the analytic rate from NL-06 at 3 currents (tol: 1 dt).
  - **Solver agreement:** each model run with RK4 at dt = 0.01 ms vs RK45 at rtol = 1e−8 agrees on spike times to 0.05 ms.
- **Done:** tests green; `notebooks/models_gallery.ipynb` showing each model's traces.
- **Model:** **Sonnet**. Reviewer: **Opus** (checks the equations against the sources and the parameter units).
- **Depends on:** NL-07. **Approval:** phase plan, failing tests, PR. **Est.:** $2.0

#### NL-10: Brian2 cross-validation
- **Goal:** Hit the original spec's metric: spike-time agreement with Brian2, coincidence factor > 0.9.
- **Tasks:**
  1. Add `brian2` as a dev/test-only dependency, in an optional group so it doesn't bloat the core.
  2. Build identical LIF and Izhikevich RS models in Brian2 with the same inputs.
  3. Implement the coincidence factor Γ (Kistler et al., 1997; coincidence window Δ = 2 ms by default **[UNVERIFIED: confirm the formula and window from the source before coding]**).
- **Tests:**
  - Γ > **0.9** for LIF and Izhikevich RS under a step current and under a frozen Poisson-driven current (seed fixed).
  - Mark these `slow` if Brian2 compile time is high.
- **Done:** tests green; a report table in `docs/engine/validation.md`.
- **Model:** **Sonnet**. Reviewer: **Opus**.
- **Depends on:** NL-09. **Approval:** PR. **Est.:** $1.5

#### NL-11: Phase-plane and bifurcation tools
- **Goal:** The original "done" definition requires seeing a model's phase plane and bifurcation. Build them as engine functions plus plots.
- **Tasks:**
  1. Nullclines for 2D models.
  2. Fixed points via Newton's method with a Jacobian (analytic via the AST, or finite differences).
  3. Classify fixed points by eigenvalues.
  4. Detect Hopf crossings over a parameter.
  5. A brute-force bifurcation diagram: sweep I, record the v min/max after transients.
  - Numerical continuation is a **stretch** (1.6).
- **Tests first:**
  - FHN with the classic parameters: the fixed point at I = 0 is **v* ≈ −1.19941** (tol 1e−5; Grok's check).
  - Classification: stable focus, complex eigenvalues with Re < 0.
  - The detected Hopf current matches NL-02 (tol 1e−4).
  - The bifurcation diagram's amplitude jumps from ≈ 0 to > 1 across I_H.
  - Newton converges quadratically: the error ratio e_{k+1}/e_k² is roughly constant over the last 3 iterates.
- **Done:** tests green; `docs/figures/fhn_phase_plane.png`, `fhn_bifurcation.png`.
- **Model:** **Sonnet**. Reviewer: **Opus** (math).
- **Depends on:** NL-02, NL-09. **Approval:** failing tests, then PR. **Est.:** $2.0

#### NL-12: Synapses (AMPA/GABA) and a two-compartment dendrite
- **Goal:** Original spec: "Model channels, synapses (AMPA/GABA), and a two-compartment dendrite."
- **Tasks:**
  - Conductance-based synapses with exponential decay: I = g(t)(E_rev − V). AMPA E_rev = 0 mV, GABA_A E_rev = −70 mV. Take the τ values from Issue #26 or a cited source **[UNVERIFIED if absent]**.
  - Two compartments coupled by g_c (soma + dendrite) in the DSL.
- **Tests first:**
  - A synaptic current reverses sign at E_rev (tol 1e−9).
  - Two passive compartments with no input settle to a common rest.
  - Current injected into the dendrite produces an attenuated, delayed soma response. Assert attenuation < 1, and that the delay increases as g_c decreases.
- **Done:** tests green; an example `.neuron` file.
- **Model:** **Sonnet**. Reviewer: **Opus**.
- **Depends on:** NL-09. **Approval:** PR. **Est.:** $1.5
- **Milestone C:** report spend.

---

### Phase D: Phase 3, Circuits & Memory (engine-only; full detail in `docs/phase3_spec.md`)

> `docs/phase3_spec.md` is the authority for Phase 3. The condensed tests below are for planning only. If they disagree with the file, **the file wins**, and you flag the disagreement.

#### NL-13: Phase 3 plan + Part A failing tests
- **Goal:** Get the phase D plan approved, then write the failing tests T-A1 to T-A13.
- **Key tests (condensed):**
  - The heap pops ties in FIFO order by `seq`.
  - `pop_until(2.0)` returns exactly 2 of the events [1.0, 2.0, 2.0000001, 5.0].
  - Ring buffer: a spike at t = 1.0 ms with delay 1.5 ms is delivered at t = 2.5 ms (step 25 at dt = 0.1). A delay < dt raises `ValueError`.
  - Exact PSP, with τ_m = 20 and τ_s = 5:
    - V(10 ms) = **0.1570651**
    - peak at **9.241962 ms**
    - V_peak = **0.1574901**
  - RK4 at dt = 0.01 is within 1e−6; Euler shows first-order error.
  - Linearity of two spikes; delay in a two-neuron chain; determinism (identical rasters, NumPy vs Numba).
  - Poisson at 20 Hz: mean ISI 50 ms ± 2%, CV 1.0 ± 0.03, KS p > 0.01.
  - Event mode raises `NotImplementedError` for HH/Izhikevich; the 72 grammar tests pass.
- **Model:** **Opus** writes the phase plan; **Sonnet** writes the tests; **Opus** reviews the tests' numerical criteria.
- **Depends on:** phase C complete (at least NL-09). **Approval:** phase plan, failing tests. **Est.:** $1.0

#### NL-14: Part A implementation (event queue, ring buffer, exact propagators, run modes)
- **Tasks:**
  - REQ-A1–A6, A9 (heap, tie-break order, ring buffer, delays, synapse kernels, run modes).
  - The fixed within-step order: deliver → integrate → threshold → reset → plasticity → push.
- **Done:** T-A1–A12 (excluding grammar) green.
- **Model:** **Sonnet**. Reviewer: **Opus**. **Depends on:** NL-13. **Approval:** PR. **Est.:** $2.0

#### NL-15: Part A DSL extension, monitors, Poisson generator
- **Tasks:**
  - REQ-A7: `synapse`, `connect` and `plasticity` blocks. The grammar stays LALR(1) and the old tests pass.
  - REQ-A8: `SpikeMonitor`, `StateMonitor`.
  - The Poisson input generator.
  - `examples/chain.neuron`.
- **Done:** T-A11, T-A13 green; `docs/engine/events.md` written.
- **Model:** **Sonnet**. Reviewer: **Opus** (grammar conflicts and numerics). **Depends on:** NL-14. **Approval:** PR. **Est.:** $1.5

#### NL-16: Part B, pair STDP (tests then implementation)
- **Key tests (condensed):** A₊ = 0.005, A₋ = 0.00525, τ = 20 ms, w_max = 1 (Song, Miller & Abbott, 2000):
  - Single pairs:
    - Δt = +10 ms → **+0.0030327**
    - Δt = −10 ms → **−0.0031843**
    - Δt = +20 ms → **+0.0018394**
  - Window integral **−0.005 ms**.
  - All-to-all (pre at 0 and 5, post at 10) → **0.0069267**; nearest-neighbor → **0.0038940**.
  - Multiplicative at w = 0.5: **+0.0015163** / **−0.0015921**.
  - Hard bounds hold exactly.
  - Trace result = brute-force pair sum (1e−10).
  - Poisson drift (slow): 10 Hz/10 Hz → **−5.0×10⁻⁴ /s ± 1.5×10⁻⁴**.
  - A 3 ms axonal delay → **0.0035234**.
- **Done:** T-B1–T-B12 green.
- **Model:** **Sonnet** (tests, then implementation; two approval stops). Reviewer: **Opus**.
- **Depends on:** NL-14. **Approval:** failing tests, then PR. **Est.:** $1.5

#### NL-17 (optional / stretch): Triplet STDP
- **Key tests:** visual-cortex all-to-all full parameters (Pfister & Gerstner, 2006, Table 3):
  - Pre at 0, post at 10 and 20 → total **1.74033×10⁻³**.
  - Post at 0, pre at 10 and 20 → **−9.1846×10⁻³**.
  - The BCM crossing is within 20% of the theoretical value.
- **Model:** **Sonnet**. Reviewer: **Opus**. **Depends on:** NL-16. **Approval:** Bharg must opt in, then PR. **Est.:** $0.8

#### NL-18: E/I network, STDP competition demo, 10k benchmark
- **Goal:**
  - Original spec: "Build an E/I network with an event-driven priority queue, plus STDP."
  - Phase 3 spec REQ-B7: a Song-style competition demo, with a bimodal (additive) vs unimodal (multiplicative) weight histogram.
- **Tasks:**
  - `network.py` populations and projections; an E/I network example; `notebooks/phase3_stdp_competition.ipynb`.
  - `benchmarks/bench_10k_network.py`: 10k LIF, in-degree 1,000, 5 Hz, 1 s, dt = 0.1 ms.
- **Done:**
  - Qualitative demo figures in `docs/figures/`.
  - The benchmark is recorded against **both** targets: "< 60 s" (Phase 3 spec) and "faster than real time" (original). See conflict C1. Report it; don't fail CI on it.
- **Model:** **Sonnet**. Reviewer: **Opus**. **Depends on:** NL-15, NL-16. **Approval:** PR. **Est.:** $1.5

#### NL-19: Part C, classic Hopfield (tests then implementation)
- **Key tests (condensed):**
  - W is symmetric with a zero diagonal.
  - One pattern with 20% of bits flipped recovers |m| = 1 within 2 sweeps.
  - Async energy is non-increasing after every flip; the ΔE formula matches.
  - Synchronous 2-cycle: N = 2, W = [[0,1],[1,0]], s₀ = (+1, −1).
  - Sign symmetry.
  - The 3-mixture overlaps are **0.5 ± 0.05**.
  - Recall at N = 1,000:
    - α = 0.05: m ≥ **0.995**
    - α = 0.10: m ≥ **0.98**
    - α = 0.20: m ≤ **0.65**
  - The incremental-field sweep at N = 2,000 takes < 0.5 s (benchmark).
- **Model:** **Sonnet**. Reviewer: **Opus**. **Depends on:** NL-13 (independent of NL-14–18; can run in parallel if concurrency allows). **Approval:** failing tests, then PR. **Est.:** $1.2

#### NL-20: Hopfield capacity curve (+ modern Hopfield stretch)
- **Key tests (condensed):**
  - Capacity curve (slow): N ∈ {250, 500, 1000}, α = 0.05–0.25, ≥ 20 trials.
    - Mean m decreases with α.
    - For N = 1,000, the α where m first drops below 0.9 is in **[0.12, 0.18]**.
    - The figure shows α_c = 0.138 (Amit, Gutfreund & Sompolinsky, 1985).
  - Modern Hopfield (stretch; Ramsauer et al., 2020): d = 64, p = 1,000, 6 of 64 bits flipped, one step → **≥ 99%** exact retrieval; β → 0 gives the pattern mean.
- **Done:** the classic tests green; `docs/figures/hopfield_capacity.png` with bootstrap CIs; `notebooks/phase3_hopfield.ipynb`.
- **Model:** **Sonnet**. Reviewer: **Opus**. **Depends on:** NL-19. **Approval:** PR; the modern stretch needs Bharg's opt-in. **Est.:** $1.0

#### NL-21: Working-memory bump attractor (original spec, BIPN 164/147, COGS 101B)
- **Goal:** A ring-attractor rate network with local excitation and broad inhibition that holds a transient cue as a persistent bump. **This is not detailed in `phase3_spec.md`.** Opus must write a mini-spec (equations, parameters with citations) for approval first. **[UNVERIFIED parameters]**
- **Tests (to be finalized in the mini-spec):**
  - After the cue is removed, the bump persists for ≥ 1 s of simulated time.
  - The bump's peak position stays within a set drift tolerance without noise.
  - With uniform weights (no structured connectivity), no bump persists.
- **Model:** **Opus** (mini-spec), then **Sonnet** (implementation). Reviewer: **Opus**. **Depends on:** NL-14. **Approval:** mini-spec, failing tests, PR. **Est.:** $1.2
- **Milestone D:** report spend. Phase 3's definition of done (from `phase3_spec.md` §6) must hold: required tests green, slow tests pass nightly, three notebooks/figures, `docs/engine/` pages, **no FastAPI/frontend changes**, benchmarks recorded.

---

### Phase E: Allen data fitting & validation

#### NL-22: Allen data retrieval, caching, preprocessing
- **Goal:** Reproducible access to **specimen 464212183, sweeps 29–31** (from Issue #26).
- **Tasks:**
  1. Run `scripts/allen_fetch.py` (it already exists in Issue #26; adapt it, don't rewrite it).
  2. Cache the raw data outside git. Commit **small fixtures** (short excerpts) under `tests/fixtures/allen/`.
  3. Extract the stimulus current, voltage response, sampling rate and units, and convert to mV / ms / pA.
  4. Detect spikes (threshold + refractory).
- **Facts to verify, not assume [UNVERIFIED]:** the stimulus type of sweeps 29–31 (e.g. long square vs ramp), the sampling rate, and whether access goes through AllenSDK or the raw API.
- **Tests first:**
  - Fixture loading gives the expected shapes and units.
  - Spike detection on a synthetic trace with known spikes finds an exact count and times within 1 sample.
  - CI makes no network calls (enforce by monkeypatching the network).
- **Done:** a tidy `SweepData` dataclass for each sweep; a summary table (spike count, rate, rest V) in `docs/engine/allen.md`.
- **Model:** **Sonnet**. Reviewer: Composer 2.5 (non-numerical) or Opus if there's spike-detection math. **Depends on:** NL-01. Can run in parallel with phases C/D. **Approval:** PR. **Est.:** $1.0

#### NL-23: Model fitting (Izhikevich or AdEx) + metrics
- **Goal:** Original spec: "Fit Izhikevich or adaptive-exponential parameters by least squares or CMA-ES." Metrics: spike-time accuracy and subthreshold RMSE. MATH 20E: use gradients of the fitting loss.
- **Tasks:**
  1. **Opus** writes a fitting plan first: which model, which loss, held-out design, optimizer.
     - Loss = w₁·(subthreshold RMSE, masked around spikes) + w₂·(1 − Γ) or a spike-count/timing term.
     - Held-out design: fit on 2 sweeps, test on the 3rd.
     - Optimizer: `scipy.optimize.least_squares` with finite-difference gradients, or CMA-ES (`cma` package, which would be a new dependency and needs approval).
  2. Implement `fitting/loss.py`, `fit.py`, `metrics.py`.
  3. Check the gradient with central differences.
- **Tests first:**
  - **Parameter recovery:** simulate an Izhikevich RS trace with known parameters, add noise, fit, and recover a, b, c, d within 10%.
  - The gradient check matches finite differences to rtol 1e−4.
  - Metrics on identical traces: RMSE = 0, Γ = 1.
- **Acceptance:** report the held-out sweep's Γ and RMSE (mV). There's no pass threshold for real data (none is in the spec); Bharg decides. **[UNVERIFIED target]**
- **Outputs:** `docs/figures/allen_fit_sweep{29,30,31}.png`, `docs/engine/fitting.md`.
- **Model:** **Opus** (fitting plan and loss math), **Sonnet** (implementation). Reviewer: **Opus**. **Depends on:** NL-09, NL-22. **Approval:** fitting plan, failing tests, PR. **Est.:** $2.5
- **Milestone E:** report spend.

---

### Phase F: Demo notebook & visualization

#### NL-24: End-to-end demo notebook
- **Goal:** The engine-only "done": type a new model in the DSL → simulate → phase plane + bifurcation → compare with Brian2 → circuit and memory demos → Allen fit.
- **Outputs:** `notebooks/neuronlab_demo.ipynb`. It runs top to bottom in < 5 min on a laptop (slow parts cached). A CI smoke test runs it with reduced sizes (nbmake/nbclient **[new dev dependency: approval]**).
- **Model:** **Sonnet**. Reviewer: Composer 2.5. **Depends on:** NL-11, NL-18, NL-20, NL-23. **Approval:** PR. **Est.:** $1.0

#### NL-25: Plot styling and figure consistency
- **Tasks:** `viz/style.py`, a consistent palette, axis labels with units, and regenerating every figure in `docs/figures/` from one script.
- **Model:** **Composer 2.5**. Reviewer: Sonnet. **Depends on:** NL-24. **Approval:** PR. **Est.:** $0.3
- **Milestone F:** report spend.

---

### Phase H: Write-up, README, video script, poster, release (run before phase G)

#### NL-29: Paper-style README + 6–8 page math and methods write-up
- **Tasks:**
  - README: the pitch, a quickstart, a DSL example, figures, a validation table, how each UCSD course maps to the work, and how AI tools were used (honestly).
  - The write-up (`docs/writeup/neuronlab.md` → PDF): models; DSL and compiler; solvers and convergence; FHN stability and Hopf (with the NL-02 reconciliation); circuits, STDP and Hopfield capacity; Allen fitting; limitations; references.
  - **Every number in it comes from a test, a figure or a benchmark in the repo.**
- **Model:** **Opus** drafts the math and methods sections. **Composer 2.5** handles formatting, the README and the PDF build. Reviewer: Sonnet (the cross-model rule).
- **Depends on:** phase F. **Approval:** PR. **Est.:** $2.0

#### NL-30: Demo video script + poster (poster optional)
- **Outputs:**
  - `docs/writeup/video_script.md`: a 2-minute script, shot list and timestamps. Bharg records it.
  - Optional `docs/writeup/poster.pdf`: one page, built from the existing figures.
- **Model:** **Composer 2.5**. Reviewer: Sonnet. **Depends on:** NL-29. **Approval:** PR. **Est.:** $0.4

#### NL-31: Final audit and release tag
- **Tasks:**
  1. Re-run the NL-00-style audit against Section 7.
  2. Run the full and slow tests.
  3. Coverage report.
  4. Draft a `CHANGELOG`.
  5. **Propose** a tag `v1.0.0`. Bharg creates or approves the tag and release.
- **Model:** Host. Reviewer: Bharg. **Depends on:** NL-30. **Approval:** release. **Est.:** $0.8
- **Milestone H:** report spend. This is where the core project is complete.

---

### Phase G: (Final, optional) FastAPI endpoints, web demo, deploy

> It starts only after phase H **and** Bharg's explicit go-ahead. It's in the original spec (FastAPI backend, React + Plotly, GitHub Pages or Vercel, "live web demo"). It likely crosses the $42 (70%) budget flag; the host must stop and flag there.

#### NL-26 (optional): FastAPI endpoints ("Future API hooks" from `phase3_spec.md` §7)
- **Endpoints (illustrative names from `phase3_spec.md`):**
  - `POST /circuits/run`, `WS /circuits/{id}/spikes`, `POST /circuits/validate`
  - `POST /plasticity/stdp/window`
  - `POST /hopfield/train`, `POST /hopfield/recall`, `POST /hopfield/capacity` (async job)
  - Plus single-neuron `POST /models/simulate` and `POST /analysis/phase-plane`, needed for the original "done" definition.
- **Tasks:** thin wrappers over engine functions; Pydantic schemas matching the data contracts in `phase3_spec.md` §7; request size and time limits.
- **Tests first:** the FastAPI `TestClient` hits each endpoint and gets results equal to direct engine calls; invalid DSL returns 422 with line/column; a time-limit test.
- **Model:** **Sonnet**. Reviewer: Composer 2.5 (or Opus if the numerics change). **Approval:** phase plan, failing tests, PR. **Est.:** $1.5

#### NL-27 (optional): React + Plotly front end
- **Tasks:** a DSL editor, a run button, live voltage traces, a phase-plane plot, a bifurcation diagram, a spike raster, Hopfield recall.
- **Tests:** component tests plus one end-to-end smoke test **[framework per the existing `apps/web`, UNVERIFIED]**.
- **Model:** **Sonnet**; styling by Composer 2.5. Reviewer: the other one. **Approval:** PR. **Est.:** $2.5

#### NL-28 (optional): Deploy
- **Tasks:** propose the hosting (the original spec names GitHub Pages or Vercel for the front end; backend hosting is **unspecified [UNVERIFIED]**); CI deploy workflow.
- **Approval:** a deploy is an externally visible action. Bharg must explicitly approve the target, any account or secrets setup, and the go-live. **Est.:** $0.7

---

## 6. Status update template (post after every session and at every milestone)

```
NeuronLab status · <SESSION-ID> · <date, PT>
Done:        <what was completed; PR link; commit SHAs>
Tests:       <passed>/<total>; new tests: <n>; slow suite: <pass/fail/not run>; coverage: <x%> (Δ <±y>)
CI:          <green/red + link>; CI failures on this task so far: <0/1/2>
Spend:       session $<x.xx> · phase $<y.yy> · project $<z.zz> of $60 (<p>%)
Model:       ran on <model>; recommended <model>; reviewer <model>
Model flags: <none | escalation needed: … | recommended model differs from what ran: …>
Approvals needed: <phase plan | failing test suite | PR #n | none>
Next:        <next session ID + recommended model line>
Blockers / spec conflicts: <none | quote both sources + options>
Unverified items touched: <list>
```

---

## 7. Master checklist

**Phase 0: Onboarding**
- [ ] NL-00 Repo audit & reconciliation (`docs/status/AUDIT.md`), approved
- [ ] NL-01 Commit `phase3_spec.md`, this spec, Issue #26 parameters and Allen script; slow marker; coverage

**Phase A: Math verification**
- [ ] NL-02 FHN dt bound and I_H verified or corrected; regression tests
- [ ] Milestone A spend reported

**Phase B: Solvers & codegen**
- [ ] NL-03 Solver failing test suite, approved
- [ ] NL-04 Euler + RK4
- [ ] NL-05 RK45 adaptive + event location
- [ ] NL-06 NumPy codegen from AST (+ LIF analytic ISI 29.726 ms)
- [ ] NL-07 Numba backend + parity + benchmark
- [ ] NL-08 Convergence plots + solver docs
- [ ] Milestone B spend reported

**Phase C: Models, validation, analysis**
- [ ] NL-09 LIF/Izhikevich/HH/FHN via DSL; firing patterns
- [ ] NL-10 Brian2 cross-validation (Γ > 0.9)
- [ ] NL-11 Phase-plane + fixed points (Newton) + Hopf + bifurcation diagram
- [ ] NL-12 AMPA/GABA synapses + two-compartment dendrite
- [ ] Milestone C spend reported

**Phase D: Circuits & Memory (engine-only)**
- [ ] NL-13 Phase 3 plan + Part A failing tests, approved
- [ ] NL-14 Event queue, ring buffer, exact propagators, run modes
- [ ] NL-15 DSL synapse/connect/plasticity blocks, monitors, Poisson
- [ ] NL-16 Pair STDP
- [ ] NL-17 (optional) Triplet STDP
- [ ] NL-18 E/I network, STDP competition demo, 10k benchmark
- [ ] NL-19 Classic Hopfield
- [ ] NL-20 Capacity curve (+ optional modern Hopfield)
- [ ] NL-21 Working-memory bump attractor (mini-spec approved first)
- [ ] Milestone D spend reported; Phase 3 definition of done met

**Phase E: Allen fitting**
- [ ] NL-22 Allen sweeps 29–31 retrieval, fixtures, preprocessing
- [ ] NL-23 Fitting plan approved; fit + metrics; held-out validation
- [ ] Milestone E spend reported

**Phase F: Demo**
- [ ] NL-24 End-to-end demo notebook
- [ ] NL-25 Plot styling
- [ ] Milestone F spend reported

**Phase H: Write-up & release**
- [ ] NL-29 README + 6–8 page write-up (PDF)
- [ ] NL-30 Video script (+ optional poster)
- [ ] NL-31 Final audit; release tag approved by Bharg
- [ ] Milestone H spend reported (core complete)

**Phase G: Optional web (only with explicit go-ahead; expect the 70% budget flag)**
- [ ] NL-26 FastAPI endpoints
- [ ] NL-27 React + Plotly front end
- [ ] NL-28 Deploy (explicit approval)

**Standing items**
- [ ] Every session: recommended-model line posted before start
- [ ] Every PR: CI green, reviewer model ≠ author model, Bharg approved before merge
- [ ] Budget: 70% ($42) flag raised and resolved

---

## 8. Known conflicts and unverified items (flag them; don't resolve them alone)

**Conflicts**
- **C1. 10k-neuron performance target.** The original spec says "runs faster than real time on a laptop". `phase3_spec.md` REQ-A10 says "< 60 s wall-clock for 1 s simulated" and calls it a target, not a correctness gate. Report both; Bharg picks.
- **C2. Build order.** The original spec put the core solvers before the model language. In reality, the DSL (Phase 2) came first. This plan follows the reality, so its phase letters don't match the original phase names.
- **C3. "3 Allen recordings."** The original spec says three recordings (which suggests different cells). Issue #26 specifies three sweeps (29–31) of one specimen (464212183). The plan uses Issue #26; confirm with Bharg.
- **C4. The Phase 3 file layout** in `phase3_spec.md` (`packages/engine/neuronlab/...`) is a suggestion. The actual repo layout wins (see the NL-00 audit).
- **C5. `math_spec.md` values** (dt < 0.055, I_H ≈ 0.29486) vs Grok's checks with the classic parameters (Section 2.1). NL-02 resolves this.

**Unverified (confirm from the repo, Issue #26, or sources)**
- Repo paths, existing conventions, the lint tool, and the Python/NumPy/Numba/Lark versions (no spec pins them).
- Whether Freebuff's solver tests and parser fuzz tests exist, and where.
- The exact parameter values in Issue #26 (this doc cites Izhikevich 2003 presets only as a cross-check).
- HH rheobase and firing frequency (not asserted in tests).
- The coincidence-factor formula and window (Kistler et al., 1997) used for "Γ > 0.9".
- AMPA/GABA time constants, if they're not in Issue #26.
- The stimulus type and sampling rate of sweeps 29–31, and whether access goes through AllenSDK or the raw API.
- The bump-attractor parameters (NL-21 mini-spec).
- All session cost estimates; actual Party metering replaces them.
- Backend hosting for phase G (the original spec names only GitHub Pages/Vercel).
- The Allen API needs no key (believed to be public).

**Verified on Nov 17, 2026 (by Grok, before this handoff)**
- The STDP parameters (Song, Miller & Abbott 2000; Pfister & Gerstner 2006, Tables 3–4, cross-checked against NEST) and the Hopfield α_c = 0.138 / m = 0.967 (Amit, Gutfreund & Sompolinsky 1985) used in `phase3_spec.md`.
- The analytic expected values in this doc (exp-decay Euler/RK4 errors, Euler oscillator energy growth, the LIF ISI, the PSP closed form, the FHN fixed point and Hopf current with the classic parameters), computed numerically.
