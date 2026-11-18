# NL-00 Phase 0 audit

**Status:** draft for owner reconciliation. Not approved. NL-01 not started.
**Date:** 2026-11-18
**Scope of this document:** repository, engineering and non-math audit.
The math verification and decision (§6) belong to the architect (Opus) and are
**pending**; nothing in this file is a math verdict.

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

## 6. Math spec comparison — PENDING architect (Opus)

Owner rule: math verification and the decision must come from architect Opus,
never Fable, and must not be replaced by engineer-only checks. This section is a
placeholder for that work.

What the committed spec (`docs/math_spec.md`, NL-FHN-1.0) contains, for the
architect's starting inventory only (structure, not correctness):

| Topic in the request | Present in committed spec? | Where |
| --- | --- | --- |
| Cardano fixed points | Partly: depressed cubic `p`, `q` and the discriminant `Δ`; **no closed-form Cardano/trigonometric root formula** | §5.2 |
| Hopf | Yes: `v_H`, `I_H`, default `I_H ≈ 0.29486` | §6.3 |
| First Lyapunov coefficient (Hopf criticality) | **Absent** — the word "Lyapunov" does not appear | — |
| Reference numerical checks | Yes: equilibrium table, limit-cycle table, 6 acceptance tests | §9 |

Points the engineer **noticed but did not adjudicate**, passed on for architect review:

- The §6.1 Jacobian has `1/ε` factors in the `v` row, while the canonical fast
  form in §3.1 has none; the §6.2 trace uses the same `(1 - v*²)/ε` form.
- The §9 row for `I = 0.1` has no `v*`/`w*` and gives coarse `T`/`D` values.

Because the newer spec is inaccessible (§5), the "committed vs newer" comparison
cannot be completed as requested. The architect can only verify the committed spec
on its own terms unless the owner provides the newer text.

## 7. Independent review

Not done. The request asks for an independent review from a different model
(for example Grok). None of the agents in this session is known to be a non-Anthropic model,
so that needs an owner decision.

## 8. Spend

Measured spend is not visible from this session (no cost meter is available to
the agent), so no figure is reported against the $60 budget. The engineering
audit consisted of read-only inspection, one uv sync and two pytest runs.

## 9. Stop point

No NL-01 work, no merge, no audit approval. Waiting for the architect (Opus) math
turn and then owner reconciliation.
