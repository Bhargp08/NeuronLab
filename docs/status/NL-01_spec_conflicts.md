# NL-01 source-document reconciliation and open conflicts

**Sources committed verbatim (owner-supplied, Nov 17, 2026 PT):**
`docs/NEURONLAB_PARTY_HOST_SPEC.md` (master handoff, "handoff") and
`docs/phase3_spec.md` ("Phase 3"). Neither file was edited. This note records
where they differ from the current session gates, the repository, or each other.
Items marked **HOLD** are not acted on until the owner decides.

## 1. Conflicts with current gates (G1–G3 resolved; see rows)

| # | Handoff / Phase 3 says | Current gate (NL-01 brief) | Treatment |
|---|---|---|---|
| G1 | Handoff §3.1, NL-01: model **Composer 2.5**; reviewer Sonnet. Rubric: Sonnet implements, Opus verifies math. | The engineer must run **Claude Sonnet**; this session does. | **Resolved, owner approval 2026-11-18 04:37 UTC (via the Host).** Sonnet 5.5 implements; the NL-01 Sonnet work is ratified; the cheapest suitable model does separately scoped docs and chores. The handoff's Composer 2.5 assignment is superseded. |
| G2 | Handoff §3.1: reviewer must be a different model; Sonnet code is reviewed by Opus (numerical) or Composer 2.5/Sonnet (other). Phase 3 §3.5/4.5/5.5 assign Gemini Pro as cross-checker and Grok as "manager". | Future code PRs need independent **non-Anthropic Grok** review before approval; Opus adjudicates any math. | **Resolved, owner approval 2026-11-18 04:37 UTC (via the Host).** Code PRs need an independent non-Anthropic review by Grok 4.7, plus Opus mathematical and numerical verification where math is involved; the Host coordinates who runs each review. Gemini and Composer sign-offs are superseded. |
| G3 | Handoff §3.1: Host runs on "GPT via Codex"; Phase 3 §3.5 uses Freebuff (tests) and Cursor (implementation). | This is a Party team chat with a Sonnet engineer. | **Resolved, owner approval 2026-11-18 04:37 UTC (via the Host).** The Host coordinates, Sonnet writes tests and code, Opus does the math and Grok reviews. The historical assignments (GPT via Codex as Host, Freebuff for tests, Cursor for implementation, Gemini as cross-checker, Grok as "manager") are superseded. Red-test checkpoints are retained (G4). |
| G4 | Handoff §3.3: failing-test suite ("red") needs approval before implementation. | Same (brief: follow failing-test approval checkpoints). | `tests/test_params_present.py` was committed red on `nl-01-params-red`; the owner approved it (03:11 UTC), then `params.py` and `scripts/allen_fetch.py` were added on PR #4. |

## 2. Conflicts with the repository

| # | Document | Repository | Treatment |
|---|---|---|---|
| R1 | Layout `packages/engine/neuronlab/...`, `tests/engine/...` (handoff §4.1, Phase 3 §2.1, C4) | Package is `neuronlab/` at the repo root; tests are in `tests/` and `apps/*/tests` | Repo layout wins (handoff §4 rule). Proposed: `neuronlab/models/params.py`, `scripts/allen_fetch.py`, `tests/test_params_present.py`. |
| R2 | Branch `nl/<id>-<slug>`, Conventional Commits, PR title `[NL-xx] ...` | Session branches are `ab/<timestamp>-<id>`; commit subjects are plain sentences | Repo convention followed; PR #4 title uses the `NL-01:` prefix. |
| R3 | Coverage target ≥ 85% on `packages/engine` | `--cov` over `neuronlab` and `neuronlab_api` is now configured; current total 100% | **Resolved, owner approval 2026-11-18 04:37 UTC (via the Host).** Engine (`neuronlab/`) coverage must be ≥ 85% with no drop of more than 1 percentage point against the merge-base under identical coverage settings; API (`neuronlab_api`) coverage is measured and reported separately. The existing combined `fail_under = 85` stays but does not by itself prove R3. No CI change. |
| R4 | Handoff §2.1 / Phase 3 §0 compare against `I_H ≈ 0.29486`, Euler `dt < 0.055` | Merged `docs/math_spec.md` is **NL-FHN-1.1**: `I_H = 0.331281`; NL-00 AUDIT §6 already corrected the spec | **Resolved by NL-02 (Issue #27).** Superseded: `I_H ≈ 0.29486`, `dt < 0.055` and the cycle test "1.1× diverges". `docs/math_spec.md` is now NL-FHN-1.2; see its §12. Oracle: `tests/test_fhn_math_spec.py`, `neuronlab/models/fhn_math.py`. |
| R5 | Handoff §2: "Phase 2 ... 72 tests", "uv monorepo" | Confirmed: 72 passed on `main` | Consistent. |

## 3. Differences between the two documents and Issue #26

| # | Item | Treatment |
|---|---|---|
| D1 | C3: handoff says three Allen "recordings"; Issue #26 specifies three sweeps (29, 30, 31) of specimen 464212183. | Issue #26 followed (as the handoff proposes); owner to confirm. |
| D2 | Handoff NL-22: stimulus type of sweeps 29–31 and sampling rate are unverified. Issue #26 reports Long Square sweeps with 9, 19, 27 spikes. | Unchanged; the NWB file has never been downloaded. |
| D3 | Handoff NL-09 cross-checks Izhikevich 2003 RS/IB/CH presets. | Matches Issue #26 (0.02/0.2/−65/8, −55/4, −50/2). |
| D4 | Phase 3 §2.1 / REQ-A10: "< 60 s for 1 s simulated" vs handoff C1 "faster than real time". | Not an NL-01 matter; report both at NL-18. |
| D5 | Phase 3 §4.1 triplet constants (e.g. A₂⁺ = 5×10⁻¹⁰, A₃⁺ = 6.2×10⁻³) were not checked against Pfister & Gerstner (2006) here. | Not used in NL-01 (stretch). Source check before NL-17. |

## 4. Other items for the owner
- Handoff §3.7 says CI must not make network calls: `scripts/allen_fetch.py` must stay out of the test path.
- `.party/` does not exist in the repository; nothing recorded there.
