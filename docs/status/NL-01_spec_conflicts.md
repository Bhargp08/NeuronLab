# NL-01 source-document reconciliation and open conflicts

**Sources committed verbatim (owner-supplied, Nov 17, 2026 PT):**
`docs/NEURONLAB_PARTY_HOST_SPEC.md` (master handoff, "handoff") and
`docs/phase3_spec.md` ("Phase 3"). Neither file was edited. This note records
where they differ from the current session gates, the repository, or each other.
Items marked **HOLD** are not acted on until the owner decides.

## 1. Conflicts with current gates (HOLD for owner decision)

| # | Handoff / Phase 3 says | Current gate (NL-01 brief) | Treatment |
|---|---|---|---|
| G1 | Handoff §3.1, NL-01: model **Composer 2.5**; reviewer Sonnet. Rubric: Sonnet implements, Opus verifies math. | The engineer must run **Claude Sonnet**; this session does. | Current gate followed. Composer 2.5 not used. |
| G2 | Handoff §3.1: reviewer must be a different model; Sonnet code is reviewed by Opus (numerical) or Composer 2.5/Sonnet (other). Phase 3 §3.5/4.5/5.5 assign Gemini Pro as cross-checker and Grok as "manager". | Future code PRs need independent **non-Anthropic Grok** review before approval; Opus adjudicates any math. | Grok review required. The engineer cannot obtain it (integrations permission is off). Gemini/Composer sign-offs are not accepted as a substitute. **HOLD** who runs it. |
| G3 | Handoff §3.1: Host runs on "GPT via Codex"; Phase 3 §3.5 uses Freebuff (tests) and Cursor (implementation). | This is a Party team chat with a Sonnet engineer. | Tool roles in the documents are historical; no Freebuff/Cursor work is assumed. |
| G4 | Handoff §3.3: failing-test suite ("red") needs approval before implementation. | Same (brief: follow failing-test approval checkpoints). | `tests/test_params_present.py` is committed red on branch `nl-01-params-red` (no PR); `params.py` and `scripts/allen_fetch.py` wait for approval. |

## 2. Conflicts with the repository

| # | Document | Repository | Treatment |
|---|---|---|---|
| R1 | Layout `packages/engine/neuronlab/...`, `tests/engine/...` (handoff §4.1, Phase 3 §2.1, C4) | Package is `neuronlab/` at the repo root; tests are in `tests/` and `apps/*/tests` | Repo layout wins (handoff §4 rule). Proposed: `neuronlab/models/params.py`, `scripts/allen_fetch.py`, `tests/test_params_present.py`. |
| R2 | Branch `nl/<id>-<slug>`, Conventional Commits, PR title `[NL-xx] ...` | Session branches are `ab/<timestamp>-<id>`; commit subjects are plain sentences | Repo convention followed; PR #4 title uses the `NL-01:` prefix. |
| R3 | Coverage target ≥ 85% on `packages/engine` | `--cov` over `neuronlab` and `neuronlab_api` is now configured; current total 100% | `fail_under = 85` added. "No PR lowers it by more than 1 point" is not enforced; needs a decision on a baseline mechanism. |
| R4 | Handoff §2.1 / Phase 3 §0 compare against `I_H ≈ 0.29486`, Euler `dt < 0.055` | Merged `docs/math_spec.md` is **NL-FHN-1.1**: `I_H = 0.331281`; NL-00 AUDIT §6 already corrected the spec | Both documents are stale on these numbers. NL-02 must reconcile; not touched here. **Math: needs Opus verification before any PR approval that depends on it.** |
| R5 | Handoff §2: "Phase 2 ... 72 tests", "uv monorepo" | Confirmed: 72 passed on `main` | Consistent. |

## 3. Differences between the two documents and Issue #26

| # | Item | Treatment |
|---|---|---|
| D1 | C3: handoff says three Allen "recordings"; Issue #26 specifies three sweeps (29, 30, 31) of specimen 464212183. | Issue #26 followed (as the handoff proposes); owner to confirm. |
| D2 | Handoff NL-22: stimulus type of sweeps 29–31 and sampling rate are unverified. Issue #26 reports Long Square sweeps with 9, 19, 27 spikes. | Unchanged; the NWB file has never been downloaded. |
| D3 | Handoff NL-09 cross-checks Izhikevich 2003 RS/IB/CH presets. | Matches Issue #26 (0.02/0.2/−65/8, −55/4, −50/2). |
| D4 | Phase 3 §2.1 / REQ-A10: "< 60 s for 1 s simulated" vs handoff C1 "faster than real time". | Not an NL-01 matter; report both at NL-18. |
| D5 | Phase 3 §4.1 gives Pfister–Gerstner triplet constants with unit-inconsistent magnitudes (e.g. A₂⁺ = 5×10⁻¹⁰ with A₃⁺ = 6.2×10⁻³). | Not used in NL-01 (stretch). Flag for Opus/Gemini-style source check before NL-17. |

## 4. Other items for the owner
- Handoff §3.7 says CI must not make network calls: `scripts/allen_fetch.py` must stay out of the test path.
- `.party/` does not exist in the repository; nothing recorded there.
