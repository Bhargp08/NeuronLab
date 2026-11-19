"""NL-05 RED tests: RK45 dense output and threshold event location (draft; expected red).

Provisional contract (see the PR description for the decisions table and open questions)
-----------------------------------------------------------------------------------------
``RK45().solve(f, span, y0, rtol=, atol=, max_steps=, dense_output=False, events=None)``

* ``events``: ``None``, a callable ``g(t, y) -> float`` or a sequence of them. An event is a sign
  change of ``g`` along the accepted trajectory (zero crossing). ``g.direction`` (optional
  attribute, default 0): ``+1`` only rising, ``-1`` only falling, ``0`` both. Events are
  NON-TERMINAL: the integration always continues to ``t1``.
* ``Result.t_events`` / ``Result.y_events``: one entry per event function, in order; ``t_events[i]``
  is a 1-D array of event times (increasing), ``y_events[i]`` has shape ``(k_i, m)``.
  The attributes' values when ``events`` is not given are not specified by these tests.
* ``dense_output=True`` adds ``Result.sol``, callable ``sol(t)``: scalar ``t`` -> shape ``(m,)``,
  1-D array ``t`` -> shape ``(len(t), m)``; ``t`` outside ``[t0, t1]`` raises ``ValueError``.
* Open (see PR decisions table): g exactly 0 at a node or at t0; ``sol`` outside [t0, t1] raises
  here (SciPy extrapolates); whether RK45 also takes the NL-04 ``event_hook``.
* Observation must not change the integration: accepted ``t``/``y`` are BYTE-identical and
  ``nfev`` identical with the options off or on (the event/dense machinery calls ``f`` zero extra
  times; ``g`` is the caller's own function and is not counted in ``nfev``).

Two kinds of test
-----------------
* RED (expected to fail today with ``TypeError: ... unexpected keyword argument 'events'`` /
  ``'dense_output'``, or ``AttributeError`` on the missing result fields): everything that
  passes ``events=`` or ``dense_output=``.
* PASSING regressions (green today, must stay green): the ``test_baseline_*``,
  ``test_controller_*`` and ``test_step_structure_*`` tests, which only call the existing API and
  compare with ``tests/fixtures/rk45_baseline.json`` (captured from main ebea2c0 by
  ``tests/fixtures/generate_rk45_baseline.py``; floats are ``float.hex`` strings, compared exactly).
The NL-03 RK45 suite lives unchanged in ``tests/test_solvers_rk45.py``.
"""

import json
import math
import pathlib

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from neuronlab.solvers import RK45
from tests.fixtures.rk45_problems import CASES, oscillator, ramp, stiffish

BASELINE = json.loads((pathlib.Path(__file__).parent / "fixtures" / "rk45_baseline.json").read_text())
CASE_NAMES = list(CASES)


# ----------------------------------------------------------------------------------- helpers
def run(name, **extra):
    """Solve a shared case; return ``(result, n_actual_f_calls)``."""
    f, span, y0, opts = CASES[name]
    calls = [0]

    def counted(t, y):
        calls[0] += 1
        return f(t, y)

    res = RK45().solve(counted, span, np.array(y0), **opts, **extra)
    return res, calls[0]


def threshold(level, direction=0):
    def g(t, y):
        return float(y[0]) - level

    g.direction = direction
    return g


def never(t, y):
    return 1.0  # constant sign: never fires


def baseline(name):
    c = BASELINE["cases"][name]
    t = np.array([float.fromhex(x) for x in c["t"]])
    y = np.array([[float.fromhex(x) for x in row] for row in c["y"]])
    return t, y, c["nfev"], c["status"]


def attempts(res):
    """Step attempts implied by ``nfev`` (1 initial f, 0-or-1 starting-step probe, 6 per attempt)."""
    extra = (res.nfev - 1) % 6
    assert extra in (0, 1)
    return (res.nfev - 1 - extra) // 6


# ============================================================ PASSING regressions (green today)
@pytest.mark.parametrize("name", CASE_NAMES)
def test_baseline_steps_nfev_status_bit_identical_to_captured_main(name):
    """Accepted steps, y and nfev equal the values captured from main ebea2c0 EXACTLY."""
    t, y, nfev, status = baseline(name)
    res, calls = run(name)
    assert res.t.tobytes() == t.tobytes()
    assert res.y.tobytes() == y.tobytes()
    assert res.nfev == nfev and res.status == status
    assert calls == res.nfev  # nfev equals the true number of f calls


def test_baseline_fixture_provenance_recorded():
    p = BASELINE["provenance"]
    assert p["generated_from_commit"] == "ebea2c040bdf80b69d11d700bb8cd0d4e8eb5a73"
    assert p["generator"] == "tests/fixtures/generate_rk45_baseline.py"


@pytest.mark.parametrize("name", CASE_NAMES)
def test_controller_step_growth_is_capped_at_10x(name):
    """Controller (safety 0.9, factors in [0.2, 10]): an accepted step never grows by more than 10x."""
    res, _ = run(name)
    h = np.diff(res.t)
    assert np.all(h > 0)
    # the last step is clipped to t1 (it can only be shorter than the controller proposed)
    assert np.all(h[1:-1] <= 10.0 * h[:-2] * (1 + 1e-12))


def test_controller_rejected_steps_are_counted_in_nfev():
    """The stiff-ish case has rejected attempts; each costs 6 evaluations and is in nfev."""
    res, calls = run("stiffish")
    accepted = len(res.t) - 1
    assert attempts(res) > accepted  # at least one rejection
    assert res.nfev == calls
    for name in CASE_NAMES:
        r, _ = run(name)
        assert attempts(r) >= len(r.t) - 1


def test_controller_tighter_tolerance_accepts_more_steps():
    f, span, y0, _ = CASES["oscillator"]
    loose = RK45().solve(f, span, np.array(y0), rtol=1e-4, atol=1e-6)
    tight = RK45().solve(f, span, np.array(y0), rtol=1e-9, atol=1e-11)
    assert len(tight.t) > len(loose.t) and tight.nfev > loose.nfev


def test_step_structure_ramp_has_a_wide_step_containing_half():
    """y' = 1, y(0) = 0 on [0, 1]: 0.5 is strictly inside one accepted step, not a node."""
    res, _ = run("ramp")
    assert 0.5 not in res.t
    k = int(np.searchsorted(res.t, 0.5)) - 1
    lo, hi = res.t[k], res.t[k + 1]
    assert lo < 0.5 < hi
    assert 0.5 - lo > 1e-3 and hi - 0.5 > 1e-3  # strictly interior with margin, not rounding
    assert len(res.t) >= 4  # the other accepted steps do not contain 0.5


# ================================================================== RED: event location
def test_event_ramp_hits_half_at_t_half_within_1e8():
    """NL-05 acceptance: y' = 1, y(0) = 0, threshold y = 0.5 at t = 0.5 +/- 1e-8."""
    res, _ = run("ramp", events=threshold(0.5))
    assert len(res.t_events) == 1 and len(res.t_events[0]) == 1
    assert abs(res.t_events[0][0] - 0.5) <= 1e-8
    assert res.y_events[0].shape == (1, 1)
    assert abs(res.y_events[0][0, 0] - 0.5) <= 1e-8


def test_event_crossing_is_strictly_inside_one_accepted_step():
    """The located time is not a step boundary; exactly one accepted step contains it."""
    res, _ = run("ramp", events=threshold(0.5))
    te = res.t_events[0][0]
    assert te not in res.t  # exact float membership
    containing = [(a, b) for a, b in zip(res.t[:-1], res.t[1:]) if a < te < b]
    assert len(containing) == 1
    a, b = containing[0]
    assert te - a > 1e-3 and b - te > 1e-3
    assert len(res.t) - 1 >= 4  # and the remaining accepted steps are crossing-free


def test_event_threshold_never_reached_reports_no_event_and_no_crossing_step():
    """A step (indeed the whole run) with no crossing: y' = 1 on [0, 1] never reaches y = 2."""
    res, _ = run("ramp", events=threshold(2.0))
    assert len(res.t_events) == 1
    assert len(res.t_events[0]) == 0 and res.y_events[0].shape == (0, 1)
    assert res.status == 0


def test_event_only_the_crossing_step_reports_an_event():
    """Every accepted step except the bracketing one has no sign change of g at its ends."""
    res, _ = run("ramp", events=threshold(0.5))
    g = res.y[:, 0] - 0.5
    changes = [k for k in range(len(g) - 1) if g[k] * g[k + 1] < 0]
    assert len(changes) == 1 and len(res.t_events[0]) == 1
    assert res.t[changes[0]] < res.t_events[0][0] < res.t[changes[0] + 1]


def test_event_direction_filters_rising_and_falling():
    """y = cos t crosses 0 falling at pi/2 and rising at 3 pi/2 on [0, 2 pi]."""
    kw = dict(rtol=1e-9, atol=1e-12)
    f, span, y0, _ = CASES["oscillator"]

    def g_for(d):
        def g(t, y):
            return float(y[0])

        g.direction = d
        return g

    both = RK45().solve(f, span, np.array(y0), events=g_for(0), **kw)
    fall = RK45().solve(f, span, np.array(y0), events=g_for(-1), **kw)
    rise = RK45().solve(f, span, np.array(y0), events=g_for(+1), **kw)
    assert both.t_events[0] == pytest.approx([math.pi / 2, 3 * math.pi / 2], abs=1e-7)
    assert fall.t_events[0] == pytest.approx([math.pi / 2], abs=1e-7)
    assert rise.t_events[0] == pytest.approx([3 * math.pi / 2], abs=1e-7)


def test_event_decay_matches_closed_form_ln2():
    f, span, y0, _ = CASES["decay"]
    res = RK45().solve(f, span, np.array(y0), rtol=1e-9, atol=1e-12, events=threshold(0.5, -1))
    assert res.t_events[0] == pytest.approx([math.log(2.0)], abs=1e-7)


def rejected_attempts():
    """``(t_start, t_end, y_start, y_end)`` of every rejected attempt of the stiffish case (events OFF).

    Derived from the recorded f calls: each attempt makes 6 calls after the initial one (and the
    optional starting-step probe); an attempt whose final stage time is not an accepted node was
    rejected. y_end is the trial state at that stage (FSAL: the proposed y_new).
    """
    f, span, y0, opts = CASES["stiffish"]
    log = []

    def spy(t, y):
        log.append((t, float(y[0])))
        return f(t, y)

    res = RK45().solve(spy, span, np.array(y0), **opts)
    calls = log[1 + (res.nfev - 1) % 6:]
    nodes = {float(t): float(v) for t, v in zip(res.t, res.y[:, 0])}
    out = []
    for i in range(0, len(calls), 6):
        t_end, y_end = calls[i + 5]
        if t_end not in nodes:
            # the attempt starts at the last accepted node before its first stage
            t_start = float(res.t[np.searchsorted(res.t, calls[i][0]) - 1])
            out.append((t_start, t_end, nodes[t_start], y_end))
    return out


def test_rejected_step_really_crosses_the_event_level():
    """Guard for the test below: a rejected trial step brackets y = -0.04 (so a buggy solver that
    reports events on rejected attempts would be caught), and the accepted path crosses it once."""
    rej = rejected_attempts()
    assert len(rej) >= 1
    assert any((y0 + 0.04) * (y1 + 0.04) < 0 for _, _, y0, y1 in rej)


def test_event_across_rejected_steps_matches_reference():
    """Rejected attempts must not produce events; located times match a DOP853 reference."""
    level = -0.04
    f, span, y0, opts = CASES["stiffish"]
    res = RK45().solve(f, span, np.array(y0), **opts, events=threshold(level))
    assert attempts(res) > len(res.t) - 1  # this run really had rejections
    ref = solve_ivp(f, span, y0, method="DOP853", rtol=1e-12, atol=1e-13, events=threshold(level))
    assert len(res.t_events[0]) == len(ref.t_events[0]) == 1  # not 2: no event from the rejected trial
    assert res.t_events[0] == pytest.approx(ref.t_events[0], abs=1e-5)  # ~1.630812


def test_events_multiple_functions_return_one_entry_each_in_order():
    res, _ = run("ramp", events=[threshold(0.25), threshold(0.75), threshold(5.0)])
    assert [len(t) for t in res.t_events] == [1, 1, 0]
    assert res.t_events[0][0] == pytest.approx(0.25, abs=1e-8)
    assert res.t_events[1][0] == pytest.approx(0.75, abs=1e-8)
    assert len(res.y_events) == 3


def test_event_function_calls_are_not_counted_in_nfev():
    seen = []

    def g(t, y):
        seen.append(t)
        return float(y[0]) - 0.5

    off, calls_off = run("ramp")
    res, calls_on = run("ramp", events=g)
    assert res.nfev == off.nfev and calls_on == off.nfev
    assert seen and all(0.0 <= t <= res.t[-1] for t in seen)


# =============================================================== RED: dense output
@pytest.mark.parametrize("name", CASE_NAMES)
def test_dense_output_matches_nodes_exactly_enough(name):
    res, _ = run(name, dense_output=True)
    sol = res.sol
    for k in range(len(res.t)):
        assert sol(res.t[k]) == pytest.approx(res.y[k], rel=1e-12, abs=1e-12)


def test_dense_output_interior_accuracy_decay():
    f, span, y0, _ = CASES["decay"]
    res = RK45().solve(f, span, np.array(y0), rtol=1e-8, atol=1e-10, dense_output=True)
    ts = np.linspace(0.0, 1.0, 101)
    err = np.max(np.abs(res.sol(ts)[:, 0] - np.exp(-ts)))
    assert err < 1e-6


def test_dense_output_shapes_and_domain():
    res, _ = run("oscillator", dense_output=True)
    assert res.sol(1.0).shape == (2,)
    assert res.sol(np.array([0.0, 1.0, 2.0])).shape == (3, 2)
    for bad in (-1e-9, 2 * math.pi + 1e-9):
        with pytest.raises(ValueError):
            res.sol(bad)


def test_dense_output_exact_for_linear_solution():
    res, _ = run("ramp", dense_output=True)
    ts = np.linspace(0.0, 1.0, 11)
    assert res.sol(ts)[:, 0] == pytest.approx(ts, abs=1e-12)


# ===================== RED: observation does not perturb integration (exact / byte equality)
@pytest.mark.parametrize("name", CASE_NAMES)
@pytest.mark.parametrize(
    "extra",
    [
        dict(dense_output=True),
        dict(events=never),
        dict(events=[never, never], dense_output=True),
        dict(events=threshold(0.5)),  # fires on most cases: still non-terminal, no reset
    ],
    ids=["dense", "event-silent", "both-silent", "event-firing"],
)
def test_observation_on_equals_off_bit_for_bit_and_equals_captured_baseline(name, extra):
    off, calls_off = run(name)
    on, calls_on = run(name, **extra)
    t, y, nfev, status = baseline(name)
    for r in (off, on):
        assert r.t.tobytes() == t.tobytes()  # byte equality, not approx
        assert r.y.tobytes() == y.tobytes()
        assert r.nfev == nfev and r.status == status
    assert calls_on == calls_off == nfev  # no extra f calls for dense output / event location
    if name == "ramp" and "events" in extra and not isinstance(extra["events"], list) and extra["events"] is not never:
        assert len(on.t_events[0]) == 1  # the firing case really fired (non-vacuous)
    assert on.t[-1] == CASES[name][1][1]  # non-terminal: reaches t1


def test_event_firing_does_not_reset_or_alter_trajectory():
    off, _ = run("ramp")
    on, _ = run("ramp", events=threshold(0.5))
    assert len(on.t_events[0]) == 1
    assert on.y.tobytes() == off.y.tobytes() and on.y[-1, 0] == off.y[-1, 0]  # y keeps rising past 0.5
