"""NL-04 red tests: fixed-step event hook interface for Euler and RK4.

Provisional contract (see PR description): ``solve(..., dt, event_hook=None)`` where
``event_hook(t, y) -> Optional[ndarray]`` is called once after every accepted step with the
step-end time ``t == result.t[k+1]`` (never at ``t0``) and a copy of the step-end state. Returning
``None`` keeps the state; returning an array of the same shape *replaces* it (a reset): the
replacement is what ``Result.y[k+1]`` stores and what the next step starts from. The hook adds no
right-hand-side calls (``nfev`` unchanged). Without a hook the output is bit-identical to today.

Expected values (all exact for constant right-hand sides, so valid for Euler and RK4):
  y' = 1, y(0) = 0, dt = 0.1, reset to 0 when y >= 0.25:
  y = [0, .1, .2, 0, .1, .2, 0, .1, .2, 0, .1] on t = 0, .1, ..., 1.0.
Fail only with ``TypeError`` (unexpected keyword ``event_hook``) until the hook exists; the
grid regression tests without a hook pass today and must stay green.
"""

import numpy as np
import pytest

from neuronlab.solvers import RK4, Euler

SOLVERS = [Euler, RK4]
IDS = ["euler", "rk4"]


@pytest.fixture(params=SOLVERS, ids=IDS)
def solver(request):
    return request.param()


def ones(t, y):
    return np.ones_like(y)


def decay(t, y):
    return -y


# --- reference oracle (passes today): the expected reset sequence -------------------------------
def test_reference_reset_sequence():
    y, seq = 0.0, [0.0]
    for _ in range(10):
        y += 0.1
        y = 0.0 if y >= 0.25 else y
        seq.append(y)
    assert seq == pytest.approx([0, .1, .2, 0, .1, .2, 0, .1, .2, 0, .1], abs=1e-12)


# --- hook call contract --------------------------------------------------------------------------
def test_hook_called_once_per_step_with_grid_time(solver):
    calls = []
    res = solver.solve(
        decay, (0.0, 1.0), np.array([1.0]), dt=0.1, event_hook=lambda t, y: calls.append(t)
    )
    assert len(calls) == len(res.t) - 1 == 10
    assert calls == list(res.t[1:])  # exact floats, t0 never passed


def test_hook_receives_post_step_state(solver):
    seen = []
    res = solver.solve(
        decay, (0.0, 1.0), np.array([1.0]), dt=0.1, event_hook=lambda t, y: seen.append(y.copy())
    )
    assert np.array_equal(np.array(seen), res.y[1:])


def test_none_return_is_identity_and_bit_identical_to_no_hook(solver):
    base = solver.solve(decay, (0.0, 1.0), np.array([1.0, 2.0]), dt=0.1)
    hooked = solver.solve(
        decay, (0.0, 1.0), np.array([1.0, 2.0]), dt=0.1, event_hook=lambda t, y: None
    )
    assert np.array_equal(base.t, hooked.t) and np.array_equal(base.y, hooked.y)
    assert base.nfev == hooked.nfev and base.status == hooked.status == 0


def test_event_hook_none_equals_omitted(solver):
    base = solver.solve(decay, (0.0, 1.0), np.array([1.0]), dt=0.1)
    res = solver.solve(decay, (0.0, 1.0), np.array([1.0]), dt=0.1, event_hook=None)
    assert np.array_equal(base.y, res.y) and base.nfev == res.nfev


# --- reset semantics --------------------------------------------------------------------------------
def reset_hook(t, y):
    return np.array([0.0]) if y[0] >= 0.25 else None


def test_reset_replaces_state_and_restarts_next_step(solver):
    res = solver.solve(ones, (0.0, 1.0), np.array([0.0]), dt=0.1, event_hook=reset_hook)
    expected = [0, .1, .2, 0, .1, .2, 0, .1, .2, 0, .1]
    assert res.y[:, 0] == pytest.approx(expected, abs=1e-12)
    assert res.y[3, 0] == 0.0  # stored state is the post-reset one


def test_reset_on_final_step_is_stored(solver):
    res = solver.solve(ones, (0.0, 0.3), np.array([0.0]), dt=0.1, event_hook=reset_hook)
    assert res.t[-1] == 0.3 and res.y[-1, 0] == 0.0


def test_reset_is_per_component_vectorized(solver):
    def hook(t, y):
        out = y.copy()
        out[0] = 0.0 if y[0] >= 0.25 else y[0]
        return out

    res = solver.solve(ones, (0.0, 1.0), np.zeros(2), dt=0.1, event_hook=hook)
    assert res.y[:, 1] == pytest.approx(np.arange(11) * 0.1, abs=1e-12)  # untouched component
    assert res.y[3, 0] == 0.0 and res.y[4, 0] == pytest.approx(0.1, abs=1e-12)


def test_hook_does_not_change_nfev(solver):
    stages = 1 if isinstance(solver, Euler) else 4
    res = solver.solve(ones, (0.0, 1.0), np.array([0.0]), dt=0.1, event_hook=reset_hook)
    assert res.nfev == stages * 10 and res.status == 0


# --- isolation ----------------------------------------------------------------------------------------
def test_hook_mutating_its_argument_does_not_alter_result(solver):
    def hook(t, y):
        y[:] = 99.0

    base = solver.solve(decay, (0.0, 1.0), np.array([1.0]), dt=0.1)
    res = solver.solve(decay, (0.0, 1.0), np.array([1.0]), dt=0.1, event_hook=hook)
    assert np.array_equal(base.y, res.y)


def test_returned_array_is_copied_not_aliased(solver):
    shared = np.zeros(1)

    def hook(t, y):
        shared[0] = t
        return shared

    res = solver.solve(ones, (0.0, 0.3), np.array([0.0]), dt=0.1, event_hook=hook)
    assert res.y[1:, 0] == pytest.approx(res.t[1:], abs=1e-12)  # rows not all equal to last t


# --- hook errors ----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad", [np.zeros(2), np.zeros((1, 1)), np.array([np.nan]), np.array([np.inf])],
    ids=["wrong-length", "wrong-ndim", "nan", "inf"],
)
def test_invalid_replacement_state_rejected(solver, bad):
    with pytest.raises(ValueError):
        solver.solve(ones, (0.0, 1.0), np.array([0.0]), dt=0.1, event_hook=lambda t, y: bad)


def test_hook_exception_propagates(solver):
    class Boom(RuntimeError):
        pass

    def hook(t, y):
        raise Boom

    with pytest.raises(Boom):
        solver.solve(ones, (0.0, 1.0), np.array([0.0]), dt=0.1, event_hook=hook)


# --- fixed-step grid with a hook (red) --------------------------------------------------------------
@pytest.mark.parametrize("t1, dt", [(1e-12, 1e-2), (5e-10, 1.0), (1e-9, 1.0)])
def test_tiny_span_hook_called_once_at_exact_t1(solver, t1, dt):
    calls = []
    res = solver.solve(decay, (0.0, t1), np.array([1.0]), dt=dt, event_hook=lambda t, y: calls.append(t))
    assert calls == [t1] and len(res.t) == 2


def test_single_shortened_final_step_with_hook(solver):
    calls = []
    res = solver.solve(
        ones, (0.0, 1.05), np.array([0.0]), dt=0.1, event_hook=lambda t, y: calls.append(t)
    )
    assert len(calls) == 11 and calls[-1] == 1.05 == res.t[-1]
    h = np.diff(res.t)
    assert h[:-1] == pytest.approx(0.1, abs=1e-12) and h[-1] == pytest.approx(0.05, abs=1e-12)


# --- grid regressions (pass today; must stay green) ---------------------------------------------
@pytest.mark.parametrize("t1, dt", [(1e-12, 1e-2), (5e-10, 1.0), (1e-9, 1.0), (1e-300, 0.1)])
def test_regression_tiny_span_one_step_exact_t1(solver, t1, dt):
    res = solver.solve(decay, (0.0, t1), np.array([1.0]), dt=dt)
    assert len(res.t) == 2 and res.t[-1] == t1 and res.status == 0


@pytest.mark.parametrize("span, n", [(1.05, 11), (0.35, 4), (1.0, 10), (0.01, 1)])
def test_regression_nominal_dt_only_last_step_shortened(solver, span, n):
    res = solver.solve(decay, (0.0, span), np.array([1.0]), dt=0.1)
    h = np.diff(res.t)
    assert len(res.t) == n + 1 and res.t[-1] == span
    assert np.all(h > 0) and np.all(h <= 0.1 * (1 + 1e-9))
    assert h[:-1] == pytest.approx(0.1, abs=1e-12)  # no uniform effective-step substitution
