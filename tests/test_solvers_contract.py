"""NL-03 red suite, contract part: Euler / RK4 solver API and fixed-step grid (Issue #28).

Structure (binding for the red step, same pattern as ``test_fhn_math_spec.py``):

* ``neuronlab.solvers`` does **not** exist yet (NL-04 adds it). Nothing is imported from it at
  module level. ``test_module_*`` tests load ``neuronlab.solvers.<name>`` through fixtures
  (``importlib.import_module``), so the file collects and every case is listed individually.
  The only allowed red reason is ``ModuleNotFoundError: No module named 'neuronlab.solvers'``.
* ``test_reference_*`` tests check the same literals against independent inline references
  (pure Python / NumPy, no solver module) and pass today.

Contract (Issue #28): ``Euler().solve(f, (t0, t1), y0, dt=h)`` and ``RK4().solve(...)`` return a
frozen ``Result`` with ``t`` shape ``(n,)``, ``y`` shape ``(n, m)`` (time-major), ``nfev`` and
``status`` (``0`` = reached ``t1``). Grid rule: ``r = (t1 - t0)/dt``; ``n = round(r)`` if
``|r - round(r)| <= 1e-9 * max(1, r)`` else ``ceil(r)``; steps use the nominal ``dt`` and only
the last step is shortened so that ``t[-1] == t1`` exactly (decision D2, not a uniform rescale).
RK45 protocol/validation tests live in ``test_solvers_rk45.py``.
"""

import dataclasses
import importlib
import math

import numpy as np
import pytest

SOLVERS = [("euler", "Euler", 1), ("rk4", "RK4", 4)]  # (module, class, f evaluations per step)


def n_steps(span, dt):
    """Independent reference of the Issue #28 fixed-step grid rule."""
    r = span / dt
    n = round(r)
    return n if abs(r - n) <= 1e-9 * max(1.0, r) else math.ceil(r)


def decay(t, y):
    return -y


@pytest.fixture
def base():
    return importlib.import_module("neuronlab.solvers.base")


@pytest.fixture(params=SOLVERS, ids=[s[1] for s in SOLVERS])
def solver_spec(request):
    """(solver instance, f evaluations per step, class name)."""
    module, cls, stages = request.param
    return getattr(importlib.import_module(f"neuronlab.solvers.{module}"), cls)(), stages, cls


# ---------------------------------------------------------------- S1 protocol and Result


def test_module_solvers_satisfy_runtime_protocol(base, solver_spec):
    """S1: ``isinstance(solver, Solver)`` holds (runtime_checkable Protocol in base.py)."""
    solver, _, _ = solver_spec
    assert isinstance(solver, base.Solver)


def test_module_result_is_frozen_dataclass(base, solver_spec):
    """S1: ``Result`` is a frozen dataclass with fields t, y, nfev, status."""
    solver, _, _ = solver_spec
    res = solver.solve(decay, (0.0, 1.0), np.array([1.0]), dt=0.1)
    assert isinstance(res, base.Result)
    assert dataclasses.is_dataclass(res)
    names = {f.name for f in dataclasses.fields(res)}
    assert {"t", "y", "nfev", "status"} <= names
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.status = 1


def test_module_result_shapes_and_endpoints(solver_spec):
    """S1: t is (n,), y is (n, m) time-major, y[0] == y0, t[0] == t0, t[-1] == t1, status 0."""
    solver, _, _ = solver_spec
    y0 = np.array([1.0, 0.0, -2.0])

    def f(t, y):
        return -y

    res = solver.solve(f, (0.0, 1.0), y0, dt=0.1)
    assert res.t.shape == (11,)
    assert res.y.shape == (11, 3)
    assert res.y.dtype == np.float64
    assert res.t[0] == 0.0
    assert res.t[-1] == 1.0
    assert np.array_equal(res.y[0], y0)
    assert isinstance(res.nfev, int)
    assert isinstance(res.status, int)
    assert res.status == 0


# ---------------------------------------------------------------- S2 grid rule


def test_module_grid_integer_ratio(solver_spec):
    """S2: (0, 6.28) at dt = 0.01 -> 628 steps, len(t) == 629, last step not shortened."""
    solver, _, _ = solver_spec
    res = solver.solve(decay, (0.0, 6.28), np.array([1.0]), dt=0.01)
    assert len(res.t) == 629
    assert res.t[0] == 0.0
    assert res.t[-1] == 6.28
    assert res.y.shape == (629, 1)
    assert np.allclose(res.t, np.arange(629) * 0.01, rtol=0, atol=1e-12)


def test_module_grid_shortened_last_step(solver_spec):
    """S2 / D2: (0, 2*pi) at dt = 0.01 -> 629 steps, len(t) == 630, t[-1] == 2*pi exactly.

    Steps use the nominal dt (t[k] = k*dt up to 628*dt); only the final step is shortened
    (about 0.003185). A uniform rescale h_eff = L/629 is NOT allowed.
    """
    solver, _, _ = solver_spec
    res = solver.solve(decay, (0.0, 2 * math.pi), np.array([1.0]), dt=0.01)
    assert len(res.t) == 630
    assert res.t[-1] == 2 * math.pi
    assert np.allclose(res.t[:-1], np.arange(629) * 0.01, rtol=0, atol=1e-12)
    last = res.t[-1] - res.t[-2]
    assert last == pytest.approx(2 * math.pi - 628 * 0.01, abs=1e-12)  # 0.00318530717958...
    assert 0.0 < last < 0.01


def test_module_grid_nonzero_start_and_tolerant_ratio(solver_spec):
    """S2: t0 != 0 offsets the grid; a ratio within 1e-9 of an integer takes that integer."""
    solver, _, _ = solver_spec
    res = solver.solve(decay, (2.0, 3.0), np.array([1.0]), dt=0.1)
    assert len(res.t) == 11 and res.t[0] == 2.0 and res.t[-1] == 3.0
    # r = 10 * (1 + 1e-12): within tolerance -> 10 steps, not 11
    res = solver.solve(decay, (0.0, 1.0 + 1e-12), np.array([1.0]), dt=0.1)
    assert len(res.t) == 11
    assert res.t[-1] == 1.0 + 1e-12
    # clearly non-integer ratio -> ceil
    res = solver.solve(decay, (0.0, 1.05), np.array([1.0]), dt=0.1)
    assert len(res.t) == 12 and res.t[-1] == 1.05


def test_module_dt_larger_than_span_takes_one_step(solver_spec):
    """S2: dt > span gives one (shortened) step: len(t) == 2, t[-1] == t1."""
    solver, _, _ = solver_spec
    res = solver.solve(decay, (0.0, 0.5), np.array([1.0]), dt=2.0)
    assert len(res.t) == 2
    assert res.t[-1] == 0.5


def test_reference_grid_rule():
    """S2 reference: the rule gives 628 steps for (0, 6.28) and 629 for (0, 2*pi) at dt = 0.01."""
    assert n_steps(6.28, 0.01) == 628
    assert n_steps(2 * math.pi, 0.01) == 629
    assert n_steps(1.0 + 1e-12, 0.1) == 10
    assert n_steps(1.05, 0.1) == 11
    assert n_steps(0.5, 2.0) == 1
    # nominal-dt grid: the shortened final step is 2*pi - 628*0.01 = 0.0031853071795865...
    assert 2 * math.pi - 628 * 0.01 == pytest.approx(0.0031853071795865, abs=1e-13)


# ---------------------------------------------------------------- S3 nfev


def test_module_nfev_counts(solver_spec):
    """S3: nfev == n (Euler) or 4n (RK4), including the shortened final step."""
    solver, stages, _ = solver_spec
    calls = []

    def f(t, y):
        calls.append(t)
        return -y

    res = solver.solve(f, (0.0, 1.0), np.array([1.0]), dt=0.1)
    assert res.nfev == stages * 10
    assert len(calls) == res.nfev
    calls.clear()
    res = solver.solve(f, (0.0, 2 * math.pi), np.array([1.0]), dt=0.01)
    assert res.nfev == stages * 629
    assert len(calls) == res.nfev


def test_reference_nfev_per_step():
    """S3 reference: Euler uses 1 and classical RK4 uses 4 right-hand-side calls per step."""
    assert [s[2] for s in SOLVERS] == [1, 4]


# ---------------------------------------------------------------- S4 validation


@pytest.mark.parametrize("dt", [0.0, -0.1, math.nan])
def test_module_rejects_bad_dt(solver_spec, dt):
    """S4: dt <= 0 (or NaN) raises ValueError."""
    solver, _, _ = solver_spec
    with pytest.raises(ValueError):
        solver.solve(decay, (0.0, 1.0), np.array([1.0]), dt=dt)


@pytest.mark.parametrize("span", [(1.0, 1.0), (1.0, 0.0)])
def test_module_rejects_empty_or_reversed_span(solver_spec, span):
    """S4: t1 <= t0 raises ValueError."""
    solver, _, _ = solver_spec
    with pytest.raises(ValueError):
        solver.solve(decay, span, np.array([1.0]), dt=0.1)


@pytest.mark.parametrize(
    "y0",
    [np.array([math.nan]), np.array([1.0, math.inf]), np.array(1.0), np.ones((2, 2))],
    ids=["nan", "inf", "0-d", "2-d"],
)
def test_module_rejects_bad_y0(solver_spec, y0):
    """S4: non-finite or non-1-D y0 raises ValueError."""
    solver, _, _ = solver_spec
    with pytest.raises(ValueError):
        solver.solve(decay, (0.0, 1.0), y0, dt=0.1)


def test_module_does_not_mutate_y0(solver_spec):
    """S4: the caller's y0 array is not modified."""
    solver, _, _ = solver_spec
    y0 = np.array([1.0, 2.0])
    solver.solve(decay, (0.0, 1.0), y0, dt=0.1)
    assert np.array_equal(y0, [1.0, 2.0])


# ---------------------------------------------------------------- S5 vectorization


def _rates():
    return np.linspace(0.1, 5.0, 1000)


def test_module_vectorized_equals_scalar_solves_bit_for_bit(solver_spec):
    """S5: an m = 1000 decoupled linear system equals 1000 scalar solves (array_equal).

    Fixed-step only: bit-for-bit equality is required here, not for RK45.
    """
    solver, _, _ = solver_spec
    lam = _rates()
    y0 = np.linspace(1.0, 2.0, 1000)
    big = solver.solve(lambda t, y: -lam * y, (0.0, 1.0), y0, dt=0.01)
    assert big.y.shape == (101, 1000)
    for i in range(1000):  # every component, not a sample
        li = lam[i : i + 1]
        small = solver.solve(lambda t, y: -li * y, (0.0, 1.0), y0[i : i + 1], dt=0.01)
        assert np.array_equal(big.t, small.t)
        assert np.array_equal(big.y[:, i], small.y[:, 0])
        assert big.nfev == small.nfev  # nfev counts RHS calls, not components


def test_reference_vectorized_decay_matches_closed_form():
    """S5 reference: the decoupled system's exact solution is y0 * exp(-lam * t)."""
    lam = _rates()
    assert lam.shape == (1000,) and lam[0] == 0.1 and lam[-1] == 5.0
    assert np.exp(-lam * 1.0)[0] == pytest.approx(math.exp(-0.1), rel=1e-15)
