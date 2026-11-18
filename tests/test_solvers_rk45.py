"""NL-03 red suite, adaptive Dormand-Prince RK45 (Issue #28).

Structure (binding, as in ``test_fhn_math_spec.py``): ``neuronlab.solvers.rk45`` is not
imported at module level; ``test_module_*`` tests use the ``rk45`` / ``base`` fixtures
(``importlib.import_module``) and are red only because the module is missing (NL-05).
``test_reference_*`` tests use ``scipy.integrate.solve_ivp(method="RK45")`` as an independent
reference and pass today. The SciPy figures are a proxy for a correct implementation, not
proof of one.

Contract: ``RK45().solve(f, (t0, t1), y0, rtol=..., atol=...)`` returns ``Result`` with ``t``
(accepted steps, strictly increasing, ``t[0] == t0``, ``t[-1] == t1``), ``y`` shape ``(n, m)``,
``nfev > 0`` and ``status == 0``. Agreement and error are checked at ``t_end`` only (D10).
Bit-for-bit vectorization equality is a fixed-step requirement and is not asked of RK45.
"""

import importlib
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

RTOL, ATOL = 1e-8, 1e-10
TWO_PI = 2 * math.pi


@pytest.fixture
def base():
    return importlib.import_module("neuronlab.solvers.base")


@pytest.fixture
def rk45():
    return importlib.import_module("neuronlab.solvers.rk45").RK45()


def decay(t, y):
    return -y


def oscillator(t, y):
    return np.array([y[1], -y[0]])


PROBLEMS = {
    "decay": (decay, (0.0, 1.0), np.array([1.0]), np.array([math.exp(-1.0)])),
    "oscillator": (oscillator, (0.0, TWO_PI), np.array([1.0, 0.0]), np.array([1.0, 0.0])),
}


def sci(problem, rtol, atol=ATOL):
    f, span, y0, _ = PROBLEMS[problem]
    return solve_ivp(f, span, y0, method="RK45", rtol=rtol, atol=atol)


# ----------------------------------------------------------------- protocol / result (S1, K4)


def test_module_rk45_satisfies_protocol(base, rk45):
    """S1: ``isinstance(RK45(), Solver)`` holds."""
    assert isinstance(rk45, base.Solver)


def test_module_result_fields_and_grid(base, rk45):
    """S1/K4: Result fields, shapes, t[0] == t0, t[-1] == t1 exactly, status 0, t increasing."""
    f, span, y0, _ = PROBLEMS["oscillator"]
    res = rk45.solve(f, span, y0, rtol=RTOL, atol=ATOL)
    assert isinstance(res, base.Result)
    assert res.t.ndim == 1 and res.y.shape == (len(res.t), 2)
    assert res.t[0] == 0.0
    assert res.t[-1] == TWO_PI
    assert np.all(np.diff(res.t) > 0)
    assert np.array_equal(res.y[0], y0)
    assert isinstance(res.nfev, int) and res.nfev > 0
    assert res.status == 0


# ----------------------------------------------------------------- K1 accuracy


@pytest.mark.parametrize("problem", ["decay", "oscillator"])
def test_module_rk45_accuracy(rk45, problem):
    """K1: rtol=1e-8, atol=1e-10: end-point error (infinity norm) < 1e-7.

    Exponential decay at t=1 and harmonic oscillator at t=2*pi. SciPy RK45 proxy: 8.0e-10
    and 7.9e-9.
    """
    f, span, y0, exact = PROBLEMS[problem]
    res = rk45.solve(f, span, y0, rtol=RTOL, atol=ATOL)
    assert np.max(np.abs(res.y[-1] - exact)) < 1e-7


# ----------------------------------------------------------------- K2 agreement with SciPy


@pytest.mark.parametrize("problem", ["decay", "oscillator"])
def test_module_rk45_agrees_with_scipy(rk45, problem):
    """K2: agrees with solve_ivp(method='RK45') at the same tolerances at t_end, < 1e-6."""
    f, span, y0, _ = PROBLEMS[problem]
    res = rk45.solve(f, span, y0, rtol=RTOL, atol=ATOL)
    ref = sci(problem, RTOL)
    assert np.max(np.abs(res.y[-1] - ref.y[:, -1])) < 1e-6


# ----------------------------------------------------------------- K3 adaptivity


@pytest.mark.parametrize("problem", ["decay", "oscillator"])
def test_module_rk45_loosening_rtol_does_less_work(rk45, problem):
    """K3: rtol 1e-8 -> 1e-4 (atol 1e-10) strictly lowers nfev and the accepted-step count.

    SciPy proxy nfev: 74 -> 20 (decay), 506 -> 122 (oscillator). Looser end-point error stays
    below 1e-3 (scipy: 1.1e-5 and 7.8e-5).
    """
    f, span, y0, exact = PROBLEMS[problem]
    tight = rk45.solve(f, span, y0, rtol=RTOL, atol=ATOL)
    loose = rk45.solve(f, span, y0, rtol=1e-4, atol=ATOL)
    assert loose.nfev < tight.nfev
    assert len(loose.t) < len(tight.t)
    assert np.max(np.abs(loose.y[-1] - exact)) < 1e-3
    assert loose.status == 0 and loose.t[-1] == span[1]


# ----------------------------------------------------------------- validation (S4)


@pytest.mark.parametrize(
    "kwargs",
    [{"rtol": 0.0}, {"rtol": -1e-6}, {"atol": -1e-10}],
    ids=["rtol-zero", "rtol-negative", "atol-negative"],
)
def test_module_rk45_rejects_bad_tolerances(rk45, kwargs):
    """S4: rtol <= 0 or atol < 0 raises ValueError."""
    args = {"rtol": 1e-6, "atol": 1e-9, **kwargs}
    with pytest.raises(ValueError):
        rk45.solve(decay, (0.0, 1.0), np.array([1.0]), **args)


@pytest.mark.parametrize("span", [(1.0, 1.0), (1.0, 0.0)])
def test_module_rk45_rejects_empty_or_reversed_span(rk45, span):
    """S4: t1 <= t0 raises ValueError."""
    with pytest.raises(ValueError):
        rk45.solve(decay, span, np.array([1.0]), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "y0",
    [np.array([math.nan]), np.array([1.0, math.inf]), np.array(1.0), np.ones((2, 2))],
    ids=["nan", "inf", "0-d", "2-d"],
)
def test_module_rk45_rejects_bad_y0(rk45, y0):
    """S4: non-finite or non-1-D y0 raises ValueError."""
    with pytest.raises(ValueError):
        rk45.solve(decay, (0.0, 1.0), y0, rtol=1e-6, atol=1e-9)


# ----------------------------------------------------------------- references (SciPy proxy)


def test_reference_scipy_accuracy():
    """K1/K2 reference: SciPy RK45 end-point errors 8.0e-10 (decay) and 7.9e-9 (oscillator)."""
    for problem, expected in (("decay", 8.0e-10), ("oscillator", 7.9e-9)):
        sol = sci(problem, RTOL)
        err = float(np.max(np.abs(sol.y[:, -1] - PROBLEMS[problem][3])))
        assert err < 1e-7
        assert err == pytest.approx(expected, rel=0.05)
        assert sol.status == 0 and sol.t[-1] == PROBLEMS[problem][1][1]
        assert np.all(np.diff(sol.t) > 0)


def test_reference_scipy_work_drops_with_looser_rtol():
    """K3 reference: SciPy nfev 74 -> 20 (decay) and 506 -> 122 (oscillator); fewer steps; err < 1e-3."""
    for problem, (n_tight, n_loose) in (("decay", (74, 20)), ("oscillator", (506, 122))):
        tight, loose = sci(problem, RTOL), sci(problem, 1e-4)
        assert (tight.nfev, loose.nfev) == (n_tight, n_loose)
        assert len(loose.t) < len(tight.t)
        assert np.max(np.abs(loose.y[:, -1] - PROBLEMS[problem][3])) < 1e-3
