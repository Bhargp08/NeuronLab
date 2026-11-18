"""Supplementary NL-03 solver tests for paths the approved suite does not reach.

Added alongside (not replacing) ``test_solvers_{contract,fixed_step,rk45}.py``: RK45 failure
statuses, the zero-derivative starting step, and non-finite ``t_span`` validation.
"""

import numpy as np
import pytest

from neuronlab.solvers import RK45, Euler


def test_rk45_zero_derivative_stays_put_and_reaches_t1():
    res = RK45().solve(lambda t, y: np.zeros_like(y), (0.0, 1.0), np.array([2.0]))
    assert res.status == 0 and res.t[-1] == 1.0
    assert np.array_equal(res.y[-1], [2.0])


def test_rk45_max_steps_exhausted_reports_failure_status():
    res = RK45().solve(
        lambda t, y: np.array([y[1], -y[0]]), (0.0, 100.0), np.array([1.0, 0.0]), max_steps=3
    )
    assert res.status == 1 and res.t[-1] < 100.0


def test_rk45_non_finite_rhs_shrinks_step_then_fails():
    def f(t, y):
        return np.full_like(y, np.inf) if t > 0.1 else np.ones_like(y)

    res = RK45().solve(f, (0.0, 1.0), np.array([0.0]))
    assert res.status == 1 and res.t[-1] <= 0.1 + 1e-12


@pytest.mark.parametrize("span", [(0.0, float("nan")), (0.0, float("inf")), (float("-inf"), 0.0)])
def test_non_finite_span_rejected(span):
    with pytest.raises(ValueError):
        Euler().solve(lambda t, y: -y, span, np.array([1.0]), dt=0.1)


@pytest.mark.parametrize(
    "t1, dt", [(1e-12, 1e-2), (5e-10, 1.0), (1e-9, 1.0)], ids=["1e-12", "5e-10", "1e-9"]
)
def test_tiny_span_takes_one_step_and_reaches_t1(t1, dt):
    from neuronlab.solvers import RK4

    for solver in (Euler(), RK4()):
        res = solver.solve(lambda t, y: -y, (0.0, t1), np.array([1.0]), dt=dt)
        assert len(res.t) == 2 and res.t[-1] == t1 and res.status == 0
