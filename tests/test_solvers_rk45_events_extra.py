"""NL-05 implementation tests: validation and edge paths of RK45 events / dense output."""

import numpy as np
import pytest

from neuronlab.solvers import RK45


def ones(t, y):
    return np.ones_like(y)


def test_events_validation():
    with pytest.raises(ValueError):
        RK45().solve(ones, (0, 1), np.array([0.0]), events=[3])
    g = lambda t, y: y[0] - 0.5  # noqa: E731
    g.direction = 2
    with pytest.raises(ValueError):
        RK45().solve(ones, (0, 1), np.array([0.0]), events=g)


def test_dense_output_rejects_2d_and_nan():
    sol = RK45().solve(ones, (0, 1), np.array([0.0]), dense_output=True).sol
    with pytest.raises(ValueError):
        sol(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        sol(float("nan"))


def test_event_exactly_zero_at_node_reported_once_at_the_node():
    res = RK45().solve(ones, (0, 1), np.array([0.0]), events=lambda t, y: t - 1.0)
    assert list(res.t_events[0]) == [1.0] and res.y_events[0].shape == (1, 1)


def test_event_zero_at_t0_is_not_an_event():
    res = RK45().solve(ones, (0, 1), np.array([0.0]), events=lambda t, y: y[0])
    assert len(res.t_events[0]) == 0


def test_failed_run_still_returns_event_fields():
    res = RK45().solve(lambda t, y: np.array([np.nan]), (0, 1), np.array([0.0]),
                       events=lambda t, y: y[0] - 1, dense_output=True)
    assert res.status == 1 and len(res.t_events[0]) == 0 and res.sol(0.0)[0] == 0.0
