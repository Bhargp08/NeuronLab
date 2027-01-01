"""NL-09: an RK45 event marked ``terminal`` ends the run at its time (needed to stop at a spike reset)."""

import numpy as np
import pytest

from neuronlab.solvers import RK45


def rising(level, terminal=False, direction=0):
    def g(t, y):
        return y[0] - level

    g.terminal = terminal
    g.direction = direction
    return g


def test_terminal_event_ends_the_run_at_the_crossing():
    res = RK45().solve(lambda t, y: np.array([1.0]), (0.0, 10.0), np.array([0.0]),
                       events=[rising(3.5, terminal=True)], dense_output=True)
    assert res.status == 0
    assert res.t[-1] == pytest.approx(3.5, abs=1e-9)
    assert res.y[-1][0] == pytest.approx(3.5, abs=1e-9)
    assert res.t_events[0] == pytest.approx([3.5], abs=1e-9)
    assert res.sol(3.0)[0] == pytest.approx(3.0, abs=1e-9)
    with pytest.raises(ValueError):
        res.sol(4.0)


def test_non_terminal_events_keep_running():
    res = RK45().solve(lambda t, y: np.array([1.0]), (0.0, 10.0), np.array([0.0]), events=[rising(3.5)])
    assert res.t[-1] == 10.0 and len(res.t_events[0]) == 1


def test_only_the_earliest_terminal_event_and_crossings_before_it_are_reported():
    events = [rising(5.0, terminal=True), rising(2.0), rising(8.0), rising(3.0, terminal=True)]
    res = RK45().solve(lambda t, y: np.array([1.0]), (0.0, 10.0), np.array([0.0]), events=events)
    assert res.t[-1] == pytest.approx(3.0, abs=1e-9)
    assert [len(e) for e in res.t_events] == [0, 1, 0, 1]


def test_terminal_respects_direction():
    # y = sin-like: rises then falls; only the falling crossing of 0.5 is terminal
    f = lambda t, y: np.array([np.cos(t)])  # noqa: E731
    res = RK45().solve(f, (0.0, 10.0), np.array([0.0]), events=[rising(0.5, terminal=True, direction=-1)])
    assert res.t[-1] == pytest.approx(np.pi - np.arcsin(0.5), abs=1e-4)


@pytest.mark.parametrize("bad", [2, 0.5, "yes"])
def test_terminal_must_be_a_bool(bad):
    """SciPy reads an integer as a crossing count; this solver only supports True/False."""
    with pytest.raises(ValueError):
        RK45().solve(lambda t, y: np.array([1.0]), (0.0, 1.0), np.array([0.0]), events=[rising(0.5, terminal=bad)])


@pytest.mark.parametrize("flag", [True, np.True_])
def test_bool_like_terminal_is_accepted(flag):
    res = RK45().solve(lambda t, y: np.array([1.0]), (0.0, 1.0), np.array([0.0]), events=[rising(0.5, terminal=flag)])
    assert res.t[-1] == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("flag", [0, 1])
def test_integer_terminal_is_rejected_even_when_0_or_1(flag):
    with pytest.raises(ValueError):
        RK45().solve(lambda t, y: np.array([1.0]), (0.0, 1.0), np.array([0.0]), events=[rising(0.5, terminal=flag)])
