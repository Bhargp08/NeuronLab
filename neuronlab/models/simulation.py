"""``simulate(model, I, T, solver)``: run a compiled model under an input current.

The input current is written into the model's parameter ``I`` before every right-hand-side
call. ``on`` statements (spike resets) are applied the way NL-06 defines them:

* Euler and RK4 call ``model.reset`` after every step. The reset is back-dated: the time of the
  earliest rising edge of an ``on`` condition inside the step is found by linear interpolation of
  the condition value between the step's ends, the reset is applied to the state interpolated there,
  and the rest of the step is integrated from the reset state (one sub-step of the same method).
  Izhikevich's original code resets at the step end instead; that delays each reset by up to one
  ``dt`` and the delays accumulate over a spike train;
* RK45 has no reset hook, so ``simulate`` locates each ``on`` condition's rising edge with the
  solver's event detection, applies ``model.reset`` there and restarts the integration.

Spike times are upward crossings of the spike variable through a threshold, located by linear
interpolation between step ends (Euler, RK4) or by RK45's event location. They are measured on
the state before a reset, so both solver families report the same kind of time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from ..solvers import RK4, RK45, Euler
from . import library

Solver = Union[str, Euler, RK4, RK45]
Current = Union[None, float, Callable[[float], float]]

_SOLVERS = {"euler": Euler, "rk4": RK4, "rk45": RK45}
_NUDGE = 1e-9  # ms past a located event, so that its ``>=`` condition holds in floating point


@dataclass(frozen=True)
class Simulation:
    """A finished run. ``y`` has shape ``(len(t), n_states)`` with columns in ``state_names`` order.

    Euler and RK4 store the state after each step, post-reset. RK45 stores its accepted steps and,
    at each reset, two rows with the same time: the state just before and just after the reset.
    """

    model: str
    solver: str
    state_names: Tuple[str, ...]
    t: np.ndarray
    y: np.ndarray
    spike_times: np.ndarray
    spike_variable: str
    spike_threshold: float

    def trace(self, name: str) -> np.ndarray:
        if name not in self.state_names:
            raise KeyError(f"unknown state {name!r}; available: {', '.join(self.state_names)}")
        return self.y[:, self.state_names.index(name)]

    @property
    def v(self) -> np.ndarray:
        return self.trace(self.spike_variable)


def _solver(solver: Solver):
    if isinstance(solver, str):
        if solver not in _SOLVERS:
            raise ValueError(f"solver must be one of {sorted(_SOLVERS)}, got {solver!r}")
        return _SOLVERS[solver]()
    if not isinstance(solver, (Euler, RK4, RK45)):
        raise TypeError(f"solver must be a name or an Euler, RK4 or RK45 instance, got {type(solver).__name__}")
    return solver


def _current(I: Current) -> Callable[[float], float]:
    if I is None or callable(I):
        return I
    x = float(I)
    if not math.isfinite(x):
        raise ValueError("I must be finite")
    return lambda t: x


def _threshold(model, p: np.ndarray, spike_threshold: Optional[float]) -> float:
    if spike_threshold is not None:
        thr = float(spike_threshold)
    elif "v_th" in model.parameter_names:
        thr = float(p[model.parameter_names.index("v_th")])
    elif model.name in library.SPIKE_THRESHOLD:
        thr = library.SPIKE_THRESHOLD[model.name]
    else:
        raise ValueError(f"no default spike threshold for model {model.name!r}; pass spike_threshold")
    if not math.isfinite(thr):
        raise ValueError("spike_threshold must be finite")
    return thr


def _pieces(current, T: float) -> List[Tuple[float, float]]:
    cuts = sorted({float(b) for b in getattr(current, "breakpoints", ()) if 0.0 < b < T})
    edges = [0.0, *cuts, T]
    return list(zip(edges[:-1], edges[1:]))


def simulate(
    model,
    I: Current = None,
    T: float = 100.0,
    solver: Solver = "rk4",
    *,
    dt: float = 0.01,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    params: Optional[dict] = None,
    spike_variable: str = "v",
    spike_threshold: Optional[float] = None,
) -> Simulation:
    """Integrate ``model`` from its initial state over ``[0, T]``.

    ``model`` is a library name (``"lif"``, ``"izhikevich"``, ``"hh"``, ``"fhn"``) or a compiled
    model. ``I`` is ``None`` (keep the model's default), a number, a protocol from
    ``neuronlab.models.protocols`` (piecewise constant: the run is split at its breakpoints) or any
    callable ``I(t)``. ``solver`` is ``"euler"``, ``"rk4"``, ``"rk45"`` or an instance; ``dt`` is the
    fixed step and ``rtol``/``atol`` the RK45 tolerances (each used only by its own solver).
    ``params`` overrides model parameters (for example ``izhikevich_preset("CH")``).
    """
    if isinstance(model, str):
        model = library.load(model)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError("T must be positive and finite")
    if "I" not in model.parameter_names and I is not None:
        raise ValueError(f"model {model.name!r} has no parameter 'I' to drive")
    if spike_variable not in model.state_names:
        raise ValueError(f"unknown spike variable {spike_variable!r}")
    solver = _solver(solver)
    current = _current(I)
    p = model.parameters(**(params or {}))
    i_idx = model.parameter_names.index("I") if "I" in model.parameter_names else None
    thr = _threshold(model, p, spike_threshold)
    v_idx = model.state_names.index(spike_variable)
    n_events = len(model.events(0.0, model.initial_state(p), p))

    def drive(t: float) -> np.ndarray:
        if current is not None:
            p[i_idx] = float(current(t))
        return p

    def rhs(t, y):
        return model.rhs(t, y, drive(t))

    y = model.initial_state(p)
    ts, ys, spikes = [0.0], [y.copy()], []
    for a, b in _pieces(current, float(T)):
        if getattr(current, "breakpoints", None) is not None:
            drive(a)  # piecewise constant: one value per piece
            f = lambda t, y: model.rhs(t, y, p)  # noqa: E731
        else:
            f = rhs
        if isinstance(solver, RK45):
            y = _run_adaptive(model, solver, f, p, (a, b), y, v_idx, thr, n_events, rtol, atol, ts, ys, spikes)
        else:
            y = _run_fixed(model, solver, f, p, (a, b), y, v_idx, thr, n_events, dt, ts, ys, spikes)
    return Simulation(
        model=model.name, solver=type(solver).__name__, state_names=tuple(model.state_names),
        t=np.array(ts), y=np.array(ys), spike_times=np.array(spikes),
        spike_variable=spike_variable, spike_threshold=thr,
    )


def _run_fixed(model, solver, f, p, span, y, v_idx, thr, n_events, dt, ts, ys, spikes):
    prev = [span[0], y.copy()]  # last stored time and state (post-reset)

    def back_dated_reset(t, y_end):
        """Reset at the earliest rising edge of an ``on`` condition inside the step, then advance to ``t``.

        Applying the reset at the step end instead would delay every reset by up to one ``dt`` and
        the delays would add up over a spike train. Edges are located by linear interpolation.
        """
        t0, y0 = prev
        g0, g1 = model.events(t0, y0, p), model.events(t, y_end, p)
        rising = (g0 < 0.0) & (g1 >= 0.0)
        at_end = model.reset(y_end, p)
        if not rising.any() or np.array_equal(at_end, y_end):
            return at_end
        frac = float(np.min(-g0[rising] / (g1[rising] - g0[rising])))
        frac = min(1.0, frac + _NUDGE / (t - t0))  # just past the edge, so that ``>=`` holds
        t_c = t0 + frac * (t - t0)
        reset = model.reset(y0 + frac * (y_end - y0), p)
        if t - t_c <= 0.0:
            return reset
        return solver.solve(f, (t_c, t), reset, dt=t - t_c).y[-1]

    def hook(t, y_end):
        v = float(y_end[v_idx])
        if prev[1][v_idx] < thr <= v:
            v0 = float(prev[1][v_idx])
            spikes.append(prev[0] + (thr - v0) / (v - v0) * (t - prev[0]))
        new = back_dated_reset(t, y_end) if n_events else y_end
        prev[0], prev[1] = t, np.array(new)
        return new

    res = solver.solve(f, span, y, dt=dt, event_hook=hook)
    ts.extend(res.t[1:])
    ys.extend(res.y[1:])
    return res.y[-1].copy()


def _run_adaptive(model, solver, f, p, span, y, v_idx, thr, n_events, rtol, atol, ts, ys, spikes):
    def crossing(t, y):
        return y[v_idx] - thr

    crossing.direction = 1

    def edge(k):
        def g(t, y):
            return model.events(t, y, p)[k]

        g.direction = 1
        g.terminal = True  # a reset ends the run; it restarts from the reset state
        return g

    fns = [crossing, *(edge(k) for k in range(n_events))]
    t, end = span
    while t < end:
        res = solver.solve(f, (t, end), y, rtol=rtol, atol=atol, events=fns)
        if res.status != 0:
            raise RuntimeError(f"RK45 failed on [{t}, {end}] (status {res.status})")
        spikes.extend(float(s) for s in res.t_events[0])
        ts.extend(res.t[1:])
        ys.extend(res.y[1:])
        y, t = res.y[-1].copy(), float(res.t[-1])
        fired = [k for k in range(n_events) if len(res.t_events[1 + k])]
        if fired:  # the run ended on a reset condition: step just past it so that ``>=`` holds
            y = model.reset(y + _NUDGE * np.asarray(f(t, y)), p)
            ts.append(t)
            ys.append(y.copy())
    return y
