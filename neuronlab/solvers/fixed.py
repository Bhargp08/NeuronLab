"""Shared fixed-step driver for explicit one-step methods (Euler, RK4)."""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np

from .base import RHS, Result, check_problem

Step = Callable[[RHS, float, np.ndarray, float], np.ndarray]

EventHook = Callable[[float, np.ndarray], Optional[np.ndarray]]

_RATIO_TOL = 1e-9


def n_steps(span: float, dt: float) -> int:
    """Grid rule: ``r = span/dt``; ``round(r)`` if within ``1e-9*max(1, r)`` of it, else ``ceil(r)``; at least 1."""
    r = span / dt
    n = round(r)
    n = n if abs(r - n) <= _RATIO_TOL * max(1.0, r) else math.ceil(r)
    return max(1, n)  # a tiny span still takes one (shortened) step


def integrate_fixed(
    step: Step, stages: int, f: RHS, t_span: Tuple[float, float], y0: np.ndarray, dt: float,
    event_hook: Optional[EventHook] = None,
) -> Result:
    """Advance with nominal ``dt``; only the last step is shortened so ``t[-1] == t1`` exactly.

    ``event_hook(t, y)`` is called after every step with the step-end time and a copy of the
    state. ``None`` keeps the state; a returned array of the same shape (finite) replaces it
    (a reset): it is stored in the result and starts the next step. It adds no ``nfev``.
    """
    dt = float(dt)
    if not dt > 0.0 or not math.isfinite(dt):
        raise ValueError("dt must be positive and finite")
    t0, t1, y = check_problem(t_span, y0)
    n = n_steps(t1 - t0, dt)
    t = np.empty(n + 1)
    out = np.empty((n + 1, y.size))
    t[0], out[0] = t0, y
    for k in range(n):
        if k < n - 1:
            h, t_next = dt, t0 + (k + 1) * dt
        else:
            h, t_next = t1 - t[k], t1
        y = step(f, t[k], y, h)
        if event_hook is not None:
            new = event_hook(t_next, y.copy())
            if new is not None:
                new = np.array(new, dtype=np.float64)  # copy
                if new.shape != y.shape or not np.all(np.isfinite(new)):
                    raise ValueError("event_hook must return None or a finite array shaped like y")
                y = new
        t[k + 1], out[k + 1] = t_next, y
    return Result(t=t, y=out, nfev=stages * n, status=0)
