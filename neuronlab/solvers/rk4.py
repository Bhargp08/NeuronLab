"""Classical fourth-order Runge-Kutta (four right-hand-side calls per step)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .base import RHS, Result
from .fixed import EventHook, integrate_fixed


def _step(f: RHS, t: float, y: np.ndarray, h: float) -> np.ndarray:
    k1 = np.asarray(f(t, y), dtype=np.float64)
    k2 = np.asarray(f(t + h / 2, y + h / 2 * k1), dtype=np.float64)
    k3 = np.asarray(f(t + h / 2, y + h / 2 * k2), dtype=np.float64)
    k4 = np.asarray(f(t + h, y + h * k3), dtype=np.float64)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class RK4:
    """Classical RK4 with weights 1/6, 1/3, 1/3, 1/6."""

    def solve(
        self,
        f: RHS,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        *,
        dt: float,
        event_hook: Optional[EventHook] = None,
    ) -> Result:
        return integrate_fixed(_step, 4, f, t_span, y0, dt, event_hook)
