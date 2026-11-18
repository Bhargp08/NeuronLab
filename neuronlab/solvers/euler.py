"""Forward Euler (first order, one right-hand-side call per step)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .base import RHS, Result
from .fixed import EventHook, integrate_fixed


def _step(f: RHS, t: float, y: np.ndarray, h: float) -> np.ndarray:
    return y + h * np.asarray(f(t, y), dtype=np.float64)


class Euler:
    """``y_{k+1} = y_k + h f(t_k, y_k)``."""

    def solve(
        self,
        f: RHS,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        *,
        dt: float,
        event_hook: Optional[EventHook] = None,
    ) -> Result:
        return integrate_fixed(_step, 1, f, t_span, y0, dt, event_hook)
