"""Common solver types: the ``Solver`` protocol, the frozen ``Result`` and shared validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

RHS = Callable[[float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Result:
    """Solution of an initial value problem.

    ``t`` has shape ``(n,)`` and ``y`` has shape ``(n, m)`` (time-major). ``nfev`` counts
    right-hand-side calls (not components). ``status`` is ``0`` for a clean run: ``t1`` was reached, or an RK45 event marked ``terminal``
    ended it early (then ``t[-1] < t1``).

    Only adaptive RK45 fills the optional fields: ``t_events[i]`` / ``y_events[i]`` hold the times
    (increasing) and states ``(k_i, m)`` of event function ``i`` (``None`` unless ``events`` was
    given), and ``sol`` is the dense-output callable (``None`` unless ``dense_output=True``).
    """

    t: np.ndarray
    y: np.ndarray
    nfev: int
    status: int
    t_events: Optional[List[np.ndarray]] = None
    y_events: Optional[List[np.ndarray]] = None
    sol: Optional[Callable[..., np.ndarray]] = None


@runtime_checkable
class Solver(Protocol):
    """``solve(f, (t0, t1), y0, **options) -> Result``; options are ``dt`` or ``rtol``/``atol``."""

    def solve(
        self, f: RHS, t_span: Tuple[float, float], y0: np.ndarray, **options: Any
    ) -> Result: ...


def check_problem(t_span: Tuple[float, float], y0: Any) -> Tuple[float, float, np.ndarray]:
    """Validate ``t_span`` and ``y0``; return ``(t0, t1, y0 copy as float64)``.

    Raises ``ValueError`` if ``t1 <= t0``, either end is not finite, or ``y0`` is not a finite
    non-empty 1-D array. The caller's array is never modified.
    """
    t0, t1 = (float(t) for t in t_span)
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError("t_span must be finite")
    if not t1 > t0:
        raise ValueError("t_span requires t1 > t0")
    y = np.array(y0, dtype=np.float64)  # copy
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y0 must be a non-empty 1-D array")
    if not np.all(np.isfinite(y)):
        raise ValueError("y0 must be finite")
    return t0, t1, y
