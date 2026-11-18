"""Adaptive Dormand-Prince 5(4) with FSAL and a standard step-size controller."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .base import RHS, Result, check_problem

# Dormand-Prince tableau (c, a, b5 = fifth-order weights, e = b5 - b4 error weights).
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_B5 = _A[6]
_E = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)

_SAFETY, _MIN_FACTOR, _MAX_FACTOR, _ORDER = 0.9, 0.2, 10.0, 5

STATUS_OK = 0
STATUS_FAILED = 1  # step size underflow, non-finite state, or max_steps exhausted


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def _scaled_rms(x: np.ndarray, scale: np.ndarray) -> float:
    """RMS of ``x/scale``; a zero scale gives 0 for ``x == 0`` and ``inf`` otherwise (never NaN)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(scale > 0.0, x / scale, np.where(x == 0.0, 0.0, np.inf))
    return _rms(r)


def _initial_step(f0, f, t0, y0, t1, rtol, atol) -> Tuple[float, int]:
    """Hairer-Norsett-Wanner starting step (two extra RHS calls at most); returns ``(h, nfev)``."""
    scale = atol + np.abs(y0) * rtol
    d0, d1 = _scaled_rms(y0, scale), _scaled_rms(f0, scale)
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    h0 = min(h0, t1 - t0)
    if not h0 > 0.0:  # underflow from a huge derivative: the main loop's step-too-small check then returns status 1
        return float(np.finfo(float).tiny), 0
    f1 = np.asarray(f(t0 + h0, y0 + h0 * f0), dtype=np.float64)
    d2 = _scaled_rms(f1 - f0, scale) / h0
    if not math.isfinite(d2):  # right-hand side not finite on the probe: start very small
        return h0 * 1e-3, 1
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1 / (_ORDER))
    return min(100 * h0, h1, t1 - t0), 1


class RK45:
    """Dormand-Prince 5(4) with local error control on ``atol + rtol*max(|y|, |y_new|)``."""

    def solve(
        self,
        f: RHS,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-9,
        max_steps: int = 10_000_000,
    ) -> Result:
        """Integrate to ``t1``; ``max_steps`` bounds step attempts, including rejected ones.

        ``atol`` must be > 0 when any component starts at 0 and has a non-zero derivative: a
        purely relative tolerance has no meaning at zero, so the run returns ``status`` 1.
        """
        if not (rtol > 0.0 and math.isfinite(rtol)):
            raise ValueError("rtol must be positive and finite")
        if not (atol >= 0.0 and math.isfinite(atol)):
            raise ValueError("atol must be non-negative and finite")
        t0, t1, y = check_problem(t_span, y0)

        t = t0
        k = [None] * 7
        k[0] = np.asarray(f(t, y), dtype=np.float64)
        nfev = 1
        if not np.all(np.isfinite(k[0])):  # nothing can be accepted: report failure, do not raise
            return Result(t=np.array([t0]), y=y[None, :], nfev=nfev, status=STATUS_FAILED)
        h, extra = _initial_step(k[0], f, t0, y, t1, rtol, atol)
        nfev += extra
        ts, ys = [t], [y]
        status = STATUS_OK
        eps_floor = 16 * np.finfo(float).eps
        steps = 0

        while t < t1:
            steps += 1
            if steps > max_steps or not math.isfinite(h) or h <= eps_floor * max(abs(t), 1.0):
                status = STATUS_FAILED
                break
            h = min(h, t1 - t)
            last = h >= t1 - t
            for i in range(1, 7):
                dy = sum(a * k[j] for j, a in enumerate(_A[i]))
                k[i] = np.asarray(f(t + _C[i] * h, y + h * dy), dtype=np.float64)
            nfev += 6
            y_new = y + h * sum(b * k[j] for j, b in enumerate(_B5))
            # k[6] was evaluated at y_new (FSAL: b5 equals the last tableau row).
            err = h * sum(e * kj for e, kj in zip(_E, k))
            if not np.all(np.isfinite(y_new)):
                factor = _MIN_FACTOR
                err_norm = math.inf
            else:
                scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
                err_norm = _scaled_rms(err, scale)
                factor = (
                    _MIN_FACTOR
                    if math.isinf(err_norm)
                    else _MAX_FACTOR
                    if err_norm == 0.0
                    else min(_MAX_FACTOR, max(_MIN_FACTOR, _SAFETY * err_norm ** (-1 / _ORDER)))
                )
            if err_norm < 1.0:
                t = t1 if last else t + h
                y = y_new
                ts.append(t)
                ys.append(y)
                k[0] = k[6]
            else:
                factor = min(1.0, factor)
            h *= factor

        return Result(t=np.array(ts), y=np.array(ys), nfev=nfev, status=status)
