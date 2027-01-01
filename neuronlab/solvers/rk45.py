"""Adaptive Dormand-Prince 5(4) with FSAL and a standard step-size controller."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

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

# Dormand-Prince continuous extension (4th order, Hairer-Norsett-Wanner): with x = (t - t_k)/h,
# y(t) = y_k + h * (K^T @ _P) @ [x, x^2, x^3, x^4], K the seven stage derivatives of the step.
_P = np.array(
    [
        [1, -8048581381 / 2820520608, 8663915743 / 2820520608, -12715105075 / 11282082432],
        [0, 0, 0, 0],
        [0, 131558114200 / 32700410799, -68118460800 / 10900136933, 87487479700 / 32700410799],
        [0, -1754552775 / 470086768, 14199869525 / 1410260304, -10690763975 / 1880347072],
        [0, 127303824393 / 49829197408, -318862633887 / 49829197408, 701980252875 / 199316789632],
        [0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844],
        [0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423],
    ]
)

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


EventFn = Callable[[float, np.ndarray], float]
_BISECT_ITERS = 200


class _Segment:
    """Interpolant of one accepted step ``[t, t + h]``."""

    __slots__ = ("t", "h", "y", "q")

    def __init__(self, t: float, h: float, y: np.ndarray, K: np.ndarray):
        self.t, self.h, self.y, self.q = t, h, y, K.T @ _P

    def __call__(self, t: float) -> np.ndarray:
        x = (t - self.t) / self.h
        return self.y + self.h * (self.q @ np.array([x, x * x, x**3, x**4]))


class _Dense:
    """``sol(t)``: scalar -> ``(m,)``, 1-D array -> ``(len(t), m)``; outside ``[t0, t[-1]]`` (the last accepted time) is a ``ValueError``."""

    def __init__(self, segments: List[_Segment], t0: float, t1: float, y0: np.ndarray):
        self._seg, self._t0, self._t1, self._y0 = segments, t0, t1, y0
        self._starts = np.array([sg.t for sg in segments])

    def _one(self, t: float) -> np.ndarray:
        if not self._t0 <= t <= self._t1:  # also rejects NaN
            raise ValueError("t is outside the integrated interval")
        if not self._seg:
            return self._y0.copy()
        i = min(int(np.searchsorted(self._starts, t, side="right")) - 1, len(self._seg) - 1)
        return self._seg[max(i, 0)](t)

    def __call__(self, t):
        a = np.asarray(t, dtype=np.float64)
        if a.ndim == 0:
            return self._one(float(a))
        if a.ndim != 1:
            raise ValueError("t must be a scalar or a 1-D array")
        return np.array([self._one(float(v)) for v in a]).reshape(a.size, -1)


def _event_list(events) -> Optional[List[EventFn]]:
    if events is None:
        return None
    fns = [events] if callable(events) else list(events)
    if not all(callable(g) for g in fns):
        raise ValueError("events must be a callable or a sequence of callables")
    for g in fns:
        if getattr(g, "direction", 0) not in (-1, 0, 1):
            raise ValueError("event direction must be -1, 0 or +1")
        if not isinstance(getattr(g, "terminal", False), (bool, np.bool_)):
            raise ValueError("event terminal must be a bool")
    return fns


def _locate(g: EventFn, seg: _Segment, t_hi: float, g_lo: float, g_hi: float) -> float:
    """Bisect ``g(t, seg(t))`` on ``[seg.t, t_hi]`` given ``g_lo * g_hi < 0``; returns the event time."""
    lo, hi = seg.t, t_hi
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        gm = float(g(mid, seg(mid)))
        if gm == 0.0:
            return mid
        if (gm < 0.0) == (g_lo < 0.0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _result(t, y, nfev, status, fns, t_ev, y_ev, dense, segments, t0, t1, y0) -> Result:
    m = y.shape[1]
    return Result(
        t=t, y=y, nfev=nfev, status=status,
        t_events=[np.array(v, dtype=np.float64) for v in t_ev] if fns is not None else None,
        y_events=[np.array(v, dtype=np.float64).reshape(len(v), m) for v in y_ev] if fns is not None else None,
        sol=_Dense(segments, t0, float(t[-1]), y0) if dense else None,
    )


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
        dense_output: bool = False,
        events: Union[None, EventFn, Sequence[EventFn]] = None,
    ) -> Result:
        """Integrate to ``t1``; ``max_steps`` bounds step attempts, including rejected ones.

        ``atol`` must be > 0 when any component starts at 0 and has a non-zero derivative: a
        purely relative tolerance has no meaning at zero, so the run returns ``status`` 1.

        ``events`` (a callable ``g(t, y) -> float`` or a sequence) reports zero crossings of ``g``
        along the accepted trajectory, located on the dense-output interpolant (bisection); an
        optional ``g.direction`` of ``+1``/``-1`` keeps only rising/falling crossings; an optional truthy
        ``g.terminal`` ends the run at the first such crossing (its time and state are the last point, and
        ``status`` stays 0). ``terminal`` must be a ``bool`` (or ``numpy.bool_``); unlike SciPy, an integer is
        not a crossing count and raises ``ValueError``. A crossing is
        a strict sign change within a step, or ``g == 0`` at a step end reached from a non-zero
        value (then the event time is that node), so two crossings inside one step are missed (as in
        SciPy); ``g`` is never an event at ``t0`` or when a step
        starts at ``g == 0``. Events are non-terminal unless marked ``terminal`` and never alter the trajectory. ``dense_output``
        adds ``Result.sol``. Neither option adds right-hand-side calls to ``nfev`` (``g`` calls are not
        counted), and rejected attempts never produce events.
        """
        if not (rtol > 0.0 and math.isfinite(rtol)):
            raise ValueError("rtol must be positive and finite")
        if not (atol >= 0.0 and math.isfinite(atol)):
            raise ValueError("atol must be non-negative and finite")
        t0, t1, y = check_problem(t_span, y0)
        fns = _event_list(events)
        observe = dense_output or fns is not None
        segments: List[_Segment] = []
        t_ev: List[list] = [[] for _ in fns or ()]
        y_ev: List[list] = [[] for _ in fns or ()]
        g_prev = [float(g(t0, y.copy())) for g in fns] if fns else []

        y0_arr = y.copy()
        t = t0
        k = [None] * 7
        k[0] = np.asarray(f(t, y), dtype=np.float64)
        nfev = 1
        if not np.all(np.isfinite(k[0])):  # nothing can be accepted: report failure, do not raise
            return _result(np.array([t0]), y[None, :], nfev, STATUS_FAILED, fns, t_ev, y_ev, dense_output, segments, t0, t1, y)
        h, extra = _initial_step(k[0], f, t0, y, t1, rtol, atol)
        nfev += extra
        ts, ys = [t], [y]
        status = STATUS_OK
        eps_floor = 16 * np.finfo(float).eps
        steps = 0
        terminal = False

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
                t_old, y_old = t, y
                t = t1 if last else t + h
                y = y_new
                if observe:
                    seg = _Segment(t_old, h, y_old, np.array(k))
                    if dense_output:
                        segments.append(seg)
                    found = []  # (event index, time, state) of every crossing in this step
                    for i, g in enumerate(fns or ()):
                        g1 = float(g(t, y.copy()))
                        g0, d = g_prev[i], getattr(g, "direction", 0)
                        te = None
                        if g0 * g1 < 0.0 and d in (0, 1 if g1 > 0 else -1):
                            te = _locate(g, seg, t, g0, g1)
                        elif g1 == 0.0 and g0 != 0.0 and d in (0, 1 if g0 < 0 else -1):
                            te = t
                        if te is not None:
                            found.append((i, te, y.copy() if te == t else seg(te)))
                        g_prev[i] = g1
                    stops = [te for i, te, _ in found if getattr(fns[i], "terminal", False)]
                    if stops:  # a terminal event ends the run at its time; later crossings never happen
                        t_stop = min(stops)
                        found = [f_ for f_ in found if f_[1] <= t_stop]
                        y = next(ye for i, te, ye in found if te == t_stop and getattr(fns[i], "terminal", False))
                        t, terminal = t_stop, True
                    for i, te, ye in found:
                        t_ev[i].append(te)
                        y_ev[i].append(ye)
                ts.append(t)
                ys.append(y)
                if terminal:
                    break
                k[0] = k[6]
            else:
                factor = min(1.0, factor)
            h *= factor

        return _result(np.array(ts), np.array(ys), nfev, status, fns, t_ev, y_ev, dense_output, segments, t0, t1, y0_arr)
