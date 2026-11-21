"""Numba code generation: the NL-06 model as ``@njit`` kernels and fixed-step loops.

``compile_numba`` lowers the model with the NumPy backend's validator (same ``CodegenError``s,
same parenthesised expression strings) and emits scalar kernels plus Euler/RK4 step loops. The
loops reproduce ``neuronlab.solvers`` element by element: the same time grid (``n_steps``, last
step shortened), ``y + h / 2 * k1`` stages and ``y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)``, with
the reset after every step and the same non-finite check as ``integrate_fixed``. All arithmetic
is float64 in source order; kernels are compiled with ``JIT_OPTIONS`` only, which never enables
fast-math or parallel execution, so results match the NumPy backend to rounding (libm functions
such as ``exp`` may differ by an ulp), not bit for bit.

Without Numba, ``compile_numba`` returns the same interface backed by the NumPy backend and the
``neuronlab.solvers`` driver (``backend == "numpy"``), silently.

Kernels are cached in process by generated kernel source and jit options: models whose kernels
are equal (for example differing only in parameter defaults or comments) share them.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np

from ..lang import parse
from ..lang.nodes import Model
from ..solvers import euler as _euler
from ..solvers import rk4 as _rk4
from ..solvers.base import Result, check_problem
from ..solvers.fixed import integrate_fixed, n_steps
from .numpy_backend import compile_numpy, lower

try:
    import numba
except ImportError:  # optional dependency
    numba = None

# ``njit`` is always nopython; error_model="numpy" makes x/0 give inf/nan as NumPy does.
JIT_OPTIONS: Dict[str, object] = {"error_model": "numpy"}

METHODS = {"euler": 1, "rk4": 4}  # method -> right-hand-side calls per step

_CACHE: Dict[Tuple[str, str], Dict[str, Callable]] = {}

# Model-independent loops; ``rhs_into``/``reset_into``/``hits`` come from the generated part.
_LOOPS = '''
def euler_step(t, y, h, p, w):
    k1 = w[0]
    rhs_into(t, y, p, k1)
    for j in range(y.shape[0]):
        y[j] = y[j] + h * k1[j]

def rk4_step(t, y, h, p, w):
    k1, k2, k3, k4, tmp = w[0], w[1], w[2], w[3], w[4]
    m = y.shape[0]
    rhs_into(t, y, p, k1)
    for j in range(m):
        tmp[j] = y[j] + h / 2 * k1[j]
    rhs_into(t + h / 2, tmp, p, k2)
    for j in range(m):
        tmp[j] = y[j] + h / 2 * k2[j]
    rhs_into(t + h / 2, tmp, p, k3)
    for j in range(m):
        tmp[j] = y[j] + h * k3[j]
    rhs_into(t + h, tmp, p, k4)
    for j in range(m):
        y[j] = y[j] + h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])

def finite(y):
    for j in range(y.shape[0]):
        if not np.isfinite(y[j]):
            return False
    return True

def euler(t0, t1, dt, n, y0, p, do_reset):
    return fixed(False, t0, t1, dt, n, y0, p, do_reset)

def rk4(t0, t1, dt, n, y0, p, do_reset):
    return fixed(True, t0, t1, dt, n, y0, p, do_reset)

def fixed(use_rk4, t0, t1, dt, n, y0, p, do_reset):
    """(t, y, k): k is the first step whose reset result is not finite, or -1."""
    m = y0.shape[0]
    t = np.empty(n + 1)
    out = np.empty((n + 1, m))
    w = np.empty((5, m))
    y = y0.copy()
    t[0] = t0
    out[0] = y
    for k in range(n):
        if k < n - 1:
            h, t_next = dt, t0 + (k + 1) * dt
        else:
            h, t_next = t1 - t[k], t1
        if use_rk4:
            rk4_step(t[k], y, h, p, w)
        else:
            euler_step(t[k], y, h, p, w)
        if do_reset:
            reset_into(y, p)
            if not finite(y):
                return t, out, k
        t[k + 1] = t_next
        out[k + 1] = y
    return t, out, -1

def population(use_rk4, t0, t1, dt, n, Y0, P):
    """(Y_final, event counts, k): neurons in turn, reset after every step, serial."""
    N, m = Y0.shape
    Y = np.empty((N, m))
    counts = np.zeros((N, n_events), dtype=np.int64)
    w = np.empty((5, m))
    y = np.empty(m)
    for i in range(N):
        p = P[i]
        c = counts[i]
        for j in range(m):
            y[j] = Y0[i, j]
        tk = t0
        for k in range(n):
            if k < n - 1:
                h, t_next = dt, t0 + (k + 1) * dt
            else:
                h, t_next = t1 - tk, t1
            if use_rk4:
                rk4_step(tk, y, h, p, w)
            else:
                euler_step(tk, y, h, p, w)
            hits(y, p, c)
            reset_into(y, p)
            if not finite(y):
                return Y, counts, k
            tk = t_next
        for j in range(m):
            Y[i, j] = y[j]
    return Y, counts, -1
'''


def numba_available() -> bool:
    """Whether Numba could be imported (the compiled backend is used)."""
    return numba is not None


def _kernel_source(m) -> str:
    """Scalar kernels for a lowered model (no parameter defaults: those stay per model)."""
    nstate, nevent = len(m.states), len(m.events)
    lines = [
        f"n_events = {nevent}",
        "",
        "def rhs_into(t, y, p, out):",
        *[f"    out[{i}] = {e}" for i, e in enumerate(m.rhs)],
        "",
        "def rhs(t, y, p):",
        f"    out = np.empty({nstate})",
        "    rhs_into(t, y, p, out)",
        "    return out",
        "",
        "def events(t, y, p):",
        f"    out = np.empty({nevent})",
        *[f"    out[{k}] = {v}" for k, (v, _, _) in enumerate(m.events)],
        "    return out",
        "",
        "def reset_into(y, p):",
        "    pass",
        *[f"    c{k} = {test}" for k, (_, test, _) in enumerate(m.events)],
        *[line for k, (_, _, body) in enumerate(m.events)
          for line in (f"    if c{k}:", *[f"        y[{i}] = {e}" for i, e in body])],
        "",
        "def reset(y, p):",
        "    y = y.copy()",
        "    reset_into(y, p)",
        "    return y",
        "",
        "def hits(y, p, c):",
        "    pass",
        *[line for k, (_, test, _) in enumerate(m.events)
          for line in (f"    if {test}:", f"        c[{k}] += 1")],
    ]
    return "\n".join(lines) + "\n" + _LOOPS


_KERNELS = ("rhs_into", "rhs", "events", "reset_into", "reset", "hits", "euler_step", "rk4_step",
            "finite", "fixed", "euler", "rk4", "population")


def _jit_kernels(source: str, name: str) -> Dict[str, Callable]:
    namespace: dict = {"np": np}
    exec(compile(source, f"<numba kernels {name}>", "exec"), namespace)
    # Replace every function by its dispatcher; callers resolve each other through these globals.
    for k in _KERNELS:
        namespace[k] = numba.njit(**JIT_OPTIONS)(namespace[k])
    return {k: namespace[k] for k in _KERNELS}


def _numpy_kernels(source: str, name: str, ref) -> Dict[str, Callable]:
    """The fallback: NumPy-backend kernels, the ``neuronlab.solvers`` driver, plain ``hits``."""
    namespace: dict = {"np": np}
    exec(compile(source, f"<numpy fallback kernels {name}>", "exec"), namespace)
    hits = namespace["hits"]
    rhs, reset = ref.rhs, ref.reset

    def fixed(use_rk4, t0, t1, dt, y0, p, hook):
        step, stages = (_rk4._step, 4) if use_rk4 else (_euler._step, 1)
        return integrate_fixed(step, stages, lambda t, y: rhs(t, y, p), (t0, t1), y0, dt, hook)

    def euler(t0, t1, dt, y0, p, do_reset):
        return fixed(False, t0, t1, dt, y0, p, (lambda t, y: reset(y, p)) if do_reset else None)

    def rk4(t0, t1, dt, y0, p, do_reset):
        return fixed(True, t0, t1, dt, y0, p, (lambda t, y: reset(y, p)) if do_reset else None)

    def population(use_rk4, t0, t1, dt, Y0, P):
        Y = np.empty(Y0.shape)
        counts = np.zeros((Y0.shape[0], namespace["n_events"]), dtype=np.int64)
        for i in range(Y0.shape[0]):
            def hook(t, y, p=P[i], c=counts[i]):
                hits(y, p, c)
                return reset(y, p)

            Y[i] = fixed(use_rk4, t0, t1, dt, Y0[i], P[i], hook).y[-1]
        return Y, counts

    return {"rhs": ref.rhs, "events": ref.events, "reset": ref.reset, "hits": hits,
            "euler": euler, "rk4": rk4, "population": population}


class NumbaModel:
    """A model compiled for Numba (or the NumPy fallback); see ``NumpyModel`` for the shared API.

    ``backend`` is ``"numba"`` or ``"numpy"``; ``kernels`` maps names to the compiled callables;
    ``source`` is the generated kernel code.
    """

    def __init__(self, ref, source: str, kernels: Dict[str, Callable], backend: str):
        self._ref = ref
        self.name: str = ref.name
        self.state_names: Tuple[str, ...] = ref.state_names
        self.parameter_names: Tuple[str, ...] = ref.parameter_names
        self.source = source
        self.kernels = kernels
        self.backend = backend

    def parameters(self, **overrides: float) -> np.ndarray:
        return self._ref.parameters(**overrides)

    def initial_state(self, p: np.ndarray) -> np.ndarray:
        return self._ref.initial_state(p)

    def rhs(self, t, y, p) -> np.ndarray:
        return self.kernels["rhs"](float(t), _vector(y), _vector(p))

    def events(self, t, y, p) -> np.ndarray:
        return self.kernels["events"](float(t), _vector(y), _vector(p))

    def reset(self, y, p) -> np.ndarray:
        return self.kernels["reset"](_vector(y), _vector(p))

    def _grid(self, method, t_span, dt):
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
        dt = float(dt)
        if not dt > 0.0 or not np.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        t0, t1 = (float(t) for t in t_span)
        return dt, t0, t1

    def _check_p(self, p, shape) -> np.ndarray:
        p = np.array(p, dtype=np.float64)
        if p.shape != shape:
            raise ValueError(f"parameters must have shape {shape}, got {p.shape}")
        return p

    def solve(self, method: str, t_span: Tuple[float, float], y0, p, *, dt: float,
              reset: bool = True) -> Result:
        """Fixed-step Euler or RK4 with ``reset`` applied after every step (like ``event_hook``)."""
        dt, _, _ = self._grid(method, t_span, dt)
        t0, t1, y = check_problem(t_span, y0)
        if y.shape != (len(self.state_names),):
            raise ValueError(f"y0 must have {len(self.state_names)} values, got {y.size}")
        p = self._check_p(p, (len(self.parameter_names),))
        n = n_steps(t1 - t0, dt)
        if self.backend == "numpy":
            return self.kernels[method](t0, t1, dt, y, p, bool(reset))
        t, out, bad = self.kernels[method](t0, t1, dt, n, y, p, bool(reset))
        if bad >= 0:
            raise ValueError("event_hook must return None or a finite array shaped like y")
        return Result(t=t, y=out, nfev=METHODS[method] * n, status=0)

    def run_population(self, method: str, t_span: Tuple[float, float], Y0, P, *,
                       dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """``(Y_final (N, m), event_counts (N, E))`` for independent neurons (rows), serial."""
        dt, t0, t1 = self._grid(method, t_span, dt)
        check_problem(t_span, [0.0])
        Y0 = np.array(Y0, dtype=np.float64)
        m, k = len(self.state_names), len(self.parameter_names)
        if Y0.ndim != 2 or Y0.shape[1] != m:
            raise ValueError(f"Y0 must have shape (N, {m}), got {Y0.shape}")
        if not np.all(np.isfinite(Y0)):
            raise ValueError("Y0 must be finite")
        P = self._check_p(P, (Y0.shape[0], k))
        use_rk4 = method == "rk4"
        if self.backend == "numpy":
            return self.kernels["population"](use_rk4, t0, t1, dt, Y0, P)
        Y, counts, bad = self.kernels["population"](use_rk4, t0, t1, dt, n_steps(t1 - t0, dt), Y0, P)
        if bad >= 0:
            raise ValueError("event_hook must return None or a finite array shaped like y")
        return Y, counts


def _vector(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def compile_numba(model: Union[str, Model], *, cache: bool = True) -> NumbaModel:
    """Compile .neuron source text or a parsed ``Model``; raises ``CodegenError``."""
    if isinstance(model, str):
        model = parse(model)
    ref = compile_numpy(model)
    source = _kernel_source(lower(model))
    backend = "numba" if numba is not None else "numpy"
    key = (source, repr(sorted(JIT_OPTIONS.items())) if backend == "numba" else backend)
    kernels: Optional[Dict[str, Callable]] = _CACHE.get(key) if cache else None
    if kernels is None:
        if backend == "numba":
            kernels = _jit_kernels(source, ref.name)
        else:
            kernels = _numpy_kernels(source, ref.name, ref)
        if cache:
            _CACHE[key] = kernels
    return NumbaModel(ref, source, kernels, backend)
