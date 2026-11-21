"""NL-07 red tests: Numba codegen backend with a NumPy fallback, parity with NL-06 at rtol 1e-12.

Provisional contract (Issue #31, decisions D1-D10; reviewers may change it before implementation):

``neuronlab.codegen.numba_backend`` provides

* ``numba_available() -> bool``: whether ``import numba`` succeeds.
* ``JIT_OPTIONS``: the options passed to every ``numba.njit``: ``error_model="numpy"`` (division by
  zero gives inf/nan as in NumPy), never ``fastmath`` or ``parallel``, and no ``nopython`` key
  (``njit`` is always nopython; passing it only raises a warning on Numba 0.68).
* ``compile_numba(source_or_model, *, cache=True) -> NumbaModel``. Same validation and
  ``CodegenError`` as ``compile_numpy``. ``NumbaModel`` mirrors ``NumpyModel`` (``name``,
  ``state_names``, ``parameter_names``, ``source``, ``parameters(**overrides)``,
  ``initial_state(p)``, ``rhs(t, y, p)``, ``events(t, y, p)``, ``reset(y, p)``) and adds

  - ``backend``: ``"numba"``, or ``"numpy"`` when Numba cannot be imported (no warning);
  - ``kernels``: dict of every compiled callable the model uses, at least ``rhs``, ``events``,
    ``reset``, ``euler``, ``rk4`` and ``population`` (Numba dispatchers under ``"numba"``);
  - ``solve(method, t_span, y0, p, *, dt, reset=True) -> Result``: compiled fixed-step loop,
    ``method`` in ``{"euler", "rk4"}``. Reference: ``Euler``/``RK4`` from NL-04 with
    ``event_hook=lambda t, y: numpy_model.reset(y, p)`` (none when ``reset=False``): same ``t``
    grid, ``nfev`` and ``status``, and the same ``ValueError`` validation (dt, t_span, y0, length
    of ``y0`` and ``p``, unknown method, non-finite reset result);
  - ``run_population(method, t_span, Y0, P, *, dt) -> (Y_final, event_counts)``: ``N``
    independent neurons (rows of ``Y0`` (N, m) and ``P`` (N, k)), reset applied after every
    step, serial; ``event_counts[i, e]`` counts the step ends where condition ``e`` held for
    neuron ``i``. Reference: ``N`` separate ``solve`` runs.

* Caching (in process, keyed on the generated kernels): models with equal kernels share them;
  ``cache=False`` always compiles fresh.

Parity is tolerance parity, not a bit-exact claim: ``t`` within 1e-12 absolute, ``nfev``/``status``
equal, values within ``rtol = 1e-12`` plus an absolute floor of ``1e-12 * max(1, |ref|)`` taken
per state column (so zero crossings do not need relative accuracy). Relative to a column's largest
value the bound is therefore up to 2e-12.

Comparison points for Hodgkin-Huxley under adaptive RK45 (Architect review 40545534, decision
D8): this is a rule about where to compare, not a looser tolerance. Numba's ``exp`` differs from
NumPy's by 1 ulp on some inputs and RK45's step-size control moves the adaptive grid by ~1e-9, so
the rows of the two runs sit at slightly different times. HH is therefore compared at common
times (``t1``, dense output on a fixed grid, located event times) with the same 1e-12 bound and
the reference run's column scale; step count and ``nfev`` are not compared there.

Until ``neuronlab/codegen/numba_backend.py`` exists every backend test fails with
``ModuleNotFoundError: No module named 'neuronlab.codegen.numba_backend'`` (imported inside each
test body), and the benchmark smoke test fails because ``benchmarks/lif_population.py`` is
missing. Tests marked ``needs_numba`` skip only when Numba is not installed (the CI job
``pytest (Python 3.10, no numba)``); ``test_real_absence_*`` run only there.
"""

import importlib
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neuronlab.codegen import FUNCTIONS, CodegenError, compile_numpy
from neuronlab.lang import parse
from neuronlab.solvers import RK4, RK45, Euler, Result

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
BENCHMARK = ROOT / "benchmarks" / "lif_population.py"
HAS_NUMBA = importlib.util.find_spec("numba") is not None
needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="numba is not installed")
RTOL = 1e-12
SOLVERS = {"euler": Euler, "rk4": RK4}


MODULE = "neuronlab.codegen.numba_backend"


class _Lazy:
    """The backend module, imported on first attribute use so a missing module fails the test body."""

    def __getattr__(self, name):
        return getattr(importlib.import_module(MODULE), name)


@pytest.fixture
def nb():
    return _Lazy()


@pytest.fixture
def fallback():
    """The backend re-imported while ``import numba`` fails; re-imported normally afterwards."""
    try:
        module = importlib.import_module(MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != MODULE:
            raise
        yield _Lazy()  # red phase: fail in the test body like every other backend test
        return
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "numba", None)  # makes ``import numba`` raise ImportError
        yield importlib.reload(module)
    importlib.reload(module)


# ---- models: every NL-06 test model and example -----------------------------------------------

DECAY = "model Decay\nparameter k = 1\nstate y = 1\ndy/dt = -k*y\n"

HARMONIC = "model Harmonic\nstate x = 1\nstate v = 0\ndx/dt = v\ndv/dt = -x\n"

LIF = """\
model LIF
parameter tau = 20
parameter E_L = -65
parameter RI = 20
parameter v_th = -50
parameter t_ref = 2

state v = E_L
state g = 1
state tr = t_ref

dv/dt = g*(-(v - E_L) + RI)/tau
dg/dt = 0
dtr/dt = 1

on tr >= t_ref: g = 1
on v >= v_th: v = E_L; g = 0; tr = 0
"""

THRESHOLDS = """\
model Thresholds
state x = 0
state z = 0
dx/dt = 1
dz/dt = 0
on x > 1: z = 1
on x >= 2: z = 2
on x < -1: z = 3
on x <= -2: z = 4
"""

SEQUENTIAL = """\
model Sequential
state x = 0
state z = 0
dx/dt = 1
dz/dt = 0
on x >= 1: x = 0; z = x + 5
on x >= 1: z = z + 10
"""

ORDER = "model Order\nparameter r = 2\nstate b = 3\nstate a = 5\nda/dt = r*a\ndb/dt = -b\n"

DRIVEN = "model Driven\nparameter w = 3\nstate v = 0\ndv/dt = sin(w*t) - v + 2*t\n"

DERIVED = "model Derived\nparameter E_L = -65\nparameter v_th = E_L + 15\nstate v = E_L\ndv/dt = (v_th - v)/10\n"

FUNCTION_MODEL = "model F\nstate x = 0.5\ndx/dt = {}\n".format(
    " + ".join(f"{f}(x)" for f in sorted(FUNCTIONS)))


def example(name):
    return (EXAMPLES / f"{name}.neuron").read_text(encoding="utf-8")


# (id, source, overrides, t_span, dt) for the fixed-step parity runs.
CASES = [
    ("decay", DECAY, {}, (0.0, 1.0), 0.1),
    ("decay-k", DECAY, {"k": 2.5}, (0.0, 1.0), 0.01),
    ("harmonic", HARMONIC, {}, (0.0, 2 * math.pi), 0.01),
    ("lif", LIF, {}, (0.0, 250.0), 0.01),
    ("lif-override", LIF, {"RI": 25.0, "t_ref": 3.0}, (0.0, 120.0), 0.01),
    ("thresholds", THRESHOLDS, {}, (0.0, 3.0), 0.3),
    ("sequential", SEQUENTIAL, {}, (0.0, 3.0), 0.3),
    ("order", ORDER, {}, (0.0, 1.0), 0.05),
    ("driven", DRIVEN, {}, (0.0, 5.0), 0.01),
    ("derived", DERIVED, {"E_L": -70.0}, (0.0, 20.0), 0.1),
    ("functions", FUNCTION_MODEL, {}, (0.0, 0.1), 0.001),
    ("izhikevich", example("izhikevich"), {}, (0.0, 200.0), 0.01),
    ("izhikevich-I", example("izhikevich"), {"I": 4.0, "b": 0.25}, (0.0, 200.0), 0.01),
    ("fitzhugh_nagumo", example("fitzhugh_nagumo"), {}, (0.0, 100.0), 0.05),
    ("hodgkin_huxley", example("hodgkin_huxley"), {}, (0.0, 30.0), 0.01),
]
CASE_PARAMS = [pytest.param(*c[1:], id=c[0]) for c in CASES]
METHODS = ["euler", "rk4"]


def assert_close(actual, expected, scale=None):
    """``|a - b| <= rtol*|b| + rtol*max(1, |b|)``; the floor is per state column for 2-D arrays
    (or the given per-column ``scale``)."""
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and a.dtype == np.float64
    if scale is not None:
        scale = np.maximum(1.0, np.asarray(scale))
    elif b.ndim == 2 and b.shape[0]:
        scale = np.maximum(1.0, np.max(np.abs(b), axis=0, keepdims=True))
    else:
        scale = np.maximum(1.0, np.abs(b))
    assert np.all(np.abs(a - b) <= RTOL * np.abs(b) + RTOL * scale), np.max(np.abs(a - b))


def assert_same_run(res, ref):
    assert isinstance(res, Result)
    assert res.t.shape == ref.t.shape and np.max(np.abs(res.t - ref.t)) <= 1e-12
    assert res.nfev == ref.nfev and res.status == ref.status == 0
    assert_close(res.y, ref.y)


def reference(source, overrides):
    ref = compile_numpy(source)
    return ref, ref.parameters(**overrides)


def reference_run(ref, p, method, t_span, y0, dt, reset=True):
    hook = (lambda t, y: ref.reset(y, p)) if reset else None
    return SOLVERS[method]().solve(lambda t, y: ref.rhs(t, y, p), t_span, y0, dt=dt, event_hook=hook)


def sample_states(ref, p, n=8, seed=7):
    """Deterministic states around the initial state (``numpy.random.Generator``)."""
    rng = np.random.default_rng(seed)
    y0 = ref.initial_state(p)
    return [y0] + [y0 + rng.normal(0.0, 1.0, y0.shape) * np.maximum(0.1, 0.2 * np.abs(y0))
                   for _ in range(n - 1)]


# ---- API --------------------------------------------------------------------------------------


def test_exported_from_codegen_package(nb):
    import neuronlab.codegen as codegen

    for name in ("compile_numba", "NumbaModel", "numba_available"):
        assert name in codegen.__all__
        assert getattr(codegen, name).__module__ == nb.__name__  # identity breaks on reload


def test_numba_available_reports_installation(nb):
    assert nb.numba_available() is HAS_NUMBA


@needs_numba
def test_backend_is_numba_when_installed(nb):
    model = nb.compile_numba(DECAY)
    assert model.backend == "numba"
    assert {"rhs", "events", "reset", "euler", "rk4", "population"} <= set(model.kernels)


@pytest.mark.parametrize("source", [LIF, example("izhikevich"), HARMONIC], ids=["lif", "izh", "harmonic"])
def test_metadata_parameters_and_initial_state_match_numpy(nb, source):
    model, ref = nb.compile_numba(source), compile_numpy(source)
    assert model.name == ref.name
    assert model.state_names == ref.state_names and model.parameter_names == ref.parameter_names
    p = model.parameters()
    assert p.dtype == np.float64 and np.array_equal(p, ref.parameters())
    assert np.array_equal(model.initial_state(p), ref.initial_state(p))
    with pytest.raises(ValueError):
        model.parameters(not_a_parameter=1.0)


def test_parameter_overrides_follow_numpy_semantics(nb):
    model, ref = nb.compile_numba(DERIVED), compile_numpy(DERIVED)
    for overrides in ({}, {"E_L": -70.0}, {"E_L": -70.0, "v_th": -40.0}):
        assert np.array_equal(model.parameters(**overrides), ref.parameters(**overrides))
    with pytest.raises(ValueError):
        model.parameters(E_L=math.inf)


def test_accepts_parsed_model(nb):
    a, b = nb.compile_numba(parse(LIF)), nb.compile_numba(LIF)
    p = a.parameters()
    assert_same_run(a.solve("rk4", (0.0, 60.0), a.initial_state(p), p, dt=0.01),
                    b.solve("rk4", (0.0, 60.0), b.initial_state(p), p, dt=0.01))


@pytest.mark.parametrize("source, line", [
    ("model Bad\nstate v = 0\ndv/dt = -missing_k*v\n", 3),
    ("model Bad\nstate v = 0\ndv/dt = -v\non v > 1: q = 0\n", 4),
    ("model Bad\nstate v = 0\nstate v = 1\ndv/dt = -v\n", 3),
], ids=["undefined", "target", "duplicate"])
def test_codegen_errors_match_numpy(nb, source, line):
    with pytest.raises(CodegenError) as info:
        nb.compile_numba(source)
    assert info.value.line == line and f"line {line}" in str(info.value)


# ---- no fastmath, float64, error model ------------------------------------------------------


def test_jit_options_never_enable_fastmath(nb):
    assert not nb.JIT_OPTIONS.get("fastmath", False)
    assert not nb.JIT_OPTIONS.get("parallel", False)
    assert nb.JIT_OPTIONS.get("error_model") == "numpy"
    assert "nopython" not in nb.JIT_OPTIONS  # njit implies it; the key only warns on Numba 0.68


def test_backend_source_never_enables_fastmath(nb):
    text = Path(nb.__file__).read_text(encoding="utf-8").replace(" ", "")
    assert "fastmath=True" not in text and "fastmath=1" not in text
    assert "parallel=True" not in text and "prange" not in text


@needs_numba
@pytest.mark.parametrize("source", [LIF, example("hodgkin_huxley"), FUNCTION_MODEL],
                         ids=["lif", "hh", "functions"])
def test_compiled_dispatchers_have_no_fastmath(nb, source):
    from numba.core.registry import CPUDispatcher

    model = nb.compile_numba(source, cache=False)
    assert "fastmath" not in model.source
    p = model.parameters()
    model.solve("rk4", (0.0, 0.1), model.initial_state(p), p, dt=0.05)  # compile the loops
    model.run_population("euler", (0.0, 0.1), model.initial_state(p)[None, :], p[None, :], dt=0.05)
    for name, kernel in model.kernels.items():
        assert isinstance(kernel, CPUDispatcher), name
        assert not kernel.targetoptions.get("fastmath", False), name
        assert not kernel.targetoptions.get("parallel", False), name
        assert kernel.targetoptions.get("error_model") == "numpy", name


def test_outputs_are_new_float64_arrays_and_inputs_untouched(nb):
    model = nb.compile_numba(example("izhikevich"))
    p = model.parameters()
    y = np.array([31.0, -13.0])
    y_copy, p_copy = y.copy(), p.copy()
    for out in (model.rhs(0.0, y, p), model.events(0.0, y, p), model.reset(y, p)):
        assert isinstance(out, np.ndarray) and out.dtype == np.float64 and out is not y
    assert np.array_equal(model.reset(y, p), [-65.0, -5.0])  # v = c; u = u + d
    assert np.array_equal(y, y_copy) and np.array_equal(p, p_copy)


def test_division_by_zero_gives_inf_like_numpy(nb):
    source = "model Z\nparameter a = 0\nstate v = 1\ndv/dt = v/a\non v > 0: v = -v/a\n"
    model, ref = nb.compile_numba(source), compile_numpy(source)
    p, y = model.parameters(), np.array([1.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.array_equal(model.rhs(0.0, y, p), ref.rhs(0.0, y, p))
        assert np.array_equal(model.reset(y, p), ref.reset(y, p))
    assert np.isposinf(model.rhs(0.0, y, p)[0])


def test_model_without_events(nb):
    model = nb.compile_numba("model M\nstate x = 0\ndx/dt = -x\n")
    p, y = model.parameters(), np.array([1.0])
    assert model.events(0.0, y, p).shape == (0,)
    out = model.reset(y, p)
    assert out is not y and np.array_equal(out, y)
    Y, counts = model.run_population("rk4", (0.0, 1.0), np.ones((3, 1)), np.empty((3, 0)), dt=0.1)
    assert Y.shape == (3, 1) and counts.shape == (3, 0)


# ---- kernel parity with the NumPy backend ----------------------------------------------------


@pytest.mark.parametrize("source, overrides, t_span, dt", CASE_PARAMS)
def test_rhs_events_reset_parity(nb, source, overrides, t_span, dt):
    ref, p = reference(source, overrides)
    model = nb.compile_numba(source)
    assert np.array_equal(model.parameters(**overrides), p)
    for k, y in enumerate(sample_states(ref, p)):
        t = t_span[0] + 0.37 * k
        assert_close(model.rhs(t, y, p), ref.rhs(t, y, p))
        assert_close(model.events(t, y, p), ref.events(t, y, p))
        assert_close(model.reset(y, p), ref.reset(y, p))


def test_thresholds_strict_inclusive_and_sequential_reset(nb):
    t_model, s_model = nb.compile_numba(THRESHOLDS), nb.compile_numba(SEQUENTIAL)
    p = t_model.parameters()
    assert np.array_equal(t_model.events(0.0, np.array([1.5, 0.0]), p), [0.5, -0.5, -2.5, -3.5])
    assert t_model.reset(np.array([1.0, 0.0]), p)[1] == 0.0  # x > 1 does not hold at x = 1
    assert t_model.reset(np.array([2.0, 0.0]), p)[1] == 2.0  # both hold; later write wins
    assert t_model.reset(np.array([-2.0, 0.0]), p)[1] == 4.0
    assert np.array_equal(s_model.reset(np.array([1.0, 0.0]), s_model.parameters()), [0.0, 15.0])


# ---- compiled fixed-step loops vs NL-04 Euler/RK4 + NL-06 reset hook ------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("source, overrides, t_span, dt", CASE_PARAMS)
def test_solve_parity_with_reset(nb, method, source, overrides, t_span, dt):
    ref, p = reference(source, overrides)
    model = nb.compile_numba(source)
    y0 = model.initial_state(p)
    assert_same_run(model.solve(method, t_span, y0, p, dt=dt),
                    reference_run(ref, p, method, t_span, y0, dt))


@pytest.mark.parametrize("method", METHODS)
def test_solve_parity_without_reset(nb, method):
    ref, p = reference(LIF, {})
    model = nb.compile_numba(LIF)
    y0 = model.initial_state(p)
    res = model.solve(method, (0.0, 60.0), y0, p, dt=0.01, reset=False)
    assert_same_run(res, reference_run(ref, p, method, (0.0, 60.0), y0, 0.01, reset=False))
    assert res.y[-1, 0] > -50.0  # never reset: v approaches E_L + RI = -45


def test_lif_refractory_spike_times_match_numpy(nb):
    """Grid-snapped spikes (RK4, dt = 0.01): every ISI 29.73 ms, identical to the NumPy backend."""
    ref, p = reference(LIF, {})
    model = nb.compile_numba(LIF)
    y0 = model.initial_state(p)
    res = model.solve("rk4", (0.0, 250.0), y0, p, dt=0.01)
    expected = reference_run(ref, p, "rk4", (0.0, 250.0), y0, 0.01)

    def spikes(r):
        return r.t[1:][(r.y[1:, 2] == 0.0) & (r.y[1:, 1] == 0.0)]  # tr = 0, g = 0 after a spike

    s, s_ref = spikes(res), spikes(expected)
    assert len(s) == 8 and s.shape == s_ref.shape and np.max(np.abs(s - s_ref)) <= 1e-12
    assert np.allclose(np.diff(s), 29.73, rtol=0, atol=1e-9)
    held = res.y[1:, 1] == 0.0  # g = 0 while refractory: v clamped at rest
    assert np.all(res.y[1:, 0][held] == -65.0)


def test_last_step_is_shortened_like_integrate_fixed(nb):
    ref, p = reference(DECAY, {})
    model = nb.compile_numba(DECAY)
    y0 = model.initial_state(p)
    res = model.solve("rk4", (0.0, 0.35), y0, p, dt=0.1)
    assert res.t.shape == (5,) and res.t[-1] == 0.35 and res.nfev == 16
    assert_same_run(res, reference_run(ref, p, "rk4", (0.0, 0.35), y0, 0.1))


@pytest.mark.parametrize("kwargs", [
    {"method": "rk45"},
    {"dt": 0.0},
    {"dt": -0.1},
    {"dt": math.nan},
    {"t_span": (1.0, 1.0)},
    {"t_span": (0.0, math.inf)},
    {"y0": np.array([1.0, 2.0, 3.0, 4.0])},
    {"y0": np.array([math.nan, 1.0, 2.0])},
    {"p": np.array([1.0, 2.0])},
], ids=["method", "dt-zero", "dt-negative", "dt-nan", "span-empty", "span-inf", "y0-length",
        "y0-nan", "p-length"])
def test_solve_validation(nb, kwargs):
    model = nb.compile_numba(LIF)
    p = model.parameters()
    args = {"method": "rk4", "t_span": (0.0, 1.0), "y0": model.initial_state(p), "p": p, "dt": 0.1}
    args.update(kwargs)
    with pytest.raises(ValueError):
        model.solve(args["method"], args["t_span"], args["y0"], args["p"], dt=args["dt"])


def test_non_finite_reset_raises_like_event_hook(nb):
    source = "model Blow\nparameter a = 0\nstate v = 0\ndv/dt = 1\non v >= 0.5: v = 1/a\n"
    ref, p = reference(source, {})
    model = nb.compile_numba(source)
    y0 = model.initial_state(p)
    with np.errstate(divide="ignore"):
        with pytest.raises(ValueError):
            reference_run(ref, p, "euler", (0.0, 1.0), y0, 0.1)
        with pytest.raises(ValueError):
            model.solve("euler", (0.0, 1.0), y0, p, dt=0.1)


def test_solve_does_not_mutate_inputs(nb):
    model = nb.compile_numba(LIF)
    p = model.parameters()
    y0 = model.initial_state(p)
    y0_copy, p_copy = y0.copy(), p.copy()
    model.solve("rk4", (0.0, 40.0), y0, p, dt=0.01)
    assert np.array_equal(y0, y0_copy) and np.array_equal(p, p_copy)


# ---- compiled kernels inside the existing Python RK45 (NL-05 events) ------------------------


@pytest.mark.parametrize("source, overrides, t_span", [
    (DECAY, {}, (0.0, 1.0)),
    (HARMONIC, {}, (0.0, 2 * math.pi)),
    (DRIVEN, {}, (0.0, 5.0)),
    (example("fitzhugh_nagumo"), {}, (0.0, 50.0)),
], ids=["decay", "harmonic", "driven", "fhn"])
def test_rk45_parity_with_compiled_rhs(nb, source, overrides, t_span):
    ref, p = reference(source, overrides)
    model = nb.compile_numba(source)
    y0 = model.initial_state(p)
    opts = {"rtol": 1e-8, "atol": 1e-10}
    res = RK45().solve(lambda t, y: model.rhs(t, y, p), t_span, y0, **opts)
    expected = RK45().solve(lambda t, y: ref.rhs(t, y, p), t_span, y0, **opts)
    assert_same_run(res, expected)


def test_rk45_hodgkin_huxley_parity_at_common_times(nb):
    """D8 comparison points: the adaptive grids differ by ~1e-9, so compare at ``t1`` and on dense
    output at common times, at 1e-12 with the reference run's column scale (no grid/nfev match)."""
    source = example("hodgkin_huxley")
    ref, p = reference(source, {})
    model = nb.compile_numba(source)
    y0 = model.initial_state(p)
    t_span, opts = (0.0, 10.0), {"rtol": 1e-8, "atol": 1e-10, "dense_output": True}
    res = RK45().solve(lambda t, y: model.rhs(t, y, p), t_span, y0, **opts)
    expected = RK45().solve(lambda t, y: ref.rhs(t, y, p), t_span, y0, **opts)
    assert res.status == expected.status == 0
    assert res.t[-1] == expected.t[-1] == t_span[1]
    scale = np.max(np.abs(expected.y), axis=0)
    assert_close(res.y[-1], expected.y[-1], scale)
    grid = np.linspace(*t_span, 2001)
    assert_close(res.sol(grid), expected.sol(grid), scale)


def test_rk45_hodgkin_huxley_spike_events_parity(nb):
    """HH spikes (``v`` crossing 0 upwards) located by NL-05: same count, times within rtol 1e-12."""
    source = example("hodgkin_huxley")
    ref, p = reference(source, {})
    model = nb.compile_numba(source)

    def run(m):
        g = lambda t, y: y[0]  # noqa: E731
        g.direction = 1
        return RK45().solve(lambda t, y: m.rhs(t, y, p), (0.0, 30.0), m.initial_state(p),
                            rtol=1e-10, atol=1e-12, events=[g])

    res, expected = run(model), run(ref)
    assert res.status == expected.status == 0
    assert len(expected.t_events[0]) >= 1
    assert res.t_events[0].shape == expected.t_events[0].shape
    assert np.all(np.abs(res.t_events[0] - expected.t_events[0]) <= RTOL * np.abs(expected.t_events[0]))
    assert_close(res.y_events[0], expected.y_events[0], np.max(np.abs(expected.y), axis=0))


def test_rk45_event_location_parity_lif(nb):
    """NL-05 dense-output location of the LIF spike condition; compiled ``events`` vs NumPy."""
    ref, p = reference(LIF, {})
    model = nb.compile_numba(LIF)

    def run(m):
        g = lambda t, y: m.events(t, y, p)[1]  # noqa: E731
        g.direction = 1
        return RK45().solve(lambda t, y: m.rhs(t, y, p), (0.0, 40.0), m.initial_state(p),
                            rtol=1e-10, atol=1e-12, events=[g])

    res, expected = run(model), run(ref)
    assert_same_run(res, expected)
    assert len(res.t_events[0]) == len(expected.t_events[0]) == 1
    assert abs(res.t_events[0][0] - expected.t_events[0][0]) <= RTOL * expected.t_events[0][0]
    assert abs(res.t_events[0][0] - 20.0 * math.log(4.0)) <= 1e-7
    assert_close(res.y_events[0], expected.y_events[0])


# ---- population loop --------------------------------------------------------------------------


def lif_population(model, n):
    """``n`` LIF neurons with RI from 14 to 30 mV (RI < theta = 15 never fires), staggered v."""
    P = np.stack([model.parameters(RI=ri) for ri in np.linspace(14.0, 30.0, n)])
    Y0 = np.stack([model.initial_state(p) for p in P])
    Y0[:, 0] += np.linspace(0.0, 10.0, n)
    return Y0, P


@pytest.mark.parametrize("method", METHODS)
def test_population_matches_independent_solves(nb, method):
    ref = compile_numpy(LIF)
    model = nb.compile_numba(LIF)
    Y0, P = lif_population(model, 6)
    Y, counts = model.run_population(method, (0.0, 100.0), Y0, P, dt=0.01)
    assert Y.shape == (6, 3) and Y.dtype == np.float64
    assert counts.shape == (6, 2) and np.issubdtype(counts.dtype, np.integer)
    for i in range(6):
        counted = np.zeros(2, dtype=np.int64)

        def hook(t, y, p=P[i]):
            counted[:] += ref.events(t, y, p) >= 0.0  # both LIF conditions are inclusive
            return ref.reset(y, p)

        expected = SOLVERS[method]().solve(lambda t, y, p=P[i]: ref.rhs(t, y, p), (0.0, 100.0),
                                           Y0[i], dt=0.01, event_hook=hook)
        assert_close(Y[i], expected.y[-1])
        assert np.array_equal(counts[i], counted)
    assert counts[0, 1] == 0 and counts[-1, 1] > 0  # RI = 14 < theta never fires; RI = 30 does


def test_population_counts_strict_conditions(nb):
    model = nb.compile_numba(THRESHOLDS)
    Y0 = np.array([[0.0, 0.0], [-4.0, 0.0]])
    P = np.empty((2, 0))
    Y, counts = model.run_population("euler", (0.0, 3.0), Y0, P, dt=0.5)
    # Step ends x = x0 + 0.5, ..., x0 + 3 (exact in binary); x > 1 does not hold at x = 1.
    assert np.array_equal(counts[0], [4, 3, 0, 0])  # x = 0.5 .. 3.0
    assert np.array_equal(counts[1], [0, 0, 5, 4])  # x = -3.5 .. -1.0; x < -1 fails at -1
    assert np.array_equal(Y[:, 0], [3.0, -1.0]) and np.array_equal(Y[:, 1], [2.0, 3.0])


def test_population_is_deterministic(nb):
    model = nb.compile_numba(LIF)
    Y0, P = lif_population(model, 5)
    a = model.run_population("rk4", (0.0, 80.0), Y0, P, dt=0.01)
    b = model.run_population("rk4", (0.0, 80.0), Y0.copy(), P.copy(), dt=0.01)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("shapes", [((3, 2), (3, 5)), ((3, 3), (2, 5)), ((3, 3), (3, 4)), ((3,), (3, 5))],
                         ids=["states", "rows", "params", "1d"])
def test_population_validation(nb, shapes):
    model = nb.compile_numba(LIF)
    with pytest.raises(ValueError):
        model.run_population("rk4", (0.0, 1.0), np.zeros(shapes[0]), np.ones(shapes[1]), dt=0.1)


# ---- caching ----------------------------------------------------------------------------------


def test_cache_shares_kernels_for_equal_models(nb):
    a = nb.compile_numba(LIF)
    b = nb.compile_numba("# same model, other text\n" + LIF.replace("tau = 20", "tau = 20.0"))
    assert a.kernels["rhs"] is b.kernels["rhs"]
    assert all(a.kernels[k] is b.kernels[k] for k in a.kernels)


def test_cache_distinguishes_models_and_can_be_bypassed(nb):
    a = nb.compile_numba(DECAY)
    assert nb.compile_numba(HARMONIC).kernels["rhs"] is not a.kernels["rhs"]
    fresh = nb.compile_numba(DECAY, cache=False)
    assert fresh.kernels["rhs"] is not a.kernels["rhs"]
    p = fresh.parameters()
    assert_same_run(fresh.solve("rk4", (0.0, 1.0), fresh.initial_state(p), p, dt=0.1),
                    a.solve("rk4", (0.0, 1.0), a.initial_state(p), p, dt=0.1))


# ---- NumPy fallback ---------------------------------------------------------------------------


def test_fallback_without_numba_uses_numpy(fallback):
    assert fallback.numba_available() is False
    model = fallback.compile_numba(LIF)
    assert model.backend == "numpy"
    assert not any(type(k).__module__.startswith("numba") for k in model.kernels.values())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", ["lif", "izhikevich", "thresholds", "hodgkin_huxley"])
def test_fallback_parity(fallback, method, name):
    _, source, overrides, t_span, dt = next(c for c in CASES if c[0] == name)
    ref, p = reference(source, overrides)
    model = fallback.compile_numba(source)
    y0 = model.initial_state(p)
    assert_same_run(model.solve(method, t_span, y0, p, dt=dt),
                    reference_run(ref, p, method, t_span, y0, dt))
    for y in sample_states(ref, p):
        assert_close(model.rhs(0.5, y, p), ref.rhs(0.5, y, p))
        assert_close(model.events(0.5, y, p), ref.events(0.5, y, p))
        assert_close(model.reset(y, p), ref.reset(y, p))


def test_fallback_population_and_validation(fallback):
    model = fallback.compile_numba(LIF)
    Y0, P = lif_population(model, 3)
    Y, counts = model.run_population("rk4", (0.0, 60.0), Y0, P, dt=0.01)
    for i in range(3):
        res = model.solve("rk4", (0.0, 60.0), Y0[i], P[i], dt=0.01)
        assert_close(Y[i], res.y[-1])
    assert counts.shape == (3, 2)
    with pytest.raises(ValueError):
        model.solve("rk4", (0.0, 1.0), Y0[0], P[0], dt=0.0)
    with pytest.raises(ValueError):
        model.run_population("rk4", (0.0, 1.0), Y0[:, :2], P, dt=0.1)


@needs_numba
def test_numba_backend_restored_after_fallback_tests(nb):
    assert nb.numba_available() is True and nb.compile_numba(DECAY).backend == "numba"


@pytest.mark.skipif(HAS_NUMBA, reason="checks a real environment without numba")
def test_real_absence_falls_back(nb):
    model = nb.compile_numba(LIF)
    assert nb.numba_available() is False and model.backend == "numpy"
    ref, p = reference(LIF, {})
    y0 = model.initial_state(p)
    assert_same_run(model.solve("rk4", (0.0, 100.0), y0, p, dt=0.01),
                    reference_run(ref, p, "rk4", (0.0, 100.0), y0, 0.01))


# ---- benchmark harness (a smoke run, not a timing gate) -------------------------------------


def test_benchmark_script_smoke(tmp_path):
    assert BENCHMARK.is_file(), f"missing {BENCHMARK.relative_to(ROOT)}"
    out = tmp_path / "lif.md"
    proc = subprocess.run(
        [sys.executable, str(BENCHMARK), "--n", "20", "--t-end", "5", "--dt", "0.1",
         "--repeats", "1", "--numpy-n", "2", "--output", str(out)],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    text = out.read_text(encoding="utf-8")
    for key in ("N = 20", "dt = 0.1 ms", "backend", "warmup", "command", "numpy", "python"):
        assert key in text, key
