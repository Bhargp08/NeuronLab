"""NL-06 red tests: NumPy code generation from the .neuron AST.

Provisional contract (see PR description; reviewers may change it before implementation):

``neuronlab.codegen.compile_numpy(source_or_model)`` accepts .neuron source text or a parsed
``neuronlab.lang.Model`` and returns a compiled model with

* ``state_names`` / ``parameter_names``: tuples in source declaration order (``y`` and ``p``
  index order). Equations may appear in any order; ``rhs`` follows ``state_names``.
* ``parameters(**overrides) -> ndarray``: float64 parameter vector (defaults, then overrides);
  an unknown override name raises ``ValueError``.
* ``initial_state(p) -> ndarray``: state initial values, which may use parameters and earlier
  states (``state u = b * v``).
* ``rhs(t, y, p) -> ndarray``: pure; returns a new float64 array, never mutates ``y`` or ``p``.
* ``events(t, y, p) -> ndarray``: one value per ``on`` statement in source order,
  ``g = lhs - rhs`` for ``>``/``>=`` and ``g = rhs - lhs`` for ``<``/``<=``, so the condition
  holds iff ``g > 0`` (strict) or ``g >= 0`` (non-strict). Usable as RK45 event functions.
* ``reset(y, p) -> ndarray``: pure, level-triggered. Every condition is evaluated on the input
  state first; the assignments of the events that hold are then applied in source order, each
  seeing the values written before it. Nothing holds -> an equal copy.
* ``CodegenError(ValueError)`` for undefined symbols (names, functions, derivative or assignment
  targets) and duplicate definitions, with ``.line`` (1-based source line) and ``line <n>`` in
  the message, whenever compiled from source text.

Spike-time semantics, kept distinct on purpose:
* Fixed step (Euler/RK4 + ``event_hook=lambda t, y: model.reset(y, p)``): events are checked at
  step ends only, so a spike is recorded at the first grid time with ``v >= threshold``
  (grid-snapped, always 0..dt late).
* RK45 (NL-05): ``events`` values located by dense-output interpolation; non-terminal, no reset.

LIF oracle (tau = 20 ms, R*I = 20 mV, threshold 15 mV above rest, reset to rest, t_ref = 2 ms):
  ISI = tau*ln(RI/(RI - theta)) + t_ref = 20*ln 4 + 2 = 29.7258872 ms (33.64 Hz).
  RK4, dt = 0.01, grid-snapped: 2.00 ms refractory + ceil(27.7259/0.01)*0.01 = 27.73 ms free
  run, so every ISI is 29.73 ms; |29.73 - 29.7259| = 0.0041 <= dt.

Until ``neuronlab.codegen`` exists every codegen test fails with
``ModuleNotFoundError: No module named 'neuronlab.codegen'`` (raised on first use inside each
test body, so collection and all other tests are unaffected). Tests named ``test_reference_*``
check the oracles with hand-written right-hand sides and pass today.
"""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest

from neuronlab.lang import parse
from neuronlab.solvers import RK4, RK45, Euler

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


class _Codegen:
    """``neuronlab.codegen``, imported on first use so a missing module fails each test body."""

    def __getattr__(self, name):
        return getattr(importlib.import_module("neuronlab.codegen"), name)


@pytest.fixture
def codegen():
    return _Codegen()


# ---- models ---------------------------------------------------------------------------------

DECAY = """\
model Decay
parameter k = 1
state y = 1
dy/dt = -k*y
"""

HARMONIC = """\
model Harmonic
state x = 1
state v = 0
dx/dt = v
dv/dt = -x
"""

# LIF with an absolute refractory period, without any grammar change: g gates the membrane
# equation (1 = free, 0 = clamped at rest) and tr is the time since the last spike. The release
# event comes first so that, in a step where both hold, the spike's g = 0 is written last.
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

TAU, E_L, RI, V_TH, T_REF, DT = 20.0, -65.0, 20.0, -50.0, 2.0, 0.01
THETA = V_TH - E_L  # 15 mV above rest
FREE_RUN = TAU * math.log(RI / (RI - THETA))  # 27.7258872 ms
ISI_ANALYTIC = FREE_RUN + T_REF  # 29.7258872 ms
T_END = 250.0  # 8 spikes, 7 intervals


def decay_rhs(t, y):
    return -y


def harmonic_rhs(t, y):
    return np.array([y[1], -y[0]])


def lif_rhs(t, y):
    v, g, tr = y
    return np.array([g * (-(v - E_L) + RI) / TAU, 0.0, 1.0])


def lif_reset(y):
    y = y.copy()
    if y[2] >= T_REF:
        y[1] = 1.0
    if y[0] >= V_TH:
        y[0], y[1], y[2] = E_L, 0.0, 0.0
    return y


def run_lif(rhs, reset):
    """RK4 at dt = 0.01 with a reset hook; returns the grid-snapped spike times."""
    spikes = []

    def hook(t, y):
        new = reset(y)
        if new[0] != y[0]:
            spikes.append(t)
        return new

    RK4().solve(rhs, (0.0, T_END), np.array([E_L, 1.0, T_REF]), dt=DT, event_hook=hook)
    return np.array(spikes)


def compiled(codegen, source, **overrides):
    model = codegen.compile_numpy(source)
    p = model.parameters(**overrides)
    return model, p, (lambda t, y: model.rhs(t, y, p))


# ---- reference oracles (pass today) ----------------------------------------------------------


def test_reference_lif_analytic_isi():
    """tau*ln(RI/(RI - theta)) + t_ref = 20*ln 4 + 2 = 29.726 ms, rate 33.64 Hz."""
    assert ISI_ANALYTIC == pytest.approx(29.7258872224, abs=1e-9)
    assert 1000.0 / ISI_ANALYTIC == pytest.approx(33.64, abs=5e-3)


def test_reference_lif_grid_snapped_isi():
    """Hand-written RHS + reset: spikes on the dt grid, every ISI 29.73 ms, error <= dt."""
    spikes = run_lif(lif_rhs, lif_reset)
    assert len(spikes) >= 6  # at least 5 intervals
    assert np.allclose(spikes / DT, np.round(spikes / DT), rtol=0, atol=1e-6)
    assert 0.0 <= spikes[0] - FREE_RUN < DT
    isi = np.diff(spikes)
    assert np.allclose(isi, 29.73, rtol=0, atol=1e-9)
    assert abs(isi.mean() - ISI_ANALYTIC) <= DT


def test_reference_lif_interpolated_crossing():
    """RK45 dense-output event location of the free-run crossing: within 1e-7 of tau*ln 4."""
    g = lambda t, y: y[0] - V_TH  # noqa: E731
    g.direction = 1
    res = RK45().solve(lif_rhs, (0.0, 40.0), np.array([E_L, 1.0, T_REF]),
                       rtol=1e-10, atol=1e-12, events=[g])
    assert len(res.t_events[0]) == 1
    assert abs(res.t_events[0][0] - FREE_RUN) <= 1e-7


# ---- parity with hand-written right-hand sides (tol 1e-12) ----------------------------------

SOLVES = [
    pytest.param(Euler, {"dt": 0.1}, id="euler-0.1"),
    pytest.param(RK4, {"dt": 0.1}, id="rk4-0.1"),
    pytest.param(RK4, {"dt": 0.01}, id="rk4-0.01"),
    pytest.param(RK45, {"rtol": 1e-8, "atol": 1e-10}, id="rk45"),
]


def assert_same(a, b):
    assert a.t.shape == b.t.shape and a.y.shape == b.y.shape
    assert np.max(np.abs(a.t - b.t)) <= 1e-12
    assert np.max(np.abs(a.y - b.y)) <= 1e-12
    assert a.nfev == b.nfev and a.status == b.status == 0


@pytest.mark.parametrize("solver, options", SOLVES)
def test_decay_parity_with_handwritten_rhs(codegen, solver, options):
    model, p, f = compiled(codegen, DECAY)
    y0 = model.initial_state(p)
    assert np.array_equal(y0, [1.0])
    assert_same(solver().solve(f, (0.0, 1.0), y0, **options),
                solver().solve(decay_rhs, (0.0, 1.0), np.array([1.0]), **options))


def test_decay_rk4_matches_nl03_value(codegen):
    """NL-03: RK4 at h = 0.1 gives y(1) = 0.3678797744."""
    model, p, f = compiled(codegen, DECAY)
    res = RK4().solve(f, (0.0, 1.0), model.initial_state(p), dt=0.1)
    assert res.y[-1, 0] == pytest.approx(0.3678797744, abs=1e-10)


def test_compile_accepts_parsed_model(codegen):
    model = codegen.compile_numpy(parse(DECAY))
    p = model.parameters()
    res = RK4().solve(lambda t, y: model.rhs(t, y, p), (0.0, 1.0), model.initial_state(p), dt=0.1)
    ref = RK4().solve(decay_rhs, (0.0, 1.0), np.array([1.0]), dt=0.1)
    assert_same(res, ref)


@pytest.mark.parametrize("solver, options", SOLVES)
def test_harmonic_parity_with_handwritten_rhs(codegen, solver, options):
    model, p, f = compiled(codegen, HARMONIC)
    y0 = model.initial_state(p)
    assert model.state_names == ("x", "v")
    assert np.array_equal(y0, [1.0, 0.0])
    span = (0.0, 2 * math.pi)
    assert_same(solver().solve(f, span, y0, **options),
                solver().solve(harmonic_rhs, span, np.array([1.0, 0.0]), **options))


# ---- examples: rhs agrees with hand-written formulas ----------------------------------------


def izhikevich_ref(y, a, b, c, d, I):
    v, u = y
    return np.array([0.04 * v**2 + 5 * v + 140 - u + I, a * (b * v - u)])


def fhn_ref(y, a, b, epsilon, I):
    v, w = y
    return np.array([v - v**3 / 3 - w + I, epsilon * (v + a - b * w)])


def hh_ref(y, C_m, g_Na, g_K, g_L, E_Na, E_K, E_L, I):
    v, m, h, n = y
    exp = math.exp
    return np.array([
        (I - g_Na * m**3 * h * (v - E_Na) - g_K * n**4 * (v - E_K) - g_L * (v - E_L)) / C_m,
        0.1 * (v + 40) / (1 - exp(-(v + 40) / 10)) * (1 - m) - 4 * exp(-(v + 65) / 18) * m,
        0.07 * exp(-(v + 65) / 20) * (1 - h) - h / (1 + exp(-(v + 35) / 10)),
        0.01 * (v + 55) / (1 - exp(-(v + 55) / 10)) * (1 - n) - 0.125 * exp(-(v + 65) / 80) * n,
    ])


@pytest.mark.parametrize("name, ref, states, y", [
    ("izhikevich", izhikevich_ref, ("v", "u"), [-60.0, -12.0]),
    ("fitzhugh_nagumo", fhn_ref, ("v", "w"), [0.3, -0.4]),
    ("hodgkin_huxley", hh_ref, ("v", "m", "h", "n"), [-58.0, 0.08, 0.55, 0.35]),
])
def test_example_rhs_matches_handwritten(codegen, name, ref, states, y):
    model = codegen.compile_numpy((EXAMPLES / f"{name}.neuron").read_text(encoding="utf-8"))
    assert model.state_names == states
    p = model.parameters()
    kw = dict(zip(model.parameter_names, p))
    y = np.array(y)
    np.testing.assert_allclose(model.rhs(0.0, y, p), ref(y, **kw), rtol=1e-12, atol=1e-12)


# ---- parameter binding and state ordering ---------------------------------------------------


def test_parameter_and_state_order_and_defaults(codegen):
    model = codegen.compile_numpy((EXAMPLES / "izhikevich.neuron").read_text(encoding="utf-8"))
    assert model.parameter_names == ("a", "b", "c", "d", "I")
    assert model.state_names == ("v", "u")
    p = model.parameters()
    assert p.dtype == np.float64
    assert np.array_equal(p, [0.02, 0.2, -65.0, 8.0, 10.0])
    assert np.array_equal(model.initial_state(p), [-65.0, -13.0])  # state u = b * v


def test_parameter_overrides(codegen):
    model = codegen.compile_numpy((EXAMPLES / "izhikevich.neuron").read_text(encoding="utf-8"))
    p = model.parameters(I=0, b=0.25)
    assert np.array_equal(p, [0.02, 0.25, -65.0, 8.0, 0.0])
    assert np.array_equal(model.initial_state(p), [-65.0, -16.25])
    y = np.array([-65.0, -16.25])
    expected = 0.04 * 65.0**2 - 5 * 65.0 + 140 + 16.25 + 0.0
    assert model.rhs(0.0, y, p)[0] == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError):
        model.parameters(not_a_parameter=1.0)


def test_rhs_follows_state_order_not_equation_order(codegen):
    model, p, f = compiled(codegen, """\
model Order
parameter r = 2
state b = 3
state a = 5
da/dt = r*a
db/dt = -b
""")
    assert model.state_names == ("b", "a") and model.parameter_names == ("r",)
    assert np.array_equal(f(0.0, np.array([3.0, 5.0])), [-3.0, 10.0])


def test_rhs_is_pure(codegen):
    model, p, f = compiled(codegen, HARMONIC)
    y = np.array([0.5, -0.25])
    y_copy, p_copy = y.copy(), p.copy()
    out1, out2 = f(0.0, y), f(0.0, y)
    assert out1 is not y and out1.dtype == np.float64 and out1.shape == (2,)
    assert np.array_equal(out1, out2) and np.array_equal(out1, [-0.25, -0.5])
    assert np.array_equal(y, y_copy) and np.array_equal(p, p_copy)


# ---- events and reset -----------------------------------------------------------------------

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


def test_events_sign_convention(codegen):
    model, p, _ = compiled(codegen, THRESHOLDS)
    g = model.events(0.0, np.array([1.5, 0.0]), p)
    assert g.dtype == np.float64
    assert np.array_equal(g, [0.5, -0.5, -2.5, -3.5])
    assert np.array_equal(model.events(0.0, np.array([-2.0, 0.0]), p), [-3.0, -4.0, 1.0, 0.0])


def test_reset_applies_izhikevich_event(codegen):
    model = codegen.compile_numpy((EXAMPLES / "izhikevich.neuron").read_text(encoding="utf-8"))
    p = model.parameters()
    y = np.array([31.0, -13.0])
    out = model.reset(y, p)
    assert np.array_equal(out, [-65.0, -5.0])  # v = c; u = u + d
    assert np.array_equal(y, [31.0, -13.0])  # input untouched
    below = np.array([29.0, -13.0])
    out = model.reset(below, p)
    assert out is not below and np.array_equal(out, below)


def test_reset_inclusive_vs_strict(codegen):
    model, p, _ = compiled(codegen, THRESHOLDS)
    assert model.reset(np.array([1.0, 0.0]), p)[1] == 0.0  # x > 1 does not hold at x = 1
    assert model.reset(np.array([2.0, 0.0]), p)[1] == 2.0  # both hold; later write wins
    assert model.reset(np.array([-2.0, 0.0]), p)[1] == 4.0


def test_reset_detects_on_input_state_then_assigns_sequentially(codegen):
    model, p, _ = compiled(codegen, """\
model Order
state x = 0
state z = 0
dx/dt = 1
dz/dt = 0
on x >= 1: x = 0; z = x + 5
on x >= 1: z = z + 10
""")
    # Both conditions hold on the input (x = 1); z = x + 5 sees the new x = 0.
    assert np.array_equal(model.reset(np.array([1.0, 0.0]), p), [0.0, 15.0])


# ---- LIF with refractory period: grid-snapped vs interpolated spike times -------------------


def lif_codegen_spikes(codegen):
    model, p, f = compiled(codegen, LIF)
    assert model.state_names == ("v", "g", "tr")
    assert np.array_equal(model.initial_state(p), [E_L, 1.0, T_REF])
    return run_lif(f, lambda y: model.reset(y, p))


def test_lif_mean_isi_rk4_within_dt(codegen):
    """Mean ISI over >= 5 intervals within dt (inclusive) of 29.726 ms, RK4 at dt = 0.01."""
    spikes = lif_codegen_spikes(codegen)
    assert len(spikes) >= 6
    isi = np.diff(spikes)
    assert abs(isi.mean() - ISI_ANALYTIC) <= DT
    assert np.all(isi >= T_REF)


def test_lif_spikes_are_grid_snapped_and_match_handwritten(codegen):
    spikes = lif_codegen_spikes(codegen)
    ref = run_lif(lif_rhs, lif_reset)
    assert spikes.shape == ref.shape and np.max(np.abs(spikes - ref)) <= 1e-9
    assert np.allclose(spikes / DT, np.round(spikes / DT), rtol=0, atol=1e-6)
    assert 0.0 <= spikes[0] - FREE_RUN < DT  # first spike recorded 0..dt late


def test_lif_rk45_interpolated_crossing(codegen):
    """NL-05 location of the codegen spike condition: within 1e-7 of tau*ln 4, not on the grid."""
    model, p, f = compiled(codegen, LIF)
    i = 1  # second on-statement: v >= v_th
    g = lambda t, y: model.events(t, y, p)[i]  # noqa: E731
    g.direction = 1
    res = RK45().solve(f, (0.0, 40.0), model.initial_state(p), rtol=1e-10, atol=1e-12, events=[g])
    assert len(res.t_events[0]) == 1
    t_spike = res.t_events[0][0]
    assert abs(t_spike - FREE_RUN) <= 1e-7
    snapped = lif_codegen_spikes(codegen)[0]
    assert snapped - t_spike == pytest.approx(27.73 - FREE_RUN, abs=1e-6)  # 0.0041 ms


# ---- undefined symbols: CodegenError with the source line ----------------------------------

BASE = """\
model Bad
# comment line
parameter a = 1

state v = 0
dv/dt = -a*v
"""  # lines 1..6; each case appends its bad statement on line 7


@pytest.mark.parametrize("statement, symbol", [
    ("dw/dt = -w", "w"),  # derivative of an undeclared state
    ("on v > a: v = 0; q = 1", "q"),  # assignment to an undeclared state
    ("on v > missing_th: v = 0", "missing_th"),  # name in a condition
    ("on v > a: v = missing_reset", "missing_reset"),  # name in an assignment value
    ("state w = missing_init", "missing_init"),  # name in an initial value
    ("parameter b = missing_param", "missing_param"),  # name in a parameter value
    ("on v > a: v = no_such_fn(v)", "no_such_fn"),  # unknown function
], ids=["derivative", "target", "condition", "reset", "initial", "parameter", "function"])
def test_undefined_symbol_reports_line(codegen, statement, symbol):
    with pytest.raises(codegen.CodegenError) as info:
        codegen.compile_numpy(BASE + statement + "\n")
    err = info.value
    assert isinstance(err, ValueError)
    assert err.line == 7
    assert "line 7" in str(err) and symbol in str(err)


def test_undefined_name_in_equation_reports_its_line(codegen):
    source = "model Bad\n\nstate v = 0\n\n\n# five\ndv/dt = -missing_k*v\nstate u = 1\ndu/dt = -u\n"
    with pytest.raises(codegen.CodegenError) as info:
        codegen.compile_numpy(source)
    assert info.value.line == 7 and "line 7" in str(info.value) and "missing_k" in str(info.value)


@pytest.mark.parametrize("statement", [
    "state v = 1",  # state declared twice
    "parameter v = 1",  # name is both a state and a parameter
    "dv/dt = v",  # second equation for v
], ids=["state", "state-parameter", "equation"])
def test_duplicate_definition_reports_line(codegen, statement):
    with pytest.raises(codegen.CodegenError) as info:
        codegen.compile_numpy(BASE + statement + "\n")
    assert info.value.line == 7 and "line 7" in str(info.value)
