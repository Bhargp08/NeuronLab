"""NL-09 red suite: the shipped ``.neuron`` files, their parameters and the ``simulate`` helper contract."""

import importlib

import numpy as np
import pytest

from neuronlab.codegen import compile_numba, compile_numpy
from neuronlab.lang import parse
from neuronlab.models import params
from neuronlab.models.fhn_math import FHNParams, equilibria
from neuronlab.solvers import RK4, RK45, Euler

NAMES = ["lif", "izhikevich", "hh", "fhn"]


class _Models:
    """``neuronlab.models``, imported on first use so a missing module fails each test body."""

    def __getattr__(self, name):
        return getattr(importlib.import_module("neuronlab.models"), name)


models = _Models()


def defaults(model):
    p = model.parameters()
    return dict(zip(model.parameter_names, p))


# ---- the files ---------------------------------------------------------------------------------


def test_available_lists_the_four_models():
    assert set(models.available()) == set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_every_file_parses_and_compiles_on_both_backends(name):
    text = models.source(name)
    assert parse(text).name
    assert "I" in compile_numpy(text).parameter_names
    assert "I" in compile_numba(text).parameter_names


def test_unknown_model_name_is_a_key_error():
    with pytest.raises(KeyError):
        models.source("nope")
    with pytest.raises(KeyError):
        models.izhikevich_preset("XX")
    with pytest.raises(ValueError):
        models.load("lif", backend="cuda")


# ---- parameters: params.py is the source of truth -------------------------------------------------


def test_hh_file_defaults_equal_params_py():
    d = defaults(models.load("hh"))
    for key in ("C_m", "g_Na", "g_K", "g_L", "E_Na", "E_K", "E_L"):
        assert d[key] == params.HODGKIN_HUXLEY_1952[key], key


def test_hh_initial_gates_are_the_resting_values_at_minus_65_mv():
    model = models.load("hh")
    y0 = dict(zip(model.state_names, model.initial_state(model.parameters())))
    v = params.HODGKIN_HUXLEY_1952["V_rest"]
    alpha = {
        "m": 0.1 * (v + 40) / (1 - np.exp(-(v + 40) / 10)), "h": 0.07 * np.exp(-(v + 65) / 20),
        "n": 0.01 * (v + 55) / (1 - np.exp(-(v + 55) / 10)),
    }
    beta = {"m": 4 * np.exp(-(v + 65) / 18), "h": 1 / (1 + np.exp(-(v + 35) / 10)), "n": 0.125 * np.exp(-(v + 65) / 80)}
    assert y0["v"] == v
    for gate in "mhn":
        assert y0[gate] == pytest.approx(alpha[gate] / (alpha[gate] + beta[gate]), abs=1e-7)


def test_izhikevich_file_defaults_are_the_rs_preset():
    d = defaults(models.load("izhikevich"))
    rs = params.IZHIKEVICH_2003["regular_spiking"]
    assert {k: d[k] for k in "abcd"} == rs


def test_izhikevich_presets_come_from_params_py():
    for key, name in models.library.IZHIKEVICH_PRESETS.items():
        assert models.izhikevich_preset(key) == {k: params.IZHIKEVICH_2003[name][k] for k in "abcd"}


def test_izhikevich_recovery_starts_at_b_times_v():
    model = models.load("izhikevich")
    for key in ("RS", "IB", "CH", "FS"):
        preset = models.izhikevich_preset(key)
        p = model.parameters(**preset)
        v0, u0 = model.initial_state(p)
        assert (v0, u0) == (-65.0, preset["b"] * -65.0)


def test_fhn_file_defaults_equal_params_py_and_start_at_the_i0_equilibrium():
    model = models.load("fhn")
    d = defaults(model)
    for key in ("a", "b", "epsilon"):
        assert d[key] == params.FITZHUGH_NAGUMO_MODERN[key]
    v_star, w_star = equilibria(FHNParams.DEFAULT, 0.0)[0]
    assert model.initial_state(model.parameters()) == pytest.approx([v_star, w_star], abs=1e-6)


def test_lif_file_defaults():
    d = defaults(models.load("lif"))
    assert (d["tau"], d["E_L"], d["v_th"], d["t_ref"], d["R"]) == (20.0, -65.0, -50.0, 2.0, 1.0)


# ---- protocols ------------------------------------------------------------------------------------


def test_step_current_is_left_closed_and_reports_its_breakpoints():
    s = models.StepCurrent(10.0, t_on=5.0, t_off=15.0, baseline=1.0)
    assert [s(t) for t in (0.0, 4.999, 5.0, 14.999, 15.0, 99.0)] == [1.0, 1.0, 10.0, 10.0, 1.0, 1.0]
    assert s.breakpoints == (5.0, 15.0)
    assert models.StepCurrent(3.0).breakpoints == (0.0,)
    assert models.constant(2.5)(123.0) == 2.5


def test_staircase_levels_and_breakpoints():
    s = models.Staircase((1.0, 2.0, 3.0), duration=10.0, t_on=5.0)
    assert [s(t) for t in (0.0, 5.0, 14.9, 15.0, 25.0, 35.0)] == [0.0, 1.0, 1.0, 2.0, 3.0, 0.0]
    assert s.breakpoints == (5.0, 15.0, 25.0, 35.0)


@pytest.mark.parametrize("make", [
    lambda: models.StepCurrent(1.0, t_on=5.0, t_off=5.0), lambda: models.StepCurrent(float("nan")),
    lambda: models.Staircase((), 1.0), lambda: models.Staircase((1.0,), 0.0), lambda: models.Staircase((float("inf"),), 1.0),
])
def test_invalid_protocols_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_staircase_gives_increasing_rates():
    sim = models.simulate("lif", models.Staircase((20.0, 30.0, 50.0), duration=100.0), 300.0, "rk4", dt=0.01)
    counts = [np.sum((sim.spike_times >= a) & (sim.spike_times < a + 100.0)) for a in (0.0, 100.0, 200.0)]
    assert counts[0] < counts[1] < counts[2]


# ---- simulate ---------------------------------------------------------------------------------------


def test_simulation_shapes_and_names():
    sim = models.simulate("hh", 0.0, 10.0, "rk4", dt=0.05)
    assert sim.model == "HodgkinHuxley" and sim.solver == "RK4"
    assert sim.state_names == ("v", "m", "h", "n")
    assert sim.t[0] == 0.0 and sim.t[-1] == pytest.approx(10.0)
    assert sim.y.shape == (sim.t.size, 4)
    assert np.array_equal(sim.v, sim.trace("v"))
    with pytest.raises(KeyError):
        sim.trace("x")


def test_none_keeps_the_model_default_current_and_a_number_is_constant():
    a = models.simulate("izhikevich", None, 100.0, "rk4", dt=0.05)  # file default I = 10
    b = models.simulate("izhikevich", 10.0, 100.0, "rk4", dt=0.05)
    c = models.simulate("izhikevich", lambda t: 10.0, 100.0, "rk4", dt=0.05)
    assert np.array_equal(a.y, b.y)
    assert np.allclose(a.spike_times, c.spike_times, atol=1e-9)


def test_a_plain_callable_current_is_evaluated_along_the_run():
    ramp = models.simulate("izhikevich", lambda t: 0.1 * t, 200.0, "rk4", dt=0.05)
    assert ramp.spike_times.size > 0
    assert ramp.spike_times[0] > 40.0  # needs a few units of current first


def test_accepts_compiled_models_and_solver_instances_and_agrees_across_backends():
    base = models.simulate("izhikevich", 10.0, 100.0, RK4(), dt=0.05)
    numba = models.simulate(models.load("izhikevich", "numba"), 10.0, 100.0, RK4(), dt=0.05)
    assert np.allclose(base.y, numba.y, atol=1e-9)
    assert np.allclose(base.spike_times, numba.spike_times, atol=1e-9)
    assert models.simulate("izhikevich", 10.0, 50.0, Euler(), dt=0.05).solver == "Euler"
    assert models.simulate("izhikevich", 10.0, 50.0, RK45()).solver == "RK45"


def test_params_override_the_file_defaults():
    slow = models.simulate("lif", 30.0, 200.0, "rk4", dt=0.05, params={"tau": 40.0})
    fast = models.simulate("lif", 30.0, 200.0, "rk4", dt=0.05)
    assert slow.spike_times.size < fast.spike_times.size
    with pytest.raises(ValueError):
        models.simulate("lif", 30.0, 10.0, "rk4", params={"nope": 1.0})


def test_lif_threshold_follows_the_v_th_parameter():
    sim = models.simulate("lif", 30.0, 100.0, "rk4", dt=0.05, params={"v_th": -55.0, "E_L": -65.0})
    assert sim.spike_threshold == -55.0


def test_euler_and_rk4_agree_at_small_dt_on_a_smooth_model():
    a = models.simulate("hh", models.StepCurrent(10.0, t_on=10.0), 60.0, "euler", dt=0.001)
    b = models.simulate("hh", models.StepCurrent(10.0, t_on=10.0), 60.0, "rk4", dt=0.01)
    assert len(a.spike_times) == len(b.spike_times)
    assert np.max(np.abs(a.spike_times - b.spike_times)) < 0.2


def test_rk45_records_the_pre_and_post_reset_rows_at_each_spike():
    sim = models.simulate("izhikevich", 10.0, 100.0, "rk45")
    jumps = np.nonzero(np.diff(sim.t) == 0.0)[0]
    assert jumps.size >= 2
    for i in jumps:
        assert sim.v[i] == pytest.approx(30.0, abs=1e-4) and sim.v[i + 1] == -65.0


def test_rk45_step_input_is_split_at_the_breakpoints():
    sim = models.simulate("izhikevich", models.StepCurrent(10.0, t_on=20.0, t_off=80.0), 120.0, "rk45")
    assert sim.spike_times.min() > 20.0
    assert sim.spike_times.max() < 80.0 + 1e-9
    assert 20.0 in sim.t and 80.0 in sim.t


@pytest.mark.parametrize("bad", [
    dict(T=0.0), dict(T=float("inf")), dict(solver="rk7"), dict(solver=object()),
    dict(spike_variable="zz"), dict(I=float("nan")), dict(spike_threshold=float("inf")),
])
def test_invalid_arguments_are_rejected(bad):
    kwargs = dict(I=1.0, T=10.0, solver="rk4") | bad
    with pytest.raises((ValueError, TypeError)):
        models.simulate("izhikevich", **kwargs)


def test_a_model_without_a_current_parameter_cannot_be_driven():
    decay = compile_numpy("model Decay\nparameter k = 1\nstate y = 1\ndy/dt = -k*y\n")
    with pytest.raises(ValueError):
        models.simulate(decay, 1.0, 10.0)
    with pytest.raises(ValueError):  # and it has no known spike threshold
        models.simulate(decay, None, 10.0, spike_variable="y")


def test_unknown_model_without_threshold_needs_one():
    decay = compile_numpy("model Decay\nparameter I = 0\nstate v = 0\ndv/dt = I - v\n")
    with pytest.raises(ValueError):
        models.simulate(decay, 1.0, 10.0)
    sim = models.simulate(decay, 2.0, 10.0, spike_threshold=1.0, dt=0.01)  # v rises through 1
    assert sim.spike_times.size == 1 and sim.spike_times[0] == pytest.approx(np.log(2.0), abs=1e-3)


# ---- analysis ---------------------------------------------------------------------------------------


def test_isi_clusters_default_gap_ratio_is_5():
    """Measured sorted-ISI gap ratios: RS 2.04 (one cluster), IB 7.8 and CH 9.7 (two); 5 separates them."""
    import inspect

    assert inspect.signature(models.isi_clusters).parameters["gap_ratio"].default == 5.0


def test_isis_and_clusters():
    assert models.isis([1.0]).size == 0
    assert models.isis([0.0, 2.0, 5.0]).tolist() == [2.0, 3.0]
    assert models.isi_clusters([]) == []
    assert len(models.isi_clusters([5.0, 5.1, 4.9, 5.0])) == 1
    two = models.isi_clusters([2.0, 40.0, 2.2, 1.9, 41.0])
    assert [c.size for c in two] == [3, 2]
    with pytest.raises(ValueError):
        models.isi_clusters([1.0], gap_ratio=1.0)
    with pytest.raises(ValueError):
        models.isi_clusters([0.0, 1.0])


def test_amplitude_of_the_tail():
    x = np.concatenate([np.linspace(0.0, 10.0, 50), np.full(50, 3.0)])
    assert models.amplitude(x, 0.5) == 0.0
    assert models.amplitude(x, 1.0) == 10.0
    with pytest.raises(ValueError):
        models.amplitude(x, 0.0)


def test_lif_spike_resets_to_e_l_not_to_a_separate_potential():
    sim = models.simulate("lif", 50.0, 40.0, "rk4", dt=0.01, params={"E_L": -70.0})
    t_spike = sim.spike_times[0]
    window = (sim.t > t_spike + 0.1) & (sim.t < t_spike + 1.9)
    assert np.all(sim.v[window] == -70.0)
