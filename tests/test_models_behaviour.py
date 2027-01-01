"""NL-09 red suite: the model library reproduces the textbook firing patterns end to end.

Every test runs a ``.neuron`` model from ``neuronlab.models`` (compiled by the NL-06 codegen)
through ``neuronlab.models.simulate``. Until ``neuronlab.models.simulate`` exists each test fails
on its first import.

Exact rheobase and firing frequency are not asserted for HH (Issue #26 does not fix them).
"""

import importlib
import math

import numpy as np
import pytest

from neuronlab.models.fhn_math import HOPF_DEFAULT, FHNParams, eigenvalues, equilibria

I_H = 0.331281  # NL-02 lower Hopf current of the default (a, b, epsilon)
DT = 0.01


class _Models:
    """``neuronlab.models``, imported on first use so a missing module fails each test body."""

    def __getattr__(self, name):
        return getattr(importlib.import_module("neuronlab.models"), name)


m = _Models()

# ---- Izhikevich (2003) ---------------------------------------------------------------------


def test_izhikevich_rs_fires_tonically_with_adaptation():
    """RS at I = 10: tonic spiking whose interspike intervals lengthen (last ISI > first ISI)."""
    sim = m.simulate("izhikevich", m.StepCurrent(10.0, t_on=10.0), 300.0, "rk4", dt=DT,
                   params=m.izhikevich_preset("RS"))
    intervals = m.isis(sim.spike_times)
    assert len(sim.spike_times) >= 5
    assert intervals[-1] > intervals[0]
    assert np.all(np.diff(sim.spike_times) > 0)
    assert len(m.isi_clusters(intervals, gap_ratio=5.0)) == 1  # regular, not bursting


def test_izhikevich_rs_is_silent_before_the_step():
    sim = m.simulate("izhikevich", m.StepCurrent(10.0, t_on=50.0), 200.0, "rk4", dt=DT)
    assert sim.spike_times.size > 0 and sim.spike_times[0] > 50.0


def test_izhikevich_ch_fires_in_bursts():
    """CH at I = 10: an ISI histogram with at least two clusters (short within-burst, long between)."""
    sim = m.simulate("izhikevich", m.StepCurrent(10.0, t_on=10.0), 300.0, "rk4", dt=DT,
                   params=m.izhikevich_preset("CH"))
    clusters = m.isi_clusters(m.isis(sim.spike_times), gap_ratio=5.0)
    assert len(clusters) >= 2
    assert clusters[-1].min() > 5.0 * clusters[0].max()  # well separated
    assert len(sim.spike_times) >= 10


def test_izhikevich_ib_bursts_then_fires_tonically():
    sim = m.simulate("izhikevich", m.StepCurrent(10.0, t_on=10.0), 300.0, "rk4", dt=DT,
                   params=m.izhikevich_preset("IB"))
    intervals = m.isis(sim.spike_times)
    assert len(m.isi_clusters(intervals, gap_ratio=5.0)) >= 2
    assert np.ptp(intervals[-3:]) < 0.05 * intervals[-1]  # settles to regular spiking


def test_izhikevich_presets_match_the_2003_values_in_params():
    """params.py is the source of truth; it must agree with Izhikevich (2003), Fig. 2 (a = 0.02, b = 0.2)."""
    assert m.izhikevich_preset("RS") == {"a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0}
    assert m.izhikevich_preset("IB") == {"a": 0.02, "b": 0.2, "c": -55.0, "d": 4.0}
    assert m.izhikevich_preset("CH") == {"a": 0.02, "b": 0.2, "c": -50.0, "d": 2.0}
    assert m.izhikevich_preset("FS") == {"a": 0.1, "b": 0.2, "c": -65.0, "d": 2.0}


# ---- Hodgkin-Huxley ---------------------------------------------------------------------------


def test_hh_is_silent_at_zero_current_for_100_ms():
    sim = m.simulate("hh", 0.0, 100.0, "rk4", dt=DT)
    assert sim.spike_times.size == 0
    assert np.all(np.abs(sim.v + 65.0) < 1.0)  # stays at rest


def test_hh_spikes_repetitively_at_10_uA_per_cm2():
    sim = m.simulate("hh", m.StepCurrent(10.0, t_on=10.0), 100.0, "rk4", dt=DT)
    assert len(sim.spike_times) >= 4
    assert sim.v.max() > 0.0
    assert sim.spike_times[0] > 10.0


def test_hh_spike_peak_and_reset_stay_physiological():
    sim = m.simulate("hh", m.StepCurrent(10.0, t_on=10.0), 100.0, "rk4", dt=DT)
    assert sim.v.max() < 60.0  # below E_Na + margin
    assert sim.v.min() > -90.0  # above E_K - margin
    for gate in ("m", "h", "n"):
        g = sim.trace(gate)
        assert g.min() >= 0.0 and g.max() <= 1.0


# ---- FitzHugh-Nagumo ---------------------------------------------------------------------------


def test_fhn_hopf_constant_is_the_nl02_value():
    assert HOPF_DEFAULT[0].I == pytest.approx(I_H, abs=1e-6)


def test_fhn_settles_to_a_stable_fixed_point_below_the_hopf_current():
    current = I_H - 0.05
    sim = m.simulate("fhn", current, 800.0, "rk4", dt=0.05)
    v_star, w_star = equilibria(FHNParams.DEFAULT, current)[0]
    assert all(z.real < 0.0 for z in eigenvalues(FHNParams.DEFAULT, v_star))
    assert sim.y[-1] == pytest.approx([v_star, w_star], abs=1e-6)
    assert m.amplitude(sim.v, 0.25) < 1e-6


def test_fhn_has_a_limit_cycle_above_the_hopf_current():
    current = I_H + 0.05
    sim = m.simulate("fhn", current, 400.0, "rk4", dt=0.05)
    v_star = equilibria(FHNParams.DEFAULT, current)[0][0]
    assert any(z.real > 0.0 for z in eigenvalues(FHNParams.DEFAULT, v_star))
    assert m.amplitude(sim.v, 0.5) > 1.0
    periods = m.isis(sim.spike_times)[-3:]
    assert np.ptp(periods) < 1e-3 * periods.mean()  # periodic


# ---- LIF ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("current", [20.0, 30.0, 50.0])  # R*I in mV, with R = 1 MOhm
def test_lif_interspike_interval_matches_the_analytic_rate(current):
    """ISI = tau*ln(RI/(RI - theta)) + t_ref, theta = v_th - E_L = 15 mV; tolerance 1 dt."""
    tau, theta, t_ref = 20.0, 15.0, 2.0
    isi = tau * math.log(current / (current - theta)) + t_ref
    sim = m.simulate("lif", m.StepCurrent(current), 300.0, "rk4", dt=DT)
    measured = m.isis(sim.spike_times)
    assert len(measured) >= 6
    assert np.all(np.abs(measured - isi) <= DT)
    assert abs(1000.0 / measured.mean() - 1000.0 / isi) <= 1000.0 * DT / isi**2 * 1.01  # rate within 1 dt of ISI


def test_lif_is_silent_below_rheobase():
    sim = m.simulate("lif", m.StepCurrent(14.0), 300.0, "rk4", dt=DT)  # R*I = 14 mV < theta = 15 mV
    assert sim.spike_times.size == 0
    assert sim.v.max() < -50.0


def test_lif_refractory_period_clamps_the_membrane():
    sim = m.simulate("lif", m.StepCurrent(50.0), 60.0, "rk4", dt=DT)
    for t_spike in sim.spike_times[:-1]:
        window = (sim.t > t_spike + 0.1) & (sim.t < t_spike + 1.9)
        assert np.all(sim.v[window] == -65.0)


# ---- RK4 vs RK45 ---------------------------------------------------------------------------------

CASES = {
    "lif": ("lif", lambda: m.StepCurrent(30.0), 150.0, None),
    "izhikevich-RS": ("izhikevich", lambda: m.StepCurrent(10.0, t_on=10.0), 200.0, "RS"),
    "izhikevich-IB": ("izhikevich", lambda: m.StepCurrent(10.0, t_on=10.0), 200.0, "IB"),
    "izhikevich-CH": ("izhikevich", lambda: m.StepCurrent(10.0, t_on=10.0), 200.0, "CH"),
    "hh": ("hh", lambda: m.StepCurrent(10.0, t_on=10.0), 100.0, None),
    "fhn": ("fhn", lambda: m.StepCurrent(I_H + 0.05), 200.0, None),
}


@pytest.mark.parametrize("case", CASES)
def test_rk4_and_rk45_agree_on_spike_times_within_0_05_ms(case):
    name, make_current, T, preset = CASES[case]
    current = make_current()
    params = m.izhikevich_preset(preset) if preset else None
    fixed = m.simulate(name, current, T, "rk4", dt=0.01, params=params)
    adaptive = m.simulate(name, current, T, "rk45", rtol=1e-8, params=params)
    assert len(fixed.spike_times) >= 3
    assert len(adaptive.spike_times) == len(fixed.spike_times)
    assert np.max(np.abs(adaptive.spike_times - fixed.spike_times)) <= 0.05
