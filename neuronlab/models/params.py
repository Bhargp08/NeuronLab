"""Canonical neuron-model parameter presets (data only; no logic).

Source: Party issue #26, transcribed in docs/reference/canonical_parameters.md,
which also lists the primary sources and the unresolved decisions. Every preset
must be read together with its equations, units, initial state and stimulus.

- Hodgkin & Huxley (1952), J. Physiol. 117:500-544, Table 3, shifted so rest is
  about -65 mV; 6.3 degC. V in mV, t in ms, currents in uA/cm^2.
- Izhikevich (2003), IEEE Trans. Neural Netw. 14:1569-1572, Fig. 2 (DC step I = 10).
- Izhikevich (2004), IEEE Trans. Neural Netw. 15:1063-1070, named behaviours from
  the author's figure1.m (panels A, C, F): dt = 0.25 ms, v updated first, then u
  with the updated v, then the v > 30 test and reset.
- FitzHugh-Nagumo, modern normalised form (dimensionless), and FitzHugh (1961)
  historical form (Biophys. J. 1:445-466, eqs. 1-2, Fig. 1).
- Allen Cell Types Database specimen from Allen's official tutorial.
"""

HODGKIN_HUXLEY_1952 = {
    "C_m": 1.0,  # uF/cm^2
    "g_Na": 120.0,  # mS/cm^2
    "g_K": 36.0,  # mS/cm^2
    "g_L": 0.3,  # mS/cm^2
    "E_Na": 50.0,  # mV
    "E_K": -77.0,  # mV
    "E_L": -54.387,  # mV
    "V_rest": -65.0,  # mV
    "temperature_C": 6.3,
    # Demonstration stimulus (not a 1952 preset): 30 spikes over 500 ms with RK4, dt = 0.01 ms.
    "demo_I_ext": 10.0,  # uA/cm^2
    "demo_step_start_ms": 10.0,
    "demo_step_end_ms": 450.0,
    "demo_t_end_ms": 500.0,
}

IZHIKEVICH_2003 = {
    "regular_spiking": {"a": 0.02, "b": 0.20, "c": -65.0, "d": 8.0},
    "intrinsically_bursting": {"a": 0.02, "b": 0.20, "c": -55.0, "d": 4.0},
    "chattering": {"a": 0.02, "b": 0.20, "c": -50.0, "d": 2.0},
    "fast_spiking": {"a": 0.10, "b": 0.20, "c": -65.0, "d": 2.0},
}
IZHIKEVICH_2003_STEP_I = 10.0

_IZH_2004_COMMON = {"b": 0.20, "v0": -70.0, "u0": -14.0, "dt_ms": 0.25}

IZHIKEVICH_2004 = {
    "tonic_spiking": {
        **_IZH_2004_COMMON,
        "a": 0.02, "c": -65.0, "d": 6.0,
        "I": 14.0, "step_start_ms": 10.0, "t_end_ms": 100.0,
    },
    "tonic_bursting": {
        **_IZH_2004_COMMON,
        "a": 0.02, "c": -50.0, "d": 2.0,
        "I": 15.0, "step_start_ms": 22.0, "t_end_ms": 220.0,
    },
    "spike_frequency_adaptation": {
        **_IZH_2004_COMMON,
        "a": 0.01, "c": -65.0, "d": 8.0,
        "I": 30.0, "step_start_ms": 8.5, "t_end_ms": 85.0,
    },
}

# dv/dt = v - v^3/3 - w + I ; dw/dt = epsilon (v + a - b w); dimensionless (tau = 1/epsilon = 12.5).
FITZHUGH_NAGUMO_MODERN = {"a": 0.7, "b": 0.8, "epsilon": 0.08, "I": 0.5}

# dx/dt = c (y + x - x^3/3 + z) ; dy/dt = -(x - a + b y)/c ; z = 0 at rest.
# Not an exact transcription of the modern epsilon = 0.08 preset.
FITZHUGH_NAGUMO_1961 = {"a": 0.7, "b": 0.8, "c": 3.0, "z": 0.0}

# Three Long Square sweeps with spikes, one cell (issue #26 reported 9, 19, 27 spikes).
ALLEN = {
    "specimen_id": 464212183,
    "sweep_numbers": (29, 30, 31),
    "stimulus_name": "Long Square",
    "base_uri": "https://api.brain-map.org",
}
