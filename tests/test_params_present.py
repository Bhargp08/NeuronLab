"""NL-01 red suite: the Issue #26 parameter dictionaries exist and carry the listed keys.

Values are deliberately not judged here (see docs/reference/canonical_parameters.md).
"""

import pytest

from neuronlab.models import params

DICTS = {
    "HODGKIN_HUXLEY_1952": {"C_m", "g_Na", "g_K", "g_L", "E_Na", "E_K", "E_L", "V_rest", "temperature_C"},
    "IZHIKEVICH_2003": {"regular_spiking", "intrinsically_bursting", "chattering", "fast_spiking"},
    "IZHIKEVICH_2004": {"tonic_spiking", "tonic_bursting", "spike_frequency_adaptation"},
    "FITZHUGH_NAGUMO_MODERN": {"a", "b", "epsilon", "I"},
    "FITZHUGH_NAGUMO_1961": {"a", "b", "c", "z"},
    "ALLEN": {"specimen_id", "sweep_numbers"},
}
IZH_KEYS = {"a", "b", "c", "d"}
IZH_2004_KEYS = IZH_KEYS | {"I", "step_start_ms", "t_end_ms"}


@pytest.mark.parametrize("name,keys", DICTS.items())
def test_dict_exists_with_keys(name, keys):
    d = getattr(params, name)
    assert isinstance(d, dict)
    assert keys <= set(d)


def test_izhikevich_2003_presets_have_abcd():
    for preset in params.IZHIKEVICH_2003.values():
        assert IZH_KEYS <= set(preset)


def test_izhikevich_2004_presets_have_step_protocol():
    for preset in params.IZHIKEVICH_2004.values():
        assert IZH_2004_KEYS <= set(preset)
        assert {"v0", "u0"} <= set(preset)


def test_allen_has_three_sweeps_of_one_specimen():
    assert len(params.ALLEN["sweep_numbers"]) == 3
