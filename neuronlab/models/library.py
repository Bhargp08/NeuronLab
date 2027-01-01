"""The model library: ``.neuron`` sources shipped with the package, and their presets.

Parameter values live in ``neuronlab.models.params`` (Issue #26, the source of truth). The
``.neuron`` files repeat the defaults they need so that they stay self-contained, and the tests
check that every repeated value equals the one in ``params``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from . import params

_DIR = Path(__file__).resolve().parent

#: Library name -> ``.neuron`` file.
FILES: Dict[str, str] = {
    "lif": "lif.neuron",
    "izhikevich": "izhikevich.neuron",
    "hh": "hh.neuron",
    "fhn": "fhn.neuron",
}

#: Izhikevich (2003) Fig. 2 presets, read from ``params.IZHIKEVICH_2003``; run with ``I = 10``.
IZHIKEVICH_PRESETS: Dict[str, str] = {
    "RS": "regular_spiking",
    "IB": "intrinsically_bursting",
    "CH": "chattering",
    "FS": "fast_spiking",
}

#: Spike-detection level on ``v`` (upward crossing) for each model's ``name``. LIF uses its
#: ``v_th`` parameter instead; HH and FHN have no reset, so 0 marks one excursion.
SPIKE_THRESHOLD: Dict[str, float] = {"Izhikevich": 30.0, "HodgkinHuxley": 0.0, "FitzHughNagumo": 0.0}


def available() -> Tuple[str, ...]:
    return tuple(FILES)


def path(name: str) -> Path:
    """Location of the ``.neuron`` file of library model ``name``."""
    if name not in FILES:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(FILES)}")
    return _DIR / FILES[name]


def source(name: str) -> str:
    return path(name).read_text(encoding="utf-8")


def load(name: str, backend: str = "numpy"):
    """Compile library model ``name`` with the ``"numpy"`` or ``"numba"`` backend."""
    from ..codegen import compile_numba, compile_numpy

    compilers = {"numpy": compile_numpy, "numba": compile_numba}
    if backend not in compilers:
        raise ValueError(f"backend must be one of {sorted(compilers)}, got {backend!r}")
    return compilers[backend](source(name))


def izhikevich_preset(name: str) -> Dict[str, float]:
    """Parameter overrides ``{a, b, c, d}`` for preset ``"RS"``, ``"IB"``, ``"CH"`` or ``"FS"``."""
    if name not in IZHIKEVICH_PRESETS:
        raise KeyError(f"unknown Izhikevich preset {name!r}; available: {', '.join(IZHIKEVICH_PRESETS)}")
    return dict(params.IZHIKEVICH_2003[IZHIKEVICH_PRESETS[name]])
