"""Fetch three Long Square current-clamp sweeps of one Allen cell (Party issue #26).

Requires `allensdk` (not a project dependency; install it separately) and network
access. Never run from tests or CI. Not executed during NL-01.

Usage: python scripts/allen_fetch.py [OUTPUT_DIR]   (default: allen_three_traces)
Each sweep is saved as <specimen>_sweep_<n>.npz (time_s, voltage_mV, current_pA,
sampling_rate_Hz, ...) plus selected_sweeps.json. Source: AllenSDK
CellTypesCache.get_ephys_sweeps / get_ephys_data (NWB), per issue #26.
"""

import json
import sys
from pathlib import Path

import numpy as np
from allensdk.core.cell_types_cache import CellTypesCache

from neuronlab.models.params import ALLEN


def main(out_dir="allen_three_traces"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ctc = CellTypesCache(
        manifest_file=str(out / "manifest.json"),
        base_uri=ALLEN["base_uri"],
    )
    specimen_id = ALLEN["specimen_id"]

    sweeps = ctc.get_ephys_sweeps(specimen_id)
    selected = sorted(
        [
            s for s in sweeps
            if s["stimulus_name"] == ALLEN["stimulus_name"]
            and (s.get("num_spikes") or 0) > 0
        ],
        key=lambda s: s["sweep_number"],
    )[:3]

    if len(selected) != 3:
        raise RuntimeError("Fewer than three qualifying sweeps")

    data = ctc.get_ephys_data(specimen_id)

    for metadata in selected:
        number = metadata["sweep_number"]
        sweep = data.get_sweep(number)

        first, last = map(int, sweep["index_range"])
        valid = slice(first, last + 1)  # Last index is inclusive.
        rate = float(sweep["sampling_rate"])
        indices = np.arange(first, last + 1)

        np.savez_compressed(
            out / f"{specimen_id}_sweep_{number}.npz",
            specimen_id=specimen_id,
            sweep_number=number,
            sample_index=indices,
            time_s=indices / rate,  # Relative to sweep start.
            voltage_mV=np.asarray(sweep["response"])[valid] * 1e3,
            current_pA=np.asarray(sweep["stimulus"])[valid] * 1e12,
            sampling_rate_Hz=rate,
        )

    (out / "selected_sweeps.json").write_text(
        json.dumps(selected, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(*sys.argv[1:2])
