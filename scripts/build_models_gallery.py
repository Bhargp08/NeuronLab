"""NL-09: build ``notebooks/models_gallery.ipynb`` and execute it in-process (headless Agg).

The notebook is generated, not hand-edited: the cells below are the source, and each code cell's
stdout and figures are stored as outputs, so the gallery shows every model's traces without a
Jupyter kernel. Usage: python scripts/build_models_gallery.py [OUTPUT.ipynb]
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "notebooks" / "models_gallery.ipynb"

CELLS = [
    ("markdown", """\
# NeuronLab model gallery (NL-09)

Each model below is a `.neuron` file in `neuronlab/models/`, compiled by the NL-06 codegen and run
with `neuronlab.models.simulate`. Parameters come from `neuronlab/models/params.py` (Issue #26).
Spike times are upward crossings of a threshold on `v`, located by interpolation. For Euler and RK4
the spike reset is back-dated to the crossing inside the step (the crossing is found by linear
interpolation and the rest of the step is integrated from the reset state), unlike the step-end reset
of Izhikevich's original code; RK45 locates the crossing with its event detection."""),
    ("code", """\
import numpy as np
import matplotlib.pyplot as plt
from neuronlab import models
from neuronlab.models import StepCurrent, isi_clusters, isis, izhikevich_preset, simulate
from neuronlab.models.fhn_math import HOPF_DEFAULT

plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
print("models:", ", ".join(models.available()))"""),
    ("markdown", """\
## LIF with a refractory period

`tau = 20 ms`, `R = 1 MOhm`, threshold 15 mV above rest, `t_ref = 2 ms`. The interspike interval is
`tau*ln(RI/(RI - theta)) + t_ref`; the table compares it with the simulation (RK4, dt = 0.01 ms)."""),
    ("code", """\
fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
print("RI (mV)  analytic ISI (ms)  simulated ISI (ms)")
for ax, current in zip(axes, (20.0, 30.0, 50.0)):
    sim = simulate("lif", StepCurrent(current), 100.0, "rk4", dt=0.01)
    analytic = 20.0 * np.log(current / (current - 15.0)) + 2.0
    print(f"{current:7.0f}  {analytic:17.4f}  {isis(sim.spike_times).mean():18.4f}")
    ax.plot(sim.t, sim.v, lw=1)
    ax.set(title=f"R*I = {current:.0f} mV", xlabel="t (ms)")
axes[0].set_ylabel("v (mV)")
fig.tight_layout()"""),
    ("markdown", """\
## Izhikevich (2003) presets

RS, IB and CH under a 10-unit step from t = 10 ms. RS lengthens its intervals (adaptation); CH fires
bursts, so its interval histogram has two clusters. Spikes are drawn at 30 mV (the reset threshold)."""),
    ("code", """\
fig, axes = plt.subplots(3, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [3, 1]})
for (name, label), (ax, hist) in zip((("RS", "regular spiking"), ("IB", "intrinsically bursting"), ("CH", "chattering")), axes):
    sim = simulate("izhikevich", StepCurrent(10.0, t_on=10.0), 300.0, "rk4", dt=0.01, params=izhikevich_preset(name))
    ax.plot(sim.t, sim.v, lw=0.8)
    ax.vlines(sim.spike_times, 30, 35, color="C3", lw=0.8)
    ax.set(title=f"{name}: {label}", ylabel="v (mV)")
    intervals = isis(sim.spike_times)
    hist.hist(intervals, bins=np.logspace(0, 2, 24))
    hist.set(xscale="log", xlabel="ISI (ms)", title=f"{len(isi_clusters(intervals))} ISI cluster(s)")
    print(f"{name}: {len(sim.spike_times)} spikes, first ISI {intervals[0]:.1f} ms, last ISI {intervals[-1]:.1f} ms")
axes[-1][0].set_xlabel("t (ms)")
fig.tight_layout()"""),
    ("markdown", """\
## Hodgkin-Huxley

Silent at `I = 0`; a 10 uA/cm^2 step from t = 10 ms gives repetitive spiking with peaks above 0 mV."""),
    ("code", """\
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
rest = simulate("hh", 0.0, 100.0, "rk4", dt=0.01)
sim = simulate("hh", StepCurrent(10.0, t_on=10.0), 100.0, "rk4", dt=0.01)
axes[0].plot(rest.t, rest.v, label="I = 0")
axes[0].plot(sim.t, sim.v, label="I = 10 from 10 ms")
axes[0].set(ylabel="v (mV)"); axes[0].legend(frameon=False)
for gate in "mhn":
    axes[1].plot(sim.t, sim.trace(gate), label=gate)
axes[1].set(xlabel="t (ms)", ylabel="gate"); axes[1].legend(frameon=False, ncol=3)
fig.tight_layout()
print(f"I = 0: {rest.spike_times.size} spikes; I = 10: {sim.spike_times.size} spikes, peak v = {sim.v.max():.1f} mV")"""),
    ("markdown", """\
## FitzHugh-Nagumo

Below the lower Hopf current `I_H = 0.331281` the rest point is stable; above it the orbit is a limit
cycle (dimensionless time)."""),
    ("code", """\
I_H = HOPF_DEFAULT[0].I
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for current, label in ((I_H - 0.05, "I_H - 0.05"), (I_H + 0.05, "I_H + 0.05")):
    sim = simulate("fhn", current, 400.0, "rk4", dt=0.05)
    axes[0].plot(sim.t, sim.v, label=label, lw=1)
    axes[1].plot(sim.v, sim.trace("w"), label=label, lw=1)
axes[0].set(xlabel="t", ylabel="v"); axes[0].legend(frameon=False)
axes[1].set(xlabel="v", ylabel="w", title="phase plane")
fig.tight_layout()
print(f"I_H = {I_H:.6f}")"""),
    ("markdown", """\
## Solver agreement

RK4 at dt = 0.01 ms against RK45 at rtol = 1e-8 (spike resets are located as events). The largest
spike-time difference per model; the NL-09 tests require at most 0.05 ms."""),
    ("code", """\
cases = {
    "LIF": ("lif", StepCurrent(30.0), 150.0, None),
    "Izhikevich RS": ("izhikevich", StepCurrent(10.0, t_on=10.0), 200.0, "RS"),
    "Izhikevich IB": ("izhikevich", StepCurrent(10.0, t_on=10.0), 200.0, "IB"),
    "Izhikevich CH": ("izhikevich", StepCurrent(10.0, t_on=10.0), 200.0, "CH"),
    "HH": ("hh", StepCurrent(10.0, t_on=10.0), 100.0, None),
    "FHN": ("fhn", StepCurrent(I_H + 0.05), 200.0, None),
}
print(f"{'model':15s} {'spikes':>6s} {'max |dt| (ms)':>14s}")
for label, (name, current, T, preset) in cases.items():
    params = izhikevich_preset(preset) if preset else None
    a = simulate(name, current, T, "rk4", dt=0.01, params=params)
    b = simulate(name, current, T, "rk45", rtol=1e-8, params=params)
    print(f"{label:15s} {len(a.spike_times):6d} {np.max(np.abs(a.spike_times - b.spike_times)):14.2e}")"""),
]


def _lines(text: str):
    return text.splitlines(keepends=True)


def build(out: Path) -> None:
    namespace: dict = {"__name__": "__gallery__"}
    cells, count = [], 0
    for kind, text in CELLS:
        if kind == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})
            continue
        count += 1
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exec(compile(text, f"<gallery cell {count}>", "exec"), namespace)
        outputs = []
        if stdout.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": _lines(stdout.getvalue())})
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format="png", dpi=100, metadata={"Software": None})
            outputs.append({
                "output_type": "display_data", "metadata": {},
                "data": {"image/png": base64.b64encode(buf.getvalue()).decode("ascii"), "text/plain": ["<Figure>"]},
            })
        plt.close("all")
        cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "source": _lines(text), "outputs": outputs})
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
