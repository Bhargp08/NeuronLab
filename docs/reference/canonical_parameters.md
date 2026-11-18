# Canonical neuron-model parameters and Allen trace retrieval

**Source:** Party issue #26 (closed), which cites the primary papers and author
scripts linked below. This file records it as repository reference. It is not a
normative math spec: `docs/math_spec.md` (NL-FHN-1.1) remains the FHN authority.
Every preset must be stored together with its equations, units, initial state
and stimulus; parameter values alone do not determine firing behaviour.

**Verification status:** only the Hodgkin–Huxley initial gates and the 30-spike
demonstration were re-run for NL-01 (see §1). Everything else is transcribed
from issue #26 and has **not** been re-checked against the primary sources here.
Items marked **UNRESOLVED** need an owner or architect decision.

## 1. Hodgkin–Huxley (1952), 6.3 °C, rest ≈ −65 mV

Source: [Hodgkin & Huxley, 1952, Table 3](https://cenl.ucsd.edu/CompNeuro/Readings/week3/Hodgkin-Huxley%2BQuatitative-description-membrane-current-nerve%2BJPhysio%2B1952.pdf), transformed to the shifted-voltage convention.

| Parameter | Value |
|---|---:|
| C_m | 1 µF/cm² |
| ḡ_Na / ḡ_K / g_L | 120 / 36 / 0.3 mS/cm² |
| E_Na / E_K / E_L | +50 / −77 / −54.387 mV |

```text
C_m dV/dt = I_ext - gNa m^3 h (V-E_Na) - gK n^4 (V-E_K) - gL (V-E_L)
dx/dt = alpha_x(V)(1-x) - beta_x(V) x        (V in mV, t in ms, rates in 1/ms)

alpha_m = 0.1(V+40)/(1-exp(-(V+40)/10))   beta_m = 4 exp(-(V+65)/18)
alpha_h = 0.07 exp(-(V+65)/20)            beta_h = 1/(1+exp(-(V+35)/10))
alpha_n = 0.01(V+55)/(1-exp(-(V+55)/10))  beta_n = 0.125 exp(-(V+65)/80)
```

Removable singularities: `alpha_m(-40) = 1`, `alpha_n(-55) = 0.1`.
Initial state: `V = -65`, `x = alpha_x/(alpha_x+beta_x)`, giving
`m = 0.0529325, h = 0.596121, n = 0.317677`.

Tonic-spiking **demonstration** (a demo choice, not a 1952 preset):
`I_ext = 10 µA/cm²` for `10 <= t < 450 ms`, else 0; RK4, dt = 0.01 ms, 500 ms.

> Re-run for NL-01 with an independent stdlib RK4 script: initial gates match to
> the digits above, and the demonstration produces **30 spikes**
> (upward crossings of 0 mV, re-armed below −20 mV).

HH 1952 has **no** canonical bursting or adaptation parameter sets. Do not
label any such preset "HH 1952"; label extensions separately.

## 2. Izhikevich

Equations: `dv/dt = 0.04 v² + 5v + 140 - u + I`, `du/dt = a(bv - u)`;
if `v >= 30`: `v ← c`, `u ← u + d`. Time in ms, `v` in mV, `I` is the model's
scaled input (no pA conversion).

**2003 cell-type presets** ([Izhikevich 2003](https://www.izhikevich.org/publications/spikes.pdf), eqs. 1–3, Fig. 2, DC step `I = 10`):

| Behaviour | a | b | c | d |
|---|---:|---:|---:|---:|
| Regular spiking | 0.02 | 0.20 | −65 | 8 |
| Intrinsically bursting | 0.02 | 0.20 | −55 | 4 |
| Chattering | 0.02 | 0.20 | −50 | 2 |
| Fast spiking | 0.10 | 0.20 | −65 | 2 |

**2004 named-behaviour presets** (author's [`figure1.m`](https://www.izhikevich.org/publications/figure1.m), panels A, C, F):

| Behaviour | a | b | c | d | Step I | Step after | End |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tonic spiking | 0.02 | 0.20 | −65 | 6 | 14 | 10 ms | 100 ms |
| Tonic bursting | 0.02 | 0.20 | −50 | 2 | 15 | 22 ms | 220 ms |
| Spike-frequency adaptation | 0.01 | 0.20 | −65 | 8 | 30 | 8.5 ms | 85 ms |

Initial state `v = -70`, `u = b·v = -14`, `I = 0` before the step. The script
uses dt = 0.25 ms, updates `v` first, then `u` **using the updated `v`**, then
tests `v > 30` and resets. Preserve this order to reproduce the plots.
Provenance: the model is from 2003; the named tonic/bursting/adaptation
examples are from the 2004 paper and code.

## 3. FitzHugh–Nagumo

- **Modern normalised form** (matches `docs/math_spec.md` §3.1):
  `dv/dt = v - v³/3 - w + I`, `dw/dt = ε(v + a - b w)`, `a = 0.7, b = 0.8,
  ε = 0.08 (τ = 12.5)`, oscillatory example `I = 0.5`. Dimensionless.
  Source: [published example, eq. 32](https://vandewouw.dc.tue.nl/Automatica2025_Thomas.pdf).
- **FitzHugh 1961 historical form**: `dx/dt = c(y + x - x³/3 + z)`,
  `dy/dt = -(x - a + b y)/c`, `a = 0.7, b = 0.8, c = 3`, `z = 0` at rest
  ([FitzHugh 1961, eqs. 1–2, Fig. 1](https://jxshix.people.wm.edu/2009-harbin-course/classic/FitzHugh-1961.pdf)).
  The modern `ε = 0.08` preset is **not** an exact transcription of it.

**UNRESOLVED:** whether the historical 1961 form is to be implemented at all.
The modern form is the only one with a normative NeuronLab spec.

## 4. Allen patch-clamp traces (three current-clamp sweeps, one cell)

"Three" is interpreted as three Long Square sweeps from one cell. Specimen
**464212183** (Allen's tutorial cell) reported spiking Long Square sweeps
**29, 30, 31** with **9, 19, 27 spikes** when queried for issue #26.

Procedure ([Allen tutorial](https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html), [CellTypesCache](https://allensdk.readthedocs.io/en/latest/allensdk.core.cell_types_cache.html)):

1. `python -m pip install allensdk` (compatible Python environment).
2. `CellTypesCache(manifest_file=..., base_uri="https://api.brain-map.org")`,
   `get_ephys_sweeps(464212183)`.
3. Keep `stimulus_name == "Long Square"` sweeps with `num_spikes > 0`; take the
   three lowest sweep numbers.
4. `get_ephys_data(464212183)` downloads the whole-cell NWB file.
5. For each sweep, `get_sweep(n)`; keep stimulus (A), response (V), sampling
   rate (Hz) and provenance. Convert to pA / mV on export. Slice to
   `index_range` (end-inclusive); this drops the test pulse but does **not**
   isolate the current step.

REST fallback: GET `https://api.brain-map.org/api/v2/data/query.json` with
`criteria=model::EphysSweep,rma::criteria,[specimen_id$eq464212183],rma::options[num_rows$eq'all']`;
resolve the NWB via `Specimen → ephys_result → well_known_files` filtered to
`NWBDownload` and GET its `download_link`.

**UNRESOLVED / not executed:** the NWB file has not been downloaded and the full
export script has not been run (neither for issue #26 nor NL-01). The
`allensdk` dependency, the export script and where trace data lives in the
repository (size, licence/attribution) need a decision before Phase A.
