# NeuronLab

A Python monorepo for computational neuroscience models and the services that
expose them.

## Layout

```
apps/api/                 FastAPI backend (package: neuronlab_api)
  src/neuronlab_api/      application code
  tests/                  pytest suite
neuronlab/lang/           .neuron model description language (Lark grammar, AST, parser)
neuronlab/codegen/        NumPy code generation from the .neuron AST (rhs, events, reset),
                          and optional Numba kernels + Euler/RK4 loops (NumPy fallback)
benchmarks/               LIF population benchmark (not a CI gate) and recorded results
examples/                 example .neuron models
tests/                    language tests
docs/math_spec.md         FitzHugh-Nagumo model spec (normative)
docs/reference/canonical_parameters.md  HH / Izhikevich / FHN presets and Allen retrieval (from issue #26)
pyproject.toml            uv workspace root, shared dev deps, pytest config
.github/workflows/ci.yml  CI on Python 3.10
```

The repository is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/):
the root `pyproject.toml` owns the dev tooling and `apps/*` are installable
members. Add a service by creating `apps/<name>/pyproject.toml`; it is picked up
automatically.

## Requirements

- Python 3.10+ (`.python-version` pins 3.10, matching CI)
- [uv](https://docs.astral.sh/uv/)

## Quickstart

```bash
uv sync --all-packages

# run the API
uv run --all-packages uvicorn neuronlab_api.main:app --reload
# -> http://127.0.0.1:8000/health, /docs
```

`--all-packages` is required: plain `uv sync` installs only the workspace root's
dependencies, not the `apps/*` members.

## Tests

```bash
uv run --all-packages pytest
```

`pytest` is configured in the root `pyproject.toml` with
`testpaths = ["apps", "tests"]`: the API suite (including a check of
`GET /health`) and the `.neuron` language tests.

## Model spec

[`docs/math_spec.md`](docs/math_spec.md) defines the FitzHugh-Nagumo equations,
phase-plane analysis, numerical contract and the reference values the API must
reproduce.

## CI

`.github/workflows/ci.yml` runs on every push to `main` and on pull requests:
it installs uv with CPython 3.10, runs `uv sync --frozen --all-packages` and then
`pytest`. The lockfile (`uv.lock`) is committed, so CI never re-resolves.

## Tests, slow marker and coverage

`pytest` runs with coverage (`--cov`, branch) and deselects tests marked `slow`.
Run them with `uv run --all-packages pytest -m slow`, or everything with
`-m 'slow or not slow'`. Markers are strict: register new ones in `pyproject.toml`.
