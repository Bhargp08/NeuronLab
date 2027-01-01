"""NL-08: smoke test and log-log order checks for ``scripts/plot_convergence.py``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = REPO_ROOT / "scripts" / "plot_convergence.py"


def _load_plot_module():
    spec = importlib.util.spec_from_file_location("plot_convergence", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plot_convergence_smoke_headless(tmp_path):
    """Plotting script runs with Agg and writes both PNGs."""
    env = {**dict(__import__("os").environ), "MPLBACKEND": "Agg"}
    subprocess.run(
        [sys.executable, str(_SCRIPT), str(tmp_path)],
        cwd=REPO_ROOT,
        check=True,
        env=env,
    )
    assert (tmp_path / "convergence_expdecay.png").is_file()
    assert (tmp_path / "convergence_harmonic.png").stat().st_size > 500
    assert (tmp_path / "convergence_harmonic.png").is_file()


def test_plot_convergence_loglog_slopes():
    """Fitted slopes match first-order Euler and fourth-order RK4 on the shared h grid."""
    plot = _load_plot_module()
    assert np.allclose(plot.HS, np.array([0.1, 0.05, 0.025, 0.0125]))

    h, e_e, e_r, _ = plot.expdecay_dataset()
    assert h.shape == e_e.shape == e_r.shape == (4,)
    assert plot.loglog_slope(h, e_e) == pytest.approx(1.0, abs=0.1)
    assert plot.loglog_slope(h, e_r) == pytest.approx(4.0, abs=0.2)
    assert e_r[0] > 1e-10

    h, e_e, e_r, _ = plot.harmonic_dataset()
    assert plot.loglog_slope(h, e_e) == pytest.approx(1.0, abs=0.1)
    assert plot.loglog_slope(h, e_r) == pytest.approx(4.0, abs=0.2)
    assert e_r[0] > 1e-10