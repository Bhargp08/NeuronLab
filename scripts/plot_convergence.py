"""NL-08: log-log global error vs step size for Euler and RK4 (headless matplotlib Agg).

Writes ``convergence_expdecay.png`` (y' = -y at t = 1) and ``convergence_harmonic.png``
(harmonic oscillator at t = 2). Reference slopes 1 and 4 are drawn on each figure.

Usage: python scripts/plot_convergence.py [OUTPUT_DIR]   (default: docs/figures)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

from neuronlab.solvers import Euler, RK4

# Step sizes shared with ``tests/test_solvers_fixed_step.py`` (large enough to stay above roundoff).
HS = np.array([0.1, 0.05, 0.025, 0.0125], dtype=float)


def decay(_t: float, y: np.ndarray) -> np.ndarray:
    return -y


def oscillator(_t: float, y: np.ndarray) -> np.ndarray:
    return np.array([y[1], -y[0]], dtype=float)


def final_state(solver, f, span: Tuple[float, float], y0, dt: float) -> np.ndarray:
    return solver.solve(f, span, np.array(y0, dtype=float), dt=dt).y[-1]


def global_errors(
    solver,
    f,
    span: Tuple[float, float],
    y0,
    exact: np.ndarray,
    hs: np.ndarray = HS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Infinity norm of the final-state error at each nominal step size ``h``."""
    exact = np.atleast_1d(np.asarray(exact, dtype=float))
    errs = np.array(
        [
            float(np.max(np.abs(np.atleast_1d(final_state(solver, f, span, y0, h)) - exact)))
            for h in hs
        ],
        dtype=float,
    )
    return np.asarray(hs, dtype=float), errs


def loglog_slope(hs: np.ndarray, errs: np.ndarray) -> float:
    """Least-squares slope of log|err| vs log h."""
    return float(np.polyfit(np.log(hs), np.log(np.abs(errs)), 1)[0])


def expdecay_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Euler and RK4 errors for y' = -y, y(0) = 1, t_end = 1."""
    exact = np.array([math.exp(-1.0)])
    span = (0.0, 1.0)
    y0 = [1.0]
    h_e, e_e = global_errors(Euler(), decay, span, y0, exact)
    _h_r, e_r = global_errors(RK4(), decay, span, y0, exact)
    return h_e, e_e, e_r, e_r


def harmonic_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Euler and RK4 errors for x'' = -x at t = 2 (whole-state infinity norm)."""
    exact = np.array([math.cos(2.0), -math.sin(2.0)])
    span = (0.0, 2.0)
    y0 = [1.0, 0.0]
    h_e, e_e = global_errors(Euler(), oscillator, span, y0, exact)
    _h_r, e_r = global_errors(RK4(), oscillator, span, y0, exact)
    return h_e, e_e, e_r, e_r


def _reference_lines(
    ax,
    hs: np.ndarray,
    errs_euler: np.ndarray,
    *,
    label1: str = "slope 1",
    label4: str = "slope 4",
) -> None:
    h0, e0 = float(hs[0]), float(errs_euler[0])
    h_line = np.array([hs.min(), hs.max()], dtype=float)
    ax.loglog(h_line, e0 * (h_line / h0) ** 1, "k--", alpha=0.5, label=label1)
    ax.loglog(h_line, e0 * (h_line / h0) ** 4, "k:", alpha=0.5, label=label4)


def _plot_convergence(
    ax,
    hs: np.ndarray,
    errs_euler: np.ndarray,
    errs_rk4: np.ndarray,
    *,
    title: str,
    xlabel: str = "step size h",
    ylabel: str = "global error (L-inf)",
) -> None:
    ax.loglog(hs, errs_euler, linestyle="-", marker="o", label="Euler")
    ax.loglog(hs, errs_rk4, linestyle="-", marker="s", label="RK4")
    _reference_lines(ax, hs, errs_euler)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)


def write_figures(out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    h, e_e, _, e_r = expdecay_dataset()
    _plot_convergence(ax, h, e_e, e_r, title=r"$y' = -y$, global error at $t = 1$")
    fig.tight_layout()
    fig.savefig(out_dir / "convergence_expdecay.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    h, e_e, _, e_r = harmonic_dataset()
    _plot_convergence(
        ax,
        h,
        e_e,
        e_r,
        title=r"$x'' = -x$, global error at $t = 2$ ($\|x, v\|_\infty$)",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "convergence_harmonic.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="docs/figures",
        help="directory for PNG output (default: docs/figures)",
    )
    args = parser.parse_args(argv)
    write_figures(Path(args.output_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())