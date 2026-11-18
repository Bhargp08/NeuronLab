"""Regenerate ``rk45_baseline.json`` from the RK45 at the commit recorded in its provenance.

Run ONLY against the verified baseline (main ebea2c0, before any NL-05 production change):
    uv run --frozen --all-packages python tests/fixtures/generate_rk45_baseline.py > tests/fixtures/rk45_baseline.json
Floats are stored as ``float.hex`` strings so the comparison in the tests is exact. Problems are
defined in ``rk45_problems.py`` and shared with the tests.
"""

import json
import os
import subprocess
import sys

import numpy as np
import scipy

sys.path.insert(0, os.path.dirname(__file__))
from rk45_problems import CASES  # noqa: E402

from neuronlab.solvers import RK45  # noqa: E402


def main():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    out = {
        "provenance": {
            "generated_from_commit": sha,
            "generator": "tests/fixtures/generate_rk45_baseline.py",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": sys.version.split()[0],
            "note": "RK45 output at the baseline with no event/dense-output options; floats are float.hex",
        },
        "cases": {},
    }
    for name, (f, span, y0, opts) in CASES.items():
        calls = [0]

        def counted(t, y, f=f, calls=calls):
            calls[0] += 1
            return f(t, y)

        r = RK45().solve(counted, span, np.array(y0), **opts)
        assert calls[0] == r.nfev
        out["cases"][name] = {
            "t": [float(x).hex() for x in r.t],
            "y": [[float(x).hex() for x in row] for row in r.y],
            "nfev": r.nfev,
            "status": r.status,
        }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
