"""NL-07 implementation tests: validation edge paths of the Numba backend (both backends)."""

import numpy as np
import pytest

from neuronlab.codegen import compile_numba

BLOW = "model Blow\nparameter a = 0\nstate v = 0\ndv/dt = 1\non v >= 0.5: v = 1/a\n"


def test_population_rejects_non_finite_initial_states():
    model = compile_numba("model M\nstate x = 0\ndx/dt = -x\n")
    with pytest.raises(ValueError, match="finite"):
        model.run_population("rk4", (0.0, 1.0), np.array([[np.nan]]), np.empty((1, 0)), dt=0.1)


def test_population_non_finite_reset_raises():
    model = compile_numba(BLOW)
    p = model.parameters()
    with np.errstate(divide="ignore"), pytest.raises(ValueError, match="finite"):
        model.run_population("euler", (0.0, 1.0), np.zeros((2, 1)), np.tile(p, (2, 1)), dt=0.1)


def test_kernels_accept_lists():
    model = compile_numba("model M\nparameter k = 2\nstate x = 1\ndx/dt = -k*x\n")
    assert np.array_equal(model.rhs(0, [1.5], [2.0]), [-3.0])
    assert model.events(0, [1.5], [2.0]).shape == (0,)
    assert np.array_equal(model.reset([1.5], [2.0]), [1.5])
