"""NL-06 edge semantics of the NumPy backend chosen at the red gate (Host decisions, 01:41 UTC).

* A state without an equation is an error, reported after undefined names.
* Parameter defaults evaluate in declaration order; overrides are substituted before later
  dependent defaults; forward or state references are rejected.
* ``t`` (time) may be read in equations, is reserved against declarations, and is rejected in
  ``on`` conditions and assignments (``reset(y, p)`` has no time).
* Functions come from an explicit allowlist (``FUNCTIONS``), each with one argument.
* Statement lines are AST metadata only: ignored by equality and ``repr``.
"""

import math

import numpy as np
import pytest

from neuronlab.codegen import FUNCTIONS, CodegenError, compile_numpy
from neuronlab.lang import Equation, Model, Number, Parameter, State, Variable, parse
from neuronlab.solvers import RK4


def error(source):
    with pytest.raises(CodegenError) as info:
        compile_numpy(source)
    return info.value


# ---- AST line metadata ----------------------------------------------------------------------


def test_statement_lines_are_metadata_only():
    m = parse("model M\n\n# c\nparameter a = 1\nstate v = a\ndv/dt = -v\non v > 2: v = 0\n")
    assert [m.parameters[0].line, m.states[0].line, m.equations[0].line, m.events[0].line] == [
        4, 5, 6, 7]
    assert m.parameters[0] == Parameter("a", Number(1.0))
    assert "line" not in repr(m.parameters[0])
    assert hash(Parameter("a", Number(1.0), line=3)) == hash(Parameter("a", Number(1.0)))


def test_ast_without_lines_reports_message_only():
    model = Model("M", (), (State("v", Number(0.0)),), (Equation("v", Variable("k")),), ())
    err = error(model)
    assert err.line is None and str(err) == "undefined symbol 'k' in dv/dt"


def test_unsupported_expression_node():
    model = Model("M", (), (State("v", Number(0.0)),), (Equation("v", "not an expression"),), ())
    assert "unsupported expression" in str(error(model))


# ---- states and equations -------------------------------------------------------------------


def test_state_without_equation_is_an_error():
    err = error("model M\nstate v = 0\nstate w = 1\ndv/dt = -v\n")
    assert err.line == 3 and "'w' has no equation" in str(err)


def test_undefined_name_is_reported_before_missing_equation():
    err = error("model M\nstate v = 0\nstate w = 1\ndv/dt = -k\n")
    assert err.line == 4 and "'k'" in str(err)


def test_constant_state_with_zero_derivative():
    m = compile_numpy("model M\nstate c = 3\ndc/dt = 0\n")
    assert np.array_equal(m.rhs(0.0, np.array([3.0]), m.parameters()), [0.0])


def test_state_initial_uses_only_earlier_states():
    err = error("model M\nstate u = v\nstate v = 1\ndu/dt = 0\ndv/dt = 0\n")
    assert err.line == 2 and "'v' is not in scope" in str(err)


# ---- parameters -----------------------------------------------------------------------------

DERIVED = "model M\nparameter E_L = -65\nparameter v_th = E_L + 15\nstate v = E_L\ndv/dt = 0\n"


def test_derived_parameter_default_follows_override():
    m = compile_numpy(DERIVED)
    assert np.array_equal(m.parameters(), [-65.0, -50.0])
    assert np.array_equal(m.parameters(E_L=-70), [-70.0, -55.0])
    assert np.array_equal(m.parameters(E_L=-70, v_th=-40), [-70.0, -40.0])
    assert np.array_equal(m.initial_state(m.parameters(E_L=-70)), [-70.0])


def test_parameter_forward_reference_is_an_error():
    err = error("model M\nparameter b = a\nparameter a = 1\n")
    assert err.line == 2 and "'a' is not in scope" in str(err)


def test_parameter_cannot_use_a_state():
    err = error("model M\nstate v = 1\nparameter a = v\ndv/dt = 0\n")
    assert err.line == 3 and "'v'" in str(err)


def test_parameter_override_must_be_finite():
    with pytest.raises(ValueError):
        compile_numpy(DERIVED).parameters(E_L=math.inf)


def test_assignment_to_parameter_is_an_error():
    err = error("model M\nparameter a = 1\nstate v = 0\ndv/dt = 1\non v > 1: a = 0\n")
    assert err.line == 5 and "parameter 'a'" in str(err)


# ---- time -----------------------------------------------------------------------------------


def test_time_in_equations():
    m = compile_numpy("model Ramp\nstate x = 0\ndx/dt = 2*t\n")
    p = m.parameters()
    assert np.array_equal(m.rhs(1.5, np.array([0.0]), p), [3.0])
    res = RK4().solve(lambda t, y: m.rhs(t, y, p), (0.0, 1.0), m.initial_state(p), dt=0.1)
    assert res.y[-1, 0] == pytest.approx(1.0, abs=1e-12)  # x = t^2, exact for RK4


@pytest.mark.parametrize("statement", ["parameter t = 1", "state t = 0"])
def test_time_is_reserved(statement):
    err = error(f"model M\n{statement}\n")
    assert err.line == 2 and "reserved" in str(err)


@pytest.mark.parametrize("statement", ["on t > 1: v = 0", "on v > 1: v = t"])
def test_time_rejected_in_events(statement):
    err = error(f"model M\nstate v = 0\ndv/dt = 1\n{statement}\n")
    assert err.line == 4 and "time 't' is not available" in str(err)


def test_time_rejected_in_initial_values():
    err = error("model M\nstate v = t\ndv/dt = 0\n")
    assert err.line == 2 and "'t'" in str(err)


# ---- functions and literals -----------------------------------------------------------------


def test_function_allowlist():
    names = sorted(FUNCTIONS)
    assert "exp" in names
    body = " + ".join(f"{f}(x)" for f in names)
    m = compile_numpy(f"model F\nstate x = 0.5\ndx/dt = {body}\n")
    x = 0.5
    expected = sum(getattr(np, FUNCTIONS[f].split(".")[1])(x) for f in names)
    assert m.rhs(0.0, np.array([x]), m.parameters())[0] == pytest.approx(expected, rel=1e-15)


def test_function_arity():
    err = error("model M\nstate x = 0\ndx/dt = exp(x, 1)\n")
    assert err.line == 3 and "1 argument" in str(err)


def test_number_out_of_range():
    err = error("model M\nstate x = 1e999\ndx/dt = 0\n")
    assert err.line == 2 and "out of range" in str(err)


def test_generated_code_has_no_builtins():
    m = compile_numpy("model M\nstate x = 0\ndx/dt = -x\n")
    assert "def rhs(t, y, p):" in m.source
    assert m.rhs.__globals__["__builtins__"] == {}


def test_model_without_events():
    m = compile_numpy("model M\nstate x = 0\ndx/dt = -x\n")
    p = m.parameters()
    assert m.events(0.0, np.array([1.0]), p).shape == (0,)
    y = np.array([1.0])
    out = m.reset(y, p)
    assert out is not y and np.array_equal(out, y)
