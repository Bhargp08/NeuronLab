"""NumPy code generation: .neuron AST -> pure ``rhs`` / ``events`` / ``reset`` functions.

``compile_numpy`` validates the model, then emits Python source that indexes ``y`` (states)
and ``p`` (parameters) by position and executes it in a namespace holding only ``np`` (no
builtins). Every emitted token comes from the validated AST: indices, float literals, the
operators below and functions from ``FUNCTIONS``, so no user text is executed.

Scopes (anything else is a ``CodegenError`` with the statement's source line):

* parameter value: parameters declared earlier;
* state initial value: parameters and states declared earlier;
* ``d<state>/dt`` right-hand side: parameters, states and the time ``t``;
* ``on`` condition and assignment values: parameters and states (``reset(y, p)`` has no time);
* assignment target: a state.

``t`` is reserved for time and cannot be declared. Every state needs exactly one equation
(write ``dx/dt = 0`` for a constant); this is checked after all names are resolved.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np

from ..lang import parse
from ..lang.nodes import (
    BinaryOp, Call, Comparison, Equation, Expr, Model, Number, Parameter, State, UnaryOp, Variable,
)

TIME = "t"

# DSL function -> NumPy function; all take one argument.
FUNCTIONS: Dict[str, str] = {
    "exp": "np.exp",
    "log": "np.log",
    "sqrt": "np.sqrt",
    "sin": "np.sin",
    "cos": "np.cos",
    "tan": "np.tan",
    "tanh": "np.tanh",
    "abs": "np.abs",
}

_OPS = {"+": "+", "-": "-", "*": "*", "/": "/", "^": "**"}


class CodegenError(ValueError):
    """A model that cannot be compiled; ``line`` is the 1-based source line, if known."""

    def __init__(self, message: str, line: Optional[int] = None):
        self.line = line
        super().__init__(f"line {line}: {message}" if line is not None else message)


class NumpyModel:
    """A compiled model. ``y`` and ``p`` are float64 vectors ordered like ``state_names`` and
    ``parameter_names`` (source declaration order).

    * ``rhs(t, y, p)``: derivatives, a new array; never mutates its arguments.
    * ``events(t, y, p)``: one value per ``on`` statement; ``lhs - rhs`` for ``>``/``>=`` and
      ``rhs - lhs`` for ``<``/``<=``, so a condition holds iff the value is ``> 0`` (strict) or
      ``>= 0``. Suitable as RK45 event functions (direction ``+1`` = entering the condition).
    * ``reset(y, p)``: a new array. All conditions are evaluated on ``y`` first; the assignments
      of those that hold then run in source order, each seeing earlier writes. Use it as a
      fixed-step ``event_hook=lambda t, y: model.reset(y, p)``, where it is checked at step ends
      (spike times snap to the grid).
    """

    def __init__(self, name, state_names, parameter_names, source, namespace):
        self.name: str = name
        self.state_names: Tuple[str, ...] = state_names
        self.parameter_names: Tuple[str, ...] = parameter_names
        self.source: str = source  # the generated Python code
        self.rhs: Callable[[float, np.ndarray, np.ndarray], np.ndarray] = namespace["rhs"]
        self.events: Callable[[float, np.ndarray, np.ndarray], np.ndarray] = namespace["events"]
        self.reset: Callable[[np.ndarray, np.ndarray], np.ndarray] = namespace["reset"]
        self._initial = namespace["initial_state"]
        self._parameters = namespace["parameters"]

    def parameters(self, **overrides: float) -> np.ndarray:
        """Parameter vector: defaults in declaration order, with ``overrides`` substituted
        before any later default that depends on them."""
        unknown = sorted(set(overrides) - set(self.parameter_names))
        if unknown:
            raise ValueError(f"unknown parameter(s) {', '.join(map(repr, unknown))} for model {self.name}")
        values = {k: float(v) for k, v in overrides.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("parameter overrides must be finite")
        return self._parameters(values)

    def initial_state(self, p: np.ndarray) -> np.ndarray:
        """State initial values for parameters ``p``."""
        return self._initial(p)


class _Emitter:
    """Validates names and turns expressions into Python source over ``y``, ``p`` and ``t``."""

    def __init__(self, params: Dict[str, int], states: Dict[str, int]):
        self.params, self.states = params, states

    def expr(self, e: Expr, line, where: str, params, states, time: bool) -> str:
        if isinstance(e, Number):
            if not math.isfinite(e.value):
                raise CodegenError(f"number out of range in {where}", line)
            return repr(e.value)
        if isinstance(e, Variable):
            n = e.name
            if n in params:
                return f"p[{self.params[n]}]"
            if n in states:
                return f"y[{self.states[n]}]"
            if n == TIME and time:
                return "t"
            if n == TIME:
                raise CodegenError(f"time 't' is not available in {where}", line)
            if n in self.params or n in self.states:
                raise CodegenError(f"'{n}' is not in scope in {where}", line)
            raise CodegenError(f"undefined symbol '{n}' in {where}", line)
        if isinstance(e, UnaryOp):
            return f"(-{self.expr(e.operand, line, where, params, states, time)})"
        if isinstance(e, BinaryOp):
            a = self.expr(e.left, line, where, params, states, time)
            b = self.expr(e.right, line, where, params, states, time)
            return f"({a} {_OPS[e.op]} {b})"
        if isinstance(e, Call):
            if e.function not in FUNCTIONS:
                raise CodegenError(f"undefined function '{e.function}' in {where}", line)
            if len(e.args) != 1:
                raise CodegenError(f"function '{e.function}' takes 1 argument, got {len(e.args)}", line)
            return f"{FUNCTIONS[e.function]}({self.expr(e.args[0], line, where, params, states, time)})"
        raise CodegenError(f"unsupported expression {e!r} in {where}", line)

    def condition(self, c: Comparison, line, params, states) -> Tuple[str, str]:
        """``(value, test)``: the event value (``>= 0`` / ``> 0`` when it holds) and the test."""
        a = self.expr(c.left, line, "an event condition", params, states, False)
        b = self.expr(c.right, line, "an event condition", params, states, False)
        value = f"{a} - {b}" if c.op in (">", ">=") else f"{b} - {a}"
        return value, f"{a} {c.op} {b}"


def _statements(model: Model):
    """All statements in source order (by line; parsed ASTs without lines keep kind order)."""
    items = [*model.parameters, *model.states, *model.equations, *model.events]
    order = {id(s): i for i, s in enumerate(items)}
    return sorted(items, key=lambda s: (s.line is None, s.line or 0, order[id(s)]))


def _declare(model: Model) -> Tuple[Dict[str, int], Dict[str, int]]:
    params: Dict[str, int] = {}
    states: Dict[str, int] = {}
    for s in _statements(model):
        if not isinstance(s, (Parameter, State)):
            continue
        kind, table = ("parameter", params) if isinstance(s, Parameter) else ("state", states)
        if s.name == TIME:
            raise CodegenError(f"'{TIME}' is reserved for time and cannot be a {kind}", s.line)
        if s.name in params or s.name in states:
            raise CodegenError(f"'{s.name}' is already declared", s.line)
        table[s.name] = len(table)
    return params, states


class Lowered:
    """A validated model as Python expression strings over ``y``, ``p`` (and ``t`` in ``rhs``).

    ``rhs`` is in state order; ``events`` holds, per ``on`` statement in source order,
    ``(value, test, assignments)`` with ``assignments`` a list of ``(state index, expression)``.
    Shared by the NumPy and Numba backends so both evaluate the same expression trees.
    """

    def __init__(self, name, states, params, param_values, state_values, rhs, events):
        self.name: str = name
        self.states: Dict[str, int] = states
        self.params: Dict[str, int] = params
        self.param_values = param_values  # default expression per parameter
        self.state_values = state_values  # initial-value expression per state
        self.rhs = rhs
        self.events = events


def lower(model: Union[str, Model]) -> Lowered:
    """Parse (if given text) and validate a model; raises ``CodegenError``."""
    if isinstance(model, str):
        model = parse(model)
    params, states = _declare(model)
    emit = _Emitter(params, states)
    nparam, nstate = len(params), len(states)

    param_values, state_values = [""] * nparam, [""] * nstate
    rhs_exprs: Dict[int, str] = {}
    equation_seen: Dict[str, int] = {}
    events = []
    known_p: Dict[str, int] = {}
    known_s: Dict[str, int] = {}
    for s in _statements(model):
        if isinstance(s, Parameter):
            param_values[params[s.name]] = emit.expr(s.value, s.line, f"parameter '{s.name}'", known_p, {}, False)
            known_p[s.name] = params[s.name]
        elif isinstance(s, State):
            state_values[states[s.name]] = emit.expr(s.initial, s.line, f"state '{s.name}'", params, known_s, False)
            known_s[s.name] = states[s.name]
        elif isinstance(s, Equation):
            if s.variable not in states:
                raise CodegenError(f"derivative of undefined state '{s.variable}'", s.line)
            if s.variable in equation_seen:
                raise CodegenError(f"second equation for state '{s.variable}'", s.line)
            equation_seen[s.variable] = s.line
            where = f"d{s.variable}/dt"
            rhs_exprs[states[s.variable]] = emit.expr(s.rhs, s.line, where, params, states, True)
        else:
            value, test = emit.condition(s.condition, s.line, params, states)
            body = []
            for a in s.assignments:
                if a.target not in states:
                    kind = "a parameter" if a.target in params else "an undefined state"
                    raise CodegenError(f"assignment to {kind} '{a.target}'", s.line)
                rhs = emit.expr(a.value, s.line, f"the assignment to '{a.target}'", params, states, False)
                body.append((states[a.target], rhs))
            events.append((value, test, body))
    for name, i in states.items():
        if i not in rhs_exprs:
            line = next(s.line for s in model.states if s.name == name)
            raise CodegenError(f"state '{name}' has no equation (write d{name}/dt = 0 for a constant)", line)
    rhs = [rhs_exprs[i] for i in range(nstate)]
    return Lowered(model.name, states, params, param_values, state_values, rhs, events)


def compile_numpy(model: Union[str, Model]) -> NumpyModel:
    """Compile .neuron source text or a parsed ``Model``; raises ``CodegenError``."""
    m = lower(model)
    names = {i: n for n, i in m.params.items()}
    source = "\n".join([
        "def parameters(o):",
        f"    p = np.empty({len(m.params)})",
        *[f"    p[{i}] = o[{names[i]!r}] if {names[i]!r} in o else {v}" for i, v in enumerate(m.param_values)],
        "    return p",
        "",
        "def initial_state(p):",
        f"    y = np.empty({len(m.states)})",
        *[f"    y[{i}] = {v}" for i, v in enumerate(m.state_values)],
        "    return y",
        "",
        "def rhs(t, y, p):",
        f"    return np.array([{', '.join(m.rhs)}], dtype=np.float64)",
        "",
        "def events(t, y, p):",
        f"    return np.array([{', '.join(v for v, _, _ in m.events)}], dtype=np.float64)",
        "",
        "def reset(y, p):",
        "    y = np.array(y, dtype=np.float64)",
        *[f"    c{k} = {test}" for k, (_, test, _) in enumerate(m.events)],
        *[line for k, (_, _, body) in enumerate(m.events)
          for line in (f"    if c{k}:", *[f"        y[{i}] = {e}" for i, e in body])],
        "    return y",
        "",
    ])
    namespace: dict = {"np": np, "__builtins__": {}}
    exec(compile(source, f"<neuron model {m.name}>", "exec"), namespace)
    return NumpyModel(m.name, tuple(m.states), tuple(m.params), source, namespace)
