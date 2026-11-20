"""Parse .neuron source into the AST defined in :mod:`neuronlab.lang.nodes`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from lark import Lark, Transformer, v_args

from .nodes import (
    Assignment,
    BinaryOp,
    Call,
    Comparison,
    Equation,
    Event,
    Model,
    Number,
    Parameter,
    State,
    UnaryOp,
    Variable,
)


@lru_cache(maxsize=1)
def _parser() -> Lark:
    # propagate_positions only records token positions (statement line numbers for codegen
    # errors); the grammar and the LALR(1) tables are unchanged.
    return Lark.open(
        "neuron.lark", rel_to=__file__, parser="lalr", lexer="basic", propagate_positions=True
    )


def _binary(op: str):
    return lambda self, left, right: BinaryOp(op, left, right)


def _comparison(op: str):
    return lambda self, left, right: Comparison(op, left, right)


@v_args(inline=True)
class _ToAst(Transformer):
    """One method per grammar rule or alias in neuron.lark."""

    def NAME(self, token):
        return str(token)

    def DERIVATIVE(self, token):
        # "dv/dt" or "dv / dt" -> "v"
        return token[1:].split("/")[0].strip()

    def number(self, token):
        return Number(float(token))

    def variable(self, name):
        return Variable(name)

    def call(self, function, *args):
        return Call(function, args)

    def neg(self, operand):
        return UnaryOp("-", operand)

    add = _binary("+")
    sub = _binary("-")
    mul = _binary("*")
    div = _binary("/")
    pow = _binary("^")

    lt = _comparison("<")
    le = _comparison("<=")
    gt = _comparison(">")
    ge = _comparison(">=")

    @v_args(inline=True, meta=True)
    def parameter(self, meta, name, value):
        return Parameter(name, value, line=meta.line)

    @v_args(inline=True, meta=True)
    def state(self, meta, name, initial):
        return State(name, initial, line=meta.line)

    @v_args(inline=True, meta=True)
    def equation(self, meta, variable, rhs):
        return Equation(variable, rhs, line=meta.line)

    def assignment(self, target, value):
        return Assignment(target, value)

    @v_args(inline=True, meta=True)
    def event(self, meta, condition, *assignments):
        return Event(condition, assignments, line=meta.line)

    def model(self, name, *statements):
        def of(kind):
            return tuple(s for s in statements if isinstance(s, kind))

        return Model(name, of(Parameter), of(State), of(Equation), of(Event))


def parse(source: str) -> Model:
    """Parse .neuron source text.

    Raises ``lark.exceptions.UnexpectedInput`` on a syntax error; the exception
    carries the line and column.
    """
    return _ToAst().transform(_parser().parse(source))


def parse_file(path: str | Path) -> Model:
    return parse(Path(path).read_text(encoding="utf-8"))
