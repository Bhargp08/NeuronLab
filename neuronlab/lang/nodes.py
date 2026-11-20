"""AST node types for the .neuron model description language."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union


def _line() -> Optional[int]:
    """Source line of a statement, set by the parser; ignored by ``==``, ``hash`` and ``repr``."""
    return field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Number:
    value: float


@dataclass(frozen=True)
class Variable:
    name: str


@dataclass(frozen=True)
class UnaryOp:
    op: str  # "-"
    operand: Expr


@dataclass(frozen=True)
class BinaryOp:
    op: str  # "+", "-", "*", "/", "^"
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Call:
    function: str
    args: tuple[Expr, ...]


Expr = Union[Number, Variable, UnaryOp, BinaryOp, Call]


@dataclass(frozen=True)
class Comparison:
    op: str  # "<", "<=", ">", ">="
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Parameter:
    name: str
    value: Expr
    line: Optional[int] = _line()


@dataclass(frozen=True)
class State:
    name: str
    initial: Expr
    line: Optional[int] = _line()


@dataclass(frozen=True)
class Equation:
    """``d<variable>/dt = rhs``."""

    variable: str
    rhs: Expr
    line: Optional[int] = _line()


@dataclass(frozen=True)
class Assignment:
    target: str
    value: Expr


@dataclass(frozen=True)
class Event:
    """``on condition: assignment; assignment; ...``."""

    condition: Comparison
    assignments: tuple[Assignment, ...]
    line: Optional[int] = _line()


@dataclass(frozen=True)
class Model:
    """A whole .neuron file. Each tuple keeps source order."""

    name: str
    parameters: tuple[Parameter, ...]
    states: tuple[State, ...]
    equations: tuple[Equation, ...]
    events: tuple[Event, ...]
