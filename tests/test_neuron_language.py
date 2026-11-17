from pathlib import Path

import pytest
from lark import Lark
from lark.exceptions import UnexpectedInput

from neuronlab.lang import (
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
    parse,
    parse_file,
)

ROOT = Path(__file__).resolve().parent.parent
GRAMMAR = ROOT / "neuronlab" / "lang" / "neuron.lark"
EXAMPLES = sorted((ROOT / "examples").glob("*.neuron"))


def expr(source: str):
    """Parse ``source`` as the value of a parameter and return its AST."""
    return parse(f"model M\nparameter p = {source}").parameters[0].value


def num(value):
    return Number(float(value))


def var(name):
    return Variable(name)


# ---- The grammar itself -----------------------------------------------------


def test_grammar_is_lalr_without_conflicts():
    # strict=True makes Lark raise on a shift/reduce conflict instead of
    # silently resolving it as a shift.
    Lark(GRAMMAR.read_text(encoding="utf-8"), parser="lalr", lexer="basic", strict=True)


def test_examples_exist():
    assert [p.name for p in EXAMPLES] == [
        "fitzhugh_nagumo.neuron",
        "hodgkin_huxley.neuron",
        "izhikevich.neuron",
    ]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_parse(path):
    model = parse_file(path)
    assert isinstance(model, Model)
    assert model.states
    assert [e.variable for e in model.equations] == [s.name for s in model.states]


# ---- Statements -------------------------------------------------------------


def test_izhikevich_ast():
    model = parse_file(ROOT / "examples" / "izhikevich.neuron")

    assert model.name == "Izhikevich"
    assert model.parameters == (
        Parameter("a", num(0.02)),
        Parameter("b", num(0.2)),
        Parameter("c", UnaryOp("-", num(65))),
        Parameter("d", num(8)),
        Parameter("I", num(10)),
    )
    assert model.states == (
        State("v", UnaryOp("-", num(65))),
        State("u", BinaryOp("*", var("b"), var("v"))),
    )
    assert model.equations[1] == Equation(
        "u",
        BinaryOp("*", var("a"), BinaryOp("-", BinaryOp("*", var("b"), var("v")), var("u"))),
    )
    assert model.events == (
        Event(
            Comparison(">=", var("v"), num(30)),
            (
                Assignment("v", var("c")),
                Assignment("u", BinaryOp("+", var("u"), var("d"))),
            ),
        ),
    )


def test_threshold_event_from_the_brief():
    model = parse("model M\non v > 30: v = c")
    assert model.events == (
        Event(Comparison(">", var("v"), num(30)), (Assignment("v", var("c")),)),
    )


@pytest.mark.parametrize("op", ["<", "<=", ">", ">="])
def test_comparison_operators(op):
    model = parse(f"model M\non v {op} w + 1: v = 0")
    assert model.events[0].condition == Comparison(op, var("v"), BinaryOp("+", var("w"), num(1)))


@pytest.mark.parametrize(
    "lhs, name",
    [("dv/dt", "v"), ("dv / dt", "v"), ("dCa_i/dt", "Ca_i"), ("dd/dt", "d"), ("dt/dt", "t")],
)
def test_derivative_names_its_variable(lhs, name):
    assert parse(f"model M\n{lhs} = 1").equations == (Equation(name, num(1)),)


def test_statements_may_come_in_any_order():
    model = parse("model M\ndv/dt = -v/tau\non v < 0: v = 0\nstate v = 1\nparameter tau = 10")
    assert [len(x) for x in (model.parameters, model.states, model.equations, model.events)] == [1] * 4


def test_model_with_no_statements():
    assert parse("model Empty") == Model("Empty", (), (), (), ())


# ---- Expressions ------------------------------------------------------------


@pytest.mark.parametrize(
    "source, expected",
    [
        ("1 - 2 - 3", BinaryOp("-", BinaryOp("-", num(1), num(2)), num(3))),
        ("8 / 4 / 2", BinaryOp("/", BinaryOp("/", num(8), num(4)), num(2))),
        ("1 + 2 * 3", BinaryOp("+", num(1), BinaryOp("*", num(2), num(3)))),
        ("(1 + 2) * 3", BinaryOp("*", BinaryOp("+", num(1), num(2)), num(3))),
        ("2 ^ 3 ^ 2", BinaryOp("^", num(2), BinaryOp("^", num(3), num(2)))),
        ("-v ^ 2", UnaryOp("-", BinaryOp("^", var("v"), num(2)))),
        ("2 ^ -x", BinaryOp("^", num(2), UnaryOp("-", var("x")))),
        ("2 * -x", BinaryOp("*", num(2), UnaryOp("-", var("x")))),
        ("a - -b", BinaryOp("-", var("a"), UnaryOp("-", var("b")))),
        ("+x", var("x")),
        ("exp(-v / 10)", Call("exp", (BinaryOp("/", UnaryOp("-", var("v")), num(10)),))),
        ("max(a, b + 1)", Call("max", (var("a"), BinaryOp("+", var("b"), num(1))))),
        ("rand()", Call("rand", ())),
    ],
)
def test_expression_structure(source, expected):
    assert expr(source) == expected


@pytest.mark.parametrize(
    "source, value",
    [("30", 30.0), ("0.04", 0.04), (".5", 0.5), ("1.", 1.0), ("1e-3", 1e-3), ("2.5E+2", 250.0)],
)
def test_number_formats(source, value):
    assert expr(source) == Number(value)


# ---- Layout: lines, blanks, comments ----------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "model M\nparameter a = 1",  # no newline at end of file
        "model M\nparameter a = 1\n",
        "\n\n  model M  \n\n\n\tparameter a = 1\n\n",  # blank lines, indentation
        "model M\r\nparameter a = 1\r\n",  # Windows line ends
        "# header\n\n# more\nmodel M # trailing\n# between\n\n  # indented\nparameter a = 1 # trailing",
        "model M\nparameter a = 1\n# last line is a comment, no newline",
        "model M\nparameter a=1",
    ],
)
def test_layout_does_not_change_the_result(source):
    assert parse(source) == Model("M", (Parameter("a", num(1)),), (), (), ())


# ---- Rejected input ---------------------------------------------------------


@pytest.mark.parametrize("source", ["", "\n\n", "# only a comment\n"])
def test_file_must_declare_a_model(source):
    with pytest.raises(UnexpectedInput):
        parse(source)


@pytest.mark.parametrize(
    "source, line, column",
    [
        ("parameter a = 1", 1, 1),  # statement before the model line
        ("model M\nmodel N", 2, 1),  # one model per file
        ("model M\nstate v\n", 2, 8),  # initial value is required
        ("model M\nparameter a\n", 2, 12),  # value is required
        ("model M\nx = 1", 2, 1),  # bare assignment outside an event
        ("model M\nparameter a = 1 parameter b = 2", 2, 17),  # one statement per line
        ("model M\nparameter a = 1 +\n2", 2, 18),  # no line continuation
        ("model M\nstate on = 1", 2, 7),  # keywords are reserved
        ("model M\nparameter model = 1", 2, 11),
        ("model M\nparameter a = state", 2, 15),
        ("model M\nparameter a = dv/dt", 2, 15),  # derivative is not an expression
        ("model M\ndv/dt = a > b", 2, 11),  # comparison is not an expression
        ("model M\non v: v = c", 2, 5),  # event needs a comparison
        ("model M\non 1 < v < 2: v = 0", 2, 10),  # comparisons do not chain
        ("model M\non v > 1:\n", 2, 10),  # event needs an assignment
        ("model M\non v > 1: v = c;\n", 2, 17),  # no trailing ';'
        ("model M\non v > 1: dv/dt = 0", 2, 11),  # no equations inside an event
        ("model M\nparameter a = 2x", 2, 16),
        ("model M\nparameter a = 1e", 2, 16),
        ("model M\nparameter a = b ** 2", 2, 18),  # power is '^'
        ("model M\nparameter a = (1 + 2\n", 2, 21),
        ("model M\nparameter a = f(1,)", 2, 19),
        ("model M\nparameter a = $", 2, 15),
    ],
)
def test_syntax_errors_report_position(source, line, column):
    with pytest.raises(UnexpectedInput) as info:
        parse(source)
    assert (info.value.line, info.value.column) == (line, column)
