"""Hidden acceptance tests for baseline-03-14: parse_python (card line I35)."""

from __future__ import annotations

import ast
import textwrap

import pytest

from memini.core.ingest import structure

SOURCE = textwrap.dedent(
    """\
    import os


    @decorator
    def top(a, b):
        return a + b


    async def fetch():
        return 1


    class Outer:
        x = 1

        def method(self):
            def inner():
                return 2

            return inner
    """
)


def test_i35_calls_stdlib_ast_parse_once(monkeypatch):
    """I35: Python files are parsed with the stdlib ast module."""
    calls = []
    real_parse = ast.parse

    def recording_parse(source, *args, **kwargs):
        calls.append(source)
        return real_parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", recording_parse)
    result = structure.parse_python(SOURCE, "pkg/mod.py")
    monkeypatch.undo()

    assert calls == [SOURCE]
    assert result["parser"] == "ast"
    assert result["path"] == "pkg/mod.py"
    assert set(result) == {"path", "parser", "units", "imports"}


def test_i35_units_qualified_names_kinds_and_lines():
    """I35: every class / function / async function at any depth, ordered by position."""
    result = structure.parse_python(SOURCE, "pkg/mod.py")
    assert result["units"] == [
        {"name": "top", "kind": "FunctionDef", "start_line": 5, "end_line": 6},
        {"name": "fetch", "kind": "AsyncFunctionDef", "start_line": 9, "end_line": 10},
        {"name": "Outer", "kind": "ClassDef", "start_line": 13, "end_line": 20},
        {"name": "Outer.method", "kind": "FunctionDef", "start_line": 16, "end_line": 20},
        {"name": "Outer.method.inner", "kind": "FunctionDef", "start_line": 17, "end_line": 18},
    ]


def test_i35_units_match_ast_line_numbers():
    """I35: start/end lines are exactly the ast node lineno / end_lineno."""
    tree = ast.parse(SOURCE)
    expected = sorted(
        (node.lineno, node.col_offset, node.end_lineno, type(node).__name__)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    units = structure.parse_python(SOURCE, "m.py")["units"]
    assert [(u["start_line"], u["end_line"], u["kind"]) for u in units] == [
        (start, end, kind) for start, _col, end, kind in expected
    ]


def test_i35_lambdas_are_not_units():
    """I35: lambdas are not definitions."""
    result = structure.parse_python("f = lambda x: x\n", "m.py")
    assert result["units"] == []


def test_i35_imports_in_source_order():
    """I35: imports at any depth, relative ones keep their dots."""
    source = textwrap.dedent(
        """\
        import a.b, c
        from x.y import z
        from ..m import n
        from . import k


        def f():
            import json
            return json
        """
    )
    result = structure.parse_python(source, "pkg/sub/mod.py")
    assert result["imports"] == ["a.b", "c", "x.y", "..m", ".", "json"]
    assert result["units"] == [{"name": "f", "kind": "FunctionDef", "start_line": 7, "end_line": 9}]


def test_i35_empty_source():
    """I35: empty source gives empty structure."""
    result = structure.parse_python("", "empty.py")
    assert result == {"path": "empty.py", "parser": "ast", "units": [], "imports": []}


def test_i35_invalid_source_raises_syntax_error():
    """I35: invalid Python raises the SyntaxError of ast.parse."""
    with pytest.raises(SyntaxError):
        structure.parse_python("def broken(:\n    pass\n", "bad.py")


def test_i35_modern_syntax_parses():
    """I35: syntax of the running interpreter parses (match, walrus, annotations)."""
    source = textwrap.dedent(
        """\
        def g(v: int | None) -> str:
            if (n := v) is not None:
                match n:
                    case 1:
                        return "one"
                    case _:
                        return "other"
            return "none"
        """
    )
    result = structure.parse_python(source, "g.py")
    assert result["units"] == [{"name": "g", "kind": "FunctionDef", "start_line": 1, "end_line": 8}]
    assert result["imports"] == []


def test_i35_done_returns_structure_not_stub():
    """I35 done: parse_python is implemented and returns a fresh structure each call."""
    first = structure.parse_python("class A:\n    pass\n", "a.py")
    second = structure.parse_python("class A:\n    pass\n", "a.py")
    assert first == second
    assert first is not second
    assert first["units"] == [{"name": "A", "kind": "ClassDef", "start_line": 1, "end_line": 2}]
