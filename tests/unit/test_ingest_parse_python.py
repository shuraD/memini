"""Acceptance tests for baseline-03-14: parse_python with the stdlib ast module (card line I35)."""

from __future__ import annotations

import ast
import textwrap

import pytest

from memini.core.ingest import structure
from memini.core.ingest.structure import parse_python

UNIT_KEYS = {"name", "kind", "start_line", "end_line"}
TOP_KEYS = {"path", "parser", "units", "imports"}


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def test_calls_ast_parse_once_with_text_and_path(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple, dict]] = []
    real_parse = ast.parse

    def recording_parse(*args, **kwargs):
        calls.append((args, kwargs))
        return real_parse(*args, **kwargs)

    text = "x = 1\n"
    monkeypatch.setattr(ast, "parse", recording_parse)
    result = parse_python(text, "pkg/mod.py")
    monkeypatch.undo()

    assert len(calls) == 1
    args, kwargs = calls[0]
    source = args[0] if args else kwargs.get("source")
    assert source == text
    filename = args[1] if len(args) > 1 else kwargs.get("filename")
    assert filename == "pkg/mod.py"
    assert result["parser"] == "ast"
    assert result["path"] == "pkg/mod.py"


def test_module_uses_stdlib_ast() -> None:
    assert structure.ast is ast


def test_returns_exactly_the_specified_keys() -> None:
    result = parse_python("def f():\n    pass\n", "a.py")
    assert isinstance(result, dict)
    assert set(result) == TOP_KEYS
    assert result["path"] == "a.py"
    assert result["parser"] == "ast"
    assert isinstance(result["units"], list)
    assert isinstance(result["imports"], list)
    for unit in result["units"]:
        assert set(unit) == UNIT_KEYS


def test_path_returned_unchanged() -> None:
    odd = "./some dir/Ünï/../x.py"
    assert parse_python("", odd)["path"] == odd


def test_units_qualified_names_kinds_lines_ordered() -> None:
    text = _src(
        """
        import os


        @decorator
        @other(1)
        def top(a, b):
            return a + b


        async def fetch():
            await thing()


        class Outer:
            attr = lambda x: x

            def method(self):
                def inner():
                    return 1

                return inner
        """
    )
    result = parse_python(text, "m.py")
    assert result["units"] == [
        {"name": "top", "kind": "FunctionDef", "start_line": 6, "end_line": 7},
        {"name": "fetch", "kind": "AsyncFunctionDef", "start_line": 10, "end_line": 11},
        {"name": "Outer", "kind": "ClassDef", "start_line": 14, "end_line": 21},
        {"name": "Outer.method", "kind": "FunctionDef", "start_line": 17, "end_line": 21},
        {"name": "Outer.method.inner", "kind": "FunctionDef", "start_line": 18, "end_line": 19},
    ]


def test_nested_function_in_function_and_class_in_function() -> None:
    text = _src(
        """
        def f():
            def inner():
                pass
            class Local:
                async def run(self):
                    pass
            return inner
        """
    )
    units = parse_python(text, "n.py")["units"]
    assert [(u["name"], u["kind"]) for u in units] == [
        ("f", "FunctionDef"),
        ("f.inner", "FunctionDef"),
        ("f.Local", "ClassDef"),
        ("f.Local.run", "AsyncFunctionDef"),
    ]
    assert [(u["start_line"], u["end_line"]) for u in units] == [(1, 7), (2, 3), (4, 6), (5, 6)]


def test_units_same_line_ordered_by_column() -> None:
    text = "class A: pass; \nclass B:\n    def m(self): pass\n"
    units = parse_python(text, "c.py")["units"]
    assert [u["name"] for u in units] == ["A", "B", "B.m"]


def test_units_match_real_ast_walk() -> None:
    text = _src(
        """
        class K:
            @property
            def p(self):
                return 1

            class Inner:
                def deep(self):
                    async def deeper():
                        pass
        """
    )
    units = parse_python(text, "k.py")["units"]
    expected = sorted(
        (
            (n.lineno, n.col_offset, n.end_lineno, type(n).__name__)
            for n in ast.walk(ast.parse(text))
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ),
    )
    assert [(u["start_line"], u["end_line"], u["kind"]) for u in units] == [
        (s, e, k) for s, _c, e, k in expected
    ]
    assert [u["name"] for u in units] == [
        "K",
        "K.p",
        "K.Inner",
        "K.Inner.deep",
        "K.Inner.deep.deeper",
    ]


def test_imports_in_source_order_any_depth() -> None:
    text = _src(
        """
        import a.b, c
        from x.y import z
        from ..m import n
        from . import k


        def f():
            import inner.mod
            return inner
        """
    )
    assert parse_python(text, "i.py")["imports"] == ["a.b", "c", "x.y", "..m", ".", "inner.mod"]


def test_imports_aliases_and_relative_variants() -> None:
    text = _src(
        """
        import os.path as osp
        from .sibling import thing as t
        from ... import up
        class C:
            from collections import OrderedDict
        """
    )
    assert parse_python(text, "j.py")["imports"] == ["os.path", ".sibling", "...", "collections"]


def test_empty_source_gives_empty_lists() -> None:
    result = parse_python("", "empty.py")
    assert result == {"path": "empty.py", "parser": "ast", "units": [], "imports": []}


def test_invalid_source_raises_syntax_error() -> None:
    with pytest.raises(SyntaxError):
        parse_python("def broken(:\n    pass\n", "bad.py")


def test_invalid_source_syntax_error_names_path() -> None:
    with pytest.raises(SyntaxError) as info:
        parse_python("class\n", "where/bad.py")
    assert info.value.filename == "where/bad.py"


def test_modern_syntax_parses() -> None:
    text = _src(
        """
        def handle(cmd: str | None, items: list[int]) -> dict[str, int]:
            if (n := len(items)) > 2:
                pass
            match cmd:
                case "go":
                    return {"n": n}
                case _:
                    return {}
        """
    )
    result = parse_python(text, "modern.py")
    assert result["units"] == [
        {"name": "handle", "kind": "FunctionDef", "start_line": 1, "end_line": 8}
    ]
    assert result["imports"] == []


def test_returns_new_dict_each_call() -> None:
    first = parse_python("import a\n", "a.py")
    first["imports"].append("mutated")
    first["units"].append({"name": "x"})
    second = parse_python("import a\n", "a.py")
    assert second["imports"] == ["a"]
    assert second["units"] == []
