"""A hidden test file may not import another hidden test file of the same slice.

The hold-out step renames sealed test modules, so such an import breaks; the spec stage
refuses it (``spec.cross_import_problems``). Self-contained hidden files pass.
"""

from __future__ import annotations

from tools.orchestrator import spec

HELPER = "def helper():\n    return 1\n"
A = "tests/unit/test_a.py"
B = "tests/unit/test_b.py"


def test_hidden_file_importing_another_hidden_file_is_refused() -> None:
    """Rule: a hidden test file importing a sibling hidden test file of the slice is a problem."""
    sources = {
        A: HELPER + "\n\ndef test_a():\n    assert helper() == 1\n",
        B: "from tests.unit.test_a import helper\n\n\ndef test_b():\n    assert helper() == 1\n",
    }
    problems = spec.cross_import_problems(sources)
    assert len(problems) == 1
    assert B in problems[0]
    assert "test_a" in problems[0]


def test_self_contained_hidden_files_pass() -> None:
    """Rule: hidden files importing only stdlib or the package under test raise no problem."""
    sources = {
        A: "import json\n\n\ndef test_a():\n    assert json.dumps(1) == '1'\n",
        B: "import memini\n\n\ndef test_b():\n    assert memini\n",
    }
    assert spec.cross_import_problems(sources) == []
