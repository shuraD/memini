"""A card served by a non-code file (deployment, config) is listed in the skeleton section named
by config ``outside_code_section`` (| Card | File | Why |); it counts as served only if its file
exists in the code at HEAD (owner 2026-11-25). Pure: a document in a temporary folder, no git.
"""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import skeleton

TITLE = "Served outside the code"
HEAD = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
ROW = "| F1 | src/app/cli.py | run | def run(): | {cards} | app.cli:run | - | entry |\n"
SECTION = (
    "\n## {title}\n\n| Card | File | Why |\n|---|---|---|\n"
    "| T55 | deploy/compose.yml | deployed |\n"
)
VERSIONS = {"A1": "v1", "T55": "v1"}
SQUADS = {"A1": "s", "T55": "s"}


def _report(tmp_path: Path, cards: str, title: str, files: set[str]) -> skeleton.Report:
    doc = tmp_path / "SKELETON.md"
    doc.write_text(HEAD + ROW.format(cards=cards) + SECTION.format(title=TITLE))
    rows, bad = skeleton.read(doc)
    assert bad == []
    outside = skeleton.outside_args(doc, title, lambda f: "x" if f in files else None)
    return skeleton.check(rows, "v1", VERSIONS, SQUADS, **outside)


def test_a_listed_card_whose_file_exists_is_served(tmp_path: Path) -> None:
    """Rule: a listed card with an existing file is not missing and raises no problem."""
    report = _report(tmp_path, "A1", TITLE, {"deploy/compose.yml"})
    assert "T55" not in report.missing
    assert report.problems == []
    assert report.ok


def test_a_listed_card_whose_file_is_missing_is_a_problem(tmp_path: Path) -> None:
    """Rule: a listed card whose file is not in the code at HEAD is a problem and stays missing."""
    report = _report(tmp_path, "A1", TITLE, set())
    assert report.missing == ["T55"]
    assert any("T55" in p and "deploy/compose.yml" in p for p in report.problems)


def test_a_listed_card_also_on_a_function_row_is_a_problem(tmp_path: Path) -> None:
    """Rule: a card served outside the code must never also be mapped to a function row."""
    report = _report(tmp_path, "A1, T55", TITLE, {"deploy/compose.yml"})
    assert any("T55" in p for p in report.problems)
    assert not report.ok


def test_an_empty_section_name_turns_the_feature_off(tmp_path: Path) -> None:
    """Rule: with outside_code_section empty nothing is read; the listed card stays missing."""
    report = _report(tmp_path, "A1", "", {"deploy/compose.yml"})
    assert report.missing == ["T55"]
