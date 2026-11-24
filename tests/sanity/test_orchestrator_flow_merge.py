"""Flow merge (owner 2026-11-24): flows merged bottom-up, design choices computed, every row
serves a functionality, stats per card. Pure: documents in a temporary folder, no git, no engine.
"""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import flowmerge, skeleton, skeletonstats

FLOWS = (
    "| Flow | Step | Functionality | Does | Reads | Writes |\n"
    "|---|---|---|---|---|---|\n"
    "| ingest-file | S1 | A1 | reads a file: path -> text | - | - |\n"
    "| ingest-file | S2 | A1 | parses: text -> facts | - | - |\n"
    "| ingest-file | S9 | A2 | stores: facts -> ids | - | Entity |\n"
    "| ingest-url | S3 | A3 | fetches: url -> html | - | - |\n"
    "| ingest-url | S4 | A3 | parses html: html -> facts | - | - |\n"
    "| ingest-url | S9 | A2 | stores: facts -> ids | - | Entity |\n"
)
KNOWN = {"A1", "A2", "A3"}
DESIGN = FLOWS + (
    "\n| Choice | Option | Lines of code | Lines of config | Cost to add one variant "
    "| Maintenance | Used by | Why | Chosen |\n|---|---|---|---|---|---|---|---|---|\n"
)
HEAD = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
SERVED = (
    HEAD + "| F1 | src/app/cli.py | run | def run(): | A1 | app.cli:run | - | runs. NEW |\n"
    "| F2 | src/app/core.py | parse | def parse(): | - | app.cli:run | F1 | parses. NEW |\n"
    "| F3 | src/app/core.py | split | def split(): | - | app.cli:run | F2 | splits. NEW |\n"
)


def _doc(tmp_path: Path, text: str) -> Path:
    doc = tmp_path / "doc.md"
    doc.write_text(text)
    return doc


def _check(tmp_path: Path, text: str) -> skeleton.Report:
    rows, bad = skeleton.read(_doc(tmp_path, text))
    assert bad == []
    return skeleton.check(rows, "v1", dict.fromkeys(["A1", "A2"], "v1"), {})


def test_flows_meeting_at_one_step_must_merge_their_previous_steps(tmp_path: Path) -> None:
    """Rule: two flows that reach the same step make their previous steps a meeting point."""
    assert flowmerge.problems(_doc(tmp_path, FLOWS), KNOWN) == [
        "flows ingest-file and ingest-url meet at S9: go one level up: merge S2 and S4 "
        "or say why not"
    ]


def test_a_merge_reports_the_level_above_until_a_why_not(tmp_path: Path) -> None:
    """Rule: once merged the previous steps share an id, so the check asks one level up; a
    Not merged row with its reason settles that pair."""
    merged = FLOWS.replace("| S4 |", "| S2 |") + (
        "\n| Steps | Merged into | Used by | Why |\n|---|---|---|---|\n"
        "| S2, S4 | S2 | ingest-file, ingest-url | both parse text |\n"
    )
    assert flowmerge.problems(_doc(tmp_path, merged), KNOWN) == [
        "flows ingest-file and ingest-url meet at S2: go one level up: merge S1 and S3 "
        "or say why not"
    ]
    why_not = merged + "\n| Steps | Why not |\n|---|---|\n| S1, S3 | a file is no URL |\n"
    assert flowmerge.problems(_doc(tmp_path, why_not), KNOWN) == []


def test_a_functionality_must_be_a_card_of_the_scope(tmp_path: Path) -> None:
    """Rule: every card id of a Functionality cell is a card of the scope."""
    text = FLOWS.replace("| S3 | A3 |", "| S3 | A3, Z9 |") + (
        "\n| Steps | Why not |\n|---|---|\n| S2, S4 | text and html |\n"
    )
    assert flowmerge.problems(_doc(tmp_path, text), KNOWN) == [
        "flow ingest-url step S3: card Z9 is not a card of the scope"
    ]


def test_a_design_choice_needs_two_options_numbers_and_one_chosen(tmp_path: Path) -> None:
    """Rule: a choice has at least 2 options, whole numbers of lines, exactly one Chosen yes."""
    text = DESIGN + (
        "| extractors | one class per format | 120 | 0 | 40 lines, 1 file | release "
        "| ingest-file | A1 | yes |\n"
        "| extractors | one extractor + config | many | 10 | 2 config lines | config "
        "| ingest-file | A1 | yes |\n"
        "| retries | the library | 5 | 0 | 0 | none | ingest-url | A3 | no |\n"
    )
    assert flowmerge.design_problems(_doc(tmp_path, text)) == [
        "design choice extractors: option one extractor + config: Lines of code is no number",
        "design choice extractors: 2 options are chosen yes, exactly one must be",
        "design choice retries: 1 option, at least 2 are compared",
        "design choice retries: 0 options are chosen yes, exactly one must be",
    ]


def test_a_chosen_config_longer_than_the_code_it_replaces_is_refused(tmp_path: Path) -> None:
    """Rule: the chosen option's config may not be longer than a replaced option's code."""
    text = DESIGN + (
        "| parsers | one parser per format | 30 | 0 | 30 lines | release | ingest-url | A3 | no |\n"
        "| parsers | one parser + config | 10 | 45 | 9 config lines | config | ingest-url | A3 "
        "| yes |\n"
    )
    assert flowmerge.design_problems(_doc(tmp_path, text)) == [
        "design choice parsers: option one parser + config: config longer than the code it "
        "replaces (45 lines of config, 30 lines of code of one parser per format)"
    ]
    assert flowmerge.design_problems(_doc(tmp_path, text.replace("| 45 |", "| 20 |"))) == []


def test_a_helper_row_inherits_the_cards_of_its_callers(tmp_path: Path) -> None:
    """Rule: a row with Cards - serves the cards of the rows that call it, transitively."""
    report = _check(tmp_path, SERVED)
    assert not [p for p in report.problems if "serves no functionality" in p]


def test_a_row_that_reaches_no_card_is_refused(tmp_path: Path) -> None:
    """Rule: a row with no card whose callers (Used by, transitively) have none is refused."""
    text = SERVED + (
        "| F4 | src/app/cli.py | idle | def idle(): | - | app.cli:idle | - | idles. NEW |\n"
        "| F5 | src/app/core.py | wait | def wait(): | - | app.cli:idle | F4 | waits. NEW |\n"
    )
    report = _check(tmp_path, text)
    assert [p for p in report.problems if "serves no functionality" in p] == [
        "row F4 serves no functionality (no card, none inherited through Used by)",
        "row F5 serves no functionality (no card, none inherited through Used by)",
    ]


def test_stats_compare_rows_per_card_with_inherited_cards(tmp_path: Path) -> None:
    """Rule: --compare counts the rows of each card in both skeletons, inherited cards too."""
    mine = _doc(tmp_path, SERVED)
    ref = tmp_path / "ref.md"
    ref.write_text(
        HEAD + "| R1 | src/a.py | run | def run(): | A1 | a:run | - | x |\n"
        "| R2 | src/a.py | ask | def ask(): | A3 | a:ask | - | x |\n"
    )
    lines, counts = skeletonstats.card_table(mine, ref)
    assert "| A1 | 3 | 1 |" in lines and "| A3 | 0 | 1 |" in lines
    assert counts == {
        "Cards same row count": 0,
        "Cards only in pipeline": 0,
        "Cards only in reference": 1,
    }
    assert skeletonstats.card_table(mine, None) == ([], {})
