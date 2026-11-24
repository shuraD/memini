"""The skeleton follows the flow-merge document (owner 2026-11-24): a row names the flow-merge
step(s) it implements (``step <id>`` at the start of its Note), every step has a row, a design
choice is not decided again, an extra merge is listed with its why; stats per step.
Pure: documents in a temporary folder, no git, no engine.
"""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import flowmerge, skeleton, skeletonstats

FLOWS = (
    "| Flow | Step | Functionality | Does | Reads | Writes |\n"
    "|---|---|---|---|---|---|\n"
    "| ingest-file | S1 | A1 | reads: path -> text | - | - |\n"
    "| ingest-file | S2 | A1 | parses: text -> facts | - | - |\n"
    "| ingest-file | S9 | A2 | stores: facts -> ids | - | Entity |\n"
    "| ingest-url | S9 | A2 | stores: facts -> ids | - | Entity |\n"
    "\n| Choice | Option | Lines of code | Lines of config | Cost to add one variant "
    "| Maintenance | Used by | Why | Chosen |\n|---|---|---|---|---|---|---|---|---|\n"
    "| parsers | one per format | 30 | 0 | 30 lines | release | ingest-file | 30 > 15 | no |\n"
    "| parsers | one + config | 10 | 5 | 2 lines | config | ingest-file | 15 < 30 | yes |\n"
)
HEAD = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
ROWS = (
    HEAD + "| F1 | src/app/cli.py | run | def run(): | A1 | app.cli:run | - | step S1; reads |\n"
    "| F2 | src/app/core.py | parse | def parse(): | A1 | app.cli:run | F1 | step S2; parses |\n"
    "| F3 | src/app/core.py | store | def store(): | A2 | app.cli:run | F1 | step S9: stores |\n"
    "| F4 | src/app/core.py | key | def key(): | - | app.cli:run | F3 | a helper |\n"
    "| W1 | src/app/mcp.py | store | def store(): | A2 | app.mcp:store | - | calls F3 |\n"
)
EXTRA = "\n| Steps | Merged into row | Why |\n|---|---|---|\n"


def _problems(tmp_path: Path, rows_text: str) -> list[str]:
    flow, skel = tmp_path / "FLOW.md", tmp_path / "SKELETON.md"
    flow.write_text(FLOWS)
    skel.write_text(rows_text)
    rows, bad = skeleton.read(skel)
    assert bad == []
    return flowmerge.skeleton_problems(flow, skel, rows)


def test_a_row_naming_a_step_not_in_the_flows_table_is_refused(tmp_path: Path) -> None:
    """Rule: a row's step must be a Step of the flow-merge Flows table; helpers need none."""
    assert _problems(tmp_path, ROWS) == []
    bad = ROWS + "| F5 | src/app/core.py | log | def log(): | A2 | app.cli:run | F3 | step S7 |\n"
    assert _problems(tmp_path, bad) == [
        "F5 src/app/core.py log: step S7 is not a step of the flow-merge Flows table"
    ]


def test_a_flow_step_no_row_implements_is_refused(tmp_path: Path) -> None:
    """Rule: every step of the Flows table has a row whose Note starts with it."""
    assert _problems(tmp_path, ROWS.replace("step S2; parses", "parses")) == [
        "flow-merge step S2 (flows ingest-file) is implemented by no row (a Note starting step S2)"
    ]


def test_a_design_choice_decided_otherwise_than_the_flow_merge_is_refused(
    tmp_path: Path,
) -> None:
    """Rule: a skeleton design choice of the same name keeps the flow-merge's chosen option."""
    design = (
        "\n| Choice | Option | Lines of code | Lines of config | Cost to add one variant "
        "| Maintenance | Used by | Why | Chosen |\n|---|---|---|---|---|---|---|---|---|\n"
        "| parsers | one per format | 30 | 0 | 30 lines | release | ingest-file | simple | yes |\n"
        "| parsers | one + config | 10 | 5 | 2 lines | config | ingest-file | 15 < 30 | no |\n"
        "| cache | own dict | 40 | 0 | 0 | release | ingest-url | card A2 | yes |\n"
        "| cache | the library | 3 | 1 | 0 | none | ingest-url | no TTL | no |\n"
    )
    assert _problems(tmp_path, ROWS + design) == [
        "design choice parsers: the skeleton chooses one per format, "
        "the flow-merge document chose one + config"
    ]


def test_an_extra_merge_must_be_listed_with_its_why(tmp_path: Path) -> None:
    """Rule: one row implementing two flow-merge steps is listed in the extra merges table."""
    merged = ROWS.replace("step S1; reads", "step S1, S2; reads").replace(
        "step S2; parses", "parses"
    )
    refused = [
        "F1 src/app/cli.py run: implements steps S1 and S2, a merge the flow-merge document "
        "does not make: list it in | Steps | Merged into row | Why |"
    ]
    assert _problems(tmp_path, merged) == refused
    assert _problems(tmp_path, merged + EXTRA + "| S1, S2 | F1 | - |\n") == refused
    assert _problems(tmp_path, merged + EXTRA + "| S1, S2 | F1 | one read |\n") == []


def test_stats_count_the_flow_steps_and_list_the_rows_per_step(tmp_path: Path) -> None:
    """Rule: Flow steps, Flow steps implemented, Skeleton extra merges; rows per step, a helper
    and an interface wrapper counting for the step they inherit."""
    flow, skel = tmp_path / "FLOW.md", tmp_path / "SKELETON.md"
    flow.write_text(FLOWS)
    skel.write_text(ROWS.replace("step S2; parses", "parses") + EXTRA + "| S1, S9 | F1 | x |\n")
    lines, counts = skeletonstats.step_table(flow, skel)
    assert counts == {"Flow steps": 3, "Flow steps implemented": 2, "Skeleton extra merges": 1}
    assert lines == [
        "",
        "## Functions per flow step",
        "",
        "| Step | Rows |",
        "|---|---|",
        "| S1 | F1, F2 |",
        "| S2 | - |",
        "| S9 | F3, F4, W1 |",
    ]
    assert skeletonstats.step_table(tmp_path / "absent.md", skel) == ([], {})
