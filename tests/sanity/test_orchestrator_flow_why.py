"""Flow merge says why and where (owner 2026-11-24): every design choice and every merge names
the flows that use it and why; the cheapest option is computed by the machine, not refused.
Pure: documents in a temporary folder, no git, no engine.
"""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import flowmerge, skeletonstats

FLOWS = (
    "| Flow | Step | Functionality | Does | Reads | Writes |\n"
    "|---|---|---|---|---|---|\n"
    "| ingest-file | S1 | A1 | parses: text -> facts | - | - |\n"
    "| ingest-file | S9 | A2 | stores: facts -> ids | - | Entity |\n"
    "| ingest-url | S1 | A1 | parses: text -> facts | - | - |\n"
    "| ingest-url | S9 | A2 | stores: facts -> ids | - | Entity |\n"
)
DESIGN = (
    "\n| Choice | Option | Lines of code | Lines of config | Cost to add one variant "
    "| Maintenance | Used by | Why | Chosen |\n|---|---|---|---|---|---|---|---|---|\n"
)


def _doc(tmp_path: Path, text: str) -> Path:
    doc = tmp_path / "doc.md"
    doc.write_text(text)
    return doc


def test_a_design_choice_names_its_flows_and_why(tmp_path: Path) -> None:
    """Rule 1: every option row has a Why and a Used by of flow ids of the Flows table."""
    text = (
        FLOWS
        + DESIGN
        + (
            "| parsers | one per format | 30 | 0 | 30 lines | release | ingest-file | - | no |\n"
            "| parsers | one + config | 10 | 5 | 2 config lines | config | - | card A1 | yes |\n"
            "| parsers | a library | 8 | 0 | 0 | none | ingest-file, ingest-ftp | 2 lines | no |\n"
        )
    )
    assert flowmerge.design_problems(_doc(tmp_path, text)) == [
        "design choice parsers: option one per format: Why is empty",
        "design choice parsers: option one + config: Used by is empty",
        "design choice parsers: option a library: Used by names ingest-ftp, "
        "which is not a flow of the Flows table",
    ]
    fixed = text.replace("| - | no |", "| 40 lines | no |").replace(
        "| config | - |", "| config | ingest-url |"
    )
    assert flowmerge.design_problems(_doc(tmp_path, fixed), {"ingest-ftp"}) == []


def test_a_merge_names_its_flows_and_why(tmp_path: Path) -> None:
    """Rule 2: a Merges row has a Why and a Used by of flow ids of the Flows table."""
    merges = "\n| Steps | Merged into | Used by | Why |\n|---|---|---|---|\n"
    text = FLOWS + merges + "| S1, S2 | S1 | - | - |\n| S3, S4 | S3 | ingest-ftp | card A1 |\n"
    assert flowmerge.problems(_doc(tmp_path, text), {"A1", "A2"}) == [
        "merge S1, S2 into S1: Used by is empty",
        "merge S1, S2 into S1: Why is empty",
        "merge S3, S4 into S3: Used by names ingest-ftp, which is not a flow of the Flows table",
    ]
    ok = FLOWS + merges + "| S1, S2 | S1 | ingest-file, ingest-url | both parse text |\n"
    assert flowmerge.problems(_doc(tmp_path, ok), {"A1", "A2"}) == []


def test_the_machine_says_whether_the_chosen_option_is_the_cheapest(tmp_path: Path) -> None:
    """Rule 3: total = lines of code + lines of config; the check output and the stats say
    whether the chosen option is the cheapest; a dearer choice is not refused."""
    text = (
        FLOWS
        + DESIGN
        + (
            "| parsers | one per format | 30 | 0 | 30 lines | release | ingest-file | 30 > 15 "
            "| no |\n"
            "| parsers | one + config | 10 | 5 | 2 lines | config | ingest-file | 15 < 30 | yes |\n"
            "| cache | own dict | 40 | 0 | 0 | release | ingest-url | card A2 | yes |\n"
            "| cache | the library | 3 | 1 | 0 | none | ingest-url | no TTL | no |\n"
        )
    )
    doc = _doc(tmp_path, text)
    assert flowmerge.design_problems(doc) == []
    assert flowmerge.cheapest_lines(doc) == [
        "design choice parsers: chosen one + config is the cheapest (15 lines of code + config)",
        "design choice cache: chosen own dict is not the cheapest (40 lines of code + config; "
        "the library has 4)",
    ]
    lines, counts = skeletonstats.design_table([doc, tmp_path / "absent.md"])
    assert counts == {"Design choices": 2, "Design choices not the cheapest": 1}
    assert lines[1:4] == [
        "## Design choices",
        "",
        "| Choice | Chosen | Chosen total | Cheapest option | Cheapest total | Why |",
    ]
    assert lines[5:] == [
        "| parsers | one + config | 15 | one + config | 15 | 15 < 30 |",
        "| cache | own dict | 40 | the library | 4 | card A2 |",
    ]
    assert skeletonstats.design_table([tmp_path / "absent.md"]) == ([], {})
