"""B-orchestrator-069, owner 2026-11-29: "so i want to remove CARDS ad stay only wiht
the Version"."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config, enqueue

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = """# Versions

## Counts (lines to build)

| Squad | baseline | later |
|---|---|---|
| dev1 llm-tools | 2 | 0 |
| dev2 ingestion | 1 | 1 |

## baseline

| Line | Capability | Squad | Status | Task | Sent |
|---|---|---|---|---|---|
| T2 | The embedding backend can be set apart. | dev1 | not done | - | - |
| T3 | Models come from the environment. | dev1 | done | GR-1 | merged (abc) |
| I1 | A CLI tool ingests a tree. | dev2 | not done | - | - |

## later

| Line | Capability | Squad | Status | Task | Sent |
|---|---|---|---|---|---|
| I9 | A later line. | dev2 | not done | - | - |
"""


def test_cards_come_from_the_version_baseline_without_card_files(tmp_path: Path) -> None:
    caps = tmp_path / "docs" / "capabilities"
    caps.mkdir(parents=True)
    (caps / "VERSIONS.md").write_text(VERSIONS, encoding="utf-8")
    cfg = config.load_config(
        ROOT,
        overrides={
            "state_dir": str(tmp_path / "s"),
            "cards_dir": str(tmp_path / "docs" / "squads"),
        },
        env={},
    )
    found = enqueue.cards(cfg)
    assert {k: (c.squad, c.done) for k, c in found.items()} == {
        "T2": ("llm-tools", False),
        "T3": ("llm-tools", True),
        "I1": ("ingestion", False),
    }
    assert found["T2"].text == "The embedding backend can be set apart."
    assert "I9" not in found
