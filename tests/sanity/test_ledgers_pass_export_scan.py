"""The ledgers pass the CI export gate's generic scan, so a ledger row cannot block every slice.

B-orchestrator-042: a bug row quoting a private-network IP (C-20261127-0010) turned the export
gate red on main; every slice then failed "gate export" (baseline-01-07, -03-16, -03-22, -11-02,
-12-02). The hooks run no export scan, so this sanity test is the per-commit check of the ledgers.
"""

from __future__ import annotations

from pathlib import Path

from tools.ci import export_gate

ROOT = Path(__file__).resolve().parents[2]


def test_the_ledgers_have_no_generic_export_finding() -> None:
    allow = export_gate.load_allow(ROOT / "tools" / "ci" / "export-allow.txt")
    found = [
        f
        for path in sorted((ROOT / "ledgers").glob("*.sql"))
        for f in export_gate.scan_text(path.read_text(encoding="utf-8"), path.name, [], allow)
    ]
    assert found == []
