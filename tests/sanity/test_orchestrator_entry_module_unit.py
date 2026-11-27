"""The spec check knows the entry modules the approved layout puts at the package top.

B-orchestrator-040: nine CLI tickets (path src/memini/cli.py) were rejected "paths must lie
inside one module", although ``[layout] entry_modules`` places cli.py at the package top, outside
the layers. A file at the top that is not an entry module is still refused.
"""

# ruff: noqa: F811
from __future__ import annotations

from pathlib import Path

from tests.gates.test_orchestrator_enqueue import cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_stages import _spec_md
from tools.orchestrator import config, spec

REFUSAL = "paths must lie inside one module"


def test_an_entry_module_is_one_module_and_another_top_file_is_not(
    cfg: config.Config, tmp_path: Path
) -> None:
    top = str(Path(next(iter(cfg.module_roots)).rstrip("/")).parent)
    entry = f"{top}/{cfg.layout.entry_modules[0]}"
    path = tmp_path / "T-1.md"
    path.write_text(_spec_md("T-1", paths=[entry]), encoding="utf-8")
    assert not [p for p in spec.check(cfg, spec.load(path), "T-1", set()) if REFUSAL in p]
    path.write_text(_spec_md("T-1", paths=[f"{top}/not_an_entry.py"]), encoding="utf-8")
    assert [p for p in spec.check(cfg, spec.load(path), "T-1", set()) if REFUSAL in p]
