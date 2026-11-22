"""The capability inventory (owner 2026-11-22, task A) and the skeleton Note check (task D).

``inventory.build`` writes ``capabilities.json`` and ``SUMMARY.md`` from the installed packages,
read with ``ast`` and never imported; a data store is asked only when its URI variable is set
and names this machine, and one that cannot be reached is recorded, never fatal.
``inventory-check`` prints every name the sources or a document use that the inventory lacks.
``inventory.ensure`` rebuilds only when the inventory is missing or older than the files that
declare the environment. Once it is built, the skeleton check refuses a Note without its
functionality line and verdict, and a citation the inventory does not hold.

Every test runs in real temp folders; no real database is used (an unused local port stands in
for a store that is down).
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import neo4j  # noqa: F401  (the project's store driver; imported before any path change)
import pytest
from tools.orchestrator import cli, config, inventory, skeleton, skeletonstage

SITE_FILES = {
    "fakecap/__init__.py": (
        "from pathlib import Path\n\n"
        "Path(__file__).with_name('IMPORTED').write_text('imported')\n"
        "raise RuntimeError('fakecap must never be imported')\n\n\n"
        "def public_fn(x):\n    '''Return x.'''\n    return x\n"
    ),
    "fakecap/broken.py": "def oops(:\n    return\n",
    "fakecap/_speed.cpython-312-darwin.so": "\x00compiled",
    "fakecap-1.0.dist-info/METADATA": (
        "Metadata-Version: 2.1\nName: fakecap\nVersion: 1.0\nSummary: a test package\n"
    ),
}
SRC = (
    "import json\n"
    "from json import qa_not_in_json\n\n"
    "import fakecap\n\n\n"
    "def run():\n"
    "    json.dumps(1)\n"
    "    fakecap.public_fn(1)\n"
    "    return fakecap.qa_missing_attr(qa_not_in_json)\n"
)
DOC = (
    "Uses json.dumps and json.qa_doc_name, cites stdlib/json:loads and stdlib/json:qa_no_cite, "
    "and runs SHOW QAWIDGETS on the store.\n"
)


@dataclass
class Built:
    """One inventory built from a fake package on the path and three stores."""

    root: Path
    site: Path
    cfg: config.Config
    over: dict[str, Any]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _store(uri_env: str) -> dict[str, Any]:
    return {
        "uri_env": uri_env,
        "connect": "neo4j:GraphDatabase.driver",
        "run": "execute_query",
        "options": {"max_transaction_retry_time": 0},
        "queries": ["SHOW PROCEDURES YIELD name"],
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    root = tmp_path_factory.mktemp("inv")
    site = root / "site"
    for rel, text in SITE_FILES.items():
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(text)
    record = [*SITE_FILES, "fakecap-1.0.dist-info/RECORD"]
    (site / "fakecap-1.0.dist-info" / "RECORD").write_text("".join(f"{r},,\n" for r in record))
    repo = root / "r"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "src" / "app" / "__init__.py").write_text("")
    (repo / "src" / "app" / "main.py").write_text(SRC)
    over: dict[str, Any] = {
        "repo": str(repo),
        "state_dir": str(root / "state"),
        "inventory": {
            "src_dirs": ["src"],
            "stores": {"qaunset": _store("QA_INV_UNSET_URI"), "qaremote": _store("QA_INV_FAR")},
        },
    }
    cfg = config.load_config(repo, overrides=over)
    env = {
        "NEO4J_URI": f"bolt://127.0.0.1:{_free_port()}",  # nothing listens there
        "QA_INV_FAR": "bolt://db.example.invalid:7687",
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(site))
        inventory.build(cfg, env)
    return Built(root, site, cfg, over)


def test_build_writes_both_files_reads_packages_without_importing_them(built: Built) -> None:
    """Rule: build writes capabilities.json and SUMMARY.md; a package is read, never imported;
    a file that does not parse and a compiled module are listed."""
    full, summary = inventory.paths(built.cfg)
    assert (full.name, summary.name) == ("capabilities.json", "SUMMARY.md")
    assert full.is_file()
    assert summary.is_file()
    assert "fakecap" in summary.read_text()
    assert not (built.site / "fakecap" / "IMPORTED").exists()
    assert "fakecap" not in sys.modules
    inv = inventory.load(built.cfg)
    assert inv is not None
    entry = inv["distributions"]["fakecap"]
    text = json.dumps(entry)
    assert "public_fn" in text  # read from the source with ast
    assert "fakecap/broken.py" in text  # the unparsable file is listed
    assert "fakecap._speed" in entry["compiled"]


@pytest.mark.parametrize(
    ("store", "state"),
    [("qaunset", "skipped"), ("qaremote", "refused"), ("neo4j", "unreachable")],
)
def test_a_store_is_skipped_refused_or_recorded_unreachable(
    built: Built, store: str, state: str
) -> None:
    """Rule: a store whose URI variable is unset is skipped, one on a host that is not local is
    refused, one that cannot be reached is recorded with its error and the build goes on."""
    inv = inventory.load(built.cfg)
    assert inv is not None
    found = inv["stores"][store]
    assert found["state"] == state
    assert found["error"]


def test_inventory_check_prints_every_unresolved_name_and_exits_1(
    built: Built, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: inventory-check exits 1 and prints each import or attribute of src that does not
    resolve, and each dotted name, citation and SHOW command of --names-from that does not."""
    doc = built.root / "doc.md"
    doc.write_text(DOC)
    argv = ["inventory-check", "--names-from", str(doc), "--config-json", json.dumps(built.over)]
    assert cli.main(argv) == 1
    out = capsys.readouterr().out
    for name in (
        "json.qa_not_in_json",
        "fakecap.qa_missing_attr",
        "json.qa_doc_name",
        "stdlib/json:qa_no_cite",
        "SHOW QAWIDGETS",
    ):
        assert name in out, name
    for name in ("json.dumps", "fakecap.public_fn", "stdlib/json:loads"):
        assert name not in out, name


@pytest.mark.parametrize("source", ["uv.lock", "pyproject.toml"])
def test_ensure_builds_when_missing_or_stale_and_never_without_an_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Rule: the inventory is built when it is missing or older than uv.lock or pyproject.toml,
    is not rebuilt when it is newer, and is never built for a repository with neither file."""
    # only the standard library on the path keeps one build short; the rule is the same
    monkeypatch.setattr(sys, "path", [p for p in sys.path if "site-packages" not in p])
    repo = tmp_path / "r"
    repo.mkdir()
    cfg = config.load_config(repo, overrides={"state_dir": str(tmp_path / "state")})
    full, _ = inventory.paths(cfg)

    assert inventory.ensure(cfg, {}) is False
    assert not full.exists()

    (repo / source).write_text("x\n")
    assert inventory.ensure(cfg, {}) is True
    assert full.is_file()
    assert inventory.ensure(cfg, {}) is False

    old = time.time() - 3600
    os.utime(full, (old, old))
    assert inventory.ensure(cfg, {}) is True
    assert full.stat().st_mtime > old


HEAD_IDS = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)


@pytest.mark.parametrize(
    ("note", "refused"),
    [
        ("-", True),
        ("REUSE", True),
        ("Loads the schema file.", True),
        ("Loads the schema file. NEW", False),
        ("Parses the text. REUSE stdlib/json:loads", False),
        ("Parses the text. REUSE stdlib/json:qa_no_such_fn", True),
        ("Calls the package. EXTEND fakecap/fakecap:public_fn", False),
        ("Calls the package. EXTEND fakecap/fakecap:qa_absent", True),
    ],
)
def test_a_note_needs_its_functionality_line_a_verdict_and_true_citations(
    built: Built, note: str, refused: bool
) -> None:
    """Rule: once the inventory is built, the skeleton check refuses a row whose Note lacks its
    functionality line followed by REUSE, EXTEND or NEW, or cites an entry not in the inventory."""
    doc = built.root / f"skeleton-{abs(hash(note))}.md"
    row = f"| F1 | src/app/x.py | load | def load(): | A1 | app.x:load | - | {note} |\n"
    doc.write_text("# Skeleton\n\n" + HEAD_IDS + row)
    rows, _ = skeleton.read(doc)
    problems = [p for p in skeletonstage.method_problems(built.cfg, doc, rows) if "F1" in p]
    assert bool(problems) is refused, problems
