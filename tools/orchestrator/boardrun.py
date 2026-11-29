"""``board-run``: a role pulls tickets from the board (ready, claim, agent run, finish).

Only the test writer exists (owner 2026-11-29: "do only headen toest for Wave 1"). It reuses the
spec stage's job (engine call, checkout, "tests fail now" check, lint autofix, seal) and changes
only what differs: the prompt (``tests_from_criteria``), the input (the ticket's functions with
their criteria and DoD from the plan graph), one attempt, and a hold-out directory that is set
aside (never deleted) when it exists.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.orchestrator import board, gates, plangraph, specstage, stages
from tools.orchestrator.config import CODE_STAGE, Config, StageSpec
from tools.orchestrator.specstage import _Job, _Stop

PROMPT = "tests_from_criteria"
_ID = re.compile(r"^\s*(\S+)")


def criteria_ids(functions: list[dict[str, Any]]) -> list[str]:
    """Return the criterion ids of the functions (the first word of each criterion)."""
    return [m[1] for f in functions for c in f.get("criteria") or [] if (m := _ID.match(c))]


def criteria_text(functions: list[dict[str, Any]]) -> str:
    """Return the criteria and the definition of done of each function, as prompt text."""
    out = []
    for f in functions:
        out.append(f"Function {f['id']} ({f['name']}):")
        out += [f"  - {c}" for c in f.get("criteria") or []]
        out.append(f"  DoD: {(f.get('dod') or '-').replace(chr(10), ' ')}")
    return "\n".join(out)


class TestsJob(_Job):
    """One ticket's hidden tests, written from its criteria."""

    def __init__(self, cfg: Config, item: stages.StageItem, functions: list[dict[str, Any]]):
        """Keep the ticket's functions and the criterion ids they carry."""
        spec = StageSpec("tests", Path("-"), CODE_STAGE, PROMPT)
        super().__init__(cfg, spec, item)
        self.functions, self.ids = functions, criteria_ids(functions)
        self.sealed: list[str] = []

    def attempts(self) -> int:
        """Return one attempt: at most one per ticket."""
        return 1  # at most one attempt per ticket

    def writable(self) -> list[str]:
        """Return the test paths only (no SPEC.md)."""
        return list(self.cfg.qa_allow)  # test files only: no SPEC.md

    def prompt_values(self) -> dict[str, str]:
        """Return the criteria and DoD text."""
        return {"criteria": criteria_text(self.functions)}

    def preflight(self) -> None:
        """Refuse a ticket whose functions carry no criteria."""
        if not self.ids:
            raise _Stop(specstage.REJECTED, "the ticket's functions have no criteria")

    def _items(self) -> list[str]:
        """Return the criterion ids to cover."""
        return self.ids

    def _file_problems(self) -> tuple[list[str], list[str]]:
        """Return the file problems; a ticket has no SPEC.md."""
        problems, tests = super()._file_problems()
        return [p for p in problems if p != f"no {specstage.SPEC_FILE} written"], tests

    def _make_room(self, dest: Path) -> None:
        """Set an existing hold-out directory aside; never delete it."""
        if dest.exists():  # set aside, never deleted
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            dest.rename(dest.with_name(f"{dest.name}.superseded-criteria-{stamp}"))

    def finish(self, result: list[str]) -> None:
        """Seal the tests as the hold-out (the old one set aside)."""
        self._write_holdout(result)
        self.sealed = result


def record_tests(driver: Any, cfg: Config, ticket: str, ids: list[str]) -> list[str]:
    """Add the sealed files as Test nodes (criteria named) with TESTS links to the functions."""
    base = gates.holdout_dir(cfg, ticket)
    rows, links = [], []
    for p in sorted(base.glob("test_*.py")):
        text = p.read_text(encoding="utf-8")
        doc = text.split('"""')[1].strip().splitlines()[0] if text.startswith('"""') else p.name
        rel = f"{ticket}/{p.name}"
        named = [
            i for i in ids if re.search(rf"(?<![A-Za-z0-9.]){re.escape(i)}(?![A-Za-z0-9])", text)
        ]
        rows.append({"id": rel, "title": doc, "path": str(p), "criteria": named})
        links += [rel]
    with driver.session() as s:
        s.run(plangraph.cypher(plangraph.TEST), rows=rows)
        fns = [
            r["f"]
            for r in s.run(
                "MATCH (f:Function)-[:IMPLEMENTED_BY]->(:Ticket {id: $t}) RETURN f.id AS f",
                t=ticket,
            )
        ]
        s.run(
            plangraph.cypher(plangraph.TESTS),
            rows=[{"a": a, "b": f, "pos": 0, "col": None} for a in links for f in fns],
        )
    return links


def cost(run_dir: Path) -> float:
    """Return the dollars of the agent runs in ``costs.tsv`` of a run directory."""
    f = run_dir / "costs.tsv"
    total = 0.0
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        cells = line.split("\t")
        if len(cells) > 3 and cells[3]:  # noqa: PLR2004 — the cost column
            total += float(cells[3])
    return total


def run_one(cfg: Config, driver: Any, ticket: dict[str, Any], by: str) -> tuple[bool, str, float]:
    """Run the test writer on a claimed ticket; return (ok, note, dollars)."""
    tid = ticket["id"]
    functions = plangraph._fetch(tid)
    module = functions[0]["file"] if functions else ""
    item = stages.StageItem(tid, module, (), (), str(ticket["name"]))
    job = TestsJob(cfg, item, functions)
    try:
        job.go()
        record_tests(driver, cfg, tid, job.ids)
    except _Stop as stop:
        return False, f"{stop.status}: {stop.reason}"[:1500], cost(job.run_dir)
    except Exception as exc:
        return False, f"unexpected error {type(exc).__name__}: {exc}"[:1500], cost(job.run_dir)
    names = ", ".join(Path(t).name for t in job.sealed)
    return True, f"hidden tests sealed: {names}; criteria {len(job.ids)}", cost(job.run_dir)


def run(
    cfg: Config, driver: Any, role: str, *, max_wave: int = 0, squad: str = "", only: str = ""
) -> list[str]:
    """Loop board-ready, board-claim, the agent run and board-finish; return the report lines."""
    if role != "test_writer":
        msg = f"board-run: only the test_writer role is built, not {role!r}"
        raise ValueError(msg)
    r, by = cfg.board.role(role), f"board-run:{role}"
    out, tried, total = [], set(), 0.0
    limit = re.compile(cfg.pause.causes.get("engine:down", r"(?!)"))
    while True:
        found = [
            t
            for t in board.ready(driver, cfg.board, role, squad=squad, max_wave=max_wave)
            if t["id"] not in tried and (not only or t["id"] == only)
        ]
        if not found:
            if only and only not in tried:
                out.append(f"{only}: not ready for {role}")
            break
        t = found[0]
        tried.add(t["id"])
        if not board.claim(driver, cfg.board, role, t["id"], by):
            out.append(f"{t['id']}: claim refused (no longer ready)")
            continue
        ok, note, dollars = run_one(cfg, driver, t, by)
        total += dollars
        board.finish(driver, cfg.board, t["id"], r.then if ok else cfg.board.owner, by, note)
        out.append(f"{t['id']}: {r.then if ok else cfg.board.owner}: {note} (${dollars:.4f})")
        if not ok and limit.search(note):
            out.append("stopped: the engine did not run (usage limit)")
            break
    out.append(f"total cost ${total:.4f}")
    return out
