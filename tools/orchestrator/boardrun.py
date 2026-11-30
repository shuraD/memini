"""``board-run``: a role pulls tickets from the board (ready, claim, agent run, finish).

The test writer, the coder and the reviewer (owner 2026-11-29: "i wat the rest agents to use the
board one"). The coder and the reviewer run the existing code stage of ``pipeline`` (two halves
of one run: the coder up to its green, the reviewer from the audit to the merge). A ticket that
has no sealed SPEC.md gets a generated one made from its graph data (:func:`ticket_spec`).

The test writer reuses the spec stage's job (engine call, checkout, "tests fail now" check, lint
autofix, seal) and changes only what differs: the prompt (``tests_from_criteria``), the input (the
ticket's functions with their criteria and DoD from the plan graph), the attempts from config (a
refusal is the next attempt's feedback) and a hold-out directory that is set aside (never deleted)
when it exists.

A failure or dispute of any role goes to ``needs_vprnd``; vp-rnd (``vprnd_one``, prompt
``vprnd_board``) sends it back to the test writer or the coder, to DevOps or to the owner.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from tools.orchestrator import (
    agent_inbox,
    board,
    engine,
    enqueue,
    gates,
    pipeline,
    plangraph,
    planner,
    spec,
    specstage,
    stages,
)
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
        """Return the attempts of the test writer role (config); the 2nd gets the refusal."""
        return self.cfg.board.role("test_writer").attempts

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


def _queue_item(cfg: Config, tid: str) -> stages.StageItem | None:
    """Return the ticket's line of the first stage's queue (its module and text), if any."""
    items = stages.read_stage_queue(cfg.stages[0].queue) if cfg.stages else []
    return next((i for i in reversed(items) if i.task_id == tid), None)


def ticket_spec(cfg: Config, ticket: dict[str, Any], functions: list[dict[str, Any]]) -> Path:
    """Return the spec file of a ticket: its sealed SPEC.md, else one generated from the graph.

    The generated spec (written to the ticket's run dir, never to the repository) is the header
    the pipeline checks plus a body of the functions' graph data, their criteria and DoD.
    """
    tid = str(ticket["id"])
    queued = _queue_item(cfg, tid)
    item = queued or stages.StageItem(tid, "", (), (), str(ticket["name"]))
    sealed = specstage.spec_path(cfg, item)
    if sealed.exists():
        return sealed
    paths = list(dict.fromkeys(f["file"] for f in functions))
    module = item.module or next(
        (m.rsplit("/", 1)[-1] for p in paths if (m := spec.module_unit(cfg, p))), tid
    )
    header = {
        "id": tid,
        "module": module,
        "paths": paths,
        "depends_on": [],  # the board holds the dependencies
        "flag": "",
        "top_caller": enqueue.part(item.title, enqueue.TOP_CALLER),
        "behavior": str(ticket["name"]),
        "interface": "\n".join(f"{f['file']}: {f['signature']}" for f in functions),
        "acceptance": "\n".join(c for f in functions for c in f.get("criteria") or []),
        "out_of_scope": "",
        "size": "ticket",
    }
    body = f"{plangraph.ticket_functions_text(tid)}\n\n{criteria_text(functions)}\n"
    out = cfg.state_dir / "runs" / tid / "SPEC.generated.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    dumped = yaml.safe_dump(header, sort_keys=False, allow_unicode=True, width=100)
    out.write_text(f"---\n{dumped}---\n{body}", encoding="utf-8")
    return out


def code_one(cfg: Config, ticket: dict[str, Any], stage: str) -> tuple[bool, str, float]:
    """Run one half of the code stage on a claimed ticket; return (ok, note, dollars)."""
    tid = ticket["id"]
    want = pipeline.CODED if stage == pipeline.CODE_STAGE else pipeline.MERGED
    try:
        path = ticket_spec(cfg, ticket, plangraph._fetch(tid))
        out = pipeline.run_task(cfg, pipeline.Task(tid, path, stage=stage, worker=f"board-{tid}"))
    except Exception as exc:
        return False, f"unexpected error {type(exc).__name__}: {exc}"[:1500], 0.0
    dollars = cost(cfg.state_dir / "runs" / tid)
    return out.status == want, f"{out.status}: {out.reason}"[:1500], dollars


VPRND_PROMPT = "vprnd_board"
DECISIONS = ("retry_tests", "retry_code", "devops", "owner")


def _history_text(ticket: dict[str, Any]) -> tuple[str, str]:
    """Return (the last failure note, the history as lines) of a ticket."""
    rows = [json.loads(raw) for raw in ticket.get("history") or []]
    lines = [f"{h['at']} {h['from']} -> {h['to']} by {h['by']}: {h['note']}" for h in rows]
    failed = [h for h in rows if h["to"] == ticket.get("status")]
    return (failed[-1]["note"] if failed else "(none)"), "\n".join(lines) or "(none)"


def vprnd_one(cfg: Config, ticket: dict[str, Any]) -> tuple[str, str]:
    """Ask vp-rnd (one engine call, prompt vprnd_board) where a failed ticket goes next.

    Return (the board status to move to, the note); an answer that is no decision goes to the
    owner with the reason. An engine that did not run raises, so the ticket stays with vp-rnd.
    """
    failure, history = _history_text(ticket)
    prompt = engine.render(
        cfg, VPRND_PROMPT, ticket=str(ticket["id"]), title=str(ticket.get("name", "")),
        status=str(ticket.get("status", "")), failure=failure, history=history,
    )  # fmt: skip
    answer = planner._ask(cfg, prompt, step="vp-rnd")
    try:
        found = json.loads(re.findall(r"\{.*\}", answer, re.DOTALL)[0])
        decision, note = str(found["decision"]), str(found["note"]).strip()
        if decision not in DECISIONS:
            raise ValueError(decision)
    except (IndexError, KeyError, TypeError, ValueError):
        return cfg.board.owner, f"vp-rnd gave no usable decision: {answer.strip()[:300]}"
    b = cfg.board
    if decision == "devops":
        agent_inbox.notify(cfg, "devops", f"{ticket['id']}: {note}", sender="vp-rnd")
        return b.owner, f"DevOps: {note}"
    return {"retry_tests": b.retry_tests, "retry_code": b.retry_code, "owner": b.owner}[
        decision
    ], note


def run(
    cfg: Config, driver: Any, role: str, *, max_wave: int = 0, squad: str = "", only: str = ""
) -> list[str]:
    """Loop board-ready, board-claim, the agent run and board-finish; return the report lines."""
    stages_of = {"coder": pipeline.CODE_STAGE, "reviewer": pipeline.REVIEW_STAGE}
    if role not in ("test_writer", "vp_rnd") and role not in stages_of:
        msg = f"board-run: no runner for the role {role!r}"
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
        if role == "vp_rnd":
            try:
                to, note = vprnd_one(cfg, t)
            except planner.EngineDownError as exc:  # nothing was decided: it waits for vp-rnd
                to, note = r.takes, f"the engine did not run: {exc}"[:1500]
            board.finish(driver, cfg.board, t["id"], to, by, note)
            out.append(f"{t['id']}: {to}: {note}")
            if to == r.takes:
                out.append("stopped: the engine did not run (usage limit)")
                break
            continue
        if role == "test_writer":
            ok, note, dollars = run_one(cfg, driver, t, by)
        else:
            ok, note, dollars = code_one(cfg, t, stages_of[role])
        total += dollars
        to = r.then if ok else cfg.board.vprnd  # only vp-rnd moves a ticket to the owner
        board.finish(driver, cfg.board, t["id"], to, by, note)
        out.append(f"{t['id']}: {to}: {note} (${dollars:.4f})")
        if not ok and limit.search(note):
            out.append("stopped: the engine did not run (usage limit)")
            break
    out.append(f"total cost ${total:.4f}")
    return out
