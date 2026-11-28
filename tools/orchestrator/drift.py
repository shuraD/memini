"""Drift check: every ticket and its spec must still ask for its whole Version lines.

Owner 2026-11-27: "check Drift this is important otherwise we will not built wha tis expected ot
build , we should have capabilities that u should vladiate agaist it". baseline-03-19's spec had
quietly dropped part of its capability (the attribute text, the second vector's name); nothing
compared a spec with the approved Version lines before a coder ran (B-orchestrator-051).

One read-only agent call per ticket. It reads the ticket text, its spec when there is one, and
each card line it names with every cell of its Version row (``enqueue.card_text``: the
requirement; the old code, when there is one, is reference only). A line other tickets also
build is listed with those tickets, so a ticket is judged only for its part. It answers, per
line, kept, weakened, changed or dropped, with the deciding words.

Three uses: ``run`` (the ``drift-check`` report, nothing rewritten), ``gate`` (the spec stage
refuses a drifting spec before it is sealed; the code stage holds a ticket whose spec drifts
before any coder runs, cached by the spec's hash) and ``repair_waiting`` (the held tickets go
through the spec stage's repair job, which fixes only the drifting lines).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tools.orchestrator import engine, enqueue, moves, pause, split, stages, state
from tools.orchestrator.config import Config

VERDICTS = ("kept", "weakened", "changed", "dropped")
NOT_KEPT = ("weakened", "changed", "dropped")
CAUSE = "drift"  # the waiting cause of a ticket whose spec drifts: drift:<ticket id>
REASON = "spec drifts from its Version lines"  # matches the [pause.causes] drift:spec pattern


def tickets(
    cfg: Config, only: Sequence[str] = (), *, merged: bool = False
) -> list[tuple[split.Line, enqueue.Ticket | None]]:
    """Return the approved splits' unbuilt (``merged``: merged) tickets with their queue line."""
    st = state.State(cfg)
    queued = {t.id: t for t in enqueue.read_tickets(cfg.stages[0].queue)} if cfg.stages else {}
    out = []
    for _, lines in split._approved_splits(cfg):
        for line in lines:
            tid = line.ticket
            if not tid or (only and tid not in only) or st.is_merged(tid) != merged:
                continue
            if stages.is_withdrawn(cfg, tid):
                continue
            out.append((line, queued.get(tid)))
    return out


def spec_text(cfg: Config, ticket: enqueue.Ticket | None) -> str:
    """Return the spec the spec stage wrote for ``ticket``, or ``""`` before it wrote one."""
    if ticket is None:
        return ""
    module = Path(ticket.module.rstrip("/")).name.removesuffix(".py").replace("_", "-")
    path = cfg.spec_dir / module / f"{ticket.id}.md"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def sharers(cfg: Config) -> dict[str, list[str]]:
    """Return card id -> ``<ticket> (<name>; builds <functions>)`` of every live ticket."""
    out: dict[str, list[str]] = {}
    for _, lines in split._approved_splits(cfg):
        for line in lines:
            if line.ticket and not stages.is_withdrawn(cfg, line.ticket):
                builds = f"; builds {', '.join(line.functions)}" if line.functions else ""
                for c in line.cards:
                    out.setdefault(c, []).append(f"{line.ticket} ({line.name}{builds})")
    return out


def others_text(cfg: Config, ticket_id: str, ids: Sequence[str]) -> str:
    """Return, per card line, the other tickets that build part of it (the names to cite)."""
    shared = sharers(cfg)
    rows = [
        f"- {c}: {'; '.join(o)}"
        for c in ids
        if (o := [s for s in shared.get(c, []) if not s.startswith(f"{ticket_id} ")])
    ]
    return "\n".join(rows) or "(no other ticket builds these lines)"


def check(
    cfg: Config,
    ticket_id: str,
    ticket_text: str,
    spec: str,
    ask: Callable[[str], str],
    *,
    shared: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Ask once whether a ticket and its spec keep its Version lines; return the report."""
    ids, cards = enqueue.card_text(cfg, ticket_text)
    shared = sharers(cfg) if shared is None else shared
    others = [
        f"- {c}: {', '.join(o)}"
        for c in ids
        if (o := [s for s in shared.get(c, []) if not s.startswith(f"{ticket_id} ")])
    ]
    prompt = engine.render(
        cfg,
        "drift_check",
        ticket_id=ticket_id,
        ticket=ticket_text,
        spec=spec or "(the spec stage has not written one yet)",
        capabilities=cards or "(the ticket names no card line)",
        others="\n".join(others) or "(no other ticket builds these lines)",
    )
    answer = ask(prompt)
    found = re.findall(r"\{.*\}", answer, re.DOTALL)
    try:
        report = json.loads(found[0]) if found else {}
    except json.JSONDecodeError:
        report = {}
    rows = [r for r in report.get("lines", []) if isinstance(r, dict)]
    for r in rows:
        if r.get("verdict") not in VERDICTS:
            r["verdict"] = "unclear"
    return {"ticket": ticket_id, "cards": ids, "lines": rows, "spec_sha": _sha(spec)}


def problems(report: dict[str, Any]) -> list[str]:
    """Return one problem per line a report does not find kept (the gate's refusal text)."""
    return [
        f"{REASON}: {r.get('id')} {r['verdict']}: the Version line says "
        f"{r.get('capability_says', '')!r}; the spec says {r.get('spec_says', '')!r}; "
        f"{r.get('why', '')}"
        for r in report["lines"]
        if r["verdict"] in NOT_KEPT
    ]


def gate(
    cfg: Config,
    ticket_id: str,
    ticket_text: str,
    spec: str,
    ask: Callable[[str], str] | None = None,
) -> list[str]:
    """Return why ``spec`` drifts from the ticket's Version lines ([] when it keeps them all).

    The last report is kept in ``<state_dir>/drift/<ticket>.json``; a spec of the same hash is
    not asked again. A ticket with no card line has nothing to drift from.
    """
    if not enqueue.card_text(cfg, ticket_text)[0]:
        return []
    path = cfg.state_dir / "drift" / f"{ticket_id}.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("spec_sha") == _sha(spec):
            return problems(old)
    report = check(cfg, ticket_id, ticket_text, spec, ask or _ask(cfg))
    _save(path, report)
    return problems(report)


def hold(cfg: Config, ticket_id: str, found: Sequence[str]) -> None:
    """Make a code-stage ticket whose spec drifts wait for the repair step (no coder runs)."""
    pause.wait(cfg, ticket_id, f"{CAUSE}:{ticket_id}")
    state.ops_log(cfg, ticket_id, "drift_hold", "; ".join(found)[:1500])


def drifting_lines(cfg: Config, ticket_id: str, spec: str) -> int:
    """Return how many lines the last report of ``spec`` (by hash) finds not kept, -1 unknown."""
    path = cfg.state_dir / "drift" / f"{ticket_id}.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if report.get("spec_sha") != _sha(spec):
        return -1
    return sum(1 for r in report.get("lines", []) if r.get("verdict") in NOT_KEPT)


def repair_waiting(
    cfg: Config,
    repair: Callable[[str], bool],
    rewrite: Callable[[str], bool] | None = None,
) -> list[str]:
    """Repair each ticket waiting for its own drift cause once per spec; return the fixed ones.

    ``repair(ticket)`` runs the spec stage's repair job and returns True when the new spec and
    hidden tests passed every spec-stage check (the drift gate included); its cause is then
    cleared, so the next lift releases the ticket. A spec already tried is never tried again: it
    stays waiting for the planner or the owner (no paid loop).
    """
    fixed = []
    queued = {t.id: t for t in enqueue.read_tickets(cfg.stages[0].queue)} if cfg.stages else {}
    for tid in pause.waiting_for(cfg, CAUSE):
        sha = _sha(spec_text(cfg, queued.get(tid)))
        tried = cfg.state_dir / "drift" / f"{tid}.repair-tried"
        if tried.is_file() and sha in tried.read_text(encoding="utf-8").split():
            continue
        tried.parent.mkdir(parents=True, exist_ok=True)
        before = tried.read_text(encoding="utf-8") if tried.is_file() else ""
        tried.write_text(before + sha + "\n", encoding="utf-8")
        many = drifting_lines(cfg, tid, spec_text(cfg, queued.get(tid)))
        if rewrite is not None and cfg.drift.rewrite_over and many >= cfg.drift.rewrite_over:
            ok = rewrite(tid)  # too far gone to patch: the spec stage writes it again (free here)
        else:
            ok = repair(tid)
        if pause.paused(cfg, pause.ALL) is not None:
            # the engine went down during the repair: it was never tried (B-orchestrator-053)
            tried.write_text(before, encoding="utf-8")
            break
        if ok:
            pause.clear(cfg, f"{CAUSE}:{tid}")
            fixed.append(tid)
    return fixed


def run(
    cfg: Config,
    only: Sequence[str] = (),
    *,
    workers: int = 4,
    merged: bool = False,
    ask: Callable[[str], str] | None = None,
) -> Path:
    """Check every unbuilt (``merged``: merged) ticket or ``only``; return the summary file."""
    out_dir = cfg.state_dir / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    asked = ask or _ask(cfg)
    todo = tickets(cfg, only, merged=merged)
    shared = sharers(cfg)

    def one(item: tuple[split.Line, enqueue.Ticket | None]) -> dict[str, Any]:
        line, ticket = item
        text = ticket.text if ticket else f"{line.name} {' '.join(line.cards)}"
        report = check(cfg, line.ticket, text, spec_text(cfg, ticket), asked, shared=shared)
        _save(out_dir / f"{line.ticket}.json", report)
        return report

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        reports = list(pool.map(one, todo))
    summary = out_dir / ("DRIFT-merged.md" if merged else "DRIFT.md")
    summary.write_text(_summary(reports), encoding="utf-8")
    state.ops_log(
        cfg, "drift", "drift_check", f"{len(reports)} tickets checked", report=str(summary)
    )
    return summary


def send_merged(cfg: Config, owner_words: str, only: Sequence[str] = ()) -> list[str]:
    """Send each merged ticket whose last report drifts to the planner as a ``drift_fix`` move.

    The planner writes a fix ticket that goes through the whole pipeline (spec stage with its
    drift gate, code stage, Verifier). An open drift fix of the same ticket is not sent again.
    """
    sent = []
    for line, ticket in tickets(cfg, only, merged=True):
        path = cfg.state_dir / "drift" / f"{line.ticket}.json"
        report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        found = problems(report) if report else []
        if not found:
            continue
        cards = [r.get("id") for r in report["lines"] if r["verdict"] in NOT_KEPT]
        posted = moves.post_once(
            cfg,
            line.ticket,
            sender="devops",
            to="planner",
            kind="drift_fix",
            text="\n".join(found)[:4000],
            owner_words=owner_words,
            cards=cards,
            module=ticket.module if ticket else "",
        )
        if posted:
            sent.append(line.ticket)
    return sent


def _ask(cfg: Config) -> Callable[[str], str]:
    from tools.orchestrator import planner  # noqa: PLC0415 — planner imports the spec stage

    return lambda p: planner._ask(cfg, p, step="drift")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _save(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state.write_atomic(path, json.dumps(report, indent=1) + "\n")


def _summary(reports: Sequence[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    bad = []
    for rep in reports:
        for r in rep["lines"]:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
            if r["verdict"] != "kept":
                bad.append((rep["ticket"], r))
        missing = set(rep["cards"]) - {r.get("id") for r in rep["lines"]}
        bad += [(rep["ticket"], {"id": c, "verdict": "unanswered"}) for c in sorted(missing)]
    head = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    lines = [
        "# Drift check: tickets and specs against the Version lines",
        "",
        f"{len(reports)} tickets checked; lines: {head or 'none'}; not kept: {len(bad)}.",
        "",
        "| ticket | line | verdict | the spec or ticket says | the Version line says | why |",
        "|---|---|---|---|---|---|",
    ]
    for tid, r in bad:
        cells = [tid, str(r.get("id", "")), str(r.get("verdict", ""))]
        cells += [str(r.get(k, "")) for k in ("spec_says", "capability_says", "why")]
        lines.append("| " + " | ".join(" ".join(c.split()).replace("|", "/") for c in cells) + " |")
    return "\n".join(lines) + "\n"
