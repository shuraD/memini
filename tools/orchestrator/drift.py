"""Drift check: every unbuilt ticket and its spec must still ask for its whole capability lines.

Owner 2026-11-27: "check Drift this is important otherwise we will not built wha tis expected ot
build , we should have capabilities that u should vladiate agaist it". baseline-03-19's spec had
quietly dropped part of its capability (the attribute text, the second vector's name); nothing
compared a spec with the approved capability lines before a coder ran.

One read-only agent call per ticket of the approved splits that is not merged or withdrawn. It
reads the ticket text, its spec when the spec stage wrote one, and the whole capability row of each
card line the ticket names (``<cards_dir>/../capabilities/<area>.md``: version, capability, how it
works, evidence). It answers, per line, kept, weakened, changed or dropped, with the deciding words.
Nothing is rewritten: the reports go to ``<state_dir>/drift/`` and the summary to ``DRIFT.md``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tools.orchestrator import engine, enqueue, planner, split, stages, state
from tools.orchestrator.config import Config

VERDICTS = ("kept", "weakened", "changed", "dropped")
_ROW_LIMIT = 1500  # characters of one capability row given to the agent


def capability_row(cfg: Config, card_id: str) -> str:
    """Return the whole row of ``card_id`` in its capability file (all cells), or ``""``."""
    name = enqueue.CAPABILITY_FILES.get(card_id[:1])
    path = cfg.cards_dir.parent / "capabilities" / f"{name}.md"
    if not name or not path.is_file():
        return ""
    for row in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if row.lstrip().startswith("|") and cells and cells[0] == card_id[1:]:
            return " | ".join(cells[1:])[:_ROW_LIMIT]
    return ""


def tickets(
    cfg: Config, only: Sequence[str] = ()
) -> list[tuple[split.Line, enqueue.Ticket | None]]:
    """Return the unbuilt tickets of the approved splits with their queue line (None: unqueued)."""
    st = state.State(cfg)
    queued = {t.id: t for t in enqueue.read_tickets(cfg.stages[0].queue)} if cfg.stages else {}
    out = []
    for _, lines in split._approved_splits(cfg):
        for line in lines:
            tid = line.ticket
            if not tid or (only and tid not in only) or st.is_merged(tid):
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


def check(
    cfg: Config, line: split.Line, ticket: enqueue.Ticket | None, ask: Callable[[str], str]
) -> dict[str, Any]:
    """Ask once whether ``line``'s ticket and spec keep its capability lines; return the report."""
    rows = "\n".join(
        f"- {c}: {capability_row(cfg, c) or '(no capability row)'}" for c in line.cards
    )
    prompt = engine.render(
        cfg,
        "drift_check",
        ticket_id=line.ticket,
        ticket=ticket.text if ticket else f"(not queued yet) {line.name}",
        spec=spec_text(cfg, ticket) or "(the spec stage has not written one yet)",
        capabilities=rows or "(the ticket names no card line)",
    )
    answer = ask(prompt)
    found = re.findall(r"\{.*\}", answer, re.DOTALL)
    try:
        report = json.loads(found[0]) if found else {}
    except json.JSONDecodeError:
        report = {}
    rows_out = [r for r in report.get("lines", []) if isinstance(r, dict)]
    for r in rows_out:
        if r.get("verdict") not in VERDICTS:
            r["verdict"] = "unclear"
    return {"ticket": line.ticket, "cards": list(line.cards), "lines": rows_out}


def run(
    cfg: Config,
    only: Sequence[str] = (),
    *,
    workers: int = 4,
    ask: Callable[[str], str] | None = None,
) -> Path:
    """Check every unbuilt ticket (or ``only``); write the reports and ``DRIFT.md``; return it."""
    out_dir = cfg.state_dir / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    asked = ask or (lambda p: planner._ask(cfg, p, step="drift"))
    todo = tickets(cfg, only)

    def one(item: tuple[split.Line, enqueue.Ticket | None]) -> dict[str, Any]:
        line, ticket = item
        report = check(cfg, line, ticket, asked)
        (out_dir / f"{line.ticket}.json").write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8"
        )
        return report

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        reports = list(pool.map(one, todo))
    summary = out_dir / "DRIFT.md"
    summary.write_text(_summary(reports), encoding="utf-8")
    state.ops_log(
        cfg, "drift", "drift_check", f"{len(reports)} tickets checked", report=str(summary)
    )
    return summary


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
        "# Drift check: tickets and specs against the capability lines",
        "",
        f"{len(reports)} tickets checked; lines: {head or 'none'}; not kept: {len(bad)}.",
        "",
        "| ticket | line | verdict | the spec or ticket says | the capability says | why |",
        "|---|---|---|---|---|---|",
    ]
    for tid, r in bad:
        cells = [tid, str(r.get("id", "")), str(r.get("verdict", ""))]
        cells += [str(r.get(k, "")) for k in ("spec_says", "capability_says", "why")]
        lines.append("| " + " | ".join(" ".join(c.split()).replace("|", "/") for c in cells) + " |")
    return "\n".join(lines) + "\n"
