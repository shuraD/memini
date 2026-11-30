"""The ticket board (owner 2026-11-29: "correct"): status, claims and the 5-minute watcher.

The board lives on the ``Ticket`` nodes of the plan graph. A ticket's ``status`` is the only
stored state; "blocked" is never stored: a ticket is ready for a role when its status is the
role's input status, nobody holds it and every HARD ``DEPENDS_ON`` target is ``done``. Only the
functions below write a status (the ``board-*`` commands); agents never write the database.
``history`` is a list of JSON texts (Neo4j keeps no maps in a list) and is only appended to.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from tools.orchestrator import schedule
from tools.orchestrator.config import Board, BoardRole, Config

WATCH_FILE = "BOARD_WATCH.md"
SEEN_FILE = "board-watch-seen.json"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _entry(at: str, old: str, new: str, by: str, note: str) -> str:
    return json.dumps({"at": at, "from": old, "to": new, "by": by, "note": note})


def _hard_open(done: str) -> str:
    """Return the Cypher condition: a hard dependency of ``t`` is not done."""
    return (
        "EXISTS { MATCH (t)-[d:DEPENDS_ON]->(u:Ticket) "
        f"WHERE d.kind = 'hard' AND coalesce(u.status, '') <> '{done}' }}"
    )


def load(driver: Any) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str, str]]]:
    """Return every ticket (by id, as a dict) and every DEPENDS_ON edge (ticket, target, kind)."""
    with driver.session() as s:
        tickets = {r["t"]["id"]: dict(r["t"]) for r in s.run("MATCH (t:Ticket) RETURN t")}
        edges = [
            (r["a"], r["b"], r["kind"])
            for r in s.run(
                "MATCH (a:Ticket)-[d:DEPENDS_ON]->(b:Ticket) "
                "RETURN a.id AS a, b.id AS b, d.kind AS kind"
            )
        ]
    return tickets, edges


def ready_ids(
    board: Board,
    role: BoardRole,
    tickets: Mapping[str, Mapping[str, Any]],
    edges: Iterable[tuple[str, str, str]],
    *,
    squad: str = "",
    max_wave: int = 0,
) -> list[str]:
    """Return the ids ready for ``role`` in the split's order (pure; "blocked" is computed here)."""
    hard: dict[str, list[str]] = {}
    for a, b, kind in edges:
        if kind == "hard":
            hard.setdefault(a, []).append(b)
    out = []
    for tid, t in tickets.items():
        if t.get("status") != role.takes or t.get("claimed_by"):
            continue
        if (squad and t.get("squad") != squad) or (max_wave and int(t.get("wave") or 0) > max_wave):
            continue
        deps = hard.get(tid, []) if role.waits_hard else []  # the test writer ignores them
        if all(tickets.get(d, {}).get("status") == board.done for d in deps):
            out.append(tid)
    return sorted(out, key=lambda i: schedule.order_key(f"{schedule.ORDER}: {tickets[i]['order']}"))


def ready(
    driver: Any, board: Board, role: str, *, squad: str = "", max_wave: int = 0
) -> list[dict[str, Any]]:
    """Read only: the tickets ready for ``role``, in order."""
    tickets, edges = load(driver)
    ids = ready_ids(board, board.role(role), tickets, edges, squad=squad, max_wave=max_wave)
    return [tickets[i] for i in ids]


def claim(driver: Any, board: Board, role: str, ticket: str, by: str) -> bool:
    """Claim ``ticket`` for ``role`` in one transaction; False when it is no longer ready."""
    r = board.role(role)
    at = _now()
    query = (
        "MATCH (t:Ticket {id: $id}) "
        "WHERE t.status = $takes AND t.claimed_by IS NULL "
        f"{f'AND NOT {_hard_open(board.done)} ' if r.waits_hard else ''}"
        "SET t.status = $to, t.claimed_by = $by, t.claimed_at = $at, t.updated_at = $at, "
        "t.history = coalesce(t.history, []) + [$entry] RETURN t.id AS id"
    )
    to = r.working or r.takes
    entry = _entry(at, r.takes, to, by, f"claimed as {role}")
    with driver.session() as s:
        found = list(s.run(query, id=ticket, takes=r.takes, to=to, by=by, at=at, entry=entry))
    return bool(found)


def finish(  # noqa: PLR0917 — the command's own six words
    driver: Any, board: Board, ticket: str, to: str, by: str, note: str
) -> None:
    """Move a ticket to ``to`` and release its claim; the history gains one entry."""
    if to not in board.statuses:
        msg = f"board-finish: {to!r} is not a status ({', '.join(board.statuses)})"
        raise ValueError(msg)
    _write(driver, [ticket], to, by, note)


def set_status(driver: Any, board: Board, tickets: Sequence[str], status: str, words: str) -> None:
    """Set the status of tickets (the owner's command); refused without the owner's words."""
    if not words.strip():
        msg = "board-set: --owner-words is required"
        raise ValueError(msg)
    if status not in board.statuses:
        msg = f"board-set: {status!r} is not a status ({', '.join(board.statuses)})"
        raise ValueError(msg)
    _write(driver, tickets, status, "owner", words)


def _write(driver: Any, tickets: Sequence[str], to: str, by: str, note: str) -> None:
    at = _now()
    with driver.session() as s:
        for tid in tickets:
            rows = list(s.run("MATCH (t:Ticket {id: $id}) RETURN t.status AS old", id=tid))
            if not rows:
                msg = f"board: no ticket {tid!r}"
                raise ValueError(msg)
            old = rows[0]["old"] or "unset"
            s.run(
                "MATCH (t:Ticket {id: $id}) SET t.status = $to, t.claimed_by = null, "
                "t.claimed_at = null, t.updated_at = $at, "
                "t.history = coalesce(t.history, []) + [$entry]",
                id=tid, to=to, at=at, entry=_entry(at, str(old), to, by, note),
            )  # fmt: skip


# ------------------------------------------------------------------ the watcher
def _age(at: str, now: datetime) -> timedelta:
    return now - datetime.fromisoformat(at) if at else timedelta.max


def _last_activity(board: Board, role: BoardRole, tickets: Mapping[str, Mapping[str, Any]]) -> str:
    """Return the newest history time of a claim or a finish of ``role`` ("" when none)."""
    mine = {role.takes, role.working} - {""}
    latest = ""
    for t in tickets.values():
        for raw in t.get("history") or []:
            h = json.loads(raw)
            if h["from"] in mine and h["at"] > latest:
                latest = h["at"]
    return latest


def problems(
    board: Board,
    tickets: Mapping[str, Mapping[str, Any]],
    edges: Sequence[tuple[str, str, str]],
    now: datetime,
) -> dict[str, str]:
    """Return the problems of the board as {key: text}; the key is stable while it lasts."""
    out: dict[str, str] = {}
    working = {r.working for r in board.roles if r.working}
    for tid, t in tickets.items():
        if t.get("status") in working and t.get("claimed_by"):
            idle = _age(str(t.get("updated_at") or t.get("claimed_at") or ""), now)
            if idle > timedelta(minutes=board.stuck_minutes):
                out[f"stuck:{tid}:{t.get('claimed_at')}"] = (
                    f"{tid} claimed by {t['claimed_by']} as {t['status']} and not updated for "
                    f"{int(idle.total_seconds() // 60)} min"
                )
        for key, waiting in (("vprnd", board.vprnd), ("owner", board.owner)):
            if t.get("status") == waiting:
                out[f"{key}:{tid}:{t.get('updated_at')}"] = f"{tid} is {waiting}"
    for a, b, kind in edges:
        a_status = tickets.get(a, {}).get("status")
        if (
            kind == "hard"
            and tickets.get(b, {}).get("status") == board.owner
            and a_status != board.done
        ):
            out[f"chain:{a}:{b}"] = f"{a} waits for {b}, which is {board.owner} (the owner)"
    for role in board.roles:
        ids = ready_ids(board, role, tickets, edges)
        if not ids:
            continue
        last = _last_activity(board, role, tickets)
        if _age(last, now) > timedelta(minutes=board.idle_minutes):
            out[f"idle:{role.name}"] = (
                f"role {role.name} is idle: {len(ids)} ready ({', '.join(ids[:5])}) and no claim "
                f"or finish for {board.idle_minutes} min"
            )
    return out


def report(
    board: Board,
    tickets: Mapping[str, Mapping[str, Any]],
    edges: Sequence[tuple[str, str, str]],
    found: Mapping[str, str],
    now: datetime,
) -> str:
    """Return the short Markdown report: counts per status, ready per role, the problems."""
    count = {
        s: sorted(i for i, t in tickets.items() if t.get("status") == s) for s in board.statuses
    }
    lines = [f"# Board watch {now.isoformat(timespec='seconds')}", ""]
    lines += [f"- {s}: {len(ids)}" for s, ids in count.items()]
    unset = sorted(i for i, t in tickets.items() if t.get("status") not in board.statuses)
    lines.append(f"- no board status: {len(unset)}")
    lines += ["", "## Ready"]
    for r in board.roles:
        ids = ready_ids(board, r, tickets, edges)
        lines.append(f"- {r.name}: {len(ids)} {', '.join(ids)}".rstrip())
    lines += ["", "## Problems"]
    lines += [f"- {text}" for text in found.values()] or ["- none"]
    return "\n".join(lines) + "\n"


def watch(driver: Any, cfg: Config, now: datetime | None = None) -> str:
    """Write the report and post each new problem once to the owner inbox; return the report.

    Read only on the board. The posted keys are kept in a file of the state dir; a key that is
    gone is forgotten, so a problem that comes back is posted again.
    """
    from tools.orchestrator import state  # noqa: PLC0415 — only the watcher writes state

    now = now or datetime.now(UTC)
    tickets, edges = load(driver)
    found = problems(cfg.board, tickets, edges, now)
    text = report(cfg.board, tickets, edges, found, now)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    (cfg.state_dir / WATCH_FILE).write_text(text, encoding="utf-8")
    seen_path = cfg.state_dir / SEEN_FILE
    seen: list[str] = json.loads(seen_path.read_text("utf-8")) if seen_path.exists() else []
    for key, line in found.items():
        if key not in seen:
            state.inbox_append(cfg, "board-watch", "board problem", 1, line)
    seen_path.write_text(json.dumps(sorted(found)), encoding="utf-8")
    return text


def watch_file(cfg: Config) -> Path:
    """Return the path of the watcher's report."""
    return cfg.state_dir / WATCH_FILE
