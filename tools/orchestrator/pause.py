"""Pause, resume and spend caps: a pipeline-side cause stops tickets instead of burning them.

Owner 2026-11-27: "we have a problem so we should beable to stop all of them and wait till the
fix"; "approve: automatic restart of tickets whose rejection cause is fixed"; "we eed to detect
that if some ticket was try to attem p and fail someting bad happen we need to protect from
spenting the money ... in case if it is critical one impact on all than we need eather to stop
or to pause"; "i do ot want you to spent my moeny code shoudl run in optimal way".

- Every rejection's reason is read into cause ids (``[pause] causes``: id template -> regex, a
  ``{1}`` in the id takes the first group, e.g. ``gate:{1}`` from "gate export failed").
- A pipeline-side cause (``[pause] pipeline_side``, ``{1}`` matches any text) pauses ``scope`` the
  first time it is seen; the same other cause on ``repeat`` tickets in a row pauses it too
  (``repeat_ignore`` never counts: a QA test the coder failed is the coder's). One move to
  devops, one owner inbox line. The ticket, and every ticket of that streak, waits
  (``waiting_fix``): no attempt used, no planner dispute.
- A ``timed`` cause (the usage limit) pauses until the time the engine says it resets
  (``until_pattern``), else for ``wait_minutes``; then the pause lifts by itself.
- While a scope is paused its runners start no new ticket; running ones finish.
- A commit on main whose message has ``<fix_trailer>: <cause id>[, ...]`` (or ``resume``) clears
  those causes: their pauses lift and every waiting ticket whose causes are all cleared is
  released (at most ``max_restarts`` automatic releases per ticket).
- Caps: a ticket whose agent runs since its last release cost ``max_ticket_usd`` or number
  ``max_agent_runs`` stops before the next agent call (``needs_review``; no planner).
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tools.orchestrator import gitops, moves, state
from tools.orchestrator.config import CODE_STAGE, Config

WAITING = "waiting_fix"
TICKET = "ticket"  # cause kind: wait until the named ticket merges
NEEDS_REVIEW = "needs_review"
ALL = "all"

Release = Callable[[str, str, str], bool]  # (task id, reason, stage) -> released


def _path(cfg: Config) -> Path:
    return cfg.state_dir / "pause.json"


def _read(cfg: Config) -> dict[str, Any]:
    path = _path(cfg)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for key in ("paused", "waiting", "restarts", "recent", "cap_base"):
        data.setdefault(key, {})
    data.setdefault("cleared", [])
    return data


def _write(cfg: Config, data: dict[str, Any]) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    state.write_atomic(_path(cfg), json.dumps(data, indent=1, sort_keys=True) + "\n")


def _lock(cfg: Config) -> Any:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    return state.locked(cfg.state_dir / "pause.lock")


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(at: datetime) -> str:
    return at.astimezone(UTC).isoformat(timespec="seconds")


def scope_of(cfg: Config) -> str:
    """Return the scope name of ``cfg``'s queue (its file name)."""
    return cfg.queue.name


def cause_ids(cfg: Config, reason: str) -> list[str]:
    """Return the cause ids ``[pause] causes`` finds in a rejection reason, in order."""
    out: list[str] = []
    for template, pattern in cfg.pause.causes.items():
        for found in re.finditer(pattern, reason):
            groups = found.groups()
            cid = template.replace("{1}", groups[0]) if groups and groups[0] else template
            if cid not in out:
                out.append(cid)
    return out


def _matches(cid: str, templates: tuple[str, ...]) -> bool:
    return any(re.fullmatch(re.escape(t).replace(re.escape("{1}"), ".+"), cid) for t in templates)


def pipeline_side(cfg: Config, cid: str) -> bool:
    """Return True for a cause the coder cannot fix (``[pause] pipeline_side``)."""
    return _matches(cid, cfg.pause.pipeline_side)


def _live(entry: dict[str, Any], now: datetime) -> bool:
    end = entry.get("until")
    return not end or datetime.fromisoformat(end) > now


def paused(cfg: Config, scope: str) -> dict[str, Any] | None:
    """Return the pause that stops ``scope`` (its own or the whole pipeline's), else None."""
    data: dict[str, dict[str, Any]] = _read(cfg)["paused"]
    now = _now()
    for key in (scope, ALL):
        if key in data and _live(data[key], now):
            return data[key]
    return None


def _add(data: dict[str, Any], scope: str, cause: str, by: str, end: str | None) -> None:
    entry = data["paused"].setdefault(scope, {"causes": [], "by": by, "at": _iso(_now())})
    if cause not in entry["causes"]:
        entry["causes"].append(cause)
    entry["cause"] = entry["causes"][0]
    if end:
        entry["until"] = max(end, entry.get("until", end))
    data["cleared"] = [c for c in data["cleared"] if c != cause]


def pause(cfg: Config, scope: str, cause: str, by: str) -> None:
    """Stop ``scope`` (a queue file name or ``all``) for ``cause`` until a fix or resume."""
    with _lock(cfg):
        data = _read(cfg)
        _add(data, scope, cause, by, None)
        _write(cfg, data)
    state.ops_log(cfg, scope, "paused", f"cause {cause}", by=by)


def _clear(data: dict[str, Any], causes: set[str]) -> list[str]:
    """Drop ``causes`` from every pause; return the scopes that are no longer paused."""
    gone = []
    for scope, entry in list(data["paused"].items()):
        entry["causes"] = [c for c in entry["causes"] if c not in causes]
        if entry["causes"]:
            entry["cause"] = entry["causes"][0]
        else:
            gone.append(scope)
            del data["paused"][scope]
    data["cleared"] = sorted(set(data["cleared"]) | causes)
    return gone


def resume(cfg: Config, scope: str, by: str) -> bool:
    """Lift the pause of ``scope`` (its causes count as cleared); False when it was not paused."""
    with _lock(cfg):
        data = _read(cfg)
        gone = data["paused"].pop(scope, None)
        if gone:
            data["cleared"] = sorted(set(data["cleared"]) | set(gone["causes"]))
        _write(cfg, data)
    if gone:
        state.ops_log(cfg, scope, "resumed", f"causes {', '.join(gone['causes'])}", by=by)
    return gone is not None


def until(cfg: Config, reason: str, now: datetime | None = None) -> str:
    """Return when a timed pause ends: the reset time ``reason`` names, else ``wait_minutes``."""
    p = cfg.pause
    now = now or _now()
    found = re.search(p.until_pattern, reason) if p.until_pattern else None
    if found:
        try:
            clock = found.group("time").replace(" ", "").upper()
            parsed = datetime.strptime(clock, "%I:%M%p" if ":" in clock else "%I%p")
            local = now.astimezone(ZoneInfo(found.group("tz")))
            at = local.replace(hour=parsed.hour, minute=parsed.minute, second=0, microsecond=0)
            if at <= local:
                at += timedelta(days=1)
            return _iso(at + timedelta(minutes=p.margin_minutes))
        except (ValueError, IndexError, ZoneInfoNotFoundError):
            pass
    return _iso(now + timedelta(minutes=p.wait_minutes))


def hold(cfg: Config, task_id: str, reason: str, stage: str = CODE_STAGE) -> bool:
    """Decide whether a rejected or failed ticket waits for a fix; record it. True: it waits.

    ``reason`` "" (a merge, a done stage task) breaks a repeat streak.
    """
    p = cfg.pause
    causes = cause_ids(cfg, reason)
    side = [c for c in causes if pipeline_side(cfg, c)]
    counted = [c for c in causes if not _matches(c, p.repeat_ignore)]
    scope = ALL if p.scope == ALL else scope_of(cfg)
    with _lock(cfg):
        data = _read(cfg)
        now = _now()
        recent = [*data["recent"].get(stage, []), {"task": task_id, "causes": counted}]
        recent = recent[-max(p.repeat, 1) :]
        data["recent"][stage] = recent
        active = {c for e in data["paused"].values() if _live(e, now) for c in e["causes"]}
        streak = recent if p.repeat and len(recent) >= p.repeat else []
        common = set(counted).intersection(*(set(r["causes"]) for r in streak)) if streak else set()
        repeated = sorted(common - active - set(side))
        new = [c for c in side if c not in active] + repeated
        blocking = [c for c in causes if c in side or c in active or c in repeated]
        held = [r["task"] for r in streak] if repeated else []
        held = list(dict.fromkeys([*held, task_id])) if blocking else held
        for t in held:
            mine = blocking if t == task_id else repeated
            data["waiting"][t] = {"causes": mine, "stage": stage, "at": _iso(now)}
        for c in new:
            by = "repeat rule" if c in repeated else "first pipeline-side failure"
            _add(data, scope, c, by, until(cfg, reason, now) if _matches(c, p.timed) else None)
        _write(cfg, data)
    if new:
        _announce(
            cfg,
            task_id,
            new=new,
            held=held,
            scope=scope,
            stage=stage,
            end=data["paused"][scope].get("until"),
        )
    return bool(blocking)


def _announce(
    cfg: Config,
    task_id: str,
    *,
    new: list[str],
    held: list[str],
    scope: str,
    stage: str,
    end: str | None,
) -> None:
    where = "the whole pipeline" if scope == ALL else f"queue {scope}"
    how = (
        f"it resumes by itself at {end}"
        if end
        else f"a commit on main with '{cfg.pause.fix_trailer}: {new[0]}' (or `resume`) lifts it"
    )
    text = (
        f"paused {where}: cause {', '.join(new)} ({stage}); waiting: {', '.join(held)}; "
        f"no new ticket starts; {how} and releases the waiting tickets"
    )
    moves.post(cfg, task_id, sender=cfg.worker or "squad", to="devops", kind="tool", text=text)
    state.inbox_append(cfg, task_id, "pipeline paused", 2, text)
    state.ops_log(cfg, task_id, "paused", text, causes=new, held=held)
    for t in held:
        if t == task_id or stage != CODE_STAGE:
            continue
        rec = state.State(cfg).task(t)
        if rec and rec["status"] != WAITING:
            state.State(cfg).update(t, WAITING, reason=f"waiting for the fix of {', '.join(new)}")


def fixed_causes(cfg: Config, since: str, head: str) -> set[str]:
    """Return the cause ids the commits ``since..head`` declare fixed (``<fix_trailer>:``)."""
    text = gitops.out(cfg.repo, "log", "--format=%B", f"{since}..{head}")
    trailer = re.escape(cfg.pause.fix_trailer)
    found = re.findall(rf"^{trailer}:\s*(.+)$", text, re.MULTILINE)
    return {c.strip() for line in found for c in line.split(",") if c.strip()}


def lift(cfg: Config, release: Release) -> list[str]:
    """Clear fixed and expired causes, release the waiting tickets they free; return those."""
    head = gitops.rev(cfg.repo, cfg.main_branch)
    now = _now()
    capped: list[str] = []
    with _lock(cfg):
        data = _read(cfg)
        since = data.get("seen_main") or head
        data["seen_main"] = head
        expired = {c for e in data["paused"].values() if not _live(e, now) for c in e["causes"]}
        fixed = fixed_causes(cfg, since, head) if since != head else set()
        gone = _clear(data, expired | fixed) if expired | fixed else []
        active = {c for e in data["paused"].values() for c in e["causes"]}
        waits = {c for e in data["waiting"].values() for c in e["causes"]}
        cleared = (set(data["cleared"]) | {c for c in waits if _merged(cfg, c)}) - active
        todo = []
        for t, e in list(data["waiting"].items()):
            if not e["causes"] or not set(e["causes"]) <= cleared:
                continue
            del data["waiting"][t]
            n = int(data["restarts"].get(t, 0))
            if n < cfg.pause.max_restarts:
                data["restarts"][t] = n + 1
                todo.append((t, e))
            else:
                capped.append(t)
        _write(cfg, data)
    for t in capped:
        state.inbox_append(cfg, t, "not restarted again", 2, f"{cfg.pause.max_restarts} restarts")
    for scope in gone:
        state.ops_log(
            cfg, scope, "resumed", "causes cleared", fixed=sorted(fixed), expired=sorted(expired)
        )
    out = []
    for t, e in todo:
        why = f"auto-restart: {', '.join(e['causes'])} cleared (main {head[:10]})"
        if release(t, why, e.get("stage", CODE_STAGE)):
            out.append(t)
    return out


def engine_down(cfg: Config, task_id: str, reason: str) -> None:
    """Pause the whole pipeline until the engine's reset: a move agent's engine did not run."""
    cause = "engine:down"
    with _lock(cfg):
        data = _read(cfg)
        _add(data, ALL, cause, "move agent", until(cfg, reason))
        _write(cfg, data)
    state.ops_log(cfg, task_id, "paused", reason, causes=[cause])


def _merged(cfg: Config, cid: str) -> bool:
    """Return True for a ``ticket:<id>`` cause whose ticket is merged (its fix landed)."""
    kind, _, ref = cid.partition(":")
    return kind == TICKET and bool(ref) and state.State(cfg).is_merged(ref)


def _signature(cfg: Config, reason: str) -> str:
    """Return what makes two failures the same: their cause ids, else the reason without numbers."""
    ids = cause_ids(cfg, reason)
    return ",".join(sorted(ids)) if ids else re.sub(r"[\d\s]+", " ", reason)[:160].strip()


def remember_release(cfg: Config, task_id: str, reason: str) -> None:
    """Record the failure a release claims to fix (``again`` compares the next one with it)."""
    if not reason:
        return
    with _lock(cfg):
        data = _read(cfg)
        data.setdefault("released", {})[task_id] = _signature(cfg, reason)
        _write(cfg, data)


def again(cfg: Config, task_id: str, reason: str) -> bool:
    """Return True when ``reason`` is the failure the ticket's last release claimed to fix.

    B-orchestrator-055: tickets were released as fixed and failed the same way again and again;
    such a ticket now stops for review instead of another run. A different failure, or a
    success (``reason`` ""), forgets the release.
    """
    with _lock(cfg):
        data = _read(cfg)
        claimed = data.setdefault("released", {}).pop(task_id, None)
        _write(cfg, data)
    return bool(reason) and claimed is not None and claimed == _signature(cfg, reason)


def waiting_for(cfg: Config, kind: str) -> list[str]:
    """Return the tickets waiting for their own ``<kind>:<ticket>`` cause."""
    data = _read(cfg)
    return [t for t, e in data["waiting"].items() if f"{kind}:{t}" in e["causes"]]


def clear(cfg: Config, cause: str) -> None:
    """Count ``cause`` as cleared: the next lift releases the tickets that wait only for it."""
    with _lock(cfg):
        data = _read(cfg)
        data["cleared"] = sorted({*data["cleared"], cause})
        _write(cfg, data)


DISPUTE = "dispute"  # the waiting stage of a refused re-cut: its release re-sends the dispute


def wait_causes(cfg: Config, task_id: str, causes: list[str], stage: str) -> None:
    """Make ``task_id`` wait for every one of ``causes`` (released when all are cleared)."""
    with _lock(cfg):
        data = _read(cfg)
        data["waiting"][task_id] = {"causes": causes, "stage": stage, "at": _iso(_now())}
        _write(cfg, data)
    state.ops_log(cfg, task_id, "waiting", f"waits for {', '.join(causes)}")


def wait(cfg: Config, task_id: str, cause: str, stage: str = CODE_STAGE) -> None:
    """Make ``task_id`` wait for ``cause`` (``ticket:<id>``: until that ticket merges)."""
    with _lock(cfg):
        data = _read(cfg)
        data["waiting"][task_id] = {"causes": [cause], "stage": stage, "at": _iso(_now())}
        _write(cfg, data)
    if stage == CODE_STAGE:
        state.State(cfg).update(task_id, WAITING, reason=f"waiting for {cause}")
    state.ops_log(cfg, task_id, "waiting", f"waits for {cause}")


def _costs(run_dir: Path) -> tuple[float, int]:
    path = run_dir / "costs.tsv"
    usd, runs = 0.0, 0
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    for line in lines:
        cols = line.split("\t")
        if len(cols) < 3:  # noqa: PLR2004 — step, role, engine[, usd[, models]]
            continue
        runs += 1
        with contextlib.suppress(ValueError):
            usd += float(cols[3]) if len(cols) > 3 and cols[3] else 0.0  # noqa: PLR2004
    return usd, runs


def over_cap(cfg: Config, run_dir: Path) -> str | None:
    """Return why the ticket of ``run_dir`` may run no more agents (its caps), else None."""
    p = cfg.pause
    usd, runs = _costs(run_dir)
    if p.max_ticket_usd_total and usd >= p.max_ticket_usd_total:  # never restarted (B-055)
        return f"ticket cap reached: ${usd:.2f} over all its runs, of ${p.max_ticket_usd_total:.2f}"
    base = _read(cfg)["cap_base"].get(run_dir.name, {})
    usd -= float(base.get("usd", 0.0))
    runs -= int(base.get("runs", 0))
    if p.max_ticket_usd and usd >= p.max_ticket_usd:
        return f"ticket cap reached: ${usd:.2f} of ${p.max_ticket_usd:.2f} since its last release"
    if p.max_agent_runs and runs >= p.max_agent_runs:
        return f"ticket cap reached: {runs} agent runs of {p.max_agent_runs} since its last release"
    return None


def step_capped(cfg: Config, step: str, today: str) -> str | None:
    """Return why move step ``step`` may not run again today (``[pause.step_day_usd]``)."""
    caps = cfg.pause.step_day_usd
    cap = caps.get(step, caps.get("default", 0.0))
    path = cfg.state_dir / "runs" / "moves" / "costs.tsv"
    if not cap or not path.is_file():
        return None
    spent = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) > 3 and cols[0].startswith(today) and cols[1] == step:  # noqa: PLR2004
            with contextlib.suppress(ValueError):
                spent += float(cols[3] or 0.0)
    return f"{step} day cap reached: ${spent:.2f} of ${cap:.2f} today" if spent >= cap else None


def reset_cap(cfg: Config, run_dir: Path) -> None:
    """Start ``run_dir``'s caps again from now (a release gives the ticket a fresh budget)."""
    usd, runs = _costs(run_dir)
    with _lock(cfg):
        data = _read(cfg)
        data["cap_base"][run_dir.name] = {"usd": usd, "runs": runs}
        _write(cfg, data)
