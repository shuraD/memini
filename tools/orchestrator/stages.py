"""The stage chain before ``code`` (owner 2026-11-15: "we can have more than 2 queues").

Every stage has its own queue file, its own task records (``stage-<name>.json``) and its own
loop (``run-queue --stage <name>``). A task that passes a stage's checks is handed to the queue
of the next stage; the last one feeds ``code``, the slice pipeline. Stages run side by side:
while a stage loop runs it holds ``locks/stage-<name>.active``, and the ``code`` loop keeps
waiting for new entries until no earlier stage is active.

A stage queue line is::

    <task id> <module path> <depends_on,...|-> <source,...> <one-line task>

Sources are files the stage agent reads (a relative path is relative to the queue file).
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.orchestrator import schedule, state
from tools.orchestrator.config import CODE_STAGE, Config, StageSpec, code_queue_for

ACTIVE, DONE, RELEASED = "active", "done", "released"
_SQUAD = re.compile(r"(?<![\w-])Squad:\s*([\w-]+)")  # enqueue.SQUAD (enqueue imports stages)


def _squad(title: str) -> str:
    """Return the role a stage item's ``Squad:`` part names, or ``""``."""
    found = _SQUAD.search(title)
    return found[1] if found else ""


WITHDRAWN = state.WITHDRAWN  # closed for good: skipped, never a blocker
_FIELDS = 5  # id, module, depends_on, sources, task text (at least one word)


@dataclass(frozen=True)
class StageItem:
    """One line of a stage queue."""

    task_id: str
    module: str
    depends_on: tuple[str, ...]
    sources: tuple[Path, ...]
    title: str


def read_stage_queue(path: Path) -> list[StageItem]:
    """Return the items of a stage queue in order (an absent file is an empty queue)."""
    if not path.exists():
        return []
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = shlex.split(line)
        if len(parts) < _FIELDS:
            msg = f"{path.name}:{n}: expected '<id> <module> <deps|-> <sources> <task text>'"
            raise ValueError(msg)
        deps = () if parts[2] == "-" else tuple(d for d in parts[2].split(",") if d)
        sources = tuple(
            p if p.is_absolute() else path.parent / p
            for p in (Path(s) for s in parts[3].split(",") if s and s != "-")
        )
        items.append(StageItem(parts[0], parts[1], deps, sources, " ".join(parts[4:])))
    return items


def stage(cfg: Config, name: str) -> StageSpec:
    """Return the configured stage ``name`` (``ValueError`` when there is none)."""
    for s in cfg.stages:
        if s.name == name:
            return s
    msg = f"unknown stage {name!r} (configured: {', '.join(s.name for s in cfg.stages) or 'none'})"
    raise ValueError(msg)


class StageState:
    """The task records of one stage: status, reason and history, in ``stage-<name>.json``."""

    def __init__(self, cfg: Config, name: str) -> None:
        """Bind to the stage's record file under ``cfg.state_dir``."""
        self.path = cfg.state_dir / f"stage-{name}.json"
        self.lock = cfg.state_dir / f"stage-{name}.lock"

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        data: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        return data

    def status(self, task_id: str) -> str | None:
        """Return the task's status in this stage, or None when it never ran here."""
        with state.locked(self.lock):
            rec = self._read().get(task_id)
        return str(rec["status"]) if rec else None

    def records(self) -> dict[str, dict[str, Any]]:
        """Return every record of this stage."""
        with state.locked(self.lock):
            return self._read()

    def set(self, task_id: str, status: str, reason: str = "") -> None:
        """Record a status transition (history is kept, never rewritten)."""
        with state.locked(self.lock):
            data = self._read()
            rec = data.setdefault(task_id, {"history": []})
            rec.update(status=status, reason=reason[:1000])
            at = datetime.now(UTC).isoformat(timespec="seconds")
            rec["history"].append({"status": status, "at": at, "reason": reason[:300]})
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)


def _active_lock(cfg: Config, name: str) -> Path:
    return cfg.state_dir / "locks" / f"stage-{name}.active"


@contextlib.contextmanager
def stage_active(cfg: Config, name: str) -> Iterator[None]:
    """Mark the stage loop ``name`` as running for the body (one loop per stage)."""
    with contextlib.ExitStack() as stack:
        if not state._try_lock(stack, _active_lock(cfg, name)):
            msg = f"a run-queue for stage {name} is already running"
            raise state.BusyError(msg)
        yield


def upstream_active(cfg: Config) -> list[str]:
    """Return the stage loops that are running now (they may still feed ``code``)."""
    out = []
    for s in cfg.stages:
        with contextlib.ExitStack() as stack:
            if not state._try_lock(stack, _active_lock(cfg, s.name)):
                out.append(s.name)
    return out


def upstream_pending(cfg: Config) -> list[str]:
    """Return the stage tasks that still have to run (not done, not failed, deps not failed).

    The code loop waits for them, so it neither starts before QA sealed anything nor exits on
    an empty queue while a stage loop has not taken its lock yet (D5).
    """
    out = []
    for s in cfg.stages:
        items = read_stage_queue(s.queue)
        records = StageState(cfg, s.name).records()

        def status(task_id: str, rec: dict[str, Any] = records) -> str | None:
            return (rec.get(task_id) or {}).get("status")

        failed = {
            i.task_id for i in items if status(i.task_id) not in (None, DONE, RELEASED, WITHDRAWN)
        }
        out += [
            f"{s.name}/{i.task_id}"
            for i in items
            if status(i.task_id) in (None, RELEASED) and not failed.intersection(i.depends_on)
        ]
    return out


def handoff(
    cfg: Config, stage_spec: StageSpec, line: str, module: str = "", squad: str = ""
) -> None:
    """Append ``line`` to the queue of the stage after ``stage_spec`` (once per task id).

    Into ``code``, the task goes to the coding queue of its squad (the ticket's ``Squad:`` part,
    from the approved split), else of its work unit (``code_queues``).
    """
    if stage_spec.next == CODE_STAGE:
        target = code_queue_for(cfg, module, squad)
    else:
        target = stage(cfg, stage_spec.next).queue
    task_id = shlex.split(line)[0]
    with state.locked(cfg.state_dir / "locks" / f"queue-{target.name}.lock"):
        target.parent.mkdir(parents=True, exist_ok=True)
        text = target.read_text(encoding="utf-8") if target.exists() else ""
        if any(shlex.split(ln)[:1] == [task_id] for ln in text.splitlines() if ln.strip()):
            return
        sep = "" if not text or text.endswith("\n") else "\n"
        with target.open("a", encoding="utf-8") as fh:
            fh.write(f"{sep}{line}\n")


def _paused(cfg: Config, name: str) -> bool:
    """Return True while a pause stops stage ``name`` (its queue's or the whole pipeline's)."""
    from tools.orchestrator import pause  # noqa: PLC0415  (pause posts moves, which import us)

    return pause.paused(cfg, stage(cfg, name).queue.name) is not None


def run_stage(
    cfg: Config,
    name: str,
    *,
    workers: int,
    launch: Callable[[StageItem], Any],
    pause: float = 2.0,
    lift: Callable[[], Sequence[str]] | None = None,
) -> int:
    """Run stage ``name``'s queue with up to ``workers`` tasks at once; return the exit code.

    A task starts when each dependency is done here (an agent may read its output) or, when it
    is not in this queue, merged on main; a dependency that is neither waits (B-030). A failed
    task holds back only its dependents. The queue is re-read every round, so lines added while
    the loop runs are picked up.
    """
    rec = StageState(cfg, name)
    with stage_active(cfg, name):
        running: dict[str, Any] = {}
        failed: set[str] = set()
        stamp = state.code_stamp()
        while True:
            items = read_stage_queue(stage(cfg, name).queue)
            for task_id, proc in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                del running[task_id]
                if code != 0 or rec.status(task_id) != DONE:
                    failed.add(task_id)
                    print(f"{name}/{task_id}: ended with exit {code}; its dependents wait")
            if lift is not None:
                failed -= set(lift())  # a fix or the reset time released them: they run again
            ids = {i.task_id for i in items}
            done = {i.task_id for i in items if rec.status(i.task_id) == DONE}
            blocked = {
                i.task_id
                for i in items
                if rec.status(i.task_id) not in (None, DONE, RELEASED, WITHDRAWN)
            }
            skipped = {i.task_id for i in items if rec.status(i.task_id) == WITHDRAWN}
            # a dependency outside this queue is met only once it is merged (B-orchestrator-030:
            # a missing ticket blocks its dependents, it is never skipped)
            met = done | _merged_outside(cfg, items, ids)
            cands = [
                schedule.Candidate(
                    i.task_id,
                    (),
                    i.depends_on,
                    schedule.order_key(i.title),
                )
                for i in items
                if i.task_id not in done | blocked | failed | skipped | set(running)
                and (
                    not cfg.pause.only_squad or _squad(i.title) == cfg.pause.only_squad
                )  # owner 2026-11-29 debug mode: one squad only
            ]
            by_id = {i.task_id: i for i in items}
            for task_id in schedule.pick(
                cands,
                merged=met,
                running=dict.fromkeys(running, ()),
                free=0
                if _paused(cfg, name) or state.code_stamp() != stamp  # B-061: new code
                else workers - len(running),
                max_wave=cfg.pause.max_wave,
            ):
                print(f"{name}/{task_id}: started")
                running[task_id] = launch(by_id[task_id])
            if not running:
                break
            time.sleep(pause)
    return _exit(name, items, rec, failed)


def _merged_outside(cfg: Config, items: Sequence[StageItem], ids: set[str]) -> set[str]:
    """Return the dependencies of ``items`` that are not in this queue and are merged on main."""
    st = state.State(cfg)
    return {d for i in items for d in i.depends_on if d not in ids and st.is_merged(d)}


def _exit(name: str, items: Sequence[StageItem], rec: StageState, failed: set[str]) -> int:
    statuses = {i.task_id: rec.status(i.task_id) for i in items}
    bad = sorted(
        t for t, s in statuses.items() if s not in (None, DONE, RELEASED, WITHDRAWN)
    ) or sorted(failed)
    left = [t for t, s in statuses.items() if s in (None, RELEASED) and t not in failed]
    if bad:
        print(f"{name}: failed or blocked: " + ", ".join(bad))
    if left:
        print(f"{name}: waiting on depends_on: " + ", ".join(left))
    if bad:
        return 1
    if left:
        return 3
    print(f"{name}: queue done")
    return 0


def status_lines(cfg: Config) -> list[str]:
    """Return one digest line per stage task (for ``status``)."""
    lines = []
    for s in cfg.stages:
        items = read_stage_queue(s.queue)
        rec = StageState(cfg, s.name)
        records = rec.records()
        lines.append(f"stage {s.name} -> {s.next}: {s.queue} ({len(items)} entries)")
        ids = {i.task_id for i in items}
        merged = _merged_outside(cfg, items, ids)
        for i in items:
            r = records.get(i.task_id)
            status = r["status"] if r else None
            waits = [
                d if d in ids else f"{d} (not queued)"
                for d in i.depends_on
                if (records.get(d) or {}).get("status") != DONE and d not in merged
            ]
            if status == DONE:
                label = "done"
            elif status == WITHDRAWN:
                label = f"withdrawn ({str(r.get('reason', ''))[:120]})" if r else WITHDRAWN
            elif status not in (None, RELEASED):
                label = f"{status} ({str(r.get('reason', ''))[:120]})" if r else str(status)
            elif waits:
                label = f"waiting on {', '.join(waits)}"
            else:
                label = "ready"
            lines.append(f"  {i.task_id}: {label}")
    return lines


def is_withdrawn(cfg: Config, task_id: str) -> bool:
    """Return True when the task was withdrawn in the code state or in any stage."""
    rec = state.State(cfg).task(task_id)
    if rec and rec["status"] == WITHDRAWN:
        return True
    return any(StageState(cfg, s.name).status(task_id) == WITHDRAWN for s in cfg.stages)


def _append(cfg: Config, queue: Path, raw: str) -> None:
    with (
        state.locked(cfg.state_dir / "locks" / f"queue-{queue.name}.lock"),
        queue.open("a", encoding="utf-8") as fh,
    ):
        fh.write(f"{raw}\n")


def relabel(cfg: Config, *, dry: bool = False) -> list[str]:  # noqa: PLR0912 — two queue kinds
    """Write back the ``Squad:`` and ``Order:`` parts a re-cut dropped; move misrouted lines.

    B-orchestrator-062: re-cut tickets lost both parts, so their code-queue line went to the
    default queue (not their squad's) and no wave limit could place them. The approved split is
    the source (each line's squad and Order label). Returns one note per change; nothing is
    deleted (a moved code line is commented out where it was).
    """
    from tools.orchestrator import split  # noqa: PLC0415 — split imports this module

    lines = {line.ticket: line for _, ls in split._approved_splits(cfg) for line in ls}
    notes: list[str] = []
    queue = stage(cfg, cfg.stages[0].name).queue if cfg.stages else None
    if queue is not None and queue.exists():
        out = []
        for raw in queue.read_text(encoding="utf-8").splitlines():
            parts = shlex.split(raw) if raw.strip() and not raw.startswith("#") else []
            line = lines.get(parts[0]) if parts else None
            if line is None or len(parts) < 5:  # noqa: PLR2004 — id, module, deps, sources, text
                out.append(raw)
                continue
            title = " ".join(parts[4:])
            add = []
            if line.squad and not _SQUAD.search(title):
                add.append(f"Squad: {line.squad}.")
            if line.label and not re.search(r"(?<![\w-])Order:\s*\d", title):
                add.append(f"Order: {line.label}.")
            if add:
                title = f"{title.rstrip()} {' '.join(add)}"
                notes.append(f"{parts[0]}: {' '.join(add)}")
            out.append(shlex.join([*parts[:4], title]))
        if not dry:
            with state.locked(cfg.state_dir / "locks" / f"queue-{queue.name}.lock"):
                queue.write_text("\n".join(out) + "\n", encoding="utf-8")
    for q in {c.queue for c in cfg.code_queues.values()}:
        if not q.exists():
            continue
        kept = []
        for raw in q.read_text(encoding="utf-8").splitlines():
            parts = shlex.split(raw) if raw.strip() and not raw.startswith("#") else []
            line = lines.get(parts[0]) if parts else None
            right = code_queue_for(cfg, "", line.squad) if line and line.squad else q
            if line is None or right == q:
                kept.append(raw)
                continue
            kept.append(f"# MOVED to {right.name} (relabel) {raw}")
            if not dry:
                _append(cfg, right, raw)
            notes.append(f"{parts[0]}: moved from {q.name} to {right.name}")
        if not dry:
            with state.locked(cfg.state_dir / "locks" / f"queue-{q.name}.lock"):
                q.write_text("\n".join(kept) + "\n", encoding="utf-8")
    if notes and not dry:
        state.ops_log(cfg, "relabel", "relabel", f"{len(notes)} changes", notes=notes[:50])
    return notes
