"""Command line of the orchestrator (see ``--help``)."""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.orchestrator import (
    architect,
    board,
    boardrun,
    ci_watch,
    config,
    docfix,
    dockerexec,
    enqueue,
    gates,
    gitops,
    inventory,
    layout,
    metrics,
    moves,
    pause,
    pipeline,
    plangraph,
    planner,
    planstage,
    reconcile,
    schedule,
    schemausage,
    skeleton,
    skeletonstage,
    skeletonsteps,
    spec,
    specstage,
    split,
    stages,
    state,
    vprnd,
    withdraw,
)
from tools.orchestrator.executor import clean_env

EPILOG = f"""\
configuration:
  defaults: {config.DEFAULTS.name} next to this tool (tools/orchestrator/{config.DEFAULTS.name})
  your file: --config <file.toml> or MEMINI_ORCH_CONFIG=<file.toml> (merged over the defaults)
  single paths: MEMINI_ORCH_STATE_DIR, MEMINI_ORCH_HOLDOUT_DIR, MEMINI_ORCH_WORKTREES_DIR,
                MEMINI_ORCH_INBOX, MEMINI_ORCH_QUEUE
  queue line:  <task id> <spec file> [engine|-] [path,path,...]   ('#' starts a comment)
  stage line:  <task id> <module path> <deps|-> <source,...> <one-line task>   (stage queues)
  stages:      run-queue --stage <name> runs one stage, --all runs every stage and code side
               by side; a task that passes a stage moves into the next stage's queue

exit codes: 0 done/merged, 1 rejected, disputed, failed or blocked, 2 usage or config error,
            3 run-queue: entries left that wait on depends_on
"""
_EXIT_WAITING = 3
_UPSTREAM_GRACE_S = 120  # how long the code loop waits for a stage loop that has not started


def _upstream_busy(cfg: config.Config, wait: bool, started: float) -> bool:
    """Return True while a stage loop runs, or (``wait``) stage tasks are still pending (D5)."""
    if stages.upstream_active(cfg):
        return True
    return (
        wait
        and time.monotonic() - started < _UPSTREAM_GRACE_S
        and bool(stages.upstream_pending(cfg))
    )


def _queue_entries(cfg: config.Config) -> list[state.QueueEntry]:
    return state.read_queue(cfg.queue) if cfg.queue.exists() else []


def _repo() -> Path:
    git = shutil.which("git") or "git"
    res = subprocess.run(  # noqa: S603 — fixed git args, no shell
        [git, "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        env=clean_env(),
        check=False,
    )
    return Path(res.stdout.strip() or ".").resolve()


def _config(args: argparse.Namespace) -> config.Config:
    overrides: dict[str, Any] = json.loads(args.config_json) if args.config_json else {}
    return config.load_config(_repo(), config_file=args.config, overrides=overrides)


def _report(outcome: pipeline.Outcome) -> int:
    print(f"{outcome.task_id}: {outcome.status}: {outcome.reason}")
    if outcome.worktree is not None:
        print(f"{outcome.task_id}: worktree left for inspection: {outcome.worktree}")
    return 0 if outcome.status == pipeline.MERGED else 1


def _cmd_run(cfg: config.Config, args: argparse.Namespace) -> int:
    task = pipeline.Task(
        task_id=args.task_id,
        spec=Path(args.spec),
        engine=args.engine,
        paths=tuple(args.paths or ()),
        worker=args.worker,
    )
    return _report(pipeline.run_task(cfg, task))


_FREE = ("released", state.WITHDRAWN)  # a record in one of these never blocks the queue


def _done(st: state.State, task_id: str) -> bool:
    return st.is_merged(task_id)


def _deps(entry: state.QueueEntry) -> tuple[str, ...]:
    try:
        return spec.load(entry.spec).depends_on
    except spec.SpecError:
        return ()  # run_task refuses the spec and reports it


HANDLERS: dict[str, dict[str, moves.Handler]] = {
    "qa": {"test_review": pipeline.review_move},
    "planner": {
        "dispute": planner.dispute,
        "batch_failure": planner.batch_fix,
        "doc_review": docfix.review,
    },
    "architect": {"ask": architect.answer, skeletonstage.KIND: skeletonstage.draft},
    "vp-rnd": {
        "ask": vprnd.answer,
        "stale_test_review": vprnd.review_stale,
        "doc_review": vprnd.review_doc,
        skeletonstage.REVIEW: skeletonstage.review,
    },
}  # role -> move kind -> handler


def _apply_role(cfg: config.Config, args: argparse.Namespace) -> int | None:
    """Point ``args`` at the queue of ``--role`` and its worker count.

    Returns the exit code when the role has no queue to run (2 unknown; planner and devops serve
    the moves sent to them), None when the code or stage loop should run.
    """
    role = cfg.roles.get(args.role)
    if role is None:
        print(f"unknown role {args.role!r} (configured: {', '.join(cfg.roles)})")
        return 2
    if not role.queue:
        moves.serve(cfg, role.name, HANDLERS.get(role.name, {}), once=True)
        return 0
    args.workers = role.workers
    if role.queue in cfg.code_queues:
        args.queue, args.wait_upstream = role.queue, True
    elif role.queue:
        args.stage = role.queue
    return None


def _cmd_run_queue(cfg: config.Config, args: argparse.Namespace) -> int:
    if args.role and (code := _apply_role(cfg, args)) is not None:
        return code
    if args.queue:
        if args.queue not in cfg.code_queues:
            print(f"unknown code queue {args.queue!r} (configured: {', '.join(cfg.code_queues)})")
            return 2
        cfg = dataclasses.replace(cfg, queue=cfg.code_queues[args.queue].queue)
    if args.all:
        return _run_all(cfg, args)
    if args.stage != config.CODE_STAGE:
        return stages.run_stage(
            cfg,
            stages.stage(cfg, args.stage).name,
            workers=max(1, args.workers),
            launch=_stage_launcher(args, args.stage),
            lift=lambda: _lift(cfg),
        )
    workers = min(args.workers, cfg.max_parallel)
    if workers > 1 and cfg.parallel:
        return run_queue_parallel(
            cfg, workers=workers, launch=_launcher(args, cfg), wait_upstream=args.wait_upstream
        )
    if args.workers > 1:
        print(
            "run-queue: parallel runs need the docker executor and max_parallel > 1; one at a time"
        )
    return _run_queue_serial(cfg, args)


def _entry_paths(entry: state.QueueEntry) -> tuple[str, ...]:
    if entry.paths:
        return entry.paths
    try:
        return spec.load(entry.spec).paths
    except spec.SpecError:
        return ()  # run_task refuses the spec and reports it


def _order_labels(cfg: config.Config) -> dict[str, tuple[int, ...]]:
    """Return the ``Order:`` label of each ticket of the first stage queue (the ticket texts)."""
    queue = cfg.stages[0].queue if cfg.stages else None
    tickets = enqueue.read_tickets(queue) if queue and queue.is_file() else []
    return {t.id: key for t in tickets if (key := schedule.order_key(t.text))}


def run_queue_parallel(
    cfg: config.Config,
    *,
    workers: int,
    launch: Callable[[state.QueueEntry], Any],
    pause: float = 2.0,
    wait_upstream: bool = False,
) -> int:
    """Run the queue with up to ``workers`` slices at once; return the exit code.

    A slice starts when its dependencies are merged and its paths overlap no running slice; of
    the ready slices, the approved split's ``Order:`` label decides first (``schedule.pick``). A
    failed or blocked slice holds back only the slices that depend on it (owner 2026-11-15: "it
    should be able to work alone"); the run reports it at the end and exits 1.
    """
    st = state.State(cfg)
    started = time.monotonic()
    entries = _queue_entries(cfg)
    seen = {e.task_id for e in entries}
    failed = _blocked(st, entries)  # only the slices that depend on them wait
    running: dict[str, Any] = {}
    stamp = state.code_stamp()
    while True:
        # an earlier stage may hand new entries over while this loop runs (stage chain)
        entries = state.read_queue(cfg.queue) if cfg.queue.exists() else entries
        new = [e for e in entries if e.task_id not in seen]
        failed |= _blocked(st, new)
        seen |= {e.task_id for e in new}
        by_id = {e.task_id: e for e in entries}
        _reap(st, running, failed)
        failed -= set(_lift(cfg))  # a fix on main released them: they run again
        merged = {e.task_id for e in entries if _done(st, e.task_id)}
        # a dependency may be merged from another work unit's queue (GS-22 needs LP-08)
        merged |= {d for e in entries for d in _deps(e) if _done(st, d)}
        labels = _order_labels(cfg)  # the approved split's order, by task id
        cands = [
            schedule.Candidate(e.task_id, _entry_paths(e), _deps(e), labels.get(e.task_id, ()))
            for e in entries
            if e.task_id not in merged
            and e.task_id not in running
            and e.task_id not in failed
            and not stages.is_withdrawn(cfg, e.task_id)
            and _holdout_ready(cfg, e.task_id)
        ]
        busy = {t: _entry_paths(by_id[t]) for t in running}
        stale = state.code_stamp() != stamp  # B-061: new code: no new ticket in this process
        free = 0 if _paused(cfg) or stale else workers - len(running)
        for task_id in schedule.pick(
            cands, merged=merged, running=busy, free=free, max_wave=cfg.pause.max_wave
        ):
            print(f"{task_id}: started")
            running[task_id] = launch(by_id[task_id])
        if stale and not running:
            print("the orchestrator code changed: a fresh process runs the queue")
            break
        if not running and not _upstream_busy(cfg, wait_upstream, started):
            break
        time.sleep(pause)
    return _batch_done(cfg, entries, _queue_exit(st, entries, failed))


def _stage_launcher(args: argparse.Namespace, stage_name: str) -> Callable[[stages.StageItem], Any]:
    """Return a function that starts one ``stage-run`` of a stage item as its own process."""
    base = [sys.executable, "-m", "tools.orchestrator"]
    if args.config:
        base += ["--config", str(args.config)]
    if args.config_json:
        base += ["--config-json", args.config_json]

    def launch(item: stages.StageItem) -> Any:
        argv = [*base, "stage-run", stage_name, item.task_id]
        return subprocess.Popen(argv, cwd=_repo())  # noqa: S603 — our own CLI, no shell

    return launch


def _run_all(cfg: config.Config, args: argparse.Namespace) -> int:
    """Run every stage loop and the code loop side by side; return the worst exit code."""
    base = [sys.executable, "-m", "tools.orchestrator"]
    if args.config:
        base += ["--config", str(args.config)]
    if args.config_json:
        base += ["--config-json", args.config_json]
    procs = []
    for name in [*(s.name for s in cfg.stages), config.CODE_STAGE]:
        argv = [*base, "run-queue", "--stage", name, "--workers", str(args.workers)]
        if name == config.CODE_STAGE:
            argv.append("--wait-upstream")
        if args.worker:
            argv += ["--worker", args.worker]
        procs.append(subprocess.Popen(argv, cwd=_repo()))  # noqa: S603 — our own CLI
        if name != config.CODE_STAGE:
            time.sleep(1)  # the stage loop takes its active lock before code looks for it
    codes = [p.wait() for p in procs]
    return 1 if 1 in codes else max(codes)


def _cmd_enqueue(cfg: config.Config, args: argparse.Namespace) -> int:
    fix = bool(args.change)
    if fix == bool(args.cards):
        print("enqueue: give --cards, or --change with --owner-words (a structured fix)")
        return 2
    text = ""
    if fix:
        text = enqueue.fix_text(
            cfg,
            args.change,
            args.remove_names,
            args.rename,
            args.owner_words or "",
            context=args.context or "",
            acceptance=args.acceptance,
            done=args.done or "",
            top_caller=args.top_caller,
        )
    _, found = enqueue.enqueue(
        cfg,
        task_id=args.task_id,
        module=args.file,
        card_list=args.cards.split(",") if args.cards else [],
        text=text,
        deps=[d for d in args.deps.split(",") if d],
        sources=[s for s in args.sources.split(",") if s],
        needs=[n for n in args.needs.split(",") if n],
        top_caller=args.top_caller,
    )
    for problem in found:
        print(f"{args.task_id}: refused: {problem}")
    if not found:
        queued = enqueue.read_tickets(cfg.stages[0].queue)
        print(f"{args.task_id}: queued; workers for the batch: {enqueue.workers(queued)}")
    return 1 if found else 0


def _cmd_metrics(cfg: config.Config, args: argparse.Namespace) -> int:
    ids = [i for i in args.ids.split(",") if i] or [e.task_id for e in _queue_entries(cfg)]
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    print(metrics.write(cfg, ids, when))
    return 0


def _skeleton_doc(cfg: config.Config, args: argparse.Namespace) -> Path:
    doc: Path = args.doc or cfg.skeleton.doc(skeletonstage.KIND, args.version)
    return doc


def _cmd_plan(cfg: config.Config, args: argparse.Namespace) -> int:
    """Plan a batch from a brief file, or queue one flow's tickets from the approved split."""
    if args.brief:
        lines = planner.plan(cfg, Path(args.brief))
    elif args.version and args.all and args.check:
        lines = split.check_all(cfg, args.version, _skeleton_doc(cfg, args))
        for line in lines:
            print(line)
        print(f"{len(lines)} ticket(s) refused by the ready gate; nothing queued")
        return 1 if lines else 0
    elif args.version and args.all:
        lines = split.plan_all(
            cfg, args.version, _skeleton_doc(cfg, args), prefix=args.prefix or "", out=args.out
        )
    elif args.version and args.top_caller:
        lines = split.plan_flow(
            cfg,
            args.version,
            args.top_caller,
            _skeleton_doc(cfg, args),
            prefix=args.prefix or "",
            out=args.out,
        )
    else:
        msg = "plan needs --brief, or --version with --top-caller (a flow of the split) or --all"
        raise ValueError(msg)
    for line in lines:
        print(line)
    return 0


def _cmd_plan_import(cfg: config.Config, args: argparse.Namespace) -> int:
    """Load the plan graph (a proof) from VERSIONS, the skeleton, the split and the hold-outs."""
    driver = plangraph.connect(os.environ, cfg.inventory.stores)
    sent = plangraph.load(driver, plangraph.parse(cfg))
    print("sent:", ", ".join(f"{k} {n}" for k, n in sent.items()))
    print("\n".join(plangraph.counts(driver)))
    return 0


def _cmd_plan_check(cfg: config.Config, args: argparse.Namespace) -> int:
    """Print the four gap checks of the plan graph (read only)."""
    print("\n".join(plangraph.check(plangraph.connect(os.environ, cfg.inventory.stores))))
    return 0


def _cmd_plan_export(cfg: config.Config, args: argparse.Namespace) -> int:
    """Write a copy of a skeleton or split whose table rows come from the plan graph; compare."""
    if bool(args.skeleton) == bool(args.split):
        print("plan-export: give exactly one of --skeleton and --split", file=sys.stderr)
        return 2
    driver = plangraph.connect(os.environ, cfg.inventory.stores)
    if args.skeleton:
        print("\n".join(plangraph.export(driver, args.skeleton, args.out)))
    else:
        print("\n".join(plangraph.export_split(driver, args.split, args.out)))
    return 0


def _cmd_plan_tickets(cfg: config.Config, args: argparse.Namespace) -> int:
    """Write each ticket's queue line, its text rendered from the plan graph (queues untouched)."""
    made = plangraph.queue_lines(cfg, plangraph.connect(os.environ, cfg.inventory.stores))
    args.out.write_text("".join(f"{x}\n" for x in made.values()), encoding="utf-8")
    print(f"plan-tickets: {len(made)} tickets written to {args.out}")
    if args.against:
        print("\n".join(plangraph.compare_lines(made, args.against)))
    return 0


def _cmd_plan_set(cfg: config.Config, args: argparse.Namespace) -> int:
    """Set one property of one Function in the plan graph and record the owner's words."""
    driver = plangraph.connect(os.environ, cfg.inventory.stores)
    old, new = plangraph.set_property(driver, args.id, args.property, args.value, args.owner_words)
    state.ops_log(
        cfg, "plan-graph", "plan_set", args.owner_words,
        id=args.id, property=args.property, old=old, new=new, words=args.owner_words,
    )  # fmt: skip
    print(f"plan-set {args.id}.{args.property}: {old!r} -> {new!r}")
    return 0


def _plan_driver(cfg: config.Config) -> Any:
    return plangraph.connect(os.environ, cfg.inventory.stores)


def _cmd_board_ready(cfg: config.Config, args: argparse.Namespace) -> int:
    """List the tickets ready for a role (read only)."""
    found = board.ready(
        _plan_driver(cfg), cfg.board, args.role, squad=args.squad, max_wave=args.max_wave
    )
    for t in found:
        print(f"{t['id']}\t{t['squad']}\twave {t['wave']}\t{t['name']}")
    print(f"{len(found)} ready for {args.role}")
    return 0


def _cmd_board_claim(cfg: config.Config, args: argparse.Namespace) -> int:
    """Claim a ticket for a role in one transaction."""
    ok = board.claim(_plan_driver(cfg), cfg.board, args.role, args.ticket, args.by)
    print(f"board-claim {args.ticket}: {'claimed' if ok else 'refused (not ready or held)'}")
    return 0 if ok else 1


def _cmd_board_finish(cfg: config.Config, args: argparse.Namespace) -> int:
    """Move a ticket to a status and release its claim."""
    board.finish(_plan_driver(cfg), cfg.board, args.ticket, args.to, args.by, args.note)
    print(f"board-finish {args.ticket}: {args.to}")
    return 0


def _cmd_board_set(cfg: config.Config, args: argparse.Namespace) -> int:
    """Set the status of tickets (the owner's command)."""
    board.set_status(_plan_driver(cfg), cfg.board, args.ticket, args.status, args.owner_words)
    state.ops_log(
        cfg, "board", "board_set", args.owner_words,
        tickets=args.ticket, status=args.status, words=args.owner_words,
    )  # fmt: skip
    print(f"board-set {args.status}: {', '.join(args.ticket)}")
    return 0


def _cmd_board_watch(cfg: config.Config, args: argparse.Namespace) -> int:
    """Write the board report and post new problems to the owner inbox (a plain script)."""
    print(board.watch(_plan_driver(cfg), cfg), end="")
    return 0


def _cmd_board_run(cfg: config.Config, args: argparse.Namespace) -> int:
    """Let a role pull tickets from the board: ready, claim, the agent run, finish."""
    lines = boardrun.run(
        cfg,
        _plan_driver(cfg),
        args.role,
        max_wave=args.max_wave,
        squad=args.squad,
        only=args.ticket,
    )
    print("\n".join(lines))
    return 0


def _cmd_plan_replay(cfg: config.Config, args: argparse.Namespace) -> int:
    """Set again the latest owner plan-set of each function property from the ops ledger."""
    changes = plangraph.replay_changes(cfg.state_dir / state.OPS_LEDGER)
    for line in plangraph.replay(plangraph.connect(os.environ, cfg.inventory.stores), changes):
        print(line)
    state.ops_log(cfg, "plan-graph", "plan_replay", "replay of the ops ledger plan_set records",
                  count=len(changes), changes=[f"{c['id']}.{c['property']}" for c in changes],
                  words=sorted({c["words"] for c in changes}))  # fmt: skip
    print(f"plan-replay: {len(changes)} changes")
    return 0


def _cmd_split(cfg: config.Config, args: argparse.Namespace) -> int:
    """Let the Planner cut the approved skeleton into flows, squads and tickets (the split)."""
    path = split.write(cfg, args.version)
    print(f"split {args.version}: written {path} (content hash {split.digest(path)})")
    print(f'approve: split-approve --version {args.version} --words "<owner words, date>"')
    return 0


def _cmd_split_approve(cfg: config.Config, args: argparse.Namespace) -> int:
    """Record the owner's approval of the split with a snapshot and its hash."""
    sha = split.approve(cfg, args.version, args.words)
    print(f"split {args.version}: approved, content hash {sha}")
    return 0


def _cmd_ready(cfg: config.Config, args: argparse.Namespace) -> int:
    """Run the ready gate over the tickets of a stage queue (default: the first stage)."""
    queue = Path(args.queue) if args.queue else cfg.stages[0].queue
    tickets = enqueue.read_tickets(queue)
    wanted = set(args.ids)
    bad = 0
    for i, ticket in enumerate(tickets):
        if wanted and ticket.id not in wanted:
            continue
        found = enqueue.problems(cfg, ticket, tickets[:i])
        print(f"{ticket.id}: " + ("ready" if not found else "refused"))
        for problem in found:
            print(f"  - {problem}")
        bad += bool(found)
        enqueue.tell_devops(cfg, ticket, found)
        state.ops_log(
            cfg, ticket.id, "ready_gate", "refused: " + "; ".join(found) if found else "ready"
        )
    print(f"workers for the batch: {enqueue.workers(tickets)}")
    return 1 if bad else 0


def _cmd_move(cfg: config.Config, args: argparse.Namespace) -> int:
    move_id = moves.post(
        cfg,
        args.task_id,
        sender=args.sender,
        to=args.to,
        kind=args.kind,
        text=args.text,
        owner_words=args.owner_words or "",
    )
    if args.kind in moves.STOPS:  # the task stops: its open skeleton moves would run first
        moves.supersede(cfg, args.task_id, (skeletonstage.KIND, skeletonstage.REVIEW), move_id)
    print(f"{args.task_id}: moved to {args.to} as {move_id}")
    return 0


def _cmd_doc_fix(cfg: config.Config, args: argparse.Namespace) -> int:
    move_id = docfix.post(
        cfg,
        args.task_id,
        sender=args.sender,
        card=args.card,
        text=args.text,
        why=args.why,
        evidence=args.evidence,
        details=args.details,
    )
    print(f"{args.card}: proposed to the planner as {move_id}; no document was edited")
    return 0


def _cmd_doc_drift(cfg: config.Config, args: argparse.Namespace) -> int:
    del args
    found = docfix.drift(cfg)
    print("\n".join(found) or "card files and VERSIONS.md agree")
    return 1 if found else 0


def _cmd_skeleton_check(cfg: config.Config, args: argparse.Namespace) -> int:
    """Check a skeleton document against its cards, the method rules and (--repo) the code."""
    doc = _skeleton_doc(cfg, args)
    rows, bad = skeleton.read(doc)
    squads = {c.id: c.squad for c in enqueue.cards(cfg).values()}
    cards = [c for c in args.cards.split(",") if c]  # a feature: these cards are the scope
    report = skeleton.check(
        rows,
        args.version,
        skeletonstage._versions(cfg, args.version, cards),
        squads,
        **skeletonstage.outside(cfg, doc),
    )
    report.problems[:0] = bad
    flows = skeletonsteps.flows(cfg, args.version)
    report.problems += skeletonstage.method_problems(cfg, doc, rows, flows=flows)
    if cfg.skeleton.steps:
        report.problems += skeleton.rw_problems(rows)
    print(f"skeleton {doc} against version {args.version}")
    print(skeleton.render(report))
    differs: list[str] = []
    if args.repo:
        differs = skeleton.compare(rows, skeletonstage.source(cfg.repo, "HEAD"))
        print("\n".join([f"code at HEAD of {cfg.repo} ({len(differs)}):", *differs]))
    return 0 if report.ok and not differs else 1


def _print_census(scope: str, items: Mapping[str, schemausage.Item], notes: Sequence[str]) -> None:
    """Print a census: the item count per source, then its notes."""
    counts = ", ".join(
        f"{s} {sum(s in i.sources for i in items.values())}" for s in schemausage.SOURCES
    )
    print(f"schema census {scope}: {len(items)} items ({counts})")
    print("\n".join(notes))


def _print_step(cfg: config.Config, step: str, scope: str, found: Sequence[str]) -> int:
    """Print a step's check result; return its exit code (1: the check fails).

    After the last step run by hand passes, the review is sent (``review_after_steps``).
    """
    print(f"{step} {scope}: " + ("check ok" if not found else f"{len(found)} problems"))
    print("\n".join(found))
    if sent := skeletonstage.review_after_steps(cfg, scope, step, found):
        print(f"skeleton {scope}: every step done, sent to {cfg.skeleton.reviewer} as {sent}")
    return 1 if found else 0


def _stats(cfg: config.Config, scope: str, cards: Sequence[str]) -> None:
    """Rewrite the scope's stats summary after a step and say where it is."""
    print(f"stats: {skeletonstage.stats(cfg, scope, cards)}")


def _cmd_skeleton_stats(cfg: config.Config, args: argparse.Namespace) -> int:
    """Write a scope's stats summary (optionally against the documents of another folder)."""
    cards = [c for c in args.cards.split(",") if c] or skeletonstage.scope_cards(cfg, args.scope)
    out = skeletonstage.stats(cfg, args.scope, cards, args.compare)
    print(out.read_text(encoding="utf-8"), end="")
    print(f"written: {out}")
    return 0


def _cmd_schema_census(cfg: config.Config, args: argparse.Namespace) -> int:
    """Take a scope's schema census: every stored item, kept and written into its document.

    With ``[skeleton] auto_steps`` false the census is the step run by hand: it prints the
    step's check too and exits 1 while that check fails.
    """
    doc = cfg.skeleton.doc(cfg.census.document, args.scope)
    if cfg.skeleton.auto_steps:
        cards = skeletonstage.scope_cards(cfg, args.scope)
        items, notes = schemausage.take(cfg, args.scope, os.environ, cards)
        _print_census(args.scope, items, notes)
        print(f"written: {doc}")
        _stats(cfg, args.scope, skeletonstage.scope_cards(cfg, args.scope))
        return 0
    if waits := skeletonstage.waits_for(cfg, args.scope, args.cmd):
        raise ValueError(waits)
    kept_file = schemausage.path(cfg, args.scope)
    before = kept_file.stat().st_mtime_ns if kept_file.is_file() else None
    cards = skeletonstage.scope_cards(cfg, args.scope)
    found = skeletonstage.run_step(cfg, args.scope, cards, args.cmd)
    kept = schemausage.load(cfg, args.scope)
    if kept is not None and kept_file.stat().st_mtime_ns != before:  # taken by this run
        _print_census(args.scope, *kept)
        print(f"written: {doc}")
    _stats(cfg, args.scope, cards)
    return _print_step(cfg, args.cmd, args.scope, found)


def _cmd_schema_check(cfg: config.Config, args: argparse.Namespace) -> int:
    """Check a scope's schema document against its census, the skeleton and the cards."""
    cards = [c for c in args.cards.split(",") if c] or skeletonstage.scope_cards(cfg, args.scope)
    rows, _ = skeleton.read(cfg.skeleton.doc(skeletonstage.KIND, args.scope))
    found = schemausage.problems(
        cfg, args.scope, rows, skeletonstage.known_ids(cfg, args.scope, cards)
    )
    print(f"schema check {args.scope}: " + ("ok" if not found else f"{len(found)} problems"))
    print("\n".join(found))
    return 1 if found else 0


def _cmd_step(cfg: config.Config, args: argparse.Namespace) -> int:
    """Run one step around the skeleton draft alone, on the current documents; print its check.

    With ``[skeleton] auto_steps`` false it refuses while the previous step is not done.
    """
    if not cfg.skeleton.auto_steps and (
        waits := skeletonstage.waits_for(cfg, args.scope, args.cmd)
    ):
        raise ValueError(waits)
    cards = [c for c in args.cards.split(",") if c] or skeletonstage.scope_cards(cfg, args.scope)
    found = skeletonstage.run_step(cfg, args.scope, cards, args.cmd)
    _stats(cfg, args.scope, cards)
    code = _print_step(cfg, args.cmd, args.scope, found)
    if notes := skeletonsteps.notes(cfg, args.scope, [args.cmd]):
        print("\n".join(notes))
    return code


def _cmd_docs_check(cfg: config.Config, args: argparse.Namespace) -> int:
    """Check the documents the steps around the skeleton write (all of them, or one step's)."""
    sk = cfg.skeleton
    cards = [c for c in args.cards.split(",") if c] or skeletonstage.scope_cards(cfg, args.scope)
    doc = sk.doc(skeletonstage.KIND, args.scope)
    rows, _ = skeleton.read(doc) if doc.is_file() else ([], [])  # a pre-step: no skeleton yet
    only = [args.step] if args.step else list((*sk.pre_steps, *sk.steps) or sk.step)
    known = skeletonstage.known_ids(cfg, args.scope, cards)
    found = skeletonsteps.problems(cfg, args.scope, rows, known, only=only)
    print(
        f"docs check {args.scope} ({', '.join(only)}): "
        + ("ok" if not found else f"{len(found)} problems")
    )
    print("\n".join([*found, *skeletonsteps.notes(cfg, args.scope, only)]))
    return 1 if found else 0


def _cmd_layout_check(cfg: config.Config, args: argparse.Namespace) -> int:
    """Check a skeleton's planned files against the layout rules."""
    doc = cfg.skeleton.doc(skeletonstage.KIND, args.scope)
    rows, _ = skeleton.read(doc)
    found = layout.problems(cfg, doc, rows)
    print(f"layout check {args.scope}: " + ("ok" if not found else f"{len(found)} problems"))
    print("\n".join(found))
    return 1 if found else 0


def _cmd_inventory(cfg: config.Config, args: argparse.Namespace) -> int:
    """Write the capability inventory and its summary; print what was found."""
    del args
    full, summary = inventory.build(cfg, os.environ)
    inv = inventory.load(cfg) or {}
    stores = ", ".join(f"{k}: {v['state']}" for k, v in inv.get("stores", {}).items())
    print(f"inventory: {len(inv.get('distributions', {}))} distributions; stores: {stores or '-'}")
    print(f"written: {full}\nsummary: {summary}")
    return 0


def _cmd_inventory_check(cfg: config.Config, args: argparse.Namespace) -> int:
    """Print every name the sources use (and --names-from cites) that the inventory lacks."""
    inv = inventory.load(cfg)
    if inv is None:
        msg = f"no inventory at {inventory.paths(cfg)[0]}: run inventory first"
        raise ValueError(msg)
    idx = inventory.index(cfg, inv)
    missing = [
        f"{n} ({w})" for n, w in inventory.used(cfg).items() if not inventory.resolves(idx, n)
    ]
    if args.names_from:
        text = args.names_from.read_text(encoding="utf-8")
        missing += [
            f"{n} ({args.names_from})" for n in inventory.missing_names(cfg, inv, idx, text)
        ]
    print("\n".join([f"not in the inventory ({len(missing)}):", *missing]))
    return 1 if missing else 0


def _log_rows(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Return the complete ops-ledger rows after byte ``offset`` and the offset after them."""
    if not path.is_file():
        return [], offset
    with path.open("rb") as fh:
        fh.seek(offset)
        data = fh.read()
    end = data.rfind(b"\n") + 1
    rows = []
    for line in data[:end].decode("utf-8", "replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a broken line is skipped, never fatal for a status view
    return rows, offset + end


def _log_line(row: Mapping[str, Any], width: int) -> str:
    """Return one ops-ledger row as ``HH:MM <target> <action>: <reason>`` cut to ``width``."""
    try:
        at = datetime.fromisoformat(str(row["at"])).astimezone().strftime("%H:%M")
    except (KeyError, ValueError):
        at = "--:--"
    text = f"{at} {row.get('target', '-')} {row.get('action', '-')}: {row.get('reason', '')}"
    return text[:width]


def _cmd_log(cfg: config.Config, args: argparse.Namespace) -> int:
    """Print the last ops-ledger rows one line each (local time); -f keeps printing new ones."""
    path = cfg.state_dir / state.OPS_LEDGER
    width = shutil.get_terminal_size().columns
    rows, offset = _log_rows(path, 0)
    keep = [r for r in rows if not args.task or r.get("target") == args.task]
    for r in keep[-args.n :] if args.n > 0 else ():
        print(_log_line(r, width))
    try:
        while args.follow:
            time.sleep(2)
            rows, offset = _log_rows(path, offset)
            for r in rows:
                if not args.task or r.get("target") == args.task:
                    print(_log_line(r, width), flush=True)
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_skeleton_draft(cfg: config.Config, args: argparse.Namespace) -> int:
    """Ask the author role for the skeleton documents of a scope, or send it review comments."""
    review = args.cmd == "skeleton-review"
    cards = (
        skeletonstage.scope_cards(cfg, args.scope)
        if review
        else [c for c in args.cards.split(",") if c]
    )
    move_id = moves.post(
        cfg,
        skeletonstage.task(args.scope),
        sender=args.sender,
        to=cfg.skeleton.author,
        kind=skeletonstage.KIND,
        text=args.text if review else f"draft the skeleton of {args.scope}",
        scope=args.scope,
        cards=cards,
        comments=review,
        fresh=not review and args.fresh,
        **({"steps": args.steps} if not review and args.steps else {}),
    )
    task = skeletonstage.task(args.scope)
    moves.supersede(cfg, task, (skeletonstage.KIND, skeletonstage.REVIEW), move_id)
    print(f"skeleton {args.scope}: moved to {cfg.skeleton.author} as {move_id}")
    return 0


def _cmd_skeleton_approve(cfg: config.Config, args: argparse.Namespace) -> int:
    """Record the owner's approval (skeleton-approve only), then queue the stub ticket."""
    if args.cmd == "skeleton-approve":
        sha = skeletonstage.approve(cfg, args.scope, args.words)
        print(f"skeleton {args.scope}: approved, content hash {sha}")
    found = skeletonstage.stub(cfg, args.scope, args.ticket, args.file)
    for problem in found:
        print(f"{args.ticket}: refused: {problem}")
    if not found:
        print(f"{args.ticket}: queued (the stubs of the skeleton of {args.scope})")
    return 1 if found else 0


def flow_steps(cfg: config.Config) -> list[tuple[str, list[tuple[str, bool]]]]:
    """Return, per step of the flow, what runs it and whether that exists in this code.

    A command exists when the parser and the command table both have it; a move kind when the
    receiving role has a handler for it; a prompt when its file is there; an engine command when
    an engine defines it. Nothing here is assumed.
    """
    sk = cfg.skeleton
    subs = next(a for a in parser()._actions if isinstance(a, argparse._SubParsersAction))

    def command(name: str) -> tuple[str, bool]:
        return f"command {name}", name in subs.choices and name in _COMMANDS

    def move(role: str, kind: str) -> tuple[str, bool]:
        return f"move {kind} -> {role}", kind in HANDLERS.get(role, {})

    def prompt(name: str) -> tuple[str, bool]:
        return f"prompt {name}.txt", (cfg.prompts_dir / f"{name}.txt").is_file()

    run = skeletonstage.ENGINE_ROLE
    agent = (f"engine command {run}", any(run in e.roles for e in cfg.engines.values()))
    spec_stage = ("stage spec", any(s.kind == "spec" for s in cfg.stages))
    return [
        ("1 scope: the Version names the cards", [command("doc-drift"), command("cards-done")]),
        (
            "2 skeleton: the author drafts and revises",
            [
                command("skeleton-draft"),
                command("skeleton-review"),
                move(sk.author, skeletonstage.KIND),
                prompt("architect_skeleton"),
                agent,
                command("inventory"),
                command("inventory-check"),
                command("layout-check"),
                *(command(n) for n in sk.step),
                *(prompt(st.prompt) for st in sk.step.values() if st.prompt),
                *(prompt(st.rules) for st in sk.step.values() if st.rules),
                command("schema-check"),
                command("docs-check"),
            ],
        ),
        (
            "3 check: the machine, then the reviewer",
            [
                command("skeleton-check"),
                move(sk.reviewer, skeletonstage.REVIEW),
                prompt(skeletonstage.REVIEW),
            ],
        ),
        ("4 approval: the owner's words are recorded", [command("skeleton-approve")]),
        (
            "5 stubs: one ticket, gated against the skeleton",
            [command("skeleton-stub"), command("enqueue"), prompt("skeleton_stub")],
        ),
        (
            "6 cut: work units by top caller",
            [
                command("split"),
                prompt(cfg.split.prompt),
                command("split-approve"),
                command("plan"),
                prompt(cfg.split.ticket_prompt),
                move(sk.author, "ask"),
            ],
        ),
        ("7 spec and hidden test", [spec_stage, command("stage-run"), move("qa", "test_review")]),
        ("8 code: the coder fills the bodies", [command("run-queue"), command("run")]),
        (
            "9 gates, audit, Verifier, merge",
            [("gates", bool(cfg.gates)), prompt("audit"), prompt("verifier"), command("land")],
        ),
        (
            "10 a unit that cannot get green",
            [
                move("planner", "dispute"),
                move("planner", "batch_failure"),
                command("move-cancel"),
                move(sk.author, "ask"),
                move(sk.reviewer, "ask"),
            ],
        ),
    ]


def _cmd_flow_check(cfg: config.Config, args: argparse.Namespace) -> int:
    del args
    bad = 0
    for step, parts in flow_steps(cfg):
        ok = all(found for _, found in parts)
        bad += not ok
        print(f"step {step}: {'ok' if ok else 'MISSING'}")
        print("\n".join(f"  {name}: {'ok' if found else 'MISSING'}" for name, found in parts))
    return 1 if bad else 0


def _cmd_cards_done(cfg: config.Config, args: argparse.Namespace) -> int:
    del args
    heads = (
        "done and proven by a merge",
        "marked done, no proof",
        "proven by a merge, not marked done",
    )
    for head, lines in zip(heads, docfix.cards_done(cfg, split.card_tickets(cfg)), strict=True):
        print(f"{head} ({len(lines)}):")
        print("\n".join(f"  {x}" for x in lines) or "  none")
    return 0


def _cmd_serve_moves(cfg: config.Config, args: argparse.Namespace) -> int:
    found = pause.paused(cfg, pause.ALL)  # a whole-pipeline pause stops the move agents too
    if found:
        print(f"{args.role}: paused ({found['cause']}): no move served")
        return 0
    done = moves.serve(cfg, args.role, HANDLERS.get(args.role, {}), once=True)
    freed = moves.release_answered(cfg)
    print(
        f"{args.role}: {done} move(s) served" + (f"; released {', '.join(freed)}" if freed else "")
    )
    return 0


def _cmd_move_done(cfg: config.Config, args: argparse.Namespace) -> int:
    task = moves.finish_tool(cfg, args.move_id, args.result, "devops")
    print(f"{task}: released; the squad's runner takes it again ({args.move_id} closed)")
    return 0


def _cmd_move_cancel(cfg: config.Config, args: argparse.Namespace) -> int:
    try:
        move = moves.cancel(cfg, args.move_id, args.reason, args.by)
    except KeyError:
        print(f"{args.move_id}: no such move")
        return 1
    except ValueError as err:
        print(err)
        return 1
    print(f"{args.move_id} ({move['kind']}, {move['task']}): cancelled; no runner serves it")
    return 0


def _cmd_ci_wait(cfg: config.Config, args: argparse.Namespace) -> int:
    # gh finds a run only by the full sha: a short one lists nothing and the wait times out
    lines = ci_watch.wait(cfg, gitops.rev(cfg.repo, args.sha), timeout_s=args.timeout)
    print("\n".join(lines))
    return 0 if lines and all("RED" not in x and "no finished" not in x for x in lines) else 1


def _cmd_ci_check(cfg: config.Config, args: argparse.Namespace) -> int:
    for line in ci_watch.check(cfg):
        print(line)
    return 0


def _cmd_mode(cfg: config.Config, args: argparse.Namespace) -> int:
    if args.mode:
        moves.set_mode(cfg, args.role, args.mode)
    print(f"{args.role}: {moves.mode(cfg, args.role)}")
    return 0


def _cmd_moves(cfg: config.Config, args: argparse.Namespace) -> int:
    for m in moves.open_for(cfg, args.role):
        words = m["payload"].get("owner_words")
        print(f"{m['id']}  {m['task']}  {m['kind']}  from {m['from']}\n  {m['text']}")
        if words:
            print(f"  owner words: {words}")
    return 0


def _cmd_move_answer(cfg: config.Config, args: argparse.Namespace) -> int:
    if moves.get(cfg, args.move_id)["kind"] == "tool":
        moves.finish_tool(cfg, args.move_id, args.result, args.by)
    else:
        moves.resolve(cfg, args.move_id, args.result, args.by)
    print(f"{args.move_id}: closed by {args.by}")
    return 0


def _cmd_land(cfg: config.Config, args: argparse.Namespace) -> int:
    changed = reconcile.land(cfg, args.task_id, args.commit)
    print(f"{args.task_id}: merged; queues updated: {', '.join(p.name for p in changed) or 'none'}")
    return 0


def _cmd_stage_run(cfg: config.Config, args: argparse.Namespace) -> int:
    stage_spec = stages.stage(cfg, args.stage)
    job = planstage.PlanJob if stage_spec.kind == "plan" else None
    return specstage.run(cfg, stage_spec, args.task_id, job)


def _holdout_ready(cfg: config.Config, task_id: str) -> bool:
    """Return False while a required hold-out is not written yet: the slice waits, unrecorded."""
    return not cfg.holdout_required or gates.has_holdout(cfg, task_id)


def _blocked(st: state.State, entries: Sequence[state.QueueEntry]) -> set[str]:
    """Return the queue entries that failed in an earlier run and were not released."""
    out = set()
    for entry in entries:
        rec = st.task(entry.task_id)
        if rec and not _done(st, entry.task_id) and rec["status"] not in _FREE:
            print(f"{entry.task_id}: blocked ({rec['status']}): {rec.get('reason', '')}")
            out.add(entry.task_id)
    return out


def _reap(st: state.State, running: dict[str, Any], failed: set[str]) -> None:
    """Collect finished runs: merged ones are done, released ones run again, others failed."""
    for task_id, proc in list(running.items()):
        code = proc.poll()
        if code is None:
            continue
        del running[task_id]
        if code == 0 and _done(st, task_id):
            st.mark_done(task_id)
        elif (st.task(task_id) or {}).get("status") in _FREE:  # a rerun on the latest main
            print(f"{task_id}: released by its run; it runs again")
        else:
            failed.add(task_id)
            print(f"{task_id}: run ended with exit {code}; its dependents wait")


def _batch_done(cfg: config.Config, entries: Sequence[state.QueueEntry], code: int) -> int:
    """After a finished batch, write its metrics into STATUS.md (D10); keep the exit code."""
    if code == 0 and entries:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
        try:
            metrics.write(cfg, [e.task_id for e in entries], stamp)
        except OSError as exc:  # a missing STATUS.md folder never fails a finished batch
            print(f"metrics not written: {exc}")
    return code


def _queue_exit(st: state.State, entries: Sequence[state.QueueEntry], failed: set[str]) -> int:
    """Print the queue summary; return 1 on any failure, 3 when entries wait, else 0."""
    left = [
        e.task_id
        for e in entries
        if not _done(st, e.task_id)
        and e.task_id not in failed
        and (st.task(e.task_id) or {}).get("status") != state.WITHDRAWN
    ]
    if failed:
        print("failed or blocked: " + ", ".join(sorted(failed)))
    if left:
        print("waiting on depends_on: " + ", ".join(left))
    if failed:
        return 1
    if left:
        return _EXIT_WAITING
    print("queue done")
    return 0


def _launcher(args: argparse.Namespace, cfg: config.Config) -> Callable[[state.QueueEntry], Any]:
    """Return a function that starts one ``run`` of an entry as its own process.

    Each run is its own worker (``<worker>-<task id>``): the one-task-per-worker rule then
    holds per run, and parallel runs do not refuse each other.
    """
    base = [sys.executable, "-m", "tools.orchestrator"]
    if args.config:
        base += ["--config", str(args.config)]
    if args.config_json:
        base += ["--config-json", args.config_json]

    def launch(entry: state.QueueEntry) -> Any:
        argv = [*base, "run", entry.task_id, "--spec", str(entry.spec)]
        if entry.engine:
            argv += ["--engine", entry.engine]
        if entry.paths:
            argv += ["--paths", *entry.paths]
        argv += ["--worker", f"{args.worker or cfg.worker}-{entry.task_id}"]
        return subprocess.Popen(argv, cwd=_repo())  # noqa: S603 — our own CLI, no shell

    return launch


def _run_queue_serial(cfg: config.Config, args: argparse.Namespace) -> int:
    st = state.State(cfg)
    started = time.monotonic()
    entries = _queue_entries(cfg)
    ids = {e.task_id for e in entries}
    while True:
        progress, waiting = False, []
        _lift(cfg)
        if _paused(cfg):
            return _EXIT_WAITING
        for entry in entries:
            if _done(st, entry.task_id):
                if entry.task_id not in st.queue_done():
                    st.mark_done(entry.task_id)
                continue
            rec = st.task(entry.task_id)
            if rec and rec["status"] == state.WITHDRAWN:
                continue  # closed for good: neither run nor a blocker
            if rec and rec["status"] not in _FREE:
                print(f"{entry.task_id}: blocked ({rec['status']}): {rec.get('reason', '')}")
                return 1
            missing = [d for d in _deps(entry) if not _done(st, d)]
            if missing:
                waiting.append(f"{entry.task_id} (waits on {', '.join(missing)})")
                continue
            task = pipeline.Task(entry.task_id, entry.spec, entry.engine, entry.paths, args.worker)
            outcome = pipeline.run_task(cfg, task, known_ids=ids)
            if _report(outcome):
                return 1
            st.mark_done(entry.task_id)
            progress = True
        if not progress:
            if not _upstream_busy(cfg, args.wait_upstream, started):
                break
            time.sleep(2)  # a stage may still hand a task over (D5)
            entries = _queue_entries(cfg)
            ids = {e.task_id for e in entries}
    if waiting:
        print("waiting on depends_on: " + "; ".join(waiting))
        return _EXIT_WAITING
    print("queue done")
    return _batch_done(cfg, _queue_entries(cfg), 0)


def _cmd_check_spec(cfg: config.Config, args: argparse.Namespace) -> int:
    st = state.State(cfg)
    known = st.task_ids()
    if cfg.queue.exists():
        known |= {e.task_id for e in state.read_queue(cfg.queue)}
    bad = 0
    for path in args.specs:
        try:
            sp = spec.load(Path(path))
            problems = pipeline.precheck(cfg, sp, sp.task_id, (), known)
        except spec.SpecError as exc:
            problems = [str(exc)]
        for problem in problems:
            print(f"{path}: {problem}")
        if not problems:
            print(f"{path}: ok")
        bad += bool(problems)
    return 1 if bad else 0


_INBOX_HEAD = re.compile(r"^## (.+)$", re.MULTILINE)


def _entry_label(st: state.State, tasks: dict[str, Any], e: state.QueueEntry) -> str:
    rec = tasks.get(e.task_id)
    missing = [d for d in _deps(e) if not _done(st, d)]
    if _done(st, e.task_id):
        return "done"
    if rec and rec["status"] == state.WITHDRAWN:
        return f"withdrawn ({str(rec.get('reason', ''))[:120]})"
    if rec and rec["status"] not in _FREE:
        label = {"disputed": "disputed", "active": "active"}.get(rec["status"], "blocked")
        return label + f" ({rec['status']}: {str(rec.get('reason', ''))[:120]})"
    if missing:
        return f"waiting on {', '.join(missing)}"
    return "ready"


def status_lines(cfg: config.Config) -> list[str]:
    """Return the plain-text digest of the queue, the task states and the inbox."""
    st = state.State(cfg)
    tasks = st.tasks()
    lines = []
    squads = [(n, q.queue) for n, q in cfg.code_queues.items()]
    # the default queue is listed once: under its squad name when a squad reads it
    queues = squads if any(q == cfg.queue for _, q in squads) else [("queue", cfg.queue), *squads]
    seen: set[str] = set()
    for name, path in queues:
        entries = state.read_queue(path) if path.exists() else []
        seen |= {e.task_id for e in entries}
        label_name = "queue" if name == "queue" else f"code queue {name}"
        lines.append(f"{label_name}: {path} ({len(entries)} entries)")
        lines += [f"  {e.task_id}: {_entry_label(st, tasks, e)}" for e in entries]
    for task_id in sorted(set(tasks) - seen):
        lines.append(f"  {task_id}: {tasks[task_id]['status']} (not in the queue)")
    lines += stages.status_lines(cfg)
    heads = _INBOX_HEAD.findall(cfg.inbox.read_text(encoding="utf-8")) if cfg.inbox.exists() else []
    lines.append(f"inbox: {cfg.inbox} ({len(heads)} entries)")
    lines += [f"  {h}" for h in heads]
    return lines


def _cmd_status(cfg: config.Config, args: argparse.Namespace) -> int:
    print("\n".join(status_lines(cfg)))
    try:
        found = reconcile.mismatches(cfg)
    except gitops.GitError as exc:
        found = [f"cannot compare with {cfg.main_branch}: {exc}"]
    print("main/state/queue mismatches: " + ("none" if not found else f"{len(found)}"))
    for line in found:
        print(f"  - {line}")
    return 0


def _cmd_sandbox_pytest(cfg: config.Config, args: argparse.Namespace) -> int:
    """Run pytest on the current directory inside a sandbox container (never on the host).

    This is what the coder's ``Bash(... sandbox-pytest ...)`` rule allows, so the agent CLI
    never runs coder-written code on the host. With executor = local it is refused.
    """
    if cfg.executor != "docker":
        print("sandbox-pytest needs executor = docker (coder code must not run on the host)")
        return 2
    sandbox = dockerexec.build_executor(cfg, cfg.env_allow)
    argv = ["uv", "run", "python", "-P", "-m", "pytest", "-q", "-o", "addopts=", *args.pytest_args]
    res = sandbox.run(argv, cwd=Path.cwd(), timeout=cfg.docker_run_timeout_s)
    print(res.output, end="")
    return res.code


def _set_aside(cfg: config.Config, task_id: str) -> None:
    """Rename the leftovers of the released task's stopped run so that it can run again."""
    tag = datetime.now(UTC).strftime("rel%H%M%S")
    moved = gitops.set_aside(cfg.repo, cfg.worktrees_dir, cfg.branch_prefix, task_id, tag)
    if moved:
        state.ops_log(
            cfg, task_id, "set_aside", "leftovers of the released run renamed", moved=moved
        )


def _cmd_release(cfg: config.Config, args: argparse.Namespace) -> int:
    if stages.is_withdrawn(cfg, args.task_id):
        print(f"{args.task_id}: withdrawn is final; only the owner reopens")
        return 1
    if args.stage == config.CODE_STAGE:
        last = str((state.State(cfg).task(args.task_id) or {}).get("reason", ""))
    else:
        rec = stages.StageState(cfg, stages.stage(cfg, args.stage).name).records()
        last = str(rec.get(args.task_id, {}).get("reason", ""))
    if refused := _release_refused(cfg, args, last):
        print(f"{args.task_id}: not released: {refused}")
        return 1
    if args.stage != config.CODE_STAGE:
        said = _release_any(cfg, args.task_id, args.reason, args.stage)
    else:
        said = _release_code(cfg, args.task_id, args.reason)
    if said == "released":
        pause.remember_release(cfg, args.task_id, last)  # its next failure is compared
    print(f"{args.stage}/{args.task_id}: {said}")
    return 0 if said == "released" else 1


def _release_refused(cfg: config.Config, args: argparse.Namespace, last: str) -> str | None:
    """Return why a hand release is refused, None when it may go (B-orchestrator-055).

    Owner 2026-11-28: tickets were released as fixed and failed the same way again. A release
    needs a commit whose ``Fixes-Cause:`` line names the ticket or one of its cause ids, or the
    owner's words; a ticket that only waited for the usage limit to pass needs neither.
    """
    if args.owner_words:
        return None
    ids = pause.cause_ids(cfg, last)
    if ids and all(
        any(fnmatch.fnmatch(c, t.replace("{1}", "*")) for t in cfg.pause.timed) for c in ids
    ):
        return None
    if not args.fixed_by:
        return (
            f"name the fix: --fixed-by <commit> whose {cfg.pause.fix_trailer}: line names "
            f"{args.task_id} or one of its causes ({', '.join(ids) or 'none found'}), "
            "or --owner-words"
        )
    msg = gitops.git(cfg.repo, "show", "-s", "--format=%B", args.fixed_by, check=False).stdout
    named = {
        w.strip()
        for line in msg.splitlines()
        if line.startswith(f"{cfg.pause.fix_trailer}:")
        for w in line.split(":", 1)[1].split(",")
    }
    if named & {args.task_id, *ids}:
        return None
    return f"commit {args.fixed_by} declares no {cfg.pause.fix_trailer} for {args.task_id} or {ids}"


def _release_code(cfg: config.Config, task_id: str, reason: str) -> str:
    """Release a code task (never while it runs); return "released" or why not."""
    st = state.State(cfg)
    try:
        with state.run_lock(cfg, task_id):  # never release a task while it runs
            if st.task(task_id) is None:
                return "unknown task"
            st.update(task_id, "released", reason=reason)
            _set_aside(cfg, task_id)
            pause.reset_cap(cfg, cfg.state_dir / "runs" / task_id)  # a fresh budget
    except state.BusyError as exc:
        return f"not released: {exc}"
    return "released"


def _scope(cfg: config.Config, args: argparse.Namespace) -> str | None:
    """Return the pause scope ``--all``/``--queue`` names, None for an unknown queue."""
    if args.all:
        return pause.ALL
    if args.queue in cfg.code_queues:
        return cfg.code_queues[args.queue].queue.name
    named = [s.queue.name for s in cfg.stages if s.name == args.queue]
    return named[0] if named else None


def _cmd_pause(cfg: config.Config, args: argparse.Namespace) -> int:
    scope = _scope(cfg, args)
    if scope is None:
        print(f"unknown queue {args.queue!r}")
        return 2
    pause.pause(cfg, scope, args.cause, args.by)
    print(f"{scope}: paused ({args.cause})")
    return 0


def _cmd_resume(cfg: config.Config, args: argparse.Namespace) -> int:
    scope = _scope(cfg, args)
    if scope is None:
        print(f"unknown queue {args.queue!r}")
        return 2
    print(f"{scope}: {'resumed' if pause.resume(cfg, scope, args.by) else 'was not paused'}")
    return 0


def _cmd_relabel(cfg: config.Config, args: argparse.Namespace) -> int:
    """Write back lost Squad/Order parts from the approved split; move misrouted code lines."""
    notes = stages.relabel(cfg, dry=args.dry_run)
    print("\n".join(notes) or "nothing to relabel")
    print(f"{len(notes)} change(s){' (dry run: nothing written)' if args.dry_run else ''}")
    return 0


def _cmd_restore(cfg: config.Config, args: argparse.Namespace) -> int:
    """Put back the set-aside spec and hidden tests of ``args.tickets`` (B-orchestrator-064)."""
    if not cfg.stages or not (args.owner_words or args.dry_run):
        print("restore needs a spec stage and --owner-words (or --dry-run)")
        return 2
    items = {i.task_id: i for i in stages.read_stage_queue(cfg.stages[0].queue)}
    bad = 0
    for tid in args.tickets:
        item = items.get(tid)
        if item is None:
            print(f"{tid}: not in {cfg.stages[0].queue.name}")
            bad += 1
            continue
        squad = enqueue.part(item.title, enqueue.SQUAD)
        note = planner.restore(cfg, tid, item.module, squad, args.owner_words, dry=args.dry_run)
        bad += "restore" not in note
        print(note)
    return 1 if bad else 0


def _cmd_wait(cfg: config.Config, args: argparse.Namespace) -> int:
    if state.State(cfg).task(args.task_id) is None:
        print(f"{args.task_id}: unknown task")
        return 1
    pause.wait(cfg, args.task_id, args.cause)
    print(f"{args.task_id}: waits for {args.cause}")
    return 0


def _lift(cfg: config.Config) -> list[str]:
    """Lift the pauses a fix or the reset clears; release what it frees."""
    return pause.lift(cfg, lambda t, r, stage: _release_any(cfg, t, r, stage) == "released")


def _resend_dispute(cfg: config.Config, task_id: str) -> str:
    """Send the task's last dispute to the planner again, counting rounds from now (B-061)."""
    last = [m for m in moves.for_task(cfg, task_id, "dispute") if m["to"] == "planner"]
    if not last:
        return "no dispute to send again"
    p = {k: v for k, v in (last[-1].get("payload") or {}).items() if k != "validated"}
    p["rounds_since"] = datetime.now(UTC).isoformat(timespec="seconds")
    moves.post(cfg, task_id, sender="devops", to="planner", kind="dispute",
               text=last[-1]["text"], **p)  # fmt: skip
    return "released"


def _release_any(cfg: config.Config, task_id: str, reason: str, stage: str) -> str:
    """Release a task of ``stage`` (never while it runs); return "released" or why not.

    A refused re-cut (stage ``dispute``) is released by sending its last dispute to the planner
    again, with a fresh round count (B-orchestrator-061).
    """
    if stage == pause.DISPUTE:
        return _resend_dispute(cfg, task_id)
    if stage == config.CODE_STAGE:
        return _release_code(cfg, task_id, reason)
    rec = stages.StageState(cfg, stages.stage(cfg, stage).name)
    try:
        with state.task_lock(cfg, f"{stage}-{task_id}"):
            if rec.status(task_id) is None:
                return "unknown task"
            spec_stage = stages.stage(cfg, stage)
            item = next(
                (i for i in stages.read_stage_queue(spec_stage.queue) if i.task_id == task_id), None
            )
            if item is not None and planner.keep_sealed(
                cfg, task_id, item.module, enqueue.part(item.title, enqueue.SQUAD), reason
            ):
                return "released"  # B-072: a sealed spec is never rewritten: it goes to code as is
            rec.set(task_id, stages.RELEASED, reason)
            _set_aside(cfg, task_id)
            pause.reset_cap(cfg, cfg.state_dir / "runs" / f"{task_id}.{stage}")
    except state.BusyError as exc:
        return f"not released: {exc}"
    return "released"


def _paused(cfg: config.Config) -> bool:
    """Return True (and say why) when this queue may start no new ticket."""
    found = pause.paused(cfg, pause.scope_of(cfg))
    if found:
        print(f"paused ({found['cause']}): no new ticket starts")
    return found is not None


def _cmd_withdraw(cfg: config.Config, args: argparse.Namespace) -> int:
    try:
        cancelled = withdraw.withdraw(cfg, args.task_id, args.by, args.reason)
    except state.BusyError as exc:
        print(f"{args.task_id}: not withdrawn: {exc}")
        return 1
    print(f"{args.task_id}: withdrawn ({len(cancelled)} open move(s) cancelled)")
    return 0


def parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    """Return the argument parser."""
    ap = argparse.ArgumentParser(
        prog="python -m tools.orchestrator",
        description="Deterministic atomic-slice orchestrator: one task, one-shot QA tests, "
        "one-shot coder, deterministic gates, one-shot audit, one squash commit on main.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    common = argparse.ArgumentParser(add_help=False)
    for target, default in ((ap, None), (common, argparse.SUPPRESS)):
        target.add_argument(
            "--config", type=Path, default=default, help="TOML file merged over the defaults"
        )
        target.add_argument(
            "--config-json", default=default, help="JSON overrides merged last (scripts, tests)"
        )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=text, parents=[common])

    run = add("run", "run one task end to end")
    run.add_argument("task_id")
    run.add_argument("--spec", required=True, help="the slice spec file")
    run.add_argument("--engine", help="the coder's engine (QA and audit: see config)")
    run.add_argument("--paths", nargs="*", help="narrow the spec's paths")
    run.add_argument("--worker")
    rq = add("run-queue", "run a stage's queue (default: code, the slice pipeline)")
    rq.add_argument("--worker")
    rq.add_argument("--stage", default=config.CODE_STAGE, help="the stage to run (default code)")
    rq.add_argument("--all", action="store_true", help="every stage and code, side by side")
    rq.add_argument("--queue", help="a work unit's coding queue (code_queues; default: queue)")
    rq.add_argument("--role", help="a role's queue and worker count (roles in config.toml)")
    rq.add_argument(
        "--workers",
        type=int,
        default=1,
        help="slices at once (docker executor; capped by max_parallel)",
    )
    rq.add_argument(
        "--wait-upstream",
        action="store_true",
        help="code only: wait for stage tasks that have not run yet (set by --all)",
    )
    cs = add("check-spec", "the $0 pre-dispatch check of spec files")
    cs.add_argument("specs", nargs="+")
    sp = add("sandbox-pytest", "run pytest in a sandbox container (the coder's test wrapper)")
    sp.add_argument("pytest_args", nargs="*")
    add("status", "digest of the queue, task states and inbox")
    rel = add("release", "mark a task released (frees its paths and worker)")
    rel.add_argument("task_id")
    rel.add_argument("--reason", default="released by the owner")
    rel.add_argument("--fixed-by", default="", help="the commit whose Fixes-Cause names the fix")
    rel.add_argument("--owner-words", default="", help="the owner's words that release it")
    rel.add_argument("--stage", default=config.CODE_STAGE, help="the task's stage (default code)")
    pz = add("pause", "stop a queue or the whole pipeline until a fix: no new ticket starts")
    pz_where = pz.add_mutually_exclusive_group(required=True)
    pz_where.add_argument("--all", action="store_true", help="the whole pipeline")
    pz_where.add_argument("--queue", help="a code queue name or a stage name")
    pz.add_argument("--cause", required=True, help="the cause id a fix commit will declare")
    pz.add_argument("--by", default="devops")
    rl = add("relabel", "write back lost Squad/Order parts; move misrouted code-queue lines")
    rl.add_argument("--dry-run", action="store_true", help="list the changes only")
    rs = add("restore", "put back the set-aside spec and hidden tests of these tickets")
    rs.add_argument("tickets", nargs="+")
    rs.add_argument("--owner-words", default="", help="the owner's words that approve it")
    rs.add_argument("--dry-run", action="store_true", help="list what would come back only")
    wt = add("wait", "a ticket waits for a cause (ticket:<id> = until it merges), then restarts")
    wt.add_argument("task_id")
    wt.add_argument("--cause", required=True)
    rs = add("resume", "lift a pause (a fix commit on main lifts it by itself)")
    rs_where = rs.add_mutually_exclusive_group(required=True)
    rs_where.add_argument("--all", action="store_true", help="the whole pipeline")
    rs_where.add_argument("--queue", help="a code queue name or a stage name")
    rs.add_argument("--by", default="devops")
    wd = add("withdraw", "close a ticket for good: never run again, open moves cancelled")
    wd.add_argument("task_id")
    wd.add_argument("--by", required=True, help="the role that withdraws it")
    wd.add_argument("--reason", required=True, help="why the ticket is closed")
    eq = add("enqueue", "add a ticket from cards; the ready gate decides (the only way to queue)")
    eq.add_argument("task_id")
    eq.add_argument("--file", required=True, help="the module the ticket writes")
    eq.add_argument("--cards", default="", help="card IDs, comma separated")
    eq.add_argument("--change", help="a structured fix (D3): what changes in existing code")
    eq.add_argument("--remove-names", nargs="*", default=[], help="names the fix removes")
    eq.add_argument("--rename", nargs="*", default=[], help="old=new renames")
    eq.add_argument("--owner-words", help="the owner's words, quoted, with the date")
    eq.add_argument("--context", help="a fix's Context: what failed (test ids, error text, file)")
    eq.add_argument("--acceptance", nargs="*", default=[], help="a fix's Acceptance: items")
    eq.add_argument("--done", help="a fix's Done: the observable end state")
    eq.add_argument(
        "--top-caller",
        default="",
        help="<dotted.module>:<function> the work is built down from (needed with card lines)",
    )
    eq.add_argument("--deps", default="")
    eq.add_argument("--sources", default="")
    eq.add_argument("--needs", default="", help="graph names the ticket needs (must have roles)")
    mt = add("metrics", "write the batch metrics into STATUS.md (default: the code queue's tasks)")
    mt.add_argument("--ids", default="", help="task ids, comma separated")
    pl = add("plan", "the Planner: a batch brief file in, ready-gated tickets out (D2)")
    pl.add_argument("--brief", help="the batch brief file vp-rnd saved")
    pl.add_argument("--version", help="without --brief: queue one flow of the approved split")
    pl.add_argument("--top-caller", help="the flow: <dotted.module>:<function> of the skeleton")
    pl.add_argument(
        "--all", action="store_true", help="with --version: queue every flow in the split's order"
    )
    pl.add_argument(
        "--check", action="store_true", help="with --all: list every ready-gate refusal, queue none"
    )
    pl.add_argument("--prefix", help="with --version: the name of the kept brief file")
    pl.add_argument("--out", default="", help="card lines out of scope, as a brief's out:")
    pl.add_argument("--doc", type=Path, help="the skeleton document (default: next to VERSIONS.md)")
    add("plan-import", "the plan graph (proof): import the baseline into the plan database")
    add("plan-check", "the plan graph: four gap checks (read only)")
    pe = add("plan-export", "the plan graph: write the skeleton's function table from the graph")
    pe.add_argument("--skeleton", type=Path, help="the skeleton file to copy (function rows)")
    pe.add_argument("--split", type=Path, help="the split file to copy (ticket rows)")
    pe.add_argument("--out", type=Path, required=True)
    pt = add("plan-tickets", "the plan graph: each ticket's queue line, rendered from the graph")
    pt.add_argument("--out", type=Path, required=True)
    pt.add_argument("--against", type=Path, help="an original queue file to compare by ticket id")
    ps = add("plan-set", "the plan graph: set one property of one function (owner words required)")
    ps.add_argument("id")
    ps.add_argument("property")
    ps.add_argument("value")
    ps.add_argument("--owner-words", default="", help="the owner's words for the change")
    br = add("board-ready", "the board: the tickets ready for a role (read only)")
    br.add_argument("--role", required=True)
    br.add_argument("--squad", default="")
    br.add_argument("--max-wave", type=int, default=0)
    bc = add("board-claim", "the board: claim a ready ticket for a role")
    bc.add_argument("--role", required=True)
    bc.add_argument("--ticket", required=True)
    bc.add_argument("--by", required=True)
    bf = add("board-finish", "the board: move a ticket to a status and release it")
    bf.add_argument("--ticket", required=True)
    bf.add_argument("--to", required=True)
    bf.add_argument("--by", required=True)
    bf.add_argument("--note", default="")
    bs = add("board-set", "the board: the owner sets the status of tickets (owner words required)")
    bs.add_argument("--ticket", nargs="+", required=True)
    bs.add_argument("--status", required=True)
    bs.add_argument("--owner-words", default="")
    add("board-watch", "the board: write the watch report, post new problems (run every 5 min)")
    brun = add("board-run", "the board: a role pulls ready tickets and runs its agent")
    brun.add_argument("--role", required=True)
    brun.add_argument("--squad", default="")
    brun.add_argument("--max-wave", type=int, default=0)
    brun.add_argument("--ticket", default="", help="run only this ticket (a trial)")
    add("plan-replay", "the plan graph: set again the owner's plan-set changes from the ops ledger")
    spl = add("split", "the Planner: cut the approved skeleton into flows, squads and tickets")
    spl.add_argument("--version", required=True, help="a version section of the Version file")
    spa = add("split-approve", "record the owner's approval of a version's split")
    spa.add_argument("--version", required=True)
    spa.add_argument("--words", required=True, help="the owner's words, with the date")
    rd = add("ready", "run the ready gate over a stage queue's tickets")
    rd.add_argument("ids", nargs="*")
    rd.add_argument("--queue")
    ld = add("land", "record a merge made outside the stage: state, queues and main agree")
    ld.add_argument("task_id")
    ld.add_argument("commit", help="the commit on main that merged the task")
    mv = add("move", "send a task to another role's queue (a ledger row is written)")
    mv.add_argument("task_id")
    mv.add_argument("--to", required=True, help="the receiving role")
    mv.add_argument("--kind", required=True, help="dispute, test_review or tool")
    mv.add_argument("--text", required=True, help="why it moves")
    mv.add_argument("--from", dest="sender", default="devops")
    mv.add_argument("--owner-words", help="the owner's words, dated (a dispute needs them)")
    df = add("doc-fix", "propose the fix of a wrong card line (planner, vp-rnd, owner if hard)")
    df.add_argument("task_id")
    df.add_argument("card", help="the card ID, e.g. A75")
    df.add_argument("--text", required=True, help="the corrected card text")
    df.add_argument("--why", required=True, help="what the spec says and the card does not")
    df.add_argument("--evidence", default="", help="the old-code evidence column, if it changes")
    df.add_argument("--details", default="", help="the Version's how-it-works cell, if it changes")
    df.add_argument("--from", dest="sender", default="devops")
    add("doc-drift", "list cards whose text differs between a squad card and VERSIONS.md")
    sk = add("skeleton-check", "check a version's skeleton document against its cards (and code)")
    sk.add_argument("version", help="the scope: a version section of the Version file")
    sk.add_argument("--doc", type=Path, help="the skeleton document (default: next to VERSIONS.md)")
    sk.add_argument("--repo", action="store_true", help="also compare with the code at HEAD")
    sk.add_argument("--cards", default="", help="a feature: its card ids, comma separated")
    lg = add("log", "print the ops-ledger rows, one line each in local time")
    lg.add_argument("-n", type=int, default=20, help="how many of the last rows (default 20)")
    lg.add_argument("--task", help="only the rows of this task id")
    lg.add_argument("-f", dest="follow", action="store_true", help="keep printing new rows")
    add("inventory", "write the capability inventory: packages, standard library, data stores")
    ic = add("inventory-check", "every name the sources use must be in the capability inventory")
    ic.add_argument("--names-from", type=Path, help="also the names a document cites")
    sd = add("skeleton-draft", "ask the author role for the skeleton documents of a scope")
    sd.add_argument("scope", help="a version section of the Version file, or a feature's name")
    sd.add_argument("--cards", default="", help="a feature: its card ids, comma separated")
    sd.add_argument("--from", dest="sender", default="devops")
    sd.add_argument(
        "--fresh",
        action="store_true",
        help="move the scope's documents to the history first, then draft from nothing",
    )
    sd.add_argument(
        "--steps",
        choices=["all", "one"],
        help="all: the later steps run on their own; one: stop after the skeleton "
        "(default: [skeleton] auto_steps)",
    )
    sc = add("schema-census", "list every stored item of a scope into its schema document")
    sc.add_argument("scope")
    for name, text in (
        ("schema-design", "design the schema from the top callers' queries (one run)"),
        ("schema-review", "fill the schema document's purpose, card and reader kind (one run)"),
        ("library-review", "write the library usage review of a scope's skeleton (one run)"),
        ("reuse-review", "write the reuse review of a scope's skeleton (one run)"),
        ("flow-merge", "merge a scope's flows from its functionalities, before the skeleton"),
    ):
        st = add(name, text)
        st.add_argument("scope")
        st.add_argument("--cards", default="", help="a feature: its card ids, comma separated")
    ss = add("skeleton-stats", "write a scope's stats summary: the documents' numbers, steps")
    ss.add_argument("scope")
    ss.add_argument("--compare", type=Path, help="count the same-named documents here too")
    ss.add_argument("--cards", default="", help="a feature: its card ids, comma separated")
    lc = add("layout-check", "check a skeleton's planned files: sizes, names, layers, imports")
    lc.add_argument("scope")
    dc = add("docs-check", "check the documents of the steps after the skeleton")
    dc.add_argument("scope")
    dc.add_argument("--step", help="only the document of this step")
    dc.add_argument("--cards", default="", help="a feature: its card ids, comma separated")
    sh = add("schema-check", "check a scope's schema document: items, readers, cards, verdicts")
    sh.add_argument("scope")
    sh.add_argument("--cards", default="", help="a feature: its card ids, comma separated")
    sv = add("skeleton-review", "send review comments on a scope's skeleton to the author role")
    sv.add_argument("scope")
    sv.add_argument("--text", required=True, help="the comments")
    sv.add_argument("--from", dest="sender", default="owner")
    for name, text in (
        ("skeleton-approve", "record the owner's approval of a skeleton; queue its stub ticket"),
        ("skeleton-stub", "queue the stub ticket of an approved skeleton"),
    ):
        sa = add(name, text)
        sa.add_argument("scope")
        if name == "skeleton-approve":
            sa.add_argument("--words", required=True, help="the owner's words, with the date")
        sa.add_argument("--ticket", required=True, help="the id of the stub ticket")
        sa.add_argument("--file", required=True, help="the path the stub ticket writes under")
    add("flow-check", "print each step of the flow and what runs it: ok or MISSING")
    add("cards-done", "report: the cards VERSIONS.md marks done against the merges that prove them")
    sm = add("serve-moves", "serve the open moves sent to a role once (the runner calls this)")
    sm.add_argument("role")
    md = add("move-done", "close a tool move: the tool is fixed, the waiting task is released")
    md.add_argument("move_id")
    md.add_argument("--result", required=True, help="what was fixed")
    mc = add("move-cancel", "cancel an open move of any kind: it is never served again")
    mc.add_argument("move_id")
    mc.add_argument("--reason", required=True, help="why the move is withdrawn")
    mc.add_argument("--by", default="owner", help="who cancels it (default: owner)")
    cw = add("ci-wait", "wait for the CI run of a pushed commit; red posts a move, exit 1")
    cw.add_argument("sha")
    cw.add_argument("--timeout", type=float, default=900)
    add("ci-check", "check the GitHub CI runs of main; a red run posts a move to devops")
    mo = add("mode", "show or set a role's mode: autonomous (the runner) or supervised (a person)")
    mo.add_argument("role")
    mo.add_argument("mode", nargs="?", choices=["autonomous", "supervised"])
    ml = add("moves", "list the open moves of a role")
    ml.add_argument("--role", required=True)
    ma = add("move-answer", "answer an open move from any session (a tool move releases its task)")
    ma.add_argument("move_id")
    ma.add_argument("--result", required=True)
    ma.add_argument("--by", required=True, help="the answering role")
    sr = add("stage-run", "run one stage task (started by run-queue --stage)")
    sr.add_argument("stage")
    sr.add_argument("task_id")
    return ap


_COMMANDS = {
    "run": _cmd_run,
    "run-queue": _cmd_run_queue,
    "check-spec": _cmd_check_spec,
    "sandbox-pytest": _cmd_sandbox_pytest,
    "status": _cmd_status,
    "release": _cmd_release,
    "pause": _cmd_pause,
    "resume": _cmd_resume,
    "wait": _cmd_wait,
    "relabel": _cmd_relabel,
    "restore": _cmd_restore,
    "stage-run": _cmd_stage_run,
    "enqueue": _cmd_enqueue,
    "metrics": _cmd_metrics,
    "plan": _cmd_plan,
    "plan-import": _cmd_plan_import,
    "plan-check": _cmd_plan_check,
    "plan-export": _cmd_plan_export,
    "plan-set": _cmd_plan_set,
    "plan-tickets": _cmd_plan_tickets,
    "board-ready": _cmd_board_ready,
    "board-claim": _cmd_board_claim,
    "board-finish": _cmd_board_finish,
    "board-set": _cmd_board_set,
    "board-watch": _cmd_board_watch,
    "board-run": _cmd_board_run,
    "plan-replay": _cmd_plan_replay,
    "split": _cmd_split,
    "split-approve": _cmd_split_approve,
    "ready": _cmd_ready,
    "land": _cmd_land,
    "move": _cmd_move,
    "move-cancel": _cmd_move_cancel,
    "withdraw": _cmd_withdraw,
    "move-done": _cmd_move_done,
    "doc-fix": _cmd_doc_fix,
    "doc-drift": _cmd_doc_drift,
    "skeleton-check": _cmd_skeleton_check,
    "log": _cmd_log,
    "inventory": _cmd_inventory,
    "inventory-check": _cmd_inventory_check,
    "skeleton-draft": _cmd_skeleton_draft,
    "schema-census": _cmd_schema_census,
    "schema-check": _cmd_schema_check,
    "schema-design": _cmd_step,
    "schema-review": _cmd_step,
    "library-review": _cmd_step,
    "reuse-review": _cmd_step,
    "flow-merge": _cmd_step,
    "skeleton-stats": _cmd_skeleton_stats,
    "docs-check": _cmd_docs_check,
    "layout-check": _cmd_layout_check,
    "skeleton-review": _cmd_skeleton_draft,
    "skeleton-approve": _cmd_skeleton_approve,
    "skeleton-stub": _cmd_skeleton_approve,
    "flow-check": _cmd_flow_check,
    "cards-done": _cmd_cards_done,
    "ci-check": _cmd_ci_check,
    "ci-wait": _cmd_ci_wait,
    "serve-moves": _cmd_serve_moves,
    "mode": _cmd_mode,
    "moves": _cmd_moves,
    "move-answer": _cmd_move_answer,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit code."""
    args = parser().parse_args(argv)
    try:
        cfg = _config(args)
    except (config.ConfigError, ValueError, OSError) as exc:
        print(f"orchestrator: configuration error: {exc}")
        return 2
    try:
        return _COMMANDS[args.cmd](cfg, args)
    except (ValueError, OSError) as exc:
        print(f"orchestrator: {exc}")
        return 2
