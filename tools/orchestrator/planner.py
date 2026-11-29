"""The Planner (FLOW-HARD.md D2): a batch brief in, ready-gated tickets out.

``plan --brief <file>`` reads the brief the owner and vp-rnd wrote (``key: value`` lines:
``version``, ``squad``, ``prefix``, ``cards``, ``out``, ``decisions``), asks one model run to group
the brief's baseline card lines into slices, and checks the answer: every card is in the brief,
none twice, dependencies point backwards, a slice's top caller is written in the brief
(``Top caller: <dotted.module>:<function>``, anywhere in its text). Each slice then goes through
``enqueue`` (the ready gate, D1), which refuses a card slice with no top caller. A card
outside the brief refuses the whole plan. The batch summary is kept under
``<state_dir>/plans/`` and posted to vp-rnd for approval.

``plan --version <v> --top-caller <module:function>`` builds the brief of one flow from the
version's skeleton document instead (``flow_brief``, FLOW-HYBRID.md step 6): the flow's cards, its
top caller and its functions with their signatures. Such a flow may hold cards of several squads.
"""

from __future__ import annotations

import json
import re
import shlex
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from tools.orchestrator import (
    agent_inbox,
    config,
    docfix,
    engine,
    enqueue,
    gates,
    gitops,
    moves,
    pause,
    reconcile,
    skeleton,
    specstage,
    stages,
    state,
)
from tools.orchestrator.config import Config
from tools.orchestrator.executor import executor_for

_KEYS = ("version", "squad", "prefix", "cards", "out", "decisions")
_SLICE_LINES = "150"


@dataclass(frozen=True)
class Slice:
    """One planned slice: a module, its card lines, the earlier slices it needs, its top caller."""

    module: str
    cards: tuple[str, ...]
    deps: tuple[int, ...]
    top_caller: str = ""


@dataclass(frozen=True)
class Brief:
    """The batch brief: the only hand-off to the Planner."""

    version: str
    squad: str
    prefix: str
    cards: str
    out: str
    decisions: str
    text: str


def read_brief(path: Path) -> Brief:
    """Parse a brief file; every key must be present and non-empty (``out`` may be empty)."""
    text = path.read_text(encoding="utf-8")
    values: dict[str, str] = {}
    key = ""
    for line in text.splitlines():
        head = re.match(r"^([a-z]+):\s*(.*)$", line)
        if head and head[1] in _KEYS:
            key = head[1]
            values[key] = head[2].strip()
        elif key and line.startswith((" ", "\t")):
            values[key] += " " + line.strip()
    missing = [k for k in _KEYS if k != "out" and not values.get(k)]
    if missing:
        msg = f"the brief lacks: {', '.join(missing)}"
        raise ValueError(msg)
    return Brief(**{k: values.get(k, "") for k in _KEYS}, text=text)


def flow_rows(
    cfg: Config, version: str, doc: Path, top: str
) -> tuple[skeleton.Row, list[skeleton.Row], list[str]]:
    """Return the top caller's row, the rows of its flow and the flow's cards of ``version``.

    The flow is every row whose top callers include ``top``. Raises ``ValueError`` when the
    document has problems or ``top`` is not one of its top callers.
    """
    rows, bad = skeleton.read(doc)
    versions = docfix.versions(cfg)
    squads = {c.id: c.squad for c in enqueue.cards(cfg).values()}

    def read(file: str) -> str | None:
        res = gitops.git(cfg.repo, "show", f"HEAD:{file}", check=False)
        return res.stdout if res.returncode == 0 else None

    outside = skeleton.outside_args(doc, cfg.skeleton.outside_code_section, read)
    report = skeleton.check(rows, version, versions, squads, **outside)
    if bad or not report.ok:
        found = [*bad, *report.problems, *(f"card {c} has no function" for c in report.missing)]
        msg = f"the skeleton document {doc} has problems: " + "; ".join(found)
        raise ValueError(msg)
    head = next((r for r in rows if r.top and r.target == top), None)
    if head is None:
        msg = f"{top} is not a top caller of the skeleton document {doc}"
        raise ValueError(msg)
    flow = [r for r in rows if top in r.callers]
    cards = dict.fromkeys(c for r in flow for c in r.cards if versions.get(c) == version)
    return head, flow, list(cards)


def flow_brief(
    cfg: Config,
    version: str,
    doc: Path,
    top: str,
    *,
    prefix: str,
    out: str = "",
    squad: str = "",
) -> str:
    """Return the brief text of one flow of the skeleton document ``doc`` (flow_brief.txt).

    The flow is every row whose top callers include ``top``; its cards are those the Version
    puts in ``version``. The squad is ``squad``, the approved split's squad of the flow (the
    ``plan`` command passes it); without one, the role that owns the top caller's file. Raises
    ``ValueError`` when the document has problems, ``top`` is not one of its top callers, or no
    squad is given and no role owns the top caller's file.
    """
    head, flow, cards = flow_rows(cfg, version, doc, top)
    squad = squad or config.role_for_module(cfg, head.file)
    if not squad:
        msg = f"no role owns the top caller's file {head.file} and no approved split names a squad"
        raise ValueError(msg)
    return engine.render(
        cfg,
        "flow_brief",
        version=version,
        squad=squad,
        prefix=prefix,
        cards=", ".join(cards),
        out=out,
        document=doc.name,
        top_caller=top,
        module=head.file,
        functions="\n".join(
            f"  - {r.file} {r.name}: {r.signature} ({', '.join(r.cards) or 'no card'})"
            for r in flow
        ),
    )


def _ask(cfg: Config, prompt: str, step: str = "planner") -> str:
    """Run the audit engine once (no tools) as ``step`` (its model); return the answer text."""
    name = engine.pick_engines(cfg, None)["audit"]
    if capped := pause.step_capped(cfg, step, f"{datetime.now(UTC):%Y-%m-%d}"):
        state.ops_log(cfg, step, "step_capped", capped)  # the item stays open (B-orchestrator-055)
        raise StepCappedError(capped)
    with tempfile.TemporaryDirectory(prefix="memini-plan-") as tmp:
        argv = engine.command(
            cfg,
            name,
            "audit",
            workdir=Path(tmp),
            settings=Path(tmp) / "none.json",
            prompt=prompt,
            step=step,
        )
        res = executor_for("local", cfg.env_allow).run(
            argv,
            cwd=Path(tmp),
            stdin=prompt if cfg.engines[name].stdin else None,
            timeout=cfg.engine_timeout_s,
            pass_env=cfg.engines[name].env,
        )
    text, cost = engine.agent_output(res.stdout)
    _record_cost(cfg, step, name, cost, engine.agent_models(res.stdout))
    if res.code != 0 and not cost:
        # the engine never worked (a usage limit): its text is no answer (B-orchestrator-050);
        # the whole pipeline pauses until the reset and the move stays open for then
        # the reset time may sit anywhere in the output (the last line is often the JSON
        # result): without it the pause lasted 30 minutes and lifted into the limit (B-053)
        found = re.search(cfg.pause.until_pattern, res.output) if cfg.pause.until_pattern else None
        last = found[0] if found else (res.output.strip().splitlines() or [""])[-1][:300]
        reason = f"the {step} engine {name} did not run (exit {res.code}): {last}"
        pause.engine_down(cfg, step, reason)
        raise EngineDownError(reason)
    return text


class EngineDownError(RuntimeError):
    """A move agent's engine did not run; the move stays open."""


class StepCappedError(EngineDownError):
    """A move step reached its dollar cap for the day; nothing ran and the move stays open."""


def _record_cost(cfg: Config, step: str, name: str, cost: float | None, models: str) -> None:
    """Append a move agent's run to ``runs/moves/costs.tsv`` (B-orchestrator-050: unrecorded)."""
    path = cfg.state_dir / "runs" / "moves" / "costs.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        usd = "" if cost is None else cost
        fh.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%S}\t{step}\t{name}\t{usd}\t{models}\n")


def parse_slices(answer: str, scope: set[str]) -> list[Slice]:
    """Return the slices of the model's answer; raise ``ValueError`` when it breaks a rule."""
    found = re.findall(r"\{.*\}", answer, re.DOTALL)
    try:
        slices = json.loads(found[0])["slices"] if found else None
    except (ValueError, KeyError, TypeError):
        slices = None
    if not isinstance(slices, list) or not slices:
        msg = "the answer is not a JSON object with a list of slices"
        raise ValueError(msg)
    seen: set[str] = set()
    out: list[Slice] = []
    for i, s in enumerate(slices):
        cards = s.get("cards") if isinstance(s, dict) else None
        if not isinstance(cards, list) or not cards or not isinstance(s.get("module"), str):
            msg = f"slice {i} needs a module and cards"
            raise ValueError(msg)
        outside = [c for c in cards if c not in scope]
        if outside:
            msg = f"slice {i} adds card lines that are not in the brief: {', '.join(outside)}"
            raise ValueError(msg)
        twice = [c for c in cards if c in seen]
        if twice:
            msg = f"slice {i} repeats card lines: {', '.join(twice)}"
            raise ValueError(msg)
        seen.update(cards)
        deps = s.get("deps") or []
        if not all(isinstance(d, int) and 0 <= d < i for d in deps):
            msg = f"slice {i} depends on a slice that does not come before it"
            raise ValueError(msg)
        top = s.get("top_caller", "")
        if top is None:
            top = ""
        if not isinstance(top, str):
            msg = f"slice {i} has a top caller that is not text"
            raise ValueError(msg)
        out.append(Slice(s["module"], tuple(cards), tuple(deps), top.strip()))
    return out


def _next_number(cfg: Config, prefix: str) -> int:
    ids = {t.id for t in enqueue.read_tickets(cfg.stages[0].queue)} | state.State(cfg).task_ids()
    nums = [int(m[1]) for i in ids if (m := re.fullmatch(rf"{re.escape(prefix)}-(\d+)b?", i))]
    return max(nums, default=0) + 1


def plan(
    cfg: Config, brief_path: Path, ask: Callable[[str], str] | None = None, *, flow: bool = False
) -> list[str]:
    """Plan one batch from its brief; return the summary lines (also kept and posted).

    ``flow``: the brief is one flow of the skeleton (``flow_brief``); its cards may be of several
    squads and its squad is the role that builds it, so the cards are not cut to one squad.
    """
    brief = read_brief(brief_path)
    known = enqueue.cards(cfg)
    scope = [c for c in enqueue.card_ids(brief.cards, known) if known.get(c, None)]
    if not flow:
        scope = [c for c in scope if known[c].squad == brief.squad]
    if not scope:
        msg = f"no baseline card line of squad {brief.squad} is named by the brief"
        raise ValueError(msg)
    spec = cfg.cards_dir / brief.squad / "SPEC.md"
    prompt = engine.render(
        cfg,
        "planner",
        brief=brief.text,
        squad_spec=spec.read_text(encoding="utf-8") if spec.exists() else "none",
        cards="\n".join(
            f"{c}: {known[c].text}"
            + (f" (old code: {e})" if (e := enqueue.evidence(cfg, c)) else "")
            for c in scope
        ),
        slice_lines=_SLICE_LINES,
    )
    slices = parse_slices((ask or (lambda p: _ask(cfg, p)))(prompt), set(scope))
    named = set(gates.TOP_CALLER.findall(brief.text))  # whole names, never a piece of one
    invented = [s.top_caller for s in slices if s.top_caller and s.top_caller not in named]
    if invented:
        msg = f"a slice names a top caller that is not in the brief: {', '.join(invented)}"
        raise ValueError(msg)
    first = _next_number(cfg, brief.prefix)
    ids = [f"{brief.prefix}-{first + i:02d}" for i in range(len(slices))]
    lines = [f"# Batch plan: {brief.squad} {brief.version} ({brief_path.name})", ""]
    for i, s in enumerate(slices):
        deps = [ids[d] for d in s.deps]
        _, refused = enqueue.enqueue(
            cfg,
            task_id=ids[i],
            module=s.module,
            card_list=s.cards,
            deps=deps,
            top_caller=s.top_caller,
        )
        lines.append(
            f"- {ids[i]} {s.module} cards {', '.join(s.cards)}"
            + (f" after {', '.join(deps)}" if deps else "")
            + (f" top caller {s.top_caller}" if s.top_caller else "")
            + ("  REFUSED: " + "; ".join(refused) if refused else "")
        )
    planned = {c for s in slices for c in s.cards}
    left = [c for c in scope if c not in planned]
    lines += ["", "Card lines of the brief not in any slice: " + (", ".join(left) or "none")]
    out = cfg.state_dir / "plans"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{brief_path.stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    state.ops_log(cfg, brief.prefix, "plan", f"{len(slices)} slices from {brief_path.name}")
    agent_inbox.notify(
        cfg, "vp-rnd", "batch plan for approval (D-4):\n" + "\n".join(lines), "planner"
    )
    return lines


def _supersede(cfg: Config, old: enqueue.Ticket, reason: str, move_id: str) -> None:
    """Comment out the task's lines, release its records; a sealed spec and hold-out are kept.

    Gate (owner 2026-11-29, B-orchestrator-064): a re-cut never sets a sealed spec and its
    hidden tests aside; the spec stage keeps them and hands them on unchanged (``keep_sealed``).
    Only an unsealed spec (no spec file or no hold-out) is renamed ``*.superseded-<move>``.
    """
    task_id = old.id
    item = stages.StageItem(task_id, old.module, (), (), "")
    spec_file = specstage.spec_path(cfg, item)
    sealed = spec_file.is_file() and gates.has_holdout(cfg, task_id)
    for old_path in () if sealed else (spec_file, gates.holdout_dir(cfg, task_id)):
        if old_path.exists():
            old_path.rename(old_path.with_name(f"{old_path.name}.superseded-{move_id}"))
    for path in reconcile.queue_files(cfg):
        lines = path.read_text(encoding="utf-8").splitlines()
        if not any(x.split(" ", 1)[0] == task_id for x in lines):
            continue
        marked = [
            f"# SUPERSEDED ({reason}) {x}" if x.split(" ", 1)[0] == task_id else x for x in lines
        ]
        with state.locked(cfg.state_dir / "locks" / f"queue-{path.name}.lock"):
            path.write_text("\n".join(marked) + "\n", encoding="utf-8")
    for stage in cfg.stages:  # a stage that already passed the ticket must take the new one
        rec = stages.StageState(cfg, stage.name)
        if sealed and stage is cfg.stages[0]:
            continue  # the gate: the sealed spec stays done (keep_sealed below)
        if rec.status(task_id) not in (None, stages.WITHDRAWN):
            rec.set(task_id, stages.RELEASED, reason)
    st = state.State(cfg)
    if st.task(task_id) is not None and not stages.is_withdrawn(cfg, task_id):
        st.update(task_id, "released", reason=reason)
    # the disputed run keeps its worktree and branch: the new ticket's run must find none
    gitops.set_aside(cfg.repo, cfg.worktrees_dir, cfg.branch_prefix, task_id, f"sup-{move_id}")
    if sealed:
        keep_sealed(cfg, task_id, old.module, enqueue.part(old.text, enqueue.SQUAD), reason)


def keep_sealed(cfg: Config, task_id: str, module: str, squad: str, reason: str) -> bool:
    """Mark a sealed spec done and hand it to the code queue unchanged; False if not sealed.

    B-orchestrator-064: used by a re-cut (the gate) and by ``restore`` (a set-aside spec put back).
    """
    spec_file = specstage.spec_path(cfg, stages.StageItem(task_id, module, (), (), ""))
    if not (spec_file.is_file() and gates.has_holdout(cfg, task_id)):
        return False
    first = cfg.stages[0]
    stages.StageState(cfg, first.name).set(task_id, stages.DONE, f"sealed spec kept: {reason}")
    if first.next == config.CODE_STAGE:
        stages.handoff(cfg, first, shlex.join([task_id, str(spec_file)]), module, squad)
    return True


def restore(
    cfg: Config, task_id: str, module: str, squad: str, reason: str, *, dry: bool = False
) -> str:
    """Put back the newest set-aside spec and hold-out of ``task_id`` (renamed, never copied).

    B-orchestrator-064: re-cuts set 47 sealed specs aside; their old spec and hidden tests are
    still there as ``*.superseded-<tag>``. Refused when a spec or hold-out exists already.
    """
    item = stages.StageItem(task_id, module, (), (), "")
    spec_file, hold = specstage.spec_path(cfg, item), gates.holdout_dir(cfg, task_id)
    if spec_file.exists() or hold.exists():
        return f"{task_id}: a spec or hold-out exists already: nothing restored"
    pairs = [
        (s, hold.with_name(f"{hold.name}.{s.name.split('.md.', 1)[1]}"))
        for s in sorted(spec_file.parent.glob(f"{spec_file.name}.superseded-*"))
    ]
    pairs = [p for p in pairs if p[1].is_dir()]
    if not pairs:
        return f"{task_id}: no set-aside spec with its hold-out: nothing restored"
    old_spec, old_hold = max(pairs, key=lambda p: p[0].stat().st_mtime)
    if dry:
        return f"{task_id}: would restore {old_spec.name}"
    old_spec.rename(spec_file)
    old_hold.rename(hold)
    keep_sealed(cfg, task_id, module, squad, reason)
    state.ops_log(cfg, task_id, "restored", reason, spec=old_spec.name, holdout=old_hold.name)
    return f"{task_id}: restored {old_spec.name}"


def _verdict(
    cfg: Config, move: moves.Move, old: enqueue.Ticket, ask: Callable[[str], str] | None
) -> tuple[str, str]:
    """Ask the model once whether the ticket matches its version and cards; log the verdict.

    Returns ``(verdict, reason)``; raises on a model error or an unusable answer.
    """
    ids, card_lines = enqueue.card_text(cfg, old.text)
    try:
        version = docfix.versions(cfg)
    except OSError:
        version = {}
    known = enqueue.cards(cfg)
    where = "\n".join(
        f"{i}: version {version.get(i, 'unknown (VERSIONS.md could not be read)')}, "
        f"squad {known[i].squad}"
        for i in ids
    )
    prompt = engine.render(
        cfg,
        "planner_validate",
        ticket=old.text,
        failure=move["text"],
        cards=card_lines or "none",
        versions=where or "none",
    )
    found = re.findall(r"\{.*\}", (ask or (lambda q: _ask(cfg, q)))(prompt), re.DOTALL)
    verdict = json.loads(found[0])
    kind, reason = verdict["verdict"], str(verdict["reason"]).strip()
    if kind not in ("slicing", "scope"):
        kind = "ok"
    state.ops_log(cfg, move["task"], "ticket_validated", f"{kind}: {reason}")
    return str(kind), reason


def _crosses_squads(cfg: Config, ticket: enqueue.Ticket) -> bool:
    """Return True when the cards the ticket names belong to more than one squad."""
    known = enqueue.cards(cfg)
    return len({known[i].squad for i in enqueue.card_ids(ticket.text, known) if i in known}) > 1


def _validate(
    cfg: Config, move: moves.Move, old: enqueue.Ticket, ask: Callable[[str], str] | None
) -> str:
    """Check the ticket against its version and cards; on slicing or scope ask a deciding role.

    A slicing fault of a ticket that crosses squads goes to the architect, every other one to
    vp-rnd. Returns ``<verdict>, asked <role>``, or ``""`` when the reissue goes on (the verdict
    is ok, or there was an error or an unusable answer).
    """
    task = move["task"]
    try:
        kind, reason = _verdict(cfg, move, old, ask)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return ""
    if kind == "ok":
        return ""
    cut = kind == "slicing" and "architect" in cfg.roles and _crosses_squads(cfg, old)
    to = "architect" if cut else "vp-rnd"
    text = f"{kind}: {reason} | failure: {move['text']}"
    agent_inbox.notify(cfg, to, f"{task}: {text}", "planner")
    moves.post(cfg, task, sender="planner", to=to, kind="ask", text=text)
    return f"{kind}, asked {to}"


_CHECKED_CHARS = 300


def reissue(  # noqa: PLR0911
    cfg: Config, move: moves.Move, ask: Callable[[str], str] | None = None
) -> str:
    """Serve a ``dispute`` move: write the D3 change ticket and send it to QA's ready review.

    The owner's words come with the move; without them nothing is written and vp-rnd is asked.
    At the round limit no ticket is written either: the ticket is validated first and the
    verdict goes to vp-rnd (and on to the owner) with the ask.
    Returns the move's result line.
    """
    task, p = move["task"], move["payload"]
    words = str(p.get("owner_words", "")).strip()
    if not words:
        why = (
            f"{task}: cannot be built as written ({move['text']}); a ticket needs the owner's words"
        )
        agent_inbox.notify(cfg, "vp-rnd", why, "planner")
        moves.post(cfg, task, sender="planner", to="vp-rnd", kind="ask", text=why)
        return "no owner words: asked vp-rnd"
    if stages.is_withdrawn(cfg, task):
        return f"{task} is withdrawn: nothing is reissued"
    # rounds burned by pipeline bugs do not count after an owner-approved re-send (B-060)
    since = str(p.get("rounds_since", ""))
    done = sum(1 for r in state.ops_rows(cfg, task, "reissued") if str(r.get("at", "")) >= since)
    machine = words == cfg.standing_reissue_words or words.startswith(
        ("vp-rnd decision", "architect decision")
    )
    queue = cfg.stages[0].queue
    old = next((t for t in enqueue.read_tickets(queue) if t.id == task), None)
    if machine and done >= cfg.max_rounds - 1:
        # the Planner looks at the cause first; an error there never opens the round gate
        try:
            if old is None:
                raise ValueError(f"{task} has no ticket in {queue.name}")
            checked = ": ".join(_verdict(cfg, move, old, ask))
        except Exception as exc:
            checked = f"failed: {exc}"
        checked = " ".join(checked.split())[:_CHECKED_CHARS].rstrip(".")
        rounds = [
            f"round {i}: {m['text'][:200]}"
            for i, m in enumerate(moves.for_task(cfg, task, "dispute"), 1)
        ]
        why = (
            f"{task}: round {done + 2} of max_rounds {cfg.max_rounds}, no ticket written; "
            f"it now waits for the owner. Planner validation: {checked}. "
            "Failures so far: " + " | ".join(rounds)
        )
        agent_inbox.notify(cfg, "vp-rnd", why, "planner")
        moves.post(cfg, task, sender="planner", to="vp-rnd", kind="ask", text=why)
        return "round limit reached: asked vp-rnd, waits for the owner"
    if old is None:
        return f"{task} has no ticket in {queue.name}"
    if machine and not p.get("validated"):
        asked = _validate(cfg, move, old, ask)
        if asked:
            return f"validated: {asked}"
    found: list[str] = []
    for _ in range(2):  # a fix the ready gate refuses gets one more try with the refusal
        said = _reissue(cfg, move, old, queue=queue, words=words, ask=ask, refused=found)
        if isinstance(said, str):
            return said
        found = said
    reason = "the corrected ticket was refused twice by the ready gate: " + "; ".join(found)
    causes = pause.cause_ids(cfg, reason)
    if causes:
        # B-061: a pipeline cause: the ticket waits for its fix, whose Fixes-Cause commit sends
        # this dispute again by itself (no hand re-send)
        pause.wait_causes(cfg, task, causes, stage=pause.DISPUTE)
        state.State(cfg).update(task, pause.WAITING, reason=f"waits for {', '.join(causes)}")
    else:  # B-060: an unknown refusal stops for the owner, visibly
        state.State(cfg).update(task, "needs_review", reason=reason[:1000])
        state.inbox_append(cfg, task, "needs the owner", 2, reason[:1500])
    return "refused by the ready gate: " + "; ".join(found)


def _reissue(
    cfg: Config,
    move: moves.Move,
    old: enqueue.Ticket,
    *,
    queue: Path,
    words: str,
    ask: Callable[[str], str] | None,
    refused: list[str],
) -> str | list[str]:
    """Ask the Planner for a fix and queue it; return the outcome, or the ready gate's refusal."""
    task = move["task"]
    reason = move["text"]
    if refused:  # B-orchestrator-046: a refused fix was a dead end; the Planner sees why
        reason += "\n" + engine.render(cfg, "planner_fix_refused", refused="; ".join(refused))
    prompt = engine.render(cfg, "planner_fix", ticket=old.text, reason=reason, owner_words=words)
    try:
        fix = json.loads(
            re.findall(r"\{.*\}", (ask or (lambda q: _ask(cfg, q)))(prompt), re.DOTALL)[0]
        )
        text = enqueue.fix_text(
            cfg,
            str(fix["change"]),
            list(fix.get("remove_names", [])),
            list(fix.get("renames", [])),
            words,
            touches=list(fix.get("touches", [])),
            context=str(fix["context"]),
            acceptance=[str(a) for a in fix["acceptance"]],
            done=str(fix["done"]),
            top_caller=enqueue.part(old.text, enqueue.TOP_CALLER),  # the original's, kept
        )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return f"the Planner answer is not a usable fix: {exc}"
    text = enqueue.cite_old_paths(cfg, text)  # B-060: before the first check too
    text = enqueue.keep_labels(old.text, text)  # B-062: the squad and the split's order stay
    ticket = enqueue.Ticket(task, old.module, old.deps, old.sources, text)
    others = [t for t in enqueue.read_tickets(queue) if t.id != task]
    found = enqueue.problems(cfg, ticket, others)
    if found:
        return found
    _supersede(cfg, old, f"cannot be built as written, move {move['id']}", move["id"])
    _, found = enqueue.enqueue(
        cfg,
        task_id=task,
        module=old.module,
        deps=old.deps,
        sources=old.sources.split(",") if old.sources else (),
        text=enqueue.cite_old_paths(cfg, text),  # B-060: old files are cited, not inputs
    )
    state.ops_log(
        cfg, task, "reissued", f"D3 change ticket for QA's ready review, move {move['id']}"
    )
    return "reissued: " + ("; ".join(found) if found else "queued for QA's ready review")


_OWNER_WORDS = re.compile(r'Owner words: "(.*?)"')
_TEST_ID = re.compile(r"tests/[\w/.\-]+\.py::[\w\[\]./\-]+")


def batch_fix(cfg: Config, move: moves.Move, ask: Callable[[str], str] | None = None) -> str:
    """Serve a ``batch_failure`` move: write a new fix ticket for the failing tests (D-9, D-10).

    The authority is the owner's words in the merged slice's own ticket (or in the move); without
    any, nothing is written and vp-rnd is asked. The new ticket is ``<task>x<n>``, on the merged
    slice's module, and goes to QA's ready review like every ticket.
    """
    task, p = move["task"], move["payload"]
    queue = cfg.stages[0].queue
    slice_ticket = next((t for t in enqueue.read_tickets(queue) if t.id == task), None)
    found_words = _OWNER_WORDS.search(slice_ticket.text) if slice_ticket else None
    words = str(p.get("owner_words", "")).strip() or (found_words[1] if found_words else "")
    module = str(p.get("module", "")) or (slice_ticket.module if slice_ticket else "")
    failing = list(dict.fromkeys(_TEST_ID.findall(move["text"])))
    if not words or not module or not failing:
        why = (
            f"{task}: the batch suite failed ({move['text'][:300]}); "
            "a fix ticket needs the owner's words, a module and the failing test ids"
        )
        agent_inbox.notify(cfg, "vp-rnd", why, "planner")
        moves.post(cfg, task, sender="planner", to="vp-rnd", kind="ask", text=why)
        return "no owner words or failing test ids: asked vp-rnd"
    return _queue_fix(
        cfg,
        move,
        module,
        words,
        ticket=f"(a new fix ticket: the unit suite failed after {task} merged)",
        first=f"{', '.join(failing)} pass again under every profile",
        context_head="",
        ask=ask,
    )


def drift_fix(cfg: Config, move: moves.Move, ask: Callable[[str], str] | None = None) -> str:
    """Serve a ``drift_fix`` move: a merged ticket drifts from its Version lines (B-orch-051).

    A new fix ticket ``<task>x<n>`` on the merged ticket's module names the drifting lines, so
    the spec stage's drift gate, the coder and the Verifier hold it to their whole Version rows.
    The authority is the owner's words in the move; without them vp-rnd is asked.
    """
    task, p = move["task"], move["payload"]
    queue = cfg.stages[0].queue
    slice_ticket = next((t for t in enqueue.read_tickets(queue) if t.id == task), None)
    words = str(p.get("owner_words", "")).strip()
    module = str(p.get("module", "")) or (slice_ticket.module if slice_ticket else "")
    cards = [str(c) for c in p.get("cards", []) if str(c)]
    if not words or not module or not cards:
        why = f"{task}: a drift fix needs the owner's words, a module and the drifting lines"
        agent_inbox.notify(cfg, "vp-rnd", why, "planner")
        moves.post(cfg, task, sender="planner", to="vp-rnd", kind="ask", text=why)
        return "no owner words, module or lines: asked vp-rnd"
    lines = " ".join(cards)
    return _queue_fix(
        cfg,
        move,
        module,
        words,
        ticket=f"(a new fix ticket: the merged {task} drifts from its Version lines {lines})",
        first=f"{lines}: the code does every detail of each Version line",
        context_head=f"Version lines {lines} (the requirement): ",
        ask=ask,
    )


def _queue_fix(
    cfg: Config,
    move: moves.Move,
    module: str,
    words: str,
    *,
    ticket: str,
    first: str,
    context_head: str,
    ask: Callable[[str], str] | None,
    refused: Sequence[str] = (),
) -> str:
    """Ask for a fix of a merged ticket and queue it as ``<task>x<n>`` for the ready review.

    A fix the ready gate refuses is asked once more with the refusal (B-orchestrator-046, now
    for fix tickets too: five drift fixes were dead ends on their first refusal).
    """
    task = move["task"]
    queue = cfg.stages[0].queue
    slice_ticket = next((t for t in enqueue.read_tickets(queue) if t.id == task), None)
    prompt = engine.render(
        cfg,
        "planner_fix",
        ticket=ticket,
        reason=move["text"]
        + (
            "\n" + engine.render(cfg, "planner_fix_refused", refused="; ".join(refused))
            if refused
            else ""
        ),
        owner_words=words,
    )
    try:
        fix = json.loads(
            re.findall(r"\{.*\}", (ask or (lambda q: _ask(cfg, q)))(prompt), re.DOTALL)[0]
        )
        text = enqueue.fix_text(
            cfg,
            str(fix["change"]),
            list(fix.get("remove_names", [])),
            list(fix.get("renames", [])),
            words,
            touches=list(fix.get("touches", [])),
            context=context_head + str(fix["context"]),
            acceptance=[first, *(str(a) for a in fix["acceptance"])],
            done=str(fix["done"]),
            pinned=sorted(set(re.findall(r"tests/[\w/.\-]+\.py", move["text"]))),
            top_caller=enqueue.part(slice_ticket.text, enqueue.TOP_CALLER) if slice_ticket else "",
        )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return f"the Planner answer is not a usable fix: {exc}"
    taken = {t.id for t in enqueue.read_tickets(queue)} | state.State(cfg).task_ids()
    n = 1
    while f"{task}x{n}" in taken:
        n += 1
    new_id = f"{task}x{n}"
    text = enqueue.cite_old_paths(cfg, text)  # B-060: old files are cited, not inputs
    if slice_ticket is not None:  # B-062: the fix ticket belongs to the merged ticket's squad
        squad = (enqueue.part(slice_ticket.text, enqueue.SQUAD).split() or [""])[0]
        if squad and not enqueue.part(text, enqueue.SQUAD):
            text = f"{text.rstrip().rstrip('.')}. {enqueue.SQUAD}: {squad.rstrip('.,;')}."
    _, gate = enqueue.enqueue(cfg, task_id=new_id, module=module, text=text)
    if gate and not refused:
        return _queue_fix(
            cfg, move, module, words, ticket=ticket, first=first,
            context_head=context_head, ask=ask, refused=gate,
        )  # fmt: skip
    if gate:
        return "refused by the ready gate: " + "; ".join(gate)
    state.ops_log(cfg, new_id, move["kind"], f"fix ticket for {task}, move {move['id']}")
    return f"{new_id}: fix ticket queued for QA's ready review"
