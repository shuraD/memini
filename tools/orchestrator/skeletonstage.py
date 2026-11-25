"""The skeleton stage: the flow's steps 2 to 5 run by moves, with nobody carrying a message.

A scope is a version (the cards of its section of the Version file) or a feature (an explicit
card list given when the draft is asked for). Everything a project differs in is ``[skeleton]``
of the config: the roles, the documents and where they are written, the inputs, the size KPI.

- Step 2: a ``skeleton`` move to the author role. ``draft`` runs one agent WITH tools (it may
  write only the scope's documents) and then the machine check; a failing check gives one
  automatic revision, then the owner inbox. A person's comments arrive as the same move.
- Step 3: when the check passes ``draft`` posts a ``skeleton_review`` move to the reviewer role.
  ``review`` asks the model once: findings go back to the author as a ``skeleton`` move (bound
  by ``max_rounds``), ``ok`` writes the owner inbox entry.
- Step 4: ``approve`` records the owner's words with the content hash of the skeleton document.
- Step 5: ``stub`` queues the one ticket that creates the stubs, only for an approved content;
  ``stub_problems`` is that ticket's slice gate.

Every step writes an ops-ledger row.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.orchestrator import (
    cypherscan,
    docfix,
    engine,
    enqueue,
    flowmerge,
    gitops,
    inventory,
    layout,
    moves,
    planner,
    schemausage,
    skeleton,
    skeletonstats,
    skeletonsteps,
    state,
    vprnd,
)
from tools.orchestrator.config import Config
from tools.orchestrator.executor import executor_for

KIND = "skeleton"  # to the author: draft the documents, or revise them (the text is the comments)
REVIEW = "skeleton_review"  # to the reviewer: judge the skeleton against the cards
PROMPT = "architect_skeleton"  # the skeleton draft's prompt file
FIRST = "the first draft"  # the mode of a run that starts its documents from nothing
ENGINE_ROLE = "architect"  # the engine command of the author's run (config: engines.<name>)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def task(scope: str) -> str:
    """Return the id the moves and ops rows of a scope's skeleton carry."""
    return f"{KIND}-{scope}"


class MoveClosedError(Exception):
    """The move was cancelled or superseded while the author's agent ran: nothing more is done."""


class AgentFailedError(RuntimeError):
    """The author's agent run exited non-zero, so its documents are not a drafted round."""


def _check_open(cfg: Config, move_id: str) -> None:
    """Raise ``MoveClosedError`` when the move is no longer open (empty ``move_id``: no check)."""
    if move_id and (status := moves.get(cfg, move_id)["status"]) != "open":
        msg = f"{move_id} is {status}"
        raise MoveClosedError(msg)


def _ended(cfg: Config, move_id: str, code: int) -> list[str]:
    """Judge a returned agent run: raise for a closed move or (a move's run) a bad exit.

    Return the problem of a bad exit for a run a person started (no ``move_id``), else none.
    """
    _check_open(cfg, move_id)
    if code == 0:
        return []
    msg = f"the agent run exited with code {code}"
    if move_id:
        raise AgentFailedError(msg)
    return [msg]


def auto(cfg: Config, move: moves.Move) -> bool:
    """Return True when the move's steps run on their own (its ``steps``, else the config)."""
    steps = move["payload"].get("steps")
    return cfg.skeleton.auto_steps if steps is None else steps == "all"


def _asked(cfg: Config, who: str, *, drop: Sequence[str] = (moves.CANCELLED,)) -> list[moves.Move]:
    """Return the skeleton moves of ``who`` that still count, oldest first.

    A withdrawn (cancelled) move never happened for the flow; ``drop`` names the statuses to skip.
    """
    return [m for m in moves.for_task(cfg, who, KIND) if m["status"] not in drop]


def scope_cards(cfg: Config, scope: str) -> list[str]:
    """Return the explicit card list the scope was drafted with ([]: its Version section)."""
    asked = _asked(cfg, task(scope))
    return list(asked[0]["payload"].get("cards", [])) if asked else []


def _versions(cfg: Config, scope: str, cards: Sequence[str]) -> dict[str, str]:
    """Return card -> version, where an explicit card list IS the scope."""
    return docfix.scope_versions(cfg, scope, cards)


def known_ids(cfg: Config, scope: str, cards: Sequence[str]) -> set[str]:
    """Return the ids a document may cite as its card: the scope's cards and every ticket id."""
    ids = {c for c, v in _versions(cfg, scope, cards).items() if v == scope}
    queues = {
        cfg.queue,
        *(s.queue for s in cfg.stages),
        *(q.queue for q in cfg.code_queues.values()),
    }
    for queue in queues:
        lines = queue.read_text(encoding="utf-8").splitlines() if queue.is_file() else []
        ids |= {x.split()[0] for x in lines if x.strip() and not x.lstrip().startswith("#")}
    return ids


def source(repo: Path, rev: str) -> Callable[[str], str | None]:
    """Return the reader of a file's text at ``rev`` (None when the file is not there)."""

    def read(file: str) -> str | None:
        res = gitops.git(repo, "show", f"{rev}:{file}", check=False)
        return res.stdout if res.returncode == 0 else None

    return read


def outside(cfg: Config, doc: Path) -> dict[str, Any]:
    """Return the ``skeleton.check`` arguments for the cards served outside the code.

    The section is ``[skeleton] outside_code_section``; a file counts when it exists in the code
    repository at HEAD. Empty setting: no section is read.
    """
    return skeleton.outside_args(doc, cfg.skeleton.outside_code_section, source(cfg.repo, "HEAD"))


def outside_hint(cfg: Config, problems: Sequence[str]) -> str:
    """Return the rule for cards served by a non-code file when a card has no function ("": none).

    It is added to the feedback of a revision, never to the check's problems.
    """
    title = cfg.skeleton.outside_code_section
    if not title or not any(p.endswith(" has no function") for p in problems):
        return ""
    return (
        f"\nA card served by a non-code file (deployment, config) goes in the section {title!r} "
        "with its file (| Card | File | Why |), never onto a function row."
    )


def digest(cfg: Config, scope: str) -> str:
    """Return the content hash of the scope's skeleton document."""
    return hashlib.sha256(cfg.skeleton.doc(KIND, scope).read_bytes()).hexdigest()


VERDICT = re.compile(r"\b(REUSE|EXTEND|PORT|NEW)\b")
PORT = re.compile(r"\bPORT\s+`?([\w./-]+\.py):([A-Za-z_][\w.]*)")  # PORT <old file:function>
ENTRY_TABLE = ("Entry point", "Function", "Top caller row")
OLD_TABLE = ("Old command", "Top caller row", "Why")
LATER = "not in this version"  # an old command table's Top caller row cell: not built now


def method_problems(
    cfg: Config,
    doc: Path,
    rows: Sequence[skeleton.Row],
    scope_text: str | None = None,
    flows: Collection[str] = (),
) -> list[str]:
    """Return where the document breaks the architect's method (each names its row or entry).

    Once the inventory is built: every Note starts with its functionality line and gives a
    verdict REUSE, EXTEND, PORT or NEW, and an inventory entry a Note cites exists. Always: a
    PORT names a function of the old code (``port_problems``), every entry point of the
    repository is in the entry point table or is a top caller, and every command of the old code
    the scope needs has a top caller of its own (``old_command_problems``; ``scope_text``), and
    a design choices table follows the flow-merge rules (``flowmerge.design_problems``; its Used
    by names ``flows``, the flows of the flow-merge document).
    """
    found: list[str] = port_problems(cfg, rows)
    inv = inventory.load(cfg) or {}
    for r in rows if inv else ():
        where = f"line {r.line} {r.label}"
        verdict = VERDICT.search(r.note)
        if not verdict or not re.search(r"\w", r.note[: verdict.start()]):
            found.append(
                f"{where}: the Note needs its functionality line first, "
                "then REUSE, EXTEND, PORT or NEW"
            )
        found += [
            f"{where}: cites {c}, which is not in the inventory"
            for c in inventory.missing_citations(inv, r.note)
        ]
    listed = {
        t for row in skeleton.table(doc, ENTRY_TABLE) for t in re.findall(r"[\w.:-]+", row[0])
    }
    tops = {r.target for r in rows if r.top}
    names = {t.rpartition(":")[2] for t in tops}
    for name, at in inventory.entry_points(cfg).items():
        if name not in listed and at not in tops and name.replace("-", "_") not in names:
            found.append(
                f"entry point {name} ({at}) is neither in the entry point table nor a top caller"
            )
    return (
        found
        + old_command_problems(cfg, doc, rows, scope_text)
        + flowmerge.design_problems(doc, flows)
    )


def _defined(path: Path) -> set[str]:
    """Return the names of the functions and classes a Python file defines (none: unreadable)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return set()
    kinds = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    return {n.name for n in ast.walk(tree) if isinstance(n, kinds)}


def port_problems(cfg: Config, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return the PORT verdicts that name no function of the old code (``[skeleton] old_code``).

    A PORT brings a functionality of the old code over: ``PORT <file>:<function>``, the file
    relative to the old code. Nothing is checked when old_code is no folder.
    """
    old = cfg.skeleton.old_code
    if old is None or not old.is_dir():
        return []
    found: list[str] = []
    for r in rows:
        where = f"line {r.line} {r.label}"
        cited = list(PORT.finditer(r.note))
        if re.search(r"\bPORT\b", r.note) and not cited:
            found.append(f"{where}: PORT needs the old function it ports: PORT <file>:<name>")
        for m in cited:
            if m[2].split(".")[-1] not in _defined(old / m[1]):
                found.append(f"{where}: PORT cites {m[1]}:{m[2]}, which is not in the old code")
    return found


def card_evidence(cfg: Config, scope: str, cards: Sequence[str]) -> str | None:
    """Return the scope's card lines with their old-code evidence (None: no card is known)."""
    return docfix.scope_evidence(cfg, scope, cards)


def _needed(name: str, at: str, text: str | None, files: cypherscan.Cited) -> bool:
    """Return True when the scope needs the old command ``name`` (no scope text: every one).

    The scope text names it, or cites (``files``: its citations) a function of the file that
    registers it (``at``: ``file:line``) whose name is the command's or its end (``memini_ask``
    serves ``ask``).
    """
    spelled = {name, name.replace("-", "_"), name.replace("_", "-")}
    if text is None or any(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", text) for n in spelled
    ):
        return True
    own, path = name.replace("-", "_"), at.rpartition(":")[0]
    return any(
        own == last or own.endswith(f"_{last}")
        for file, names in files.items()
        if path and cypherscan.same_file(path, file)
        for last in (n.rpartition(".")[2] for n in names if n)
    )


def old_command_problems(
    cfg: Config, doc: Path, rows: Sequence[skeleton.Row], scope_text: str | None = None
) -> list[str]:
    """Return the old code's commands the scope needs that have no top caller of their own.

    The commands are the entry points of ``[skeleton] old_code`` (``inventory.entry_points``):
    its packaging scripts and every interface of every kind (CLI sub-commands, MCP tools ...) in
    its whole tree, minus ``old_code_skip``. With ``scope_text`` (the scope's card lines and
    their evidence) only a command it names, or whose serving function it cites, is checked.
    A command is served by a top caller whose function has its name (dashes as underscores) or
    ends in ``_<name>``, or by a row of the old command table that names a top caller row, or
    ``not in this version``, and gives the reason. Nothing is checked when old_code is no folder.
    """
    old = cfg.skeleton.old_code
    if old is None or not old.is_dir():
        return []
    tops = {r.id: r.name.rpartition(".")[2] for r in rows if r.top}
    table: dict[str, tuple[str, str]] = {}
    for cells in skeleton.table(doc, OLD_TABLE):
        command, row_id, why = [*cells, "", "", ""][:3]
        if command.split():  # "group add" or "add": the command is its last word
            table.setdefault(command.split()[-1], (row_id, why.strip(" -")))
    found: list[str] = []
    files = cypherscan.cited(scope_text) if scope_text else {}
    for name, at in inventory.entry_points(cfg, old, cfg.skeleton.old_code_skip).items():
        own = name.replace("-", "_")
        if not _needed(name, at, scope_text, files) or any(
            f == own or f.endswith(f"_{own}") for f in tops.values()
        ):
            continue
        row_id, why = table.get(name, ("", ""))
        where = f"old command {name} ({at})"
        if row_id.casefold() == LATER and why:
            continue
        if not row_id:
            found.append(
                f"{where} has no top caller of its own and no row in the old command table "
                f"({' | '.join(OLD_TABLE)})"
            )
        elif row_id not in tops:
            found.append(f"{where}: row {row_id} of the old command table is not a top caller")
        elif not why:
            found.append(f"{where}: the old command table gives no reason why {row_id} serves it")
    return found


def interface_problems(cfg: Config, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return the interface rows that do not wrap one core row.

    An interface row is a top caller whose function serves an interface of the repository's or
    the old code's interface scan (its name, or ``_<name>`` at its end). It names the core row it
    calls (``calls <row id>`` in its Note), reads and writes nothing itself, and every interface
    row of the same name (an MCP tool and a CLI command of one action) calls the same core row.
    """
    ids = {r.id for r in rows if r.id}
    names = [n.replace("-", "_") for n in skeletonstats.interface_groups(cfg)]
    found: list[str] = []
    cores: dict[str, set[str]] = {}
    for r in rows if names else ():
        function = r.name.rpartition(".")[2]
        served = [n for n in names if function == n or function.endswith(f"_{n}")]
        if not r.top or not served:
            continue
        where = f"line {r.line} {r.label}: the interface row of {', '.join(served)}"
        core = skeleton.core_row(r, ids)
        if core is None:
            found.append(f"{where} names no core row it calls ('calls <row id>' in its Note)")
        if r.reads or r.writes:
            found.append(f"{where} reads or writes itself: its core row does the work")
        for n in served:
            cores.setdefault(n, set()).add(core or "")
    found += [
        f"interface {n}: its interface rows call different core rows ({', '.join(sorted(c))})"
        for n, c in sorted(cores.items())
        if len(c) > 1
    ]
    return found


_OLD_FUNCTION = re.compile(r"([\w./-]+\.py):([A-Za-z_][\w.]*)")  # file:function of the evidence
_EVIDENCE = " (old code: "  # where a card line's old-code evidence starts (enqueue.card_text)


def top_caller_problems(
    cfg: Config, rows: Sequence[skeleton.Row], scope_text: str | None
) -> list[str]:
    """Return the top callers that are no interface entry.

    A top caller serves an interface of the repository's or the old code's interface scan (its
    function's name, or ``_<name>`` at its end), or a card of its row names an interface: the
    card's old-code evidence first cites a function of ``[skeleton] entry_functions``, or its
    line matches ``[skeleton] interface_words``. A card naming a plain function gives a core row
    on the path of the top caller that calls it. Rows whose cards are not in ``scope_text`` (the
    scope's card lines and evidence) are not asked; nothing is checked when ``[skeleton]
    old_code`` is no folder.
    """
    sk = cfg.skeleton
    old = sk.old_code
    if scope_text is None or old is None or not old.is_dir():
        return []
    names = [n.replace("-", "_") for n in skeletonstats.interface_groups(cfg)]
    lines = dict(re.findall(r"^([\w-]+): (.*)$", scope_text, re.MULTILINE))
    words = re.compile(sk.interface_words) if sk.interface_words else None
    found: list[str] = []
    for r in rows:
        function = r.name.rpartition(".")[2]
        texts = [lines[c] for c in r.cards if c in lines]
        served = any(function == n or function.endswith(f"_{n}") for n in names)
        if not r.top or not texts or served:
            continue
        plain: list[str] = []
        named = False
        for text in texts:
            line, _, evidence = text.partition(_EVIDENCE)
            first = _OLD_FUNCTION.search(evidence)
            if (first and first[2].rpartition(".")[2] in sk.entry_functions) or (
                words and words.search(line)
            ):
                named = True
            elif first and first[2].rpartition(".")[2] in _defined(old / first[1]):
                plain.append(f"{first[1]}:{first[2]}")
        if not named:
            found.append(
                f"line {r.line} {r.label}: a top caller but no interface entry (no interface of "
                "the interface scan, no card naming a command, tool or API)"
                + (
                    f"; its card names the plain function {', '.join(plain)}: make it a core row "
                    "on the path of the top caller that calls it"
                    if plain
                    else ""
                )
            )
    return found


def check(
    cfg: Config, scope: str, cards: Sequence[str], *, documents: bool = True
) -> tuple[list[skeleton.Row], skeleton.Report | None, list[str]]:
    """Run the machine check; return the rows, the report and every problem (none: it passes).

    A problem is a document that is not written, a card with no function, an inconsistent row,
    or existing code that differs from its row (a planned file is not expected in the code yet).
    With a flow-merge pre-step on, the skeleton follows its document
    (``skeletonsteps.flow_problems``). With ``[skeleton] steps`` the rows must declare their
    Reads and Writes, and the documents of the steps get their checks; ``documents=False``
    checks the skeleton document alone.
    """
    sk = cfg.skeleton
    kinds = list(sk.documents) if documents else [KIND]
    absent = [p for p in (sk.doc(k, scope) for k in kinds) if not p.is_file()]
    problems = [f"{p.name} is not written" for p in absent]
    if sk.doc(KIND, scope) in absent:
        return [], None, problems
    rows, bad = skeleton.read(sk.doc(KIND, scope))
    squads = {c.id: c.squad for c in enqueue.cards(cfg).values()}
    try:
        report = skeleton.check(
            rows, scope, _versions(cfg, scope, cards), squads, **outside(cfg, sk.doc(KIND, scope))
        )
    except ValueError as exc:
        return rows, None, [*problems, str(exc)]
    report.problems[:0] = bad
    differs = skeleton.compare(rows, source(cfg.repo, cfg.main_branch))
    problems += [f"card {c} has no function" for c in report.missing]
    problems += report.problems
    evidence = card_evidence(cfg, scope, cards)
    problems += method_problems(
        cfg, sk.doc(KIND, scope), rows, evidence, skeletonsteps.flows(cfg, scope)
    )
    problems += skeletonsteps.flow_problems(cfg, scope, rows)
    problems += skeleton.unexplained(rows, differs, built=False)
    if sk.steps:  # the separate steps read the stored items from the rows
        problems += skeleton.rw_problems(rows)
        problems += layout.problems(cfg, sk.doc(KIND, scope), rows)
        problems += interface_problems(cfg, rows)
        problems += top_caller_problems(cfg, rows, evidence)
        problems += schemausage.skeleton_problems(cfg, scope, rows)
        if documents:
            problems += skeletonsteps.problems(cfg, scope, rows, known_ids(cfg, scope, cards))
    return rows, report, problems


def _size(rows: Sequence[skeleton.Row]) -> str:
    return f"{len(rows)} functions in {len({r.file for r in rows})} files"


def kpi(cfg: Config) -> str:
    """Return the size KPI text: the section of ``kpi_file`` under ``kpi_heading``."""
    sk = cfg.skeleton
    if sk.kpi_file is None or not sk.kpi_file.is_file():
        return "none given"
    text = sk.kpi_file.read_text(encoding="utf-8")
    if not sk.kpi_heading:
        return text.strip()
    parts = re.split(r"^#+ ", text, flags=re.MULTILINE)
    return next((p.strip() for p in parts if p.startswith(sk.kpi_heading)), "none given")


def _values(
    cfg: Config, scope: str, cards: Sequence[str], step: str, own: Sequence[str]
) -> dict[str, str]:
    """Return the prompt values a run of ``step`` shares with every other step's run."""
    sk = cfg.skeleton
    docs = {k: sk.doc(k, scope) for k in sk.documents}
    command = ["uv", "run", "python", "-m", "tools.orchestrator"]
    if step == KIND:
        argv_check = [*command, "skeleton-check", scope, "--doc", str(docs[KIND]), "--repo"]
    else:
        argv_check = [*command, "docs-check", scope, "--step", step]
    argv_check += ["--cards", ",".join(cards)] if cards else []
    store = next((x for x in cfg.inventory.stores if x.name == cfg.census.store), None)
    note = "  (before the stubs exist, a planned file or function reported as missing is expected)"
    return {
        "scope": scope,
        "cards": ", ".join(cards) or f"every card line of the section {scope} of the Version file",
        "version_file": str(cfg.version_file),
        "cards_dir": str(cfg.cards_dir),
        "inventories": str(sk.inventories),
        "old_code": str(sk.old_code or "none"),
        "repo": str(cfg.repo),
        "kpi": kpi(cfg),
        "store_language": store.query_language if store and store.query_language else "query",
        "store_capabilities_hint": store.capabilities_hint if store else "",
        "documents": "\n".join(f"- {docs[k]}" for k in own),
        "pre_documents": "\n".join(f"- {docs[sk.step[n].document]}" for n in sk.pre_steps)
        or "none",
        "doc": str(docs[own[0]]),
        "census": str(schemausage.path(cfg, scope)),
        "check_command": " ".join(argv_check) + (note if step == KIND else ""),
        "names_command": " ".join([*command, "inventory-check", "--names-from", str(docs[own[0]])]),
        **{f"doc_{k}": str(p) for k, p in docs.items()},
    }


# ------------------------------------------------------------------ step 2: the author
def _run(
    cfg: Config,
    scope: str,
    cards: Sequence[str],
    feedback: str,
    step: str = KIND,
    *,
    mode: str = "",
    move_id: str = "",
) -> list[str]:
    """Run the author's agent once for ``step``; return the problems of the run itself.

    With ``move_id`` (the run belongs to a move) the move's status is read again once the agent
    returns: a cancelled or superseded move raises ``MoveClosedError``, and a non-zero exit raises
    ``AgentFailedError``; without it (a person runs the step) the exit shows as a problem.

    ``step`` is the skeleton draft or a later step with a prompt; ``mode`` forces the first
    draft (default: revise a document that exists). Every document the run may write is then
    stamped with the fingerprint of its prompt files. The agent's working directory
    is the repository (so it can run the read-only check); the guard hook lets it write only the
    step's documents (the skeleton draft: every document, or only the skeleton when later steps
    write the others), read nothing private, and name only paths of the repository and the
    documents in a shell command. A change to the repository's files is a problem.
    """
    sk = cfg.skeleton
    name = engine.pick_engines(cfg, None)["qa"]
    if ENGINE_ROLE not in cfg.engines[name].roles:
        msg = f"engine {name} has no {ENGINE_ROLE} command"
        raise ValueError(msg)
    run_dir = cfg.state_dir / "runs" / task(scope)
    run_dir.mkdir(parents=True, exist_ok=True)
    n = len(list(run_dir.glob("*-settings.json"))) + 1
    docs = {k: sk.doc(k, scope) for k in sk.documents}
    if step == KIND:
        prompt_name, budget, timeout = PROMPT, sk.budget_usd, sk.timeout_s
        own = skeletonsteps.draft_documents(cfg)
    else:
        st = sk.step[step]
        prompt_name, own = st.prompt, [st.document]
        budget, timeout = st.budget_usd or sk.budget_usd, st.timeout_s or sk.timeout_s
    sk.dir.mkdir(parents=True, exist_ok=True)
    inventory.ensure(cfg, os.environ)  # the architect cites what the environment provides
    full, summary = inventory.paths(cfg)
    settings_path = run_dir / f"{n:02d}-settings.json"
    settings = engine.settings(
        cfg,
        sk.dir,
        writable=[docs[k].relative_to(sk.dir).as_posix() for k in own],
        guard_config=run_dir / f"{n:02d}-guard.json",
        protected=[],
        deny_read=sk.deny_read,
        bash_roots=[cfg.repo],
        allow_read=[full.parent, schemausage.path(cfg, scope).parent],  # the census file too
    )
    settings_path.write_text(engine.json_text(settings), encoding="utf-8")
    values = _values(cfg, scope, cards, step, own)
    values.update(
        mode=mode or ("revise the documents" if docs[own[0]].is_file() else FIRST),
        feedback=feedback,
        inventory=str(full),
        inventory_summary=str(summary),
    )
    rules = sk.step[step].rules if step != KIND else ""
    values["rules"] = engine.render(cfg, rules, **values).strip() if rules else ""
    values["document_rules"] = skeletonsteps.document_rules(cfg, values)
    values["layout_rules"] = engine.render(cfg, layout.PROMPT, **layout.values(cfg)).strip()
    prompt = engine.render(cfg, prompt_name, **values)
    run_cfg = dataclasses.replace(cfg, max_budget_usd=budget or cfg.max_budget_usd)
    argv = engine.command(
        run_cfg, name, ENGINE_ROLE, workdir=cfg.repo, settings=settings_path, prompt=prompt
    )
    before = gitops.out(cfg.repo, "status", "--porcelain")
    limit = timeout or cfg.engine_timeout_s
    which = "" if step == KIND else f" {step}"
    state.ops_log(
        cfg,
        task(scope),
        "agent_started",
        f"run {n}{which}: {sk.author} ({name}), time limit {limit // 60} min",
        run=n,
        role=sk.author,
        limit_min=limit // 60,
        **({"step": step} if step != KIND else {}),
    )
    started = time.monotonic()
    with state.heartbeat(
        cfg, task(scope), f"run {n} {step}", sk.heartbeat_min, run=n, step=step, role=sk.author
    ):
        res = executor_for("local", cfg.env_allow).run(
            argv,
            cwd=cfg.repo,
            stdin=prompt if cfg.engines[name].stdin else None,
            timeout=limit,
            pass_env=cfg.engines[name].env,
        )
    text, cost = engine.agent_output(res.stdout)
    minutes = round((time.monotonic() - started) / 60, 1)
    state.ops_log(
        cfg,
        task(scope),
        "agent_finished",
        f"run {n}: exit {res.code}, cost {cost} usd, {minutes} min",
        run=n,
        exit=res.code,
        cost_usd=cost,
        minutes=minutes,
    )
    (run_dir / f"{n:02d}.log").write_text(
        f"exit {res.code}\ncost_usd {cost}\n{text}{res.stderr}", encoding="utf-8"
    )
    if exited := _ended(cfg, move_id, res.code):
        return exited
    value = skeletonsteps.fingerprint(cfg, skeletonsteps.prompt_files(cfg, step, PROMPT))
    for k in own:
        if docs[k].is_file():
            skeletonsteps.stamp(docs[k], value)
    if gitops.out(cfg.repo, "status", "--porcelain") != before:
        return ["the run changed files of the repository: it may write only its documents"]
    return []


def gate(cfg: Config, scope: str, cards: Sequence[str]) -> tuple[list[skeleton.Row], list[str]]:
    """Return the skeleton's rows and the problems that keep the later steps waiting."""
    rows, _, found = check(cfg, scope, cards, documents=False)
    return rows, found + ([] if cfg.skeleton.steps else skeleton.rw_problems(rows))


def run_step(
    cfg: Config, scope: str, cards: Sequence[str], step: str, move_id: str = ""
) -> list[str]:
    """Run one step around the skeleton draft alone; return its document's problems (none: ok).

    A later step runs only once the skeleton passes its own check with Reads and Writes
    declared; a pre-step (``[skeleton] pre_steps``) runs before the skeleton exists. A
    machine step writes its document; a step with a prompt runs the author's agent on the
    current documents (told the current check output), then the machine writes its own cells
    of that document again.
    """
    sk = cfg.skeleton
    if step not in sk.step:
        msg = f"no [skeleton.step.{step}] table"
        raise ValueError(msg)
    st = sk.step[step]
    if (not st.prompt and step not in skeletonsteps.MACHINE) or (
        st.check and st.check not in skeletonsteps.CHECKS
    ):
        msg = f"[skeleton.step.{step}] names no machine step or no known check"
        raise ValueError(msg)
    rows, found = ([], []) if step in sk.pre_steps else gate(cfg, scope, cards)
    if found:
        head = f"the skeleton of {scope} fails its check, {step} waits for it"
        return [f"{p} {skeleton.OWNED}" for p in (head, *found)]
    known = known_ids(cfg, scope, cards)
    if not st.prompt:
        skeletonsteps.MACHINE[step](cfg, scope, cards)
    else:
        feedback, mode = "none", ""
        files = skeletonsteps.prompt_files(cfg, step, PROMPT)
        if skeletonsteps.stale(sk.doc(st.document, scope), skeletonsteps.fingerprint(cfg, files)):
            to_history(cfg, scope, [st.document], why=f"{step}: its prompt changed")
            for other, o in sk.step.items():  # the machine's part of the document, again
                if o.document == st.document and not o.prompt:
                    skeletonsteps.MACHINE[other](cfg, scope, cards)
            mode = FIRST
        elif sk.doc(st.document, scope).is_file():
            now = skeletonsteps.problems(cfg, scope, rows, known, only=[step])
            feedback = "The machine check now:\n- " + ("\n- ".join(now) or "passes")
        ran = _run(cfg, scope, cards, feedback, step, mode=mode, move_id=move_id)
        if ran:
            return ran
        if st.check in skeletonsteps.AFTER:
            skeletonsteps.AFTER[st.check](cfg, scope, rows)
    found = skeletonsteps.problems(cfg, scope, rows, known, only=[step])
    state.ops_log(
        cfg,
        task(scope),
        "skeleton_step",
        f"{step}: " + ("check ok" if not found else f"check failed ({len(found)})"),
        step=step,
        problems=found[:20],
    )
    return found


def step_done(cfg: Config, scope: str, step: str, then: str = "") -> bool:
    """Return True when ``step`` is done: its document written, its check passed when it last ran.

    A step whose document ``then`` (the next step) completes is done once it ran.
    """
    sk = cfg.skeleton
    st = sk.step[step]
    if not sk.doc(st.document, scope).is_file():
        return False
    ran = [
        r for r in state.ops_rows(cfg, task(scope), "skeleton_step") if r["details"]["step"] == step
    ]
    shared = bool(then) and sk.step[then].document == st.document
    return bool(ran) and (shared or not ran[-1]["details"]["problems"])


def waits_for(cfg: Config, scope: str, step: str) -> str:
    """Return why ``step`` may not run by hand yet: the previous step is not done ("": it may).

    The first step waits for the skeleton's own check, which ``run_step`` runs.
    """
    steps = cfg.skeleton.steps
    at = steps.index(step) if step in steps else 0
    if at == 0 or step_done(cfg, scope, steps[at - 1], then=step):
        return ""
    return f"{step} waits: {steps[at - 1]} is not done; run `{steps[at - 1]} {scope}` first"


def _step_rows(cfg: Config, scope: str, cards: Sequence[str]) -> list[tuple[str, str]]:
    """Return a (name, value) row per step: done or not, and its check's problems now."""
    sk = cfg.skeleton
    rows, found = gate(cfg, scope, cards)
    known = known_ids(cfg, scope, cards)

    def row(step: str, then: str = "") -> tuple[str, str]:
        done = "done" if step_done(cfg, scope, step, then=then) else "not done"
        n = len(skeletonsteps.problems(cfg, scope, rows, known, only=[step]))
        return (f"Step {step}", f"{done}, {n} problems")

    steps = [row(step) for step in sk.pre_steps]
    steps.append(("Step skeleton", f"{'not done' if found else 'done'}, {len(found)} problems"))
    for at, step in enumerate(sk.steps):
        steps.append(row(step, sk.steps[at + 1] if at + 1 < len(sk.steps) else ""))
    return steps


def stats(cfg: Config, scope: str, cards: Sequence[str], compare: Path | None = None) -> Path:
    """(Re)write the scope's stats summary (``skeletonstats``); return its path.

    After the documents' numbers, a row per step: done or not, and its check's problems now
    (None when the checks cannot run, e.g. no Version file).
    """
    try:
        steps = _step_rows(cfg, scope, cards)
    except (OSError, ValueError):
        names = (*cfg.skeleton.pre_steps, KIND, *cfg.skeleton.steps)
        steps = [(f"Step {s}", skeletonstats.NONE) for s in names]
    return skeletonstats.write(cfg, scope, steps, VERDICT, compare)


def to_history(
    cfg: Config, scope: str, kinds: Sequence[str] = (), why: str = "--fresh"
) -> Path | None:
    """Move the scope's documents (or those of ``kinds``) to the skeleton history.

    The folder is ``<state_dir>/skeleton-history/<scope>/<UTC time>/``. Nothing is deleted:
    the documents keep their names in a new folder, and an ops-ledger row says where they went
    and ``why``. Return that folder, or None when no document exists.
    """
    sk = cfg.skeleton
    found = [p for p in (sk.doc(k, scope) for k in kinds or sk.documents) if p.is_file()]
    if not found:
        return None
    when = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = cfg.state_dir / "skeleton-history" / scope / when
    while dest.exists():  # an existing folder is never written into
        dest = dest.with_name(dest.name + "+")
    dest.mkdir(parents=True)
    for p in found:
        shutil.move(p, dest / p.name)
    names = [p.name for p in found]
    state.ops_log(
        cfg,
        task(scope),
        "skeleton_moved_to_history",
        f"{why}: {', '.join(names)} moved to {dest}",
        to=str(dest),
        files=names,
    )
    return dest


def later_steps(cfg: Config, scope: str, cards: Sequence[str], move_id: str = "") -> list[str]:
    """Run the configured steps after the skeleton in order, then the whole stage check.

    Return every problem left (``run_steps``, then the check).
    """
    left = run_steps(cfg, scope, cards, cfg.skeleton.steps, move_id)
    return list(dict.fromkeys([*check(cfg, scope, cards)[2], *left]))


def run_steps(
    cfg: Config, scope: str, cards: Sequence[str], names: Sequence[str], move_id: str = ""
) -> list[str]:
    """Run the steps ``names`` in order; return the problems their documents keep.

    A machine step runs once (its document may still lack the cells a later review fills); a
    step with a prompt whose document fails its check runs again, up to ``max_rounds`` runs,
    while a problem it can fix is left: problems unchanged after a run, or only the skeleton's
    (``skeleton.OWNED``), stop it.
    """
    left: list[str] = []
    for name in names:
        found = run_step(cfg, scope, cards, name, move_id)
        for _ in range(cfg.max_rounds - 1) if cfg.skeleton.step[name].prompt else ():
            if all(skeleton.OWNED in p for p in found):
                break
            again = run_step(cfg, scope, cards, name, move_id)
            unchanged, found = again == found, again
            if unchanged:
                break
        left += found if cfg.skeleton.step[name].prompt else []
        stats(cfg, scope, cards)
    return left


def _rounds(cfg: Config, who: str) -> int:
    """Return the automatic skeleton rounds since a person last spoke (reviewer and author)."""
    asked = _asked(cfg, who)
    sk = cfg.skeleton
    last_person = max(
        (i for i, m in enumerate(asked) if m["from"] not in (sk.reviewer, sk.author)), default=-1
    )
    return len(asked) - 1 - last_person


def _before_draft(cfg: Config, move: moves.Move, scope: str, cards: Sequence[str]) -> str:
    """Move old documents to the history, run the pre-steps; return why the draft stops ("").

    ``fresh`` moves every document; a skeleton written from other prompt files moves the draft's
    own. The pending pre-steps run in order (``run_steps``); with ``auto`` false the owner runs
    each by hand and the draft waits; a pre-step document that still fails goes to the owner.
    """
    sk = cfg.skeleton
    files = skeletonsteps.prompt_files(cfg, KIND, PROMPT)
    if move["payload"].get("fresh"):
        to_history(cfg, scope)
    elif skeletonsteps.stale(sk.doc(KIND, scope), skeletonsteps.fingerprint(cfg, files)):
        own = skeletonsteps.draft_documents(cfg)
        to_history(cfg, scope, own, why="the skeleton prompt changed")
    before = skeletonsteps.pending(cfg, scope)
    if before and not auto(cfg, move):
        text = f"the draft waits: run `{before[0]} {scope}`, then skeleton-draft {scope}"
        state.ops_log(cfg, move["task"], "skeleton_step_waiting", text, next=before[0])
        return text
    if left := run_steps(cfg, scope, cards, before, move["id"]):
        found = "; ".join(left)
        vprnd._escalate(cfg, {**move, "text": f"the pre-steps of {scope} fail: {found}"})
        return f"check failed: {found}"
    return ""


def draft(cfg: Config, move: moves.Move) -> str:
    """Handle a ``skeleton`` move: draft or revise, check, then the reviewer or the owner.

    First the pre-steps whose document is missing or stale run (``skeletonsteps.pending``); with
    ``auto`` false the draft waits for them instead, each run by hand, and a pre-step document
    that still fails its check goes to the owner without a draft.
    With ``[skeleton] steps`` the draft writes the skeleton alone; once it passes its own check
    the steps run in their order (``later_steps``) and the whole check decides. With
    ``auto_steps`` false no step runs: an ops row names the step that waits and the reviewer
    gets the move, as without steps. A move with
    ``fresh`` first moves the scope's documents to the history (``to_history``), so the run is
    a first draft; so does a skeleton document that records the fingerprint of other prompt
    files than the current ones (only the documents this run writes are moved).
    """
    sk = cfg.skeleton
    scope = str(move["payload"]["scope"])
    cards = list(move["payload"].get("cards", []))
    who = move["task"]
    feedback = move["text"] if move["payload"].get("comments") else "none"
    try:
        if stopped := _before_draft(cfg, move, scope, cards):
            return stopped
        alone = not sk.steps  # the single run is checked with every document it writes
        if sk.doc(KIND, scope).is_file():  # a revision starts from the current check output
            now = check(cfg, scope, cards, documents=alone)[2]
            feedback += "\nThe machine check now:\n- " + ("\n- ".join(now) or "passes")
            feedback += outside_hint(cfg, now)
        for attempt in (1, 2):  # one automatic revision, like the spec stage's one retry
            ran = _run(cfg, scope, cards, feedback, move_id=move["id"])
            rows, report, problems = check(cfg, scope, cards, documents=alone)
            problems = [*ran, *problems]
            state.ops_log(
                cfg,
                who,
                "skeleton_drafted",
                f"round {attempt} for {move['from']}: {_size(rows)}; "
                + ("check ok" if not problems else f"check failed ({len(problems)})"),
                move=move["id"],
                functions=len(rows),
                files=len({r.file for r in rows}),
                missing=len(report.missing) if report else None,
                extra=len(report.extra) if report else None,
                problems=problems[:20],
            )
            if not problems:
                break
            feedback = "Fix only these problems:\n- " + "\n- ".join(problems)
            feedback += outside_hint(cfg, problems)
        if sk.steps:  # the skeleton is the first step of the stats summary
            stats(cfg, scope, cards)
        if not problems and sk.steps and auto(cfg, move):
            problems = later_steps(cfg, scope, cards, move["id"])
            _check_open(cfg, move["id"])
        elif not problems and sk.steps:  # the owner runs each step's command by hand
            state.ops_log(
                cfg,
                who,
                "skeleton_step_waiting",
                f"{sk.steps[0]} waits: run `{sk.steps[0]} {scope}` ([skeleton] auto_steps = false)",
                next=sk.steps[0],
                steps=list(sk.steps),
            )
            return f"drafted: {_size(rows)}; check ok; the review follows the last step"
    except (
        MoveClosedError
    ) as exc:  # cancelled or superseded during a run: no log, no step, no review
        return f"stopped: {exc}; nothing recorded"
    except Exception as exc:  # an open move would repeat the agent run every cycle
        problems = [f"the run failed ({type(exc).__name__}: {exc})"]
    steps = {"steps": move["payload"]["steps"]} if move["payload"].get("steps") else {}
    owned = [p for p in problems if skeleton.OWNED in p]
    if owned and _rounds(cfg, who) < cfg.max_rounds - 1:  # the steps cannot fix these
        text = "the later steps cannot fix these, fix the skeleton: " + "; ".join(owned)
        state.ops_log(cfg, who, "skeleton_findings", text, round=_rounds(cfg, who) + 1)
        sent = moves.post(
            cfg,
            who,
            sender=sk.author,
            to=sk.author,
            kind=KIND,
            text=text,
            scope=scope,
            cards=cards,
            comments=True,
            **steps,
        )
        moves.supersede(cfg, who, (KIND,), sent, keep=[move["id"]])
        problems = [p for p in problems if p not in owned]
        if not problems:
            return f"sent back to {sk.author}: {text}"
    if problems:
        found = "; ".join(problems)
        vprnd._escalate(cfg, {**move, "text": f"the skeleton of {scope} fails its check: {found}"})
        return f"check failed: {found}"
    sent = moves.post(
        cfg,
        who,
        sender=sk.author,
        to=sk.reviewer,
        kind=REVIEW,
        text=f"judge the skeleton of {scope} against its cards ({_size(rows)}, check ok)",
        scope=scope,
        cards=cards,
        **steps,
    )
    moves.supersede(cfg, who, (REVIEW,), sent)
    return f"drafted: {_size(rows)}; check ok; sent to {sk.reviewer}"


def review_after_steps(cfg: Config, scope: str, step: str, found: Sequence[str]) -> str | None:
    """Send the review once the last step run by hand passes; return the move id (None: not yet).

    Only for a draft whose steps run by hand (``auto`` false), after the last configured step
    whose check passed, when the whole stage check passes. An auto move that is still open sends
    its review itself; once it is closed (done, escalated) a by-hand pass of the last step does.
    """
    sk = cfg.skeleton
    asked = _asked(cfg, task(scope), drop=(moves.CANCELLED, moves.SUPERSEDED))
    if found or not asked or not sk.steps or step != sk.steps[-1]:
        return None
    if auto(cfg, asked[-1]) and asked[-1]["status"] not in moves.FINISHED:
        return None
    cards = scope_cards(cfg, scope)
    rows, _, problems = check(cfg, scope, cards)
    if problems:
        return None
    last = asked[-1]["payload"]
    sent = moves.post(
        cfg,
        task(scope),
        sender=sk.author,
        to=sk.reviewer,
        kind=REVIEW,
        text=f"judge the skeleton of {scope} against its cards ({_size(rows)}, every step done)",
        scope=scope,
        cards=cards,
        **({"steps": last["steps"]} if last.get("steps") else {}),
    )
    moves.supersede(cfg, task(scope), (REVIEW,), sent)
    return sent


# ------------------------------------------------------------------ step 3: the reviewer
def _card_lines(cfg: Config, scope: str, cards: Sequence[str]) -> str:
    """Return the Version file's lines of the scope's cards."""
    wanted = _versions(cfg, scope, cards)
    lines = cfg.version_file.read_text(encoding="utf-8").splitlines()
    return "\n".join(x for x in lines if (m := docfix._ROW.match(x)) and wanted.get(m[1]) == scope)


def review(cfg: Config, move: moves.Move) -> str:
    """Handle a ``skeleton_review`` move: one model call; ``ok`` or findings back to the author."""
    sk = cfg.skeleton
    scope = str(move["payload"]["scope"])
    cards = list(move["payload"].get("cards", []))
    who = move["task"]
    try:
        # by hand the review comes after the last step: every document is checked
        rows, report, problems = check(cfg, scope, cards)
        if problems or report is None:
            findings = [f"the machine check fails: {p}" for p in problems]
        else:
            prompt = engine.render(
                cfg,
                REVIEW,
                scope=scope,
                cards=_card_lines(cfg, scope, cards),
                check=skeleton.render(report),
                rows="\n".join(
                    f"{r.id} | {r.file} | {r.name} | {r.signature} | "
                    f"{', '.join(r.cards) or '-'} | {r.note}"
                    for r in rows
                ),
            )
            verdict = json.loads(re.findall(r"\{.*\}", planner._ask(cfg, prompt), re.DOTALL)[0])
            findings = [vprnd.one_line(f) for f in verdict.get("findings") or []]
            if verdict["verdict"] != "ok" and not any(findings):
                findings = ["the reviewer gave no usable finding"]
            findings = [] if verdict["verdict"] == "ok" else findings
    except Exception as exc:  # an open move would repeat the model call every cycle
        text = f"the review of the skeleton of {scope} failed ({type(exc).__name__})"
        vprnd._escalate(cfg, {**move, "text": text})
        return text
    if not findings:
        sha = digest(cfg, scope)
        state.ops_log(cfg, who, "skeleton_reviewed", f"ok: {_size(rows)}", sha256=sha)
        paths = ", ".join(str(sk.doc(k, scope)) for k in sk.documents)
        state.inbox_append(
            cfg,
            who,
            f"skeleton {scope} is ready for approval",
            2,
            f"{_size(rows)}; machine check ok; {sk.reviewer}: ok. Size KPI: {kpi(cfg)} "
            f"Documents: {paths}. Content hash {sha}. To approve: skeleton-approve {scope} "
            "--words '<your dated words>' --ticket <id> --file <path>.",
        )
        return "ok"
    text = "; ".join(findings)
    automatic = _rounds(cfg, who)  # the automatic rounds since a person last spoke
    state.ops_log(cfg, who, "skeleton_findings", text, round=automatic + 1)
    if automatic >= cfg.max_rounds - 1:
        vprnd._escalate(
            cfg, {**move, "text": f"the skeleton of {scope} is at its round limit: {text}"}
        )
        return f"escalated to the owner at the round limit: {text}"
    sent = moves.post(
        cfg,
        who,
        sender=sk.reviewer,
        to=sk.author,
        kind=KIND,
        text=text,
        scope=scope,
        cards=cards,
        comments=True,
        **({"steps": move["payload"]["steps"]} if move["payload"].get("steps") else {}),
    )
    moves.supersede(cfg, who, (KIND,), sent)
    return f"findings: {text}"


# ------------------------------------------------------------------ steps 4 and 5
def approved(cfg: Config, scope: str) -> bool:
    """Return True when the owner approved the skeleton document's current content."""
    doc = cfg.skeleton.doc(KIND, scope)
    rows = state.ops_rows(cfg, task(scope), "skeleton_approved")
    return doc.is_file() and any(r["details"].get("sha256") == digest(cfg, scope) for r in rows)


def approve(cfg: Config, scope: str, words: str) -> str:
    """Record the owner's approval (the only way one is recorded); return the content hash."""
    if not _DATE.search(words):
        msg = "words must quote the owner and give the date (YYYY-MM-DD)"
        raise ValueError(msg)
    problems = check(cfg, scope, scope_cards(cfg, scope))[2]
    if problems:
        msg = f"the skeleton of {scope} fails its check: " + "; ".join(problems)[:1000]
        raise ValueError(msg)
    sha = digest(cfg, scope)
    seen = any(
        r["details"].get("sha256") == sha
        for r in state.ops_rows(cfg, task(scope), "skeleton_reviewed")
    )
    state.ops_log(cfg, task(scope), "skeleton_approved", words, sha256=sha, reviewed=seen)
    return sha


def stub(cfg: Config, scope: str, task_id: str, module: str) -> list[str]:
    """Queue the one ticket that creates the stubs; return why it was refused (none: queued)."""
    doc = cfg.skeleton.doc(KIND, scope)
    if not approved(cfg, scope):
        return [f"no skeleton_approved row for the current content of {doc}"]
    rows, _ = skeleton.read(doc)
    text = engine.render(
        cfg,
        "skeleton_stub",
        scope=scope,
        functions=str(len(rows)),
        files=str(len({r.file for r in rows})),
    )
    _, found = enqueue.enqueue(
        cfg, task_id=task_id, module=module, text=" ".join(text.split()), sources=[str(doc)]
    )
    return found


def stub_problems(cfg: Config, scope: str, read: Callable[[str], str | None]) -> list[str]:
    """Return why a slice's tree (``read``) is not the approved skeleton of ``scope`` (the gate)."""
    if not approved(cfg, scope):
        return [f"skeleton gate: the document of {scope} is not approved in its current content"]
    rows, _ = skeleton.read(cfg.skeleton.doc(KIND, scope))
    differs = skeleton.unexplained(rows, skeleton.compare(rows, read), built=True)
    return [f"skeleton gate: {d}" for d in differs]
