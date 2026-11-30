"""Orchestrator configuration: defaults from ``config.toml``, a user file, env, overrides.

Nothing here is a machine path: relative paths resolve against the repository root, and
:func:`load_config` refuses a state, hold-out, inbox or queue location inside the
repository or the worktree directory (agents work there; they must never reach those).
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULTS = Path(__file__).with_name("config.toml")
PROMPTS = Path(__file__).with_name("prompts")
# keys whose override replaces the default instead of merging into it
_REPLACE = frozenset({"engines", "gates", "profiles", "module_roots"})
_ENV_PATHS = {
    "state_dir": "MEMINI_ORCH_STATE_DIR",
    "holdout_dir": "MEMINI_ORCH_HOLDOUT_DIR",
    "worktrees_dir": "MEMINI_ORCH_WORKTREES_DIR",
    "inbox": "MEMINI_ORCH_INBOX",
    "queue": "MEMINI_ORCH_QUEUE",
}
STAGES = frozenset({"slice", "merge", "batch"})


class ConfigError(ValueError):
    """The configuration is unusable; nothing is run."""


@dataclass(frozen=True)
class Gate:
    """One gate command: a ci.yml step (by name prefix) or an argv."""

    name: str
    stages: frozenset[str]
    ci_step: str | None = None
    run: tuple[str, ...] = ()
    profiles: bool = False
    forbid_output: bool = False
    sandbox: bool = False  # runs coder code: in the sandbox executor; else on the host


@dataclass(frozen=True)
class EngineSpec:
    """How to start one engine per role (``qa``, ``coder``, ``audit``)."""

    name: str
    author: str
    stdin: bool
    roles: Mapping[str, tuple[str, ...]]
    env: tuple[str, ...] = ()
    # step -> model (owner 2026-11-27, model per step): fills {model}; a step not listed: no flag
    models: Mapping[str, str] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class ProfileSpec:
    """An env profile: extra env vars, optionally every flag switched on."""

    name: str
    env: Mapping[str, str]
    all_flags: bool


@dataclass(frozen=True)
class StageSpec:
    """One stage of the chain before ``code``: its queue, prompt and the stage it feeds."""

    name: str
    queue: Path
    next: str
    prompt: str
    kind: str = "spec"  # what the stage's agent produces: "plan" (task lines) or "spec"


@dataclass(frozen=True)
class CodeQueue:
    """A coding queue of one work unit: run by its own dev session (run-queue --queue <name>)."""

    name: str
    queue: Path
    modules: tuple[str, ...]  # module paths whose tasks the stage chain hands to this queue


@dataclass(frozen=True)
class Role:
    """One role session (D-10): its queue (a code queue or a stage; "" for a moves-only role)."""

    name: str
    queue: str
    workers: int


@dataclass(frozen=True)
class Step:
    """One step before or after the skeleton draft (``[skeleton.step.<name>]``; its command)."""

    document: str  # the [skeleton] documents kind it alone writes
    prompt: str = ""  # its prompt file (empty: a machine step)
    rules: str = ""  # a rules prompt file its prompt includes as $rules
    check: str = ""  # the machine check of its document (skeletonsteps.CHECKS)
    budget_usd: str = ""  # its run's budget; empty = [skeleton] budget_usd
    timeout_s: int = 0  # its run's time limit; 0 = [skeleton] timeout_s


@dataclass(frozen=True)
class Skeleton:
    """The skeleton stage's settings (``[skeleton]``): roles, documents, inputs, limits."""

    author: str = "architect"
    reviewer: str = "vp-rnd"
    dir: Path = Path()
    documents: Mapping[str, str] = dataclasses.field(default_factory=dict)  # kind -> pattern
    inventories: Path = Path()
    old_code: Path | None = None
    old_code_skip: tuple[
        str, ...
    ] = ()  # glob patterns of the old code's folders and files not read
    deny_read: tuple[Path, ...] = ()
    kpi_file: Path | None = None
    kpi_heading: str = ""
    budget_usd: str = ""
    timeout_s: int = 0
    # the steps that follow the skeleton draft, in order (empty: one run writes every document)
    steps: tuple[str, ...] = ()
    # the steps that run before the skeleton draft, in order, each its own run
    pre_steps: tuple[str, ...] = ()
    step: Mapping[str, Step] = dataclasses.field(default_factory=dict)  # by name
    # True: the stage runs the steps itself once the skeleton passes; False: the owner runs each
    # step's command by hand and the stage goes on to the review
    auto_steps: bool = True
    stats_document: str = "STATS-{scope}.md"  # the stats summary, next to the documents
    # what each number of the stats summary means, by its name (a family: by its first words,
    # with {value} for the rest of the name, e.g. "Schema verdict" for "Schema verdict KEEP")
    stats: Mapping[str, str] = dataclasses.field(default_factory=dict)
    single_run_rules: tuple[str, ...] = ()  # rules prompt files the single run follows
    heartbeat_min: float = 3.0  # an agent run logs a heartbeat row this often (0: never)
    # interface kinds ([inventory.interfaces]) counted together in the stats, by group name
    interface_groups: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # a top caller's card names an interface when its old-code evidence first cites one of these
    # functions, or its line matches interface_words (a regex; empty: never)
    entry_functions: tuple[str, ...] = ()
    interface_words: str = ""
    # title of the skeleton section (| Card | File | Why |) of cards served by a non-code file
    outside_code_section: str = ""
    # the function (by name) every top caller opens the data store through; the schema design's
    # coverage check counts a top caller as reaching the store only through it (empty: any row)
    store_gateway: str = ""
    # a hand-written reference's schema verdict -> the verdict the per-label stats count it as
    reference_verdicts: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def doc(self, kind: str, scope: str) -> Path:
        """Return the path of the document of ``kind`` for ``scope``."""
        return self.dir / self.documents[kind].format(scope=scope)


@dataclass(frozen=True)
class Store:
    """One data store the inventory asks (``[inventory.stores.<name>]``)."""

    name: str
    uri_env: str
    connect: str  # <module>:<callable> of its installed driver, called (uri, auth=(user, password))
    run: str  # the connection's method that runs one query
    queries: tuple[str, ...] = ()
    user_env: str = ""
    password_env: str = ""
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)  # keywords of connect
    census: tuple[str, ...] = ()  # read-only queries returning rows of kind, name, property
    query_language: str = ""  # the name of the store's query language, filled into prompts
    capabilities_hint: str = ""  # examples of the store's built-in capabilities, for prompts
    explain: str = ""  # the text put before a query to get its plan without running it
    plan: str = "plan"  # the attribute of the run's second result (the summary) holding the plan
    scan_operators: tuple[str, ...] = ()  # plan operators that read every node of a label or all
    product_operators: tuple[str, ...] = ()  # plan operators that join without a shared key
    notifications: str = "notifications"  # the summary attribute holding the store's notifications
    notice_code: str = "code"  # the field of a notification holding its status code
    notice_text: str = "description"  # the field of a notification holding its text
    deprecated: tuple[str, ...] = ()  # notification codes meaning a query uses a deprecated call
    index_missing: tuple[
        str, ...
    ] = ()  # error status codes meaning the query names a missing index
    quiet_loggers: tuple[str, ...] = ()  # driver loggers silenced (errors only) during a plan check
    index_query: str = ""  # read-only query returning rows of labelsOrTypes, properties (lists)
    # True: a store that cannot be reached to plan the design's queries fails the schema-design
    # step when its uri_env is set in the environment (otherwise, or False: the step only notes it)
    require_plan: bool = False


@dataclass(frozen=True)
class Interface:
    """How the code registers one kind of interface (``[inventory.interfaces.<kind>]``)."""

    calls: tuple[str, ...] = ()  # a registering call: <x>.<call>("name") or <call>(name="name")
    decorators: tuple[str, ...] = ()  # a decorator registering the function it decorates


@dataclass(frozen=True)
class Inventory:
    """The capability inventory's settings (``[inventory]``)."""

    src_dirs: tuple[str, ...] = ()  # the repository's source roots (an import name starts there)
    sources: tuple[str, ...] = ()  # the files that declare the environment (staleness, presence)
    stores: tuple[Store, ...] = ()
    notes_file: Path | None = None
    local_hosts: tuple[str, ...] = ()
    # the KEY=value file that holds the stores' variables when the process was started without
    # them (relative to the main checkout); empty: none
    env_file: str = ""
    interfaces: Mapping[str, Interface] = dataclasses.field(default_factory=dict)  # by kind
    name_keywords: tuple[str, ...] = ()  # the keyword argument that names an interface


@dataclass(frozen=True)
class Census:
    """Where the schema census finds the stored items (``[schema_census]``)."""

    document: str = "schema"  # the [skeleton] documents kind the census writes into
    files: tuple[Path, ...] = ()  # the schema files (YAML)
    nodes_key: str = ""  # the schema file's key of the node labels
    relationships_key: str = ""  # its key of the relationship types
    properties_key: str = ""  # a label's or type's key of its property list
    values_key: str = ""  # a label's or type's key of its allowed values per property
    store: str = ""  # the [inventory.stores] entry whose census queries are asked
    writer_clauses: tuple[str, ...] = ()  # an old query clause after which a name is written
    reader_clauses: tuple[str, ...] = ()  # an old query clause after which a name is read
    decision: str = ""  # the pattern of an open decision's id in a Card cell (WAITING <id>)
    # old label or type (a full-match pattern) -> its name in the new schema
    renames: Mapping[str, str] = dataclasses.field(default_factory=dict)
    group_old_only: int = 0  # an owner with this many old-only items gets one row (0: never)


@dataclass(frozen=True)
class Split:
    """The Planner's split of a version into flows, squads and tickets (``[split]``)."""

    # the visible split document, next to the skeleton documents ({version}: the version)
    document: str = "SPLIT-{version}.md"
    prompt: str = "planner_split"  # the Planner's prompt file
    ticket_prompt: str = "ticket_split"  # the text of a ticket the split queues
    # a ticket's id ({version}, {flow}: the flow's order from 1, {ticket}: its number in the flow)
    ticket_id: str = "{version}-{flow:02d}-{ticket:02d}"
    # a flow's closing ticket, its real end-to-end run ({version}, {flow}: the flow's order)
    e2e_id: str = "{version}-{flow:02d}-E2E"
    e2e_prompt: str = "ticket_e2e"  # the text of a flow's closing ticket
    # a split ticket's ``Order:`` label ({wave}, {rank}: its place in the schedule's start
    # order, from 1): the runners start the ready ticket with the lowest label first
    order_label: str = "{wave}.{rank:03d}"
    # the shared layers (path prefixes): the "Shared parts added" column; a flow takes only the
    # functions of a layer it reaches (owner 2026-11-26, decision 1)
    shared_layers: tuple[str, ...] = ()
    # the data store's code (path prefixes): the "DB functions" column, only what a flow reaches
    db_paths: tuple[str, ...] = ()
    history: str = "split-history"  # approved snapshots, under state_dir
    # the numbers of the method; every one is set in [split] (0: not configured, refused)
    ticket_max_lines: int = 0  # a ticket's estimated lines at most (one function may pass it)
    ticket_max_functions: int = 0  # a ticket's functions at most
    balance: float = 0.0  # a ticket leaves its home squad above this x the wave's fair share
    squads: tuple[str, ...] = ()  # the roles (with a coding queue) that take the split's tickets
    workers: int = 0  # the workers of each squad
    # the layers of a walking skeleton: name -> path prefixes
    layers: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class Layout:
    """The layout rules of planned code (``[layout]``): generic limits, a project's layers."""

    file_target: int = 0  # lines a file aims at
    file_limit: int = 0  # lines a file never passes
    function_target: int = 0  # lines a function aims at
    function_limit: int = 0  # lines a function never passes
    forbidden_names: tuple[str, ...] = ()  # generic file and package names, the project's added
    layers: tuple[str, ...] = ()  # from the bottom up: a layer imports itself and those below
    entry_modules: tuple[str, ...] = ()  # globs, from the package top: entry points, no layer


@dataclass(frozen=True)
class BoardRole:
    """One board role: it takes a status, works in another one (``""``: none) and hands on."""

    name: str
    takes: str
    working: str
    then: str
    runner: str = ""  # the role session that runs it ("": every squad role runs it for its squad)
    waits_hard: bool = True  # False: the role ignores hard dependencies (tests come before code)
    attempts: int = 1  # agent attempts of one run (the test writer retries with the refusal)


@dataclass(frozen=True)
class Board:
    """The ticket board (``[board]``): the statuses, the roles and the watcher's limits."""

    statuses: tuple[str, ...] = ()
    done: str = "done"  # the status a hard dependency must have
    owner: str = (
        "needs_owner"  # the status that waits for the owner (only vp-rnd moves a ticket here)
    )
    vprnd: str = "needs_vprnd"  # every failure or dispute waits here for vp-rnd first
    retry_tests: str = "needs_tests"  # vp-rnd's decision "retry_tests" moves a ticket here
    retry_code: str = "needs_code"  # vp-rnd's decision "retry_code" moves a ticket here
    roles: tuple[BoardRole, ...] = ()
    stuck_minutes: int = 30  # a claimed ticket with no update for this long is stuck
    idle_minutes: int = 30  # ready tickets and no claim or finish of the role for this long

    def role(self, name: str) -> BoardRole:
        """Return the role ``name`` (``ValueError`` when there is none)."""
        for r in self.roles:
            if r.name == name:
                return r
        msg = f"unknown board role {name!r}; one of {', '.join(r.name for r in self.roles)}"
        raise ValueError(msg)


@dataclass(frozen=True)
class Pause:
    """Pause and resume (``[pause]``): which rejections wait for a fix (owner 2026-11-27)."""

    repeat: int = 0  # the same cause on this many tickets in a row pauses; 0 = never
    scope: str = "all"  # what the repeat rule pauses: "all" or "queue" (the ticket's queue)
    max_restarts: int = 2  # automatic releases per ticket once its causes are fixed
    fix_trailer: str = "Fixes-Cause"  # the commit trailer that declares fixed cause ids
    causes: Mapping[str, str] = dataclasses.field(default_factory=dict)  # id template -> regex
    pipeline_side: tuple[str, ...] = ()  # causes the coder cannot fix: wait and pause at once
    repeat_ignore: tuple[str, ...] = ()  # causes the repeat rule never counts (the coder's own)
    timed: tuple[str, ...] = ()  # causes whose pause ends by itself (the usage limit)
    until_pattern: str = ""  # regex with groups time and tz: when a timed cause resets
    margin_minutes: int = 2  # added to the reset time
    wait_minutes: int = 30  # a timed pause with no reset time in its reason
    max_ticket_usd: float = 0.0  # agent dollars per ticket since its last release; 0 = no cap
    max_agent_runs: int = 0  # agent runs per ticket since its last release; 0 = no cap
    max_ticket_usd_total: float = 0.0  # agent dollars per ticket over all its runs; 0 = no cap
    max_wave: int = 0  # only tickets of the split's waves up to this one start; 0 = every wave
    only_squad: str = ""  # debug mode: the stages start only this squad's tickets; "" = all
    step_day_usd: Mapping[str, float] = dataclasses.field(
        default_factory=dict
    )  # move step -> $/day


@dataclass(frozen=True)
class Config:
    """Every setting the orchestrator uses (see ``config.toml`` for their meaning)."""

    repo: Path
    main_branch: str
    branch_prefix: str
    worker: str
    default_engine: str
    role_engines: Mapping[str, str]
    engine_preference: tuple[str, ...]
    executor: str
    docker_cli: str
    docker_image: str
    dockerfile: str
    docker_memory: str
    docker_pids: int
    docker_run_timeout_s: int
    allow: tuple[str, ...]
    deny_patterns: tuple[str, ...]
    ast_forbidden_calls: tuple[str, ...]
    ast_dunder_allow: tuple[str, ...]
    ast_dunder_names: tuple[str, ...]
    import_allow: tuple[str, ...]
    forbidden_names: tuple[str, ...]
    import_never: tuple[str, ...]
    dependency_modules: Mapping[str, str]
    local_coder_engines: tuple[str, ...]
    module_roots: Mapping[str, str]
    ignored_ok: tuple[str, ...]
    reference_repos: Mapping[str, Path]
    reference_tools: str
    protected: tuple[str, ...]
    guard_protected: tuple[str, ...]
    qa_allow: tuple[str, ...]
    old_test_paths: tuple[str, ...]
    state_dir: Path
    holdout_dir: Path
    worktrees_dir: Path
    inbox: Path
    queue: Path
    prompts_dir: Path
    holdout_required: bool
    holdout_python: str
    python: str
    setup: tuple[tuple[str, ...], ...]
    pytest_args: tuple[str, ...]
    qa_lint: tuple[tuple[str, ...], ...]
    env_allow: tuple[str, ...]
    max_coder_attempts: int
    merge_retries: int
    max_parallel: int
    engine_timeout_s: int
    standing_reissue_words: str
    max_rounds: int
    gate_timeout_s: int
    max_budget_usd: str
    forbid_output: str
    sandbox_skip_markers: tuple[str, ...]
    identity_name: str
    identity_email: str
    flags_file: str
    flags_function: str
    flags_on_value: str
    profiles: tuple[ProfileSpec, ...]
    gates: tuple[Gate, ...]
    engines: Mapping[str, EngineSpec]
    # the stage chain (owner 2026-11-15): stages before "code", and where the spec stage writes
    stages: tuple[StageSpec, ...] = ()
    spec_dir: Path = Path()
    # per gate name: a check run on QA's files before sealing, when that gate is configured
    qa_gate_checks: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # coding queues per work unit (owner 2026-11-15); a task whose module matches none goes to queue
    code_queues: Mapping[str, CodeQueue] = dataclasses.field(default_factory=dict)
    roles: Mapping[str, Role] = dataclasses.field(default_factory=dict)
    sandbox_network: str = ""
    sandbox_neo4j_uri: str = ""
    sandbox_neo4j_user: str = ""
    test_review: bool = False
    gate_runs_pinned_tests: bool = True  # False: the gate runs only the ticket's own tests
    skeleton_built_file: str = ""  # the merge step lists the skeleton rows each ticket built
    # where the per-environment keys an agent must read instead of a literal are listed:
    # (toml file, dotted key) naming the env example files (rules_env.txt shows their keys)
    env_key_source: tuple[str, str] = ("", "")
    # files under the git common dir that git itself rewrites from the refs (gc, repack): the
    # watch never treats them as tampering, because the refs they list are watched directly
    git_generated: tuple[str, ...] = ()
    # the mechanical fixes of the gates' checks (a formatter; {python}, {files}): run on the
    # files each coder and QA test-writer run changed, before the gates
    autofix: tuple[tuple[str, ...], ...] = ()
    owner_role: str = ""  # the sender name of the owner's own proposals (a doc fix of the owner)
    doc_fix_history: Path = Path()  # before/after copies of every owner doc fix
    # header names (a header cell starts with the name, any case) of the capability tables'
    # columns that hold a card's text and its old-code evidence (the doc fix writes them)
    card_column: str = "capability"
    evidence_column: str = "evidence"
    details_column: str = "how it works"  # the Version cell that says how a line works
    # a table with no header row: the split-row cells (the first cell after the leading bar is 1)
    card_column_index: int = 4
    evidence_column_index: int = 6
    details_column_index: int = 5
    graph_name_paths: tuple[str, ...] = ()
    docstring_paths: tuple[str, ...] = ()
    nonproduction_patterns: tuple[str, ...] = ()
    cards_dir: Path = Path()
    version_file: Path = Path()
    skeleton: Skeleton = Skeleton()
    inventory: Inventory = Inventory()
    census: Census = Census()
    layout: Layout = Layout()
    pause: Pause = Pause()
    handoff_pattern: str = ""  # an out_of_scope item matching it hands work away: needs a ticket id
    split: Split = Split()
    board: Board = Board()
    # the plan stage refuses a module plan whose dependency chain needs more waves than this
    plan_max_waves: int = 4

    @property
    def parallel(self) -> bool:
        """Return True when slices may run at once (docker executor and max_parallel > 1)."""
        return self.executor == "docker" and self.max_parallel > 1


def _merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict) and key not in _REPLACE:
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _path(repo: Path, value: str) -> Path:
    p = Path(value).expanduser()
    return (p if p.is_absolute() else repo / p).resolve()


CODE_STAGE = "code"  # the slice pipeline; its queue is ``queue``
STAGE_KINDS = frozenset({"plan", "spec"})


def _stages(repo: Path, raw: object, paths: Mapping[str, Path]) -> tuple[StageSpec, ...]:
    """Return the configured stages; each feeds a later stage or ``code``, never a loop."""
    if not isinstance(raw, list):
        msg = "stages must be a list of tables"
        raise ConfigError(msg)
    out = []
    for item in raw:
        name = str(item.get("name", ""))
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name) or name == CODE_STAGE:
            msg = (
                f"stage name {name!r} must be lowercase letters, digits or '-', not {CODE_STAGE!r}"
            )
            raise ConfigError(msg)
        queue = _path(repo, str(item.get("queue", "")))
        for root in (repo, paths["worktrees_dir"]):
            if not item.get("queue") or _inside(queue, root):
                msg = f"stage {name}: queue {queue} must be set and outside the repository"
                raise ConfigError(msg)
        kind = str(item.get("kind", "spec"))
        if kind not in STAGE_KINDS:
            msg = f"stage {name}: kind must be one of {sorted(STAGE_KINDS)}, not {kind!r}"
            raise ConfigError(msg)
        out.append(
            StageSpec(name, queue, str(item.get("next", "")), str(item.get("prompt", name)), kind)
        )
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        msg = f"stage names must be unique: {names}"
        raise ConfigError(msg)
    for i, stage in enumerate(out):
        later = {*names[i + 1 :], CODE_STAGE}
        if stage.next not in later:
            msg = (
                f"stage {stage.name}: next must be a later stage or {CODE_STAGE!r}, "
                f"not {stage.next!r}"
            )
            raise ConfigError(msg)
    return tuple(out)


def _code_queues(repo: Path, raw: object, paths: Mapping[str, Path]) -> dict[str, CodeQueue]:
    """Return the per-unit coding queues; each lies outside the repository and every worktree."""
    if not isinstance(raw, dict):
        msg = "code_queues must be a table of {queue, modules}"
        raise ConfigError(msg)
    out = {}
    for name, item in raw.items():
        queue = _path(repo, str(item.get("queue", "")))
        if not item.get("queue") or any(_inside(queue, r) for r in (repo, paths["worktrees_dir"])):
            msg = f"code queue {name}: queue {queue} must be set and outside the repository"
            raise ConfigError(msg)
        modules = item.get("modules", [])
        if not isinstance(modules, list) or not all(isinstance(m, str) and m for m in modules):
            msg = f"code queue {name}: modules must be a list of module paths"
            raise ConfigError(msg)
        out[str(name)] = CodeQueue(str(name), queue, tuple(modules))
    return out


def _roles(
    raw: object, queues: Mapping[str, CodeQueue], stage_names: Sequence[str]
) -> dict[str, Role]:
    """Return the roles; a role's queue names an existing code queue or stage, or is empty."""
    if not isinstance(raw, dict):
        msg = "roles must be a table of {queue, workers}"
        raise ConfigError(msg)
    out = {}
    for name, item in raw.items():
        queue, workers = str(item.get("queue", "")), int(item.get("workers", 1))
        if queue and queue not in queues and queue not in stage_names:
            msg = f"role {name}: {queue!r} is neither a code queue nor a stage"
            raise ConfigError(msg)
        if workers < 1:
            msg = f"role {name}: workers must be at least 1"
            raise ConfigError(msg)
        out[str(name)] = Role(str(name), queue, workers)
    return out


def role_for_module(cfg: Config, module: str) -> str:
    """Return the role (dev1..dev4) whose coding queue takes ``module``; "" when none does."""
    queue = next(
        (
            cq.name
            for cq in cfg.code_queues.values()
            if any(module == m or module.startswith(m.rstrip("/") + "/") for m in cq.modules)
        ),
        "",
    )
    return next((r.name for r in cfg.roles.values() if queue and r.queue == queue), "")


def squad_queue(cfg: Config, squad: str) -> Path | None:
    """Return the coding queue of the role ``squad`` (None: no such role, or no code queue)."""
    role = cfg.roles.get(squad)
    queue = cfg.code_queues.get(role.queue) if role else None
    return queue.queue if queue else None


def code_queue_for(cfg: Config, module: str, squad: str = "") -> Path:
    """Return the coding queue for a task of ``module`` (``queue`` when no squad matches).

    A ``squad`` (a role with a code queue, named by the ticket's ``Squad:`` part from the
    approved split) decides before the module paths do.
    """
    if squad and (queue := squad_queue(cfg, squad)):
        return queue
    for cq in cfg.code_queues.values():
        if any(module == m or module.startswith(m.rstrip("/") + "/") for m in cq.modules):
            return cq.queue
    return cfg.queue


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _flag(raw: Mapping[str, Any], key: str, *, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        msg = f"{key} must be true or false, not {value!r}"
        raise ConfigError(msg)
    return value


def _strs(raw: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        msg = f"{key} must be a list of strings"
        raise ConfigError(msg)
    return tuple(value)


def _gates(raw: list[Mapping[str, Any]]) -> tuple[Gate, ...]:
    out = []
    for g in raw:
        stages = frozenset(g.get("stages", ["slice", "merge"]))
        if (
            not stages <= STAGES
            or not g.get("name")
            or bool(g.get("ci_step")) == bool(g.get("run"))
        ):
            msg = f"gate {g!r}: needs a name, stages in {sorted(STAGES)}, and ci_step or run"
            raise ConfigError(msg)
        out.append(
            Gate(
                name=str(g["name"]),
                stages=stages,
                ci_step=g.get("ci_step"),
                run=tuple(g.get("run", ())),
                profiles=bool(g.get("profiles", False)),
                forbid_output=bool(g.get("forbid_output", False)),
                sandbox=bool(g.get("sandbox", False)),
            )
        )
    return tuple(out)


def _engines(raw: Mapping[str, Mapping[str, Any]]) -> dict[str, EngineSpec]:
    out = {}
    for name, e in raw.items():
        roles = {r: tuple(e[r]) for r in ("qa", "coder", "audit", "architect") if r in e}
        if not {"qa", "coder", "audit"} <= set(roles):
            msg = f"engine {name}: needs qa, coder and audit commands"
            raise ConfigError(msg)
        models = e.get("models", {})
        if not isinstance(models, dict) or not all(isinstance(v, str) for v in models.values()):
            msg = f"engine {name}: models must map step names to model names"
            raise ConfigError(msg)
        out[name] = EngineSpec(
            name,
            str(e.get("author", name)),
            bool(e.get("stdin")),
            roles,
            _strs(e, "env"),
            {str(k): v for k, v in models.items()},
        )
    return out


def _git_user(repo: Path, field: str) -> str:
    """Return the repository's configured git ``user.<field>`` (name or email), or ""."""
    res = subprocess.run(  # noqa: S603 — fixed git args, no shell
        ["git", "-C", str(repo), "config", "--get", f"user.{field}"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def _default_executor(raw: Mapping[str, Any]) -> str:
    """Return "docker" when the configured docker CLI answers ``docker info``, else "local"."""
    cli = str(raw.get("docker_cli", "docker"))
    if shutil.which(cli) is None:
        return "local"
    try:
        ok = (
            subprocess.run(  # noqa: S603 — fixed CLI from config, no shell
                [cli, "info"], capture_output=True, timeout=20, check=False
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return "local"
    return "docker" if ok else "local"


def _at_least_one(raw: Mapping[str, Any], key: str, default: int | None) -> int:
    value = raw[key] if default is None else raw.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        msg = f"{key} must be an integer of at least 1, not {value!r}"
        raise ConfigError(msg)
    return value


def _documents(raw: Mapping[str, Any]) -> dict[str, str]:
    """Return the document kinds: ``documents``, plus each ``pre_documents`` kind whose step is on.

    A pre-step's document is a document of the run only while the step is in ``pre_steps``.
    """
    on = {str(raw.get("step", {}).get(n, {}).get("document", "")) for n in _strs(raw, "pre_steps")}
    pre = {str(k): str(v) for k, v in raw.get("pre_documents", {}).items() if k in on}
    return {**{str(k): str(v) for k, v in raw.get("documents", {}).items()}, **pre}


def _skeleton(
    repo: Path, raw: Mapping[str, Any], version_file: Path, roles: Mapping[str, Role]
) -> Skeleton:
    """Return the ``[skeleton]`` settings; empty paths default to the Version file's folder."""

    def path(key: str) -> Path | None:
        return _path(repo, str(raw[key])) if raw.get(key) else None

    out = Skeleton(
        author=str(raw.get("author", "")),
        reviewer=str(raw.get("reviewer", "")),
        dir=path("dir") or version_file.parent,
        documents=_documents(raw),
        inventories=path("inventories") or version_file.parent,
        old_code=path("old_code"),
        old_code_skip=_strs(raw, "old_code_skip"),
        deny_read=tuple(_path(repo, p) for p in _strs(raw, "deny_read")),
        kpi_file=path("kpi_file"),
        kpi_heading=str(raw.get("kpi_heading", "")),
        budget_usd=str(raw.get("budget_usd", "")),
        timeout_s=int(raw.get("timeout_s", 0)),
        steps=_strs(raw, "steps"),
        pre_steps=_strs(raw, "pre_steps"),
        step={
            str(name): Step(
                document=str(st.get("document", "")),
                **{k: str(st.get(k, "")) for k in ("prompt", "rules", "check", "budget_usd")},
                timeout_s=int(st.get("timeout_s", 0)),
            )
            for name, st in raw.get("step", {}).items()
        },
        auto_steps=_flag(raw, "auto_steps", default=True),
        stats_document=str(raw.get("stats_document") or "STATS-{scope}.md"),
        stats={str(k): str(v) for k, v in raw.get("stats", {}).items()},
        single_run_rules=_strs(raw, "single_run_rules"),
        heartbeat_min=float(raw.get("heartbeat_min", 3)),
        interface_groups={
            str(k): tuple(str(x) for x in v) for k, v in raw.get("interface_groups", {}).items()
        },
        entry_functions=_strs(raw, "entry_functions"),
        interface_words=str(raw.get("interface_words", "")),
        outside_code_section=str(raw.get("outside_code_section", "")),
        store_gateway=str(raw.get("store_gateway", "")),
        reference_verdicts={str(k): str(v) for k, v in raw.get("reference_verdicts", {}).items()},
    )
    for role in (out.author, out.reviewer):
        if role not in roles:
            msg = f"[skeleton] role {role!r} is not a configured role"
            raise ConfigError(msg)
    if "skeleton" not in out.documents or any("{scope}" not in p for p in out.documents.values()):
        msg = "[skeleton] documents needs a 'skeleton' entry and {scope} in every pattern"
        raise ConfigError(msg)
    for name, st in out.step.items():
        if st.document in raw.get("pre_documents", {}) and name not in out.pre_steps:
            continue  # a pre-step that is off: its document is no document of the run
        if st.document not in out.documents or st.document == "skeleton":
            msg = f"[skeleton.step.{name}] document {st.document!r} is not a later document kind"
            raise ConfigError(msg)
    unknown = [s for s in (*out.pre_steps, *out.steps) if s not in out.step]
    if unknown:
        msg = f"[skeleton] steps {unknown} have no [skeleton.step.<name>] table"
        raise ConfigError(msg)
    return out


def _inventory(repo: Path, raw: Mapping[str, Any]) -> Inventory:
    """Return the ``[inventory]`` settings."""
    stores = []
    for name, st in raw.get("stores", {}).items():
        if not all(st.get(k) for k in ("uri_env", "connect", "run")):
            msg = f"[inventory.stores.{name}] needs uri_env, connect and run"
            raise ConfigError(msg)
        stores.append(
            Store(
                name=str(name),
                uri_env=str(st["uri_env"]),
                connect=str(st["connect"]),
                run=str(st["run"]),
                queries=_strs(st, "queries"),
                user_env=str(st.get("user_env", "")),
                password_env=str(st.get("password_env", "")),
                options=dict(st.get("options", {})),
                census=_strs(st, "census"),
                query_language=str(st.get("query_language", "")),
                capabilities_hint=str(st.get("capabilities_hint", "")),
                explain=str(st.get("explain", "")),
                plan=str(st.get("plan", "plan")),
                scan_operators=_strs(st, "scan_operators"),
                product_operators=_strs(st, "product_operators"),
                notifications=str(st.get("notifications", "notifications")),
                notice_code=str(st.get("notice_code", "code")),
                notice_text=str(st.get("notice_text", "description")),
                deprecated=_strs(st, "deprecated"),
                index_missing=_strs(st, "index_missing"),
                quiet_loggers=_strs(st, "quiet_loggers"),
                index_query=str(st.get("index_query", "")),
                require_plan=_flag(st, "require_plan", default=False),
            )
        )
    notes = raw.get("notes_file")
    return Inventory(
        src_dirs=_strs(raw, "src_dirs"),
        sources=_strs(raw, "sources"),
        stores=tuple(stores),
        notes_file=_path(repo, str(notes)) if notes else None,
        local_hosts=_strs(raw, "local_hosts"),
        env_file=str(raw.get("env_file", "")),
        interfaces={
            str(kind): Interface(calls=_strs(i, "calls"), decorators=_strs(i, "decorators"))
            for kind, i in raw.get("interfaces", {}).items()
        },
        name_keywords=_strs(raw, "name_keywords"),
    )


def _census(repo: Path, raw: Mapping[str, Any], documents: Mapping[str, str]) -> Census:
    """Return the ``[schema_census]`` settings."""
    out = Census(
        document=str(raw.get("document", "schema")),
        files=tuple(_path(repo, f) for f in _strs(raw, "files")),
        **{k: str(raw.get(k, "")) for k in ("nodes_key", "relationships_key")},
        **{k: str(raw.get(k, "")) for k in ("properties_key", "values_key", "store")},
        writer_clauses=_strs(raw, "writer_clauses"),
        reader_clauses=_strs(raw, "reader_clauses"),
        decision=str(raw.get("decision", "")),
        renames={str(k): str(v) for k, v in raw.get("renames", {}).items()},
        group_old_only=int(raw.get("group_old_only", 0)),
    )
    if out.document not in documents:
        msg = f"[schema_census] document {out.document!r} is not a [skeleton] documents kind"
        raise ConfigError(msg)
    return out


_LIMITS = ("file_target", "file_limit", "function_target", "function_limit")


_SPLIT_COUNTS = ("ticket_max_lines", "ticket_max_functions", "workers")


def _split_numbers(raw: Mapping[str, Any], squads: Mapping[str, Role]) -> None:
    """Refuse ``[split]`` numbers that are missing or below their floor, and unknown squads."""
    for k in _SPLIT_COUNTS:
        if not isinstance(raw.get(k), int) or raw[k] < 1:
            msg = f"[split] {k} must be a whole number of at least 1"
            raise ConfigError(msg)
    if not isinstance(raw.get("balance"), int | float) or raw["balance"] < 1:
        msg = "[split] balance must be a number of at least 1 (1.15: 15% over the fair share)"
        raise ConfigError(msg)
    names = _strs(raw, "squads")
    if not names or [s for s in names if s not in squads]:
        msg = f"[split] squads must name roles with a coding queue ({', '.join(squads)})"
        raise ConfigError(msg)


def _split_layers(raw: object) -> dict[str, tuple[str, ...]]:
    """Return the walking-skeleton layers (``[split.layers]``: name -> path prefixes)."""
    if not isinstance(raw, Mapping):
        msg = "[split.layers] must be a table of name = [path prefixes]"
        raise ConfigError(msg)
    return {str(k): _strs(raw, k) for k in raw}


def _split(raw: Mapping[str, Any], squads: Mapping[str, Role]) -> Split:
    """Return the ``[split]`` settings; the document names {version}, a ticket id its parts.

    ``squads`` are the roles with a coding queue.
    """
    base = Split()
    _split_numbers(raw, squads)
    text = {
        k: str(raw.get(k) or getattr(base, k))
        for k in (
            "document",
            "prompt",
            "ticket_prompt",
            "ticket_id",
            "history",
            "e2e_id",
            "e2e_prompt",
            "order_label",
        )
    }
    out = Split(
        document=text["document"],
        prompt=text["prompt"],
        ticket_prompt=text["ticket_prompt"],
        ticket_id=text["ticket_id"],
        e2e_id=text["e2e_id"],
        e2e_prompt=text["e2e_prompt"],
        order_label=text["order_label"],
        history=text["history"],
        shared_layers=_strs(raw, "shared_layers"),
        db_paths=_strs(raw, "db_paths"),
        ticket_max_lines=int(raw["ticket_max_lines"]),
        ticket_max_functions=int(raw["ticket_max_functions"]),
        balance=float(raw["balance"]),
        squads=_strs(raw, "squads"),
        workers=int(raw["workers"]),
        layers=_split_layers(raw.get("layers", {})),
    )
    if "{version}" not in out.document:
        msg = "[split] document needs {version} in its pattern"
        raise ConfigError(msg)
    try:
        out.ticket_id.format(version="v", flow=1, ticket=1)
    except (KeyError, IndexError, ValueError) as exc:
        msg = f"[split] ticket_id {out.ticket_id!r} takes only {{version}}, {{flow}}, {{ticket}}"
        raise ConfigError(msg) from exc
    try:
        closing = out.e2e_id.format(version="v", flow=1)
    except (KeyError, IndexError, ValueError) as exc:
        msg = f"[split] e2e_id {out.e2e_id!r} takes only {{version}}, {{flow}}"
        raise ConfigError(msg) from exc
    try:
        label = out.order_label.format(wave=1, rank=2)
    except (KeyError, IndexError, ValueError) as exc:
        msg = f"[split] order_label {out.order_label!r} takes only {{wave}}, {{rank}}"
        raise ConfigError(msg) from exc
    if not re.fullmatch(r"\d+(\.\d+)*", label):
        msg = f"[split] order_label {out.order_label!r} must give numbers joined by '.'"
        raise ConfigError(msg)
    if closing == out.ticket_id.format(version="v", flow=1, ticket=1):
        msg = "[split] e2e_id must differ from every ticket_id"
        raise ConfigError(msg)
    return out


def _layout(raw: Mapping[str, Any], defaults: Mapping[str, Any]) -> Layout:
    """Return the ``[layout]`` settings; a project may tighten the defaults, never loosen them.

    The numbers may only go down and the forbidden names may only grow.
    """
    for key in _LIMITS:
        if key in defaults and int(raw.get(key, 0)) > int(defaults[key]):
            msg = f"[layout] {key} may only be lowered from {defaults[key]}, not {raw[key]}"
            raise ConfigError(msg)
    lost = set(_strs(defaults, "forbidden_names")) - set(_strs(raw, "forbidden_names"))
    if lost:
        msg = f"[layout] forbidden_names may only grow: {sorted(lost)} removed"
        raise ConfigError(msg)
    return Layout(
        **{k: int(raw.get(k, 0)) for k in _LIMITS},
        forbidden_names=_strs(raw, "forbidden_names") + _strs(raw, "extra_forbidden_names"),
        layers=_strs(raw, "layers"),
        entry_modules=_strs(raw, "entry_modules"),
    )


def _handoff_pattern(raw: Mapping[str, Any]) -> str:
    """Return ``[spec_stage] handoff_pattern``; the regex must compile."""
    pattern = str(raw.get("handoff_pattern", ""))
    try:
        re.compile(pattern)
    except re.error as exc:
        msg = f"[spec_stage] handoff_pattern: {exc}"
        raise ConfigError(msg) from exc
    return pattern


def _board(raw: Mapping[str, Any]) -> Board:
    """Return the ``[board]`` settings; every role status must be a listed status."""
    statuses = _strs(raw, "statuses")
    roles = tuple(
        BoardRole(
            str(n),
            str(r["takes"]),
            str(r.get("working", "")),
            str(r["then"]),
            str(r.get("runner", "")),
            bool(r.get("waits_hard", True)),
            int(r.get("attempts", 1)),
        )
        for n, r in dict(raw.get("roles", {})).items()
    )
    done, owner = str(raw.get("done", "done")), str(raw.get("owner", "needs_owner"))
    vprnd = str(raw.get("vprnd", "needs_vprnd"))
    retry_tests = str(raw.get("retry_tests", "needs_tests"))
    retry_code = str(raw.get("retry_code", "needs_code"))
    named = {done, owner, vprnd, retry_tests, retry_code} | {
        x for r in roles for x in (r.takes, r.then, r.working) if x
    }
    if missing := sorted(named - set(statuses)):
        msg = f"[board] statuses lack {', '.join(missing)}"
        raise ConfigError(msg)
    return Board(
        statuses=statuses,
        done=done,
        owner=owner,
        vprnd=vprnd,
        retry_tests=retry_tests,
        retry_code=retry_code,
        roles=roles,
        stuck_minutes=int(raw.get("stuck_minutes", 30)),
        idle_minutes=int(raw.get("idle_minutes", 30)),
    )


def _pause(raw: Mapping[str, Any]) -> Pause:
    """Return the ``[pause]`` settings; every cause regex must compile."""
    causes = {str(k): str(v) for k, v in dict(raw.get("causes", {})).items()}
    for cid, pattern in causes.items():
        try:
            re.compile(pattern)
        except re.error as exc:
            msg = f"[pause] causes {cid!r}: {exc}"
            raise ConfigError(msg) from exc
    until_pattern = str(raw.get("until_pattern", ""))
    if until_pattern and not {"time", "tz"} <= set(re.compile(until_pattern).groupindex):
        msg = "[pause] until_pattern needs the named groups time and tz"
        raise ConfigError(msg)
    scope = str(raw.get("scope", "all"))
    if scope not in ("all", "queue"):
        msg = f"[pause] scope must be 'all' or 'queue', not {scope!r}"
        raise ConfigError(msg)
    return Pause(
        repeat=int(raw.get("repeat", 0)),
        scope=scope,
        max_restarts=int(raw.get("max_restarts", 2)),
        fix_trailer=str(raw.get("fix_trailer", "Fixes-Cause")),
        causes=causes,
        pipeline_side=_strs(raw, "pipeline_side"),
        repeat_ignore=_strs(raw, "repeat_ignore"),
        timed=_strs(raw, "timed"),
        until_pattern=until_pattern,
        margin_minutes=int(raw.get("margin_minutes", 2)),
        wait_minutes=int(raw.get("wait_minutes", 30)),
        max_ticket_usd=float(raw.get("max_ticket_usd", 0.0)),
        max_agent_runs=int(raw.get("max_agent_runs", 0)),
        max_ticket_usd_total=float(raw.get("max_ticket_usd_total", 0.0)),
        max_wave=int(raw.get("max_wave", 0)),
        only_squad=str(raw.get("only_squad", "")),
        step_day_usd={str(k): float(v) for k, v in dict(raw.get("step_day_usd", {})).items()},
    )


def load_config(
    repo: Path,
    *,
    config_file: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Return the configuration for ``repo``: defaults < file < env paths < overrides."""
    env = os.environ if env is None else env
    raw: dict[str, Any] = tomllib.loads(DEFAULTS.read_text(encoding="utf-8"))
    layout_defaults = dict(raw.get("layout", {}))
    user = config_file or (
        Path(env["MEMINI_ORCH_CONFIG"]) if env.get("MEMINI_ORCH_CONFIG") else None
    )
    if user is not None:
        raw = _merge(raw, tomllib.loads(user.read_text(encoding="utf-8")))
    raw = _merge(raw, {k: env[v] for k, v in _ENV_PATHS.items() if env.get(v)})
    raw = _merge(raw, overrides or {})
    repo = Path(raw.get("repo") or repo).resolve()
    paths = {k: _path(repo, str(raw[k])) for k in _ENV_PATHS}
    for key in ("state_dir", "holdout_dir", "inbox", "queue"):
        for root in (repo, paths["worktrees_dir"]):
            if _inside(paths[key], root):
                msg = f"{key} {paths[key]} must be outside the repository and every worktree"
                raise ConfigError(msg)
    stages = _stages(repo, raw.get("stages", []), paths)
    code_queues = _code_queues(repo, raw.get("code_queues", {}), paths)
    if _inside(paths["worktrees_dir"], repo):
        msg = "worktrees_dir must be outside the repository"
        raise ConfigError(msg)
    deny = _strs(raw, "deny_patterns")
    nonproduction = _strs(raw, "nonproduction_patterns")
    for kind, pattern in [("deny", p) for p in deny] + [
        ("nonproduction", p) for p in nonproduction
    ]:
        try:
            re.compile(pattern)
        except re.error as exc:
            msg = f"{kind} pattern {pattern!r} is not a valid regex: {exc}"
            raise ConfigError(msg) from exc
    env_allow = _strs(raw, "env_allow")
    if any(name.startswith("MEMINI_ORCH_") for name in env_allow):
        msg = "env_allow must not pass MEMINI_ORCH_* variables to an executor"
        raise ConfigError(msg)
    flags = raw.get("flags", {})
    identity = raw.get("identity", {})
    ident_name = str(identity.get("name") or "") or _git_user(repo, "name")
    # may stay empty: reading the config (CI steps, AST rules) needs no identity; a task run
    # does, and pipeline.precheck refuses it before dispatch (a fresh CI runner has none)
    ident_email = str(identity.get("email") or "") or _git_user(repo, "email")
    profiles = tuple(
        ProfileSpec(name, dict(p.get("env", {})), bool(p.get("all_flags", False)))
        for name, p in raw.get("profiles", {}).items()
    )
    engines = _engines(raw.get("engines", {}))
    role_engines = {r: str(raw.get(f"{r}_engine", "")) for r in ("qa", "coder", "audit")}
    for name in (raw["default_engine"], *[v for v in role_engines.values() if v]):
        if name not in engines:
            msg = f"unknown engine {name!r} (configured: {sorted(engines)})"
            raise ConfigError(msg)
    executor = str(raw.get("executor", "") or _default_executor(raw))
    max_parallel = _at_least_one(raw, "max_parallel", 1)
    max_rounds = _at_least_one(raw, "max_rounds", None)
    if executor not in ("local", "docker"):
        msg = f"executor {executor!r} is not available (use 'local' or 'docker')"
        raise ConfigError(msg)
    cards_dir = _path(repo, str(raw.get("cards_dir") or "../cards"))
    version_file = (
        _path(repo, str(raw["version_file"]))
        if raw.get("version_file")
        else cards_dir.parent / "capabilities" / "VERSIONS.md"
    )
    roles = _roles(raw.get("roles", {}), code_queues, [s.name for s in stages])
    return Config(
        repo=repo,
        main_branch=str(raw["main_branch"]),
        branch_prefix=str(raw["branch_prefix"]),
        worker=str(raw["worker"]),
        default_engine=str(raw["default_engine"]),
        role_engines=role_engines,
        engine_preference=_strs(raw, "engine_preference"),
        executor=executor,
        docker_cli=str(raw.get("docker_cli", "docker")),
        docker_image=str(raw.get("docker_image", "memini-orchestrator-sandbox")),
        dockerfile=str(raw.get("dockerfile", "tools/orchestrator/Dockerfile")),
        docker_memory=str(raw.get("docker_memory", "2g")),
        docker_pids=int(raw.get("docker_pids", 512)),
        docker_run_timeout_s=int(raw.get("docker_run_timeout_s", 1800)),
        allow=_strs(raw, "allow"),
        deny_patterns=deny,
        ast_forbidden_calls=_strs(raw, "ast_forbidden_calls"),
        ast_dunder_allow=_strs(raw, "ast_dunder_allow"),
        ast_dunder_names=_strs(raw, "ast_dunder_names"),
        import_allow=_strs(raw, "import_allow"),
        forbidden_names=_strs(raw, "forbidden_names"),
        import_never=_strs(raw, "import_never"),
        dependency_modules={str(k): str(v) for k, v in raw.get("dependency_modules", {}).items()},
        local_coder_engines=_strs(raw, "local_coder_engines"),
        module_roots={str(k): str(v) for k, v in raw.get("module_roots", {}).items()},
        ignored_ok=_strs(raw, "ignored_ok"),
        reference_repos={
            str(k): _path(repo, str(v)) for k, v in raw.get("reference_repos", {}).items()
        },
        reference_tools=str(raw.get("reference_tools", "")),
        protected=_strs(raw, "protected"),
        guard_protected=_strs(raw, "guard_protected"),
        qa_allow=_strs(raw, "qa_allow"),
        old_test_paths=_strs(raw, "old_test_paths"),
        state_dir=paths["state_dir"],
        holdout_dir=paths["holdout_dir"],
        worktrees_dir=paths["worktrees_dir"],
        inbox=paths["inbox"],
        queue=paths["queue"],
        prompts_dir=_path(repo, raw["prompts_dir"]) if raw.get("prompts_dir") else PROMPTS,
        holdout_required=bool(raw["holdout_required"]),
        holdout_python=str(raw.get("holdout_python", "")),
        python=str(raw["python"]),
        setup=tuple(tuple(cmd) for cmd in raw.get("setup", [])),
        pytest_args=_strs(raw, "pytest_args"),
        qa_lint=tuple(tuple(cmd) for cmd in raw.get("qa_lint", [])),
        env_allow=env_allow,
        max_coder_attempts=int(raw["max_coder_attempts"]),
        merge_retries=int(raw["merge_retries"]),
        max_parallel=max_parallel,
        engine_timeout_s=int(raw["engine_timeout_s"]),
        standing_reissue_words=str(raw["standing_reissue_words"]),
        max_rounds=max_rounds,
        gate_timeout_s=int(raw["gate_timeout_s"]),
        max_budget_usd=str(raw["max_budget_usd"]),
        forbid_output=str(raw["forbid_output"]),
        sandbox_skip_markers=_strs(raw, "sandbox_skip_markers"),
        sandbox_network=str(raw.get("sandbox_network", "")),
        sandbox_neo4j_uri=str(raw.get("sandbox_neo4j_uri", "")),
        sandbox_neo4j_user=str(raw.get("sandbox_neo4j_user", "")),
        test_review=bool(raw.get("test_review", False)),
        gate_runs_pinned_tests=bool(raw.get("gate_runs_pinned_tests", True)),
        skeleton_built_file=str(raw.get("skeleton_built_file", "")),
        graph_name_paths=_strs(raw, "graph_name_paths"),
        docstring_paths=_strs(raw, "docstring_paths"),
        nonproduction_patterns=nonproduction,
        cards_dir=cards_dir,
        version_file=version_file,
        skeleton=_skeleton(repo, raw.get("skeleton", {}), version_file, roles),
        inventory=_inventory(repo, raw.get("inventory", {})),
        layout=_layout(raw.get("layout", {}), layout_defaults),
        pause=_pause(raw.get("pause", {})),
        board=_board(raw.get("board", {})),
        handoff_pattern=_handoff_pattern(raw.get("spec_stage", {})),
        split=_split(
            raw.get("split", {}),
            {n: r for n, r in roles.items() if r.queue in code_queues},
        ),
        census=_census(
            repo, raw.get("schema_census", {}), raw.get("skeleton", {}).get("documents", {})
        ),
        identity_name=ident_name,
        identity_email=ident_email,
        flags_file=str(flags.get("file", "")),
        flags_function=str(flags.get("function", "_env_bool")),
        flags_on_value=str(flags.get("on_value", "1")),
        profiles=profiles,
        gates=_gates(raw.get("gates", [])),
        engines=engines,
        stages=stages,
        spec_dir=_path(repo, str(raw.get("spec_dir") or "../specs")),
        code_queues=code_queues,
        roles=roles,
        plan_max_waves=int(raw.get("plan_max_waves", 4)),
        owner_role=str(raw.get("owner_role", "")),
        doc_fix_history=paths["state_dir"] / str(raw.get("doc_fix_history", "doc-fix-history")),
        card_column=str(raw.get("card_column", "capability")),
        evidence_column=str(raw.get("evidence_column", "evidence")),
        details_column=str(raw.get("details_column", "how it works")),
        details_column_index=int(raw.get("details_column_index", 5)),
        card_column_index=int(raw.get("card_column_index", 4)),
        evidence_column_index=int(raw.get("evidence_column_index", 6)),
        qa_gate_checks={
            str(k): tuple(str(a) for a in v) for k, v in raw.get("qa_gate_checks", {}).items()
        },
        env_key_source=(
            str((raw.get("env_key_source") or {}).get("file", "")),
            str((raw.get("env_key_source") or {}).get("key", "")),
        ),
        git_generated=_strs(raw, "git_generated"),
        autofix=tuple(tuple(str(a) for a in cmd) for cmd in raw.get("autofix", [])),
    )
