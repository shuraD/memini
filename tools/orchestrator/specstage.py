"""The ``spec`` stage: one QA agent turns a task line into a slice spec and its hidden tests.

The agent works in a fresh detached checkout of main and sees only the task line, the source
files named on it (copied into ``.sources/``) and the specs of the tasks it depends on. It may
write ``SPEC.md`` and new ``test_*.py`` files under ``qa_allow``, nothing else. Its output is
accepted only when every check holds (else one retry with the reasons, then the task is
rejected and reported in the owner inbox):

- exactly ``SPEC.md`` plus at least one new test file, no other file added or changed;
- the spec parses, names this task and module, keeps the task line's dependencies and passes
  the same pre-dispatch check as any queued spec;
- the test files define tests, pass the QA lint, and FAIL on main (nothing is implemented yet).

Then the tests are sealed as the task's hold-out (``<holdout_dir>/<ID>/``), the spec is written
to ``<spec_dir>/<module>/<ID>.md`` and the task is handed to the next stage's queue. Files are
never overwritten: an existing hold-out or spec stops the task for the owner.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.orchestrator import (
    dockerexec,
    drift,
    engine,
    enqueue,
    gates,
    gitops,
    moves,
    pause,
    plangraph,
    reconcile,
    spec,
    split,
    stages,
    state,
)
from tools.orchestrator.config import CODE_STAGE, Config, StageSpec
from tools.orchestrator.executor import Executor, executor_for

SPEC_FILE = "SPEC.md"
SOURCES = ".sources"
REJECTED, FAILED = "rejected", "failed"


class _Stop(Exception):  # noqa: N818 — internal control flow, not an error type
    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


def spec_path(cfg: Config, item: stages.StageItem) -> Path:
    """Return where the spec of ``item`` is written: ``<spec_dir>/<module name>/<ID>.md``."""
    module = Path(item.module.rstrip("/")).name.removesuffix(".py").replace("_", "-")
    return cfg.spec_dir / module / f"{item.task_id}.md"


def known_ids(cfg: Config) -> set[str]:
    """Return every task id the chain knows (code queue, stage queues, recorded tasks)."""
    ids = state.State(cfg).task_ids()
    if cfg.queue.exists():
        ids |= {e.task_id for e in state.read_queue(cfg.queue)}
    for s in cfg.stages:
        ids |= {i.task_id for i in stages.read_stage_queue(s.queue)}
    return ids


def run(cfg: Config, stage_spec: StageSpec, task_id: str, job: type[_Job] | None = None) -> int:
    """Run a stage task (the spec stage by default); return 0 when it was handed on, else 1."""
    items = {i.task_id: i for i in stages.read_stage_queue(stage_spec.queue)}
    if task_id not in items:
        print(f"{stage_spec.name}/{task_id}: not in {stage_spec.queue}")
        return 1
    rec = stages.StageState(cfg, stage_spec.name)
    try:
        with state.task_lock(cfg, f"{stage_spec.name}-{task_id}"):
            if rec.status(task_id) not in (None, stages.RELEASED):
                print(f"{stage_spec.name}/{task_id}: already {rec.status(task_id)}")
                return 1
            rec.set(task_id, stages.ACTIVE)
            runner = (job or _Job)(cfg, stage_spec, items[task_id])
            try:
                runner.go()
            except _Stop as stop:
                if pause.again(cfg, task_id, stop.reason):  # B-orchestrator-055
                    stop = _Stop(
                        pause.NEEDS_REVIEW,
                        f"the same failure after a release (the fix did not work): {stop.reason}",
                    )
                if "hands work away to no named ticket" in stop.reason:
                    moves.post_once(  # a part of a Version line no ticket builds (B-055)
                        cfg, task_id, sender=stage_spec.name, to="vp-rnd", kind="ask",
                        text=f"{task_id}: a Version line part no ticket builds: "
                        + stop.reason[:1200],
                    )  # fmt: skip
                waits = pause.hold(cfg, task_id, stop.reason, stage=stage_spec.name)
                status = pause.WAITING if waits else stop.status  # waiting: no dispute
                rec.set(task_id, status, stop.reason)
                if not waits:
                    state.inbox_append(
                        cfg, task_id, f"{stage_spec.name} stage {stop.status}", 1, stop.reason
                    )
                    _dead_end(cfg, stage_spec, task_id, stop.status, stop.reason)
                print(f"{stage_spec.name}/{task_id}: {status}: {stop.reason}")
                return 1
            except Exception as exc:  # any crash must leave the task blocked, not active
                reason = f"unexpected error {type(exc).__name__}: {exc}"
                rec.set(task_id, FAILED, reason)
                state.inbox_append(cfg, task_id, f"{stage_spec.name} stage error", 1, reason)
                _dead_end(cfg, stage_spec, task_id, FAILED, reason)
                print(f"{stage_spec.name}/{task_id}: {FAILED}: {reason}")
                return 1
            pause.again(cfg, task_id, "")  # a success forgets the release
            pause.hold(cfg, task_id, "", stage=stage_spec.name)  # a done task breaks a streak
            rec.set(task_id, stages.DONE, f"handed to {stage_spec.next}")
            print(f"{stage_spec.name}/{task_id}: done, handed to {stage_spec.next}")
            return 0
    except state.BusyError as exc:
        print(f"{stage_spec.name}/{task_id}: {exc}")
        return 1


def _dead_end(cfg: Config, stage_spec: StageSpec, task_id: str, status: str, reason: str) -> None:
    """Send a task whose stage ends rejected or failed to the planner (no person relays it).

    A task stopped on a broken tool (an engine that did not run) waits for DevOps instead.
    """
    if moves.has_open(cfg, task_id, "tool"):
        return
    moves.post_once(
        cfg,
        task_id,
        sender=stage_spec.name,
        to="planner",
        kind="dispute",
        text=f"{task_id} {stage_spec.name} stage {status}: {reason[:1500]}",
        owner_words=cfg.standing_reissue_words,
    )


class _Job:
    """One spec-stage task: workspace, agent attempts, checks, seal and hand-off."""

    def __init__(self, cfg: Config, stage_spec: StageSpec, item: stages.StageItem) -> None:
        self.cfg, self.stage, self.item = cfg, stage_spec, item
        self.wt = cfg.worktrees_dir / f"{item.task_id}.{stage_spec.name}"
        self.run_dir = cfg.state_dir / "runs" / f"{item.task_id}.{stage_spec.name}"
        self.host = executor_for("local", cfg.env_allow)
        self.ex: Executor = (
            dockerexec.build_executor(cfg, cfg.env_allow) if cfg.executor == "docker" else self.host
        )
        self.calls = 0
        self.free_only = False  # a dry run: no model call at all (the drift findings on file)

    # ------------------------------------------------------------------ per stage kind
    def attempts(self) -> int:
        """Return the agent attempts of one run (the first and one retry)."""
        return 2

    def writable(self) -> list[str]:
        """Return the paths the agent may write."""
        return [SPEC_FILE, *self.cfg.qa_allow]

    def _deny_hits(self, text: str) -> list[str]:
        """Return the deny-list hits of a text, as the gate counts them."""
        return gates.text_problems(text, engine.test_deny(self.cfg))

    def prompt_values(self) -> dict[str, str]:
        """Return extra prompt placeholders of this stage kind."""
        return {}

    def preflight(self) -> None:
        """Refuse before any agent runs when the output exists already (never overwritten)."""
        target = spec_path(self.cfg, self.item)
        if target.exists() or gates.has_holdout(self.cfg, self.item.task_id):
            raise _Stop(FAILED, f"{target} or its hold-out exists already: nothing overwritten")

    def finish(self, result: list[str]) -> None:
        """Seal the accepted output and hand the task on."""
        self._seal(result, spec_path(self.cfg, self.item))

    def go(self) -> None:
        sources = self.prepare()
        cfg = self.cfg
        failures = "none (first attempt)"
        for attempt in range(1, self.attempts() + 1):
            self._agent(sources, failures)
            problems, result = self._check()
            if not problems:
                break
            if attempt == self.attempts():
                raise _Stop(REJECTED, "; ".join(problems)[:1500])
            failures = "Fix only these problems:\n- " + "\n- ".join(problems)
        self.finish(result)
        gitops.git(cfg.repo, "worktree", "remove", "--force", str(self.wt))

    def prepare(self) -> list[str]:
        """Check the task, make its checkout from main, run the setup, copy the sources."""
        cfg = self.cfg
        self.preflight()
        if self.wt.exists():  # an earlier run's worktree is renamed, never deleted
            aside = self.wt.with_name(f"{self.wt.name}-rerun{datetime.now(UTC):%H%M%S%f}")
            try:
                gitops.git(cfg.repo, "worktree", "move", str(self.wt), str(aside))
            except gitops.GitError:  # a leftover folder git no longer knows: renamed (B-055)
                self.wt.rename(aside)
            state.ops_log(
                cfg,
                self.item.task_id,
                "set_aside",
                "leftover spec worktree renamed",
                moved=[aside.name],
            )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg.worktrees_dir.mkdir(parents=True, exist_ok=True)
        base = gitops.rev(cfg.repo, cfg.main_branch)
        gitops.git(cfg.repo, "worktree", "add", "-q", "--detach", str(self.wt), base)
        for cmd in cfg.setup:
            res = self.host.run(cmd, cwd=self.wt, timeout=cfg.gate_timeout_s)
            if res.code != 0:
                raise _Stop(FAILED, f"setup {' '.join(cmd)} failed: {res.output.strip()[-500:]}")
        return self._copy_sources()

    # ------------------------------------------------------------------ inputs
    def _copy_sources(self) -> list[str]:
        """Copy the task's sources and its dependencies' specs into ``.sources/``."""
        root = self.wt / SOURCES
        root.mkdir()
        out = []
        for n, src in enumerate(self.item.sources, 1):
            if not src.is_file():
                raise _Stop(FAILED, f"source {src} is not a readable file")
            dest = root / f"{n:02d}-{src.name}"
            shutil.copyfile(src, dest)
            out.append(dest.relative_to(self.wt).as_posix())
        for dep in self.item.depends_on:
            found = self._dep_spec(dep)
            if found is not None:
                dest = root / "deps" / f"{dep}.md"
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(found, dest)
                out.append(dest.relative_to(self.wt).as_posix())
        return out

    def _dep_spec(self, dep: str) -> Path | None:
        if self.cfg.queue.exists():
            for e in state.read_queue(self.cfg.queue):
                if e.task_id == dep and e.spec.is_file():
                    return e.spec
        return None

    def _agent(self, sources: list[str], failures: str) -> None:
        cfg, item = self.cfg, self.item
        name = engine.pick_engines(cfg, None)["qa"]
        capped = pause.over_cap(cfg, self.run_dir)  # owner 2026-11-27: protect the money
        if capped:
            raise _Stop(pause.NEEDS_REVIEW, capped)
        self.calls += 1
        settings_path = self.run_dir / f"{self.calls:02d}-{self.stage.name}-settings.json"
        guard = self.run_dir / f"{self.calls:02d}-{self.stage.name}-guard.json"
        settings = engine.settings(
            cfg,
            self.wt,
            writable=self.writable(),
            guard_config=guard,
            protected=[*cfg.protected, "**/conftest.py"],
        )
        settings_path.write_text(engine.json_text(settings), encoding="utf-8")
        prompt = engine.render(
            cfg,
            self.stage.prompt,
            task_id=item.task_id,
            module=item.module,
            depends_on=", ".join(item.depends_on) or "(no dependencies: leave the field empty)",
            task=item.title,
            sources="\n".join(f"  {s}" for s in sources) or "  none",
            cards=enqueue.card_text(cfg, item.title)[1] or "  none",
            top_caller=self._top_caller() or "none",
            skeleton=enqueue.part(item.title, enqueue.SKELETON) or "none",
            graph_functions=plangraph.prompt_section(item.task_id),
            rules=engine.rules_text(cfg, self._top_caller()),
            failures=failures,
            others=drift.others_text(cfg, item.task_id, self._card_lines()),
            **self.prompt_values(),
        )
        argv = engine.command(
            cfg,
            name,
            "qa",
            workdir=self.wt,
            settings=settings_path,
            prompt=prompt,
            step=self.stage.name,
        )
        res = self.host.run(
            argv,
            cwd=self.wt,
            stdin=prompt if cfg.engines[name].stdin else None,
            timeout=cfg.engine_timeout_s,
            pass_env=cfg.engines[name].env,
        )
        text, cost = engine.agent_output(res.stdout)
        models = engine.agent_models(res.stdout)
        res = dataclasses.replace(res, stdout=text)
        log = self.run_dir / f"{self.calls:02d}-{self.stage.name}.log"
        log.write_text(f"exit {res.code}\ncost_usd {cost}\n{res.output}", encoding="utf-8")
        with (self.run_dir / "costs.tsv").open("a", encoding="utf-8") as fh:
            fh.write(
                f"{self.calls:02d}\t{self.stage.name}\t{name}\t{'' if cost is None else cost}"
                f"\t{models}\n"
            )
        if res.code != 0 and not cost:
            # the engine never worked (a usage limit): no answer to check, so the task is not
            # rejected for "no test file written"; it waits on the tool (B-orchestrator-039)
            last = (res.output.strip().splitlines() or [""])[-1][:300]
            reason = f"the {self.stage.name} engine {name} did not run (exit {res.code}): {last}"
            moves.post(
                cfg,
                self.item.task_id,
                sender=self.stage.name,
                to="devops",
                kind="tool",
                text=reason,
            )
            raise _Stop(FAILED, reason)

    # ------------------------------------------------------------------ checks
    def _added(self) -> tuple[list[str], list[str]]:
        """Return (new files outside .sources and caches, changed tracked files)."""
        listed = gitops.out(self.wt, "ls-files", "-z", "--others", "--exclude-standard")
        added = [
            p
            for p in listed.split("\0")
            if p and not p.startswith(f"{SOURCES}/") and not _cache(p, self.cfg.ignored_ok)
        ]
        changed = [p for p in gitops.out(self.wt, "diff", "--name-only", "-z").split("\0") if p]
        return sorted(added), changed

    def _check(self) -> tuple[list[str], list[str]]:
        """Return (problems, the test files); no problems means the output is accepted."""
        problems, tests = self._file_problems()
        if SPEC_FILE in self._added()[0]:
            problems += self._spec_problems()
        if problems or not tests:
            return problems, tests
        sources = {t: (self.wt / t).read_text(encoding="utf-8") for t in tests}
        if cross := spec.cross_import_problems(sources):
            return cross, tests
        found = self._test_problems(tests)
        # B-orchestrator-051: last, it is a paid call (never in a dry run)
        if not found and self.cfg.drift.in_spec and not self.free_only:
            text = (self.wt / SPEC_FILE).read_text(encoding="utf-8")
            found = drift.gate(self.cfg, self.item.task_id, self.item.title, text)
        return found, tests

    def _file_problems(self) -> tuple[list[str], list[str]]:
        allow = self.cfg.qa_allow
        added, changed = self._added()
        problems = [f"existing file changed: {p}" for p in changed]
        tests = [
            p
            for p in added
            if any(gates.matches(a, p) for a in allow)
            and p.rsplit("/", 1)[-1].startswith("test_")
            and p.endswith(".py")
        ]
        only = f"only {SPEC_FILE} and test_*.py under {', '.join(allow)}"
        problems += [
            f"file not allowed: {p} ({only})" for p in added if p != SPEC_FILE and p not in tests
        ]
        if not tests:
            problems.append("no hidden test file written")
        if SPEC_FILE not in added:
            problems.append(f"no {SPEC_FILE} written")
        return problems, tests

    def _spec_problems(self) -> list[str]:
        item = self.item
        try:
            sp = spec.load(self.wt / SPEC_FILE)
        except spec.SpecError as exc:
            return [str(exc)]
        problems = []
        if sp.module.rstrip("/") != item.module.rstrip("/"):
            problems.append(f"spec module {sp.module!r} is not the task's module {item.module!r}")
        problems += [
            f"spec depends_on lost {d} from the task line"
            for d in item.depends_on
            if d not in sp.depends_on
        ]
        if sp.top_caller != self._top_caller():  # carried as written: the code stage reads it
            problems.append(
                f"spec top_caller {sp.top_caller or 'none'!r} is not the task's "
                f"{enqueue.TOP_CALLER} {self._top_caller() or 'none'!r}"
            )
        wanted = enqueue.part(item.title, enqueue.SKELETON)
        if sp.skeleton != wanted:  # carried as written: the code stage's skeleton gate reads it
            problems.append(
                f"spec skeleton {sp.skeleton or 'none'!r} is not the task's "
                f"{enqueue.SKELETON} {wanted or 'none'!r}"
            )
        accepted = str(sp.header.get("acceptance", ""))
        cards = self._card_lines()
        for item_id in self._items():  # per card line or acceptance item: its acceptance line
            if not re.search(rf"^\s*-\s*{item_id}:", accepted, re.MULTILINE):
                problems.append(
                    f"acceptance has no line for {_what(item_id)}: start one with '- {item_id}:'"
                )
            if item_id in cards and not re.search(
                rf"^\s*-\s*{item_id} done:", accepted, re.MULTILINE
            ):
                problems.append(
                    f"acceptance has no definition of done for {item_id}: '- {item_id} done:'"
                )
        if not cards and not re.search(r"^\s*-\s*done:", accepted, re.MULTILINE):
            problems.append("acceptance has no definition of done: start one with '- done:'")
        problems += [
            f"{SPEC_FILE} interface: {h}: the coder may not write this, so the spec may not require it"  # noqa: E501
            for h in self._deny_hits(str(sp.header.get("interface", "")))
        ]
        interface = str(sp.header.get("interface", ""))
        problems += split.off_skeleton(self.cfg, item.task_id, interface, sp.paths)
        problems += self._handoff_problems(sp.header.get("out_of_scope"))
        problems += self._import_problems(interface)
        return problems + spec.check(self.cfg, sp, item.task_id, known_ids(self.cfg))

    def _import_problems(self, interface: str) -> list[str]:
        """Return a problem per standard-library module the interface needs and may not import.

        A spec that needs a module outside ``import_allow`` cannot be built: the coder disputed
        it (B-orchestrator-057, baseline-03-17 and xml.parsers.expat).
        """
        allow, never = self.cfg.import_allow, self.cfg.import_never
        found = set(re.findall(r"\b(?:import|from)\s+([a-z_][\w.]*)", interface))
        found |= {m for m in re.findall(r"\b([a-z_]+(?:\.[a-z_]+)+)\.", interface)
                  if m.split(".")[0] in sys.stdlib_module_names}  # fmt: skip
        out = []
        for mod in sorted(found):
            if mod.split(".")[0] not in sys.stdlib_module_names:
                continue
            ok = any(mod == a or mod.startswith(f"{a}.") for a in allow)
            if not ok or any(mod == n or mod.startswith(f"{n}.") for n in never):
                out.append(
                    f"interface needs module {mod}, which the coder may not import (allowed: "
                    f"{', '.join(allow)}): use an allowed module, or name the module in a "
                    "FOLLOW-UP line for DevOps instead of requiring it"
                )
        return out

    def _handoff_problems(self, out_of_scope: object) -> list[str]:
        """Return a problem per out_of_scope item that hands work away to no named ticket.

        An item hands work away when it names a card line of this task or matches
        ``[drift] handoff_pattern`` ("a later slice", "a new unit"); it must then name the id of
        the ticket that builds it (B-orchestrator-051: behaviour vanished into "a later unit").
        """
        raw = (
            out_of_scope if isinstance(out_of_scope, list) else str(out_of_scope or "").splitlines()
        )
        items = [str(i).strip().removeprefix("-").strip() for i in raw]
        pattern, cards = self.cfg.drift.handoff_pattern, self._card_lines()
        others = known_ids(self.cfg) - {self.item.task_id}
        out = []
        for text in filter(None, items):
            names_card = any(re.search(rf"(?<![A-Za-z0-9]){c}(?!\d)", text) for c in cards)
            if (names_card or (pattern and re.search(pattern, text))) and not any(
                k in text for k in others
            ):
                out.append(
                    f"out_of_scope hands work away to no named ticket: {text!r}; build it here "
                    "or name the id of the ticket that builds it"
                )
        return out

    def _top_caller(self) -> str:
        """Return the task text's ``Top caller:`` part, or ``""``."""
        return enqueue.part(self.item.title, enqueue.TOP_CALLER)

    def _card_lines(self) -> list[str]:
        """Return the card lines the task text names (baseline lines only)."""
        known = enqueue.cards(self.cfg)
        return [c for c in enqueue.card_ids(self.item.title, known) if c in known]

    def _items(self) -> list[str]:
        """Return the ids to cover: the card lines, else AC1.. for the ticket's acceptance items."""
        return self._card_lines() or [
            f"AC{n}" for n, _ in enumerate(enqueue.acceptance_items(self.item.title), 1)
        ]

    def _uncovered(self, tests: list[str]) -> list[str]:
        """Return a problem per card line or acceptance item no hidden test names (id, any case)."""
        text = "\n".join((self.wt / t).read_text(encoding="utf-8") for t in tests)
        return [
            f"no hidden test covers {_what(item_id)}: name it in a test name or comment"
            for item_id in self._items()
            if not re.search(rf"(?<![A-Za-z0-9]){item_id}(?!\d)", text, re.IGNORECASE)
        ]

    def _test_problems(self, tests: list[str]) -> list[str]:
        cfg = self.cfg
        if uncovered := self._uncovered(tests):
            return uncovered
        if not gates.defines_tests(self.wt, tests):
            return ["the test files define no test function"]
        found: list[str] = []
        texts = {rel: (self.wt / rel).read_text(encoding="utf-8") for rel in tests}
        for rel, text in texts.items():
            found += [f"{rel}: {p}: reword the test without it" for p in self._deny_hits(text)]
        found += split.stub_claims(cfg, self.item.task_id, texts)
        if found:
            return found
        python = gates.python_for(cfg, self.wt)
        for fix in gates.fix_argvs(cfg, python, tests):  # the configured autofix, before lint
            self.host.run(fix, cwd=self.wt, timeout=cfg.gate_timeout_s)
        lint = self._lint(tests)
        if lint:
            return [f"the tests fail lint:\n{lint}"]
        argv = [python, "-P", "-m", "pytest", "-q", *cfg.pytest_args, *tests]
        res = self.ex.run(
            argv, cwd=self.wt, env={"PYTHONPATH": "src:."}, timeout=cfg.gate_timeout_s
        )
        if res.code == 0:
            return ["the tests pass on main without any implementation: they prove nothing"]
        return []

    def _lint(self, files: list[str]) -> str:
        python = gates.python_for(self.cfg, self.wt)
        out = []
        for argv in gates.qa_lint_argvs(self.cfg, python, files):
            res = self.host.run(argv, cwd=self.wt, timeout=self.cfg.gate_timeout_s)
            if res.code != 0:  # a silent failure is still a failure
                out.append(res.output.strip() or f"{' '.join(argv)}: exit {res.code}")
        return "\n".join(out)[-1500:]

    # ------------------------------------------------------------------ output
    def _seal(self, tests: list[str], target: Path) -> None:
        """Write the hold-out, then the spec, then hand the task on (in that order)."""
        cfg, item = self.cfg, self.item
        tmp = cfg.holdout_dir / f".tmp-{item.task_id}"
        if tmp.exists():
            raise _Stop(FAILED, f"{tmp} exists from an earlier run: inspect and remove it")
        tmp.mkdir(parents=True)
        for rel in tests:
            name = rel.rsplit("/", 1)[-1]
            if (tmp / name).exists():
                raise _Stop(REJECTED, f"two hidden test files share the name {name}")
            shutil.copyfile(self.wt / rel, tmp / name)
        tmp.rename(gates.holdout_dir(cfg, item.task_id))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as fh:  # never overwrite a spec
            fh.write((self.wt / SPEC_FILE).read_text(encoding="utf-8"))
        if self.stage.next == CODE_STAGE:
            line = shlex.join([item.task_id, str(target)])
        else:  # a later stage reads the same task line
            line = shlex.join(
                [
                    item.task_id,
                    item.module,
                    ",".join(item.depends_on) or "-",
                    ",".join(str(s) for s in item.sources),
                    item.title,
                ]
            )
        squad = enqueue.part(item.title, enqueue.SQUAD)  # the approved split's squad
        stages.handoff(cfg, self.stage, line, item.module, squad)


def _cache(path: str, ignored_ok: tuple[str, ...]) -> bool:
    return any(
        path == d.rstrip("/") or path.startswith(d) or f"/{d}" in f"/{path}" for d in ignored_ok
    )


def _what(item_id: str) -> str:
    """Name an item in a message: a card line (``A14``) or a ticket acceptance item (``AC1``)."""
    return f"card line {item_id}" if re.fullmatch(r"[AIQT]\d+", item_id) else item_id


class _RepairJob(_Job):
    """Fix only the drifting lines of a sealed spec and its hidden tests: one call, no tools.

    Every spec-stage check runs on the result (the drift gate included). Only an accepted result
    sets the old spec and hold-out aside (renamed ``*.superseded-drift-<time>``, never deleted)
    and hands the new ones on; a refused one leaves everything as it was.
    """

    def attempts(self) -> int:
        """Return ``[drift] repair_attempts`` (owner 2026-11-28: one attempt, cheap model)."""
        return max(1, self.cfg.drift.repair_attempts)

    def preflight(self) -> None:
        cfg, tid = self.cfg, self.item.task_id
        target = spec_path(cfg, self.item)
        if not target.is_file() or not gates.has_holdout(cfg, tid):
            raise _Stop(FAILED, f"{target} or its hold-out is missing: nothing to repair")
        self.old_spec = target.read_text(encoding="utf-8")
        self.old_tests = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(gates.holdout_dir(cfg, tid).glob("test_*.py"))
        }
        if self.free_only:  # the last drift report on file, whatever spec it judged
            path = cfg.state_dir / "drift" / f"{tid}.json"
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            self.findings = drift.problems(report) if report.get("lines") else []
        else:
            self.findings = drift.gate(cfg, tid, self.item.title, self.old_spec)

    def _write(self, spec_text: str, tests: dict[str, object]) -> None:
        """Write a spec and the hidden tests (the old ones, ``tests`` over them) into the wt."""
        (self.wt / SPEC_FILE).write_text(spec_text, encoding="utf-8")
        folder = self.wt / self.cfg.qa_allow[0]
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in {**self.old_tests, **tests}.items():
            if re.fullmatch(r"test_\w+\.py", str(name)) and isinstance(text, str):
                (folder / str(name)).write_text(text, encoding="utf-8")

    def known_problems(self) -> list[str]:
        """Return every problem the free checks find in the OLD spec and tests (no model call).

        B-orchestrator-056: the repair was told only the drift findings, so it fixed them and was
        then refused for the old spec's other problems (an unnamed hand-off, off-skeleton names)
        with no attempt left; 0 of 14 repairs passed. The model now gets them all at once.
        """
        self._write(self.old_spec, {})
        problems, _ = self._check()
        return list(dict.fromkeys([*self.findings, *problems]))

    def _lint(self, files: list[str]) -> str:
        """Lint only the test files this repair changed: the old ones passed when sealed."""
        folder = self.cfg.qa_allow[0].rstrip("/")
        changed = [
            f for f in files
            if (self.wt / f).read_text(encoding="utf-8")
            != self.old_tests.get(f.removeprefix(f"{folder}/"), None)
        ]  # fmt: skip
        return super()._lint(changed) if changed else ""

    def _agent(self, sources: list[str], failures: str) -> None:
        from tools.orchestrator import planner  # noqa: PLC0415 — planner imports this module

        cfg, item = self.cfg, self.item
        if capped := pause.over_cap(cfg, self.run_dir):
            raise _Stop(pause.NEEDS_REVIEW, capped)
        if not self.calls:  # before the first paid call: every free check of the old spec
            self.findings = self.known_problems()
        self.calls += 1
        prompt = engine.render(
            cfg,
            "drift_repair",
            task_id=item.task_id,
            findings="\n".join(f"- {f}" for f in self.findings),
            cards=enqueue.card_text(cfg, item.title)[1] or "  none",
            ticket=item.title,
            spec=self.old_spec,
            tests="\n".join(f"== {n}\n{t}" for n, t in self.old_tests.items()),
            rules=engine.rules_text(cfg, self._top_caller()),
            failures=failures,
            others=drift.others_text(cfg, item.task_id, self._card_lines()),
        )
        answer = planner._ask(cfg, prompt, step="drift_repair")
        found = re.findall(r"\{.*\}", answer, re.DOTALL)
        try:
            new = json.loads(found[0]) if found else {}
        except json.JSONDecodeError:
            new = {}
        if not isinstance(new, dict) or not isinstance(new.get("spec"), str):
            raise _Stop(REJECTED, "the drift repair gave no spec in its answer")
        given = new.get("tests")
        changed: dict[str, object] = given if isinstance(given, dict) else {}
        self._write(new["spec"], changed)

    def finish(self, result: list[str]) -> None:
        cfg, tid = self.cfg, self.item.task_id
        tag = f"superseded-drift-{datetime.now(UTC):%Y%m%dT%H%M%S}"
        for old in (spec_path(cfg, self.item), gates.holdout_dir(cfg, tid)):
            old.rename(old.with_name(f"{old.name}.{tag}"))
        stage_queues = {s.queue for s in cfg.stages}
        for path in reconcile.queue_files(cfg):  # the code queue gets the new spec's line
            if path in stage_queues:
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
            if any(x.split(" ", 1)[0] == tid for x in lines):
                marked = [
                    f"# SUPERSEDED (drift repair) {x}" if x.split(" ", 1)[0] == tid else x
                    for x in lines
                ]
                with state.locked(cfg.state_dir / "locks" / f"queue-{path.name}.lock"):
                    path.write_text("\n".join(marked) + "\n", encoding="utf-8")
        state.ops_log(cfg, tid, "drift_repaired", "; ".join(self.findings)[:1500], tag=tag)
        super().finish(result)


def repair(cfg: Config, stage_spec: StageSpec, task_id: str) -> bool:
    """Repair a sealed spec that drifts (``_RepairJob``); True when it keeps its lines now."""
    queued = {i.task_id: i for i in stages.read_stage_queue(stage_spec.queue)}
    if task_id not in queued:
        return False
    if not drift.gate(
        cfg,
        task_id,
        queued[task_id].title,
        spec_path(cfg, queued[task_id]).read_text(encoding="utf-8")
        if spec_path(cfg, queued[task_id]).is_file()
        else "",
    ):
        return True  # nothing drifts (any more): the ticket may go on
    rec = stages.StageState(cfg, stage_spec.name)
    if rec.status(task_id) in (stages.DONE, REJECTED, FAILED):  # a refused repair, asked again
        rec.set(task_id, stages.RELEASED, "drift repair")
    return run(cfg, stage_spec, task_id, _RepairJob) == 0


def repair_dry_run(cfg: Config, stage_spec: StageSpec, task_id: str) -> list[str]:
    """Return what a repair of ``task_id`` would ask the model to fix, with no model call."""
    queued = {i.task_id: i for i in stages.read_stage_queue(stage_spec.queue)}
    if task_id not in queued:
        return [f"{task_id} is not in {stage_spec.queue}"]
    job = _RepairJob(cfg, stage_spec, queued[task_id])
    job.free_only = True
    try:
        job.prepare()
        return job.known_problems()
    except _Stop as stop:
        return [stop.reason]
    finally:
        if job.wt.exists():
            gitops.git(cfg.repo, "worktree", "remove", "--force", str(job.wt), check=False)


def rewrite(cfg: Config, stage_spec: StageSpec, task_id: str, why: str) -> bool:
    """Set a sealed spec and its hold-out aside and hand the ticket to the spec stage again.

    Nothing is deleted (renamed ``*.superseded-rewrite-<time>``); the code queue's line of the old
    spec is commented out, the spec stage writes a fresh spec (checked before it is sealed) and
    hands a new line on. Free: no model call here.
    """
    queued = {i.task_id: i for i in stages.read_stage_queue(stage_spec.queue)}
    if task_id not in queued:
        return False
    tag = f"superseded-rewrite-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    for old in (spec_path(cfg, queued[task_id]), gates.holdout_dir(cfg, task_id)):
        if old.exists():
            old.rename(old.with_name(f"{old.name}.{tag}"))
    stage_queues = {s.queue for s in cfg.stages}
    for path in reconcile.queue_files(cfg):
        if path in stage_queues:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        if any(x.split(" ", 1)[0] == task_id for x in lines):
            marked = [
                f"# SUPERSEDED (spec rewrite) {x}" if x.split(" ", 1)[0] == task_id else x
                for x in lines
            ]
            with state.locked(cfg.state_dir / "locks" / f"queue-{path.name}.lock"):
                path.write_text("\n".join(marked) + "\n", encoding="utf-8")
    stages.StageState(cfg, stage_spec.name).set(task_id, stages.RELEASED, why)
    state.ops_log(cfg, task_id, "spec_rewrite", why, tag=tag)
    return True
