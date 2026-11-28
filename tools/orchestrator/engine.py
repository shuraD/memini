"""Agent steps: engine command lines, the generated Claude settings, prompts and markers.

Each step is stateless and one-shot: a fresh process gets one prompt and exits. Only what
the step needs is granted on the command line (``config.toml``). Claude also gets a
generated settings file with ``permissions.deny`` rules and the PreToolUse guard hook; both
are early warnings only. The path gate decides for every engine.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Template
from typing import Any

from tools.orchestrator.config import Config

GUARD = Path(__file__).resolve().parent / "hooks" / "guard_worktree.py"
GUARDED_TOOLS = "Write|Edit|MultiEdit|NotebookEdit|Read|Grep|Glob|LS|NotebookRead|Bash"
DISPUTE = re.compile(r"^[ \t>*_`-]*TEST-DISPUTE:[ \t]*(\S.*)$", re.MULTILINE)
FOLLOW_UP = re.compile(r"^[ \t>*_`-]*FOLLOW-UP:[ \t]*(\S.*)$", re.MULTILINE)
ROLES = ("qa", "coder", "audit")


def pick_engines(
    cfg: Config, coder: str | None, available: Mapping[str, bool] | None = None
) -> dict[str, str]:
    """Return the engine of each role.

    The coder uses ``coder`` (the CLI choice), else ``coder_engine``, else the default.
    QA and audit use their configured engine; when none is set, the first engine of
    ``engine_preference`` that differs from the coder's and is installed, else the coder's.
    """
    have = (
        available
        if available is not None
        else {
            name: shutil.which(spec.roles["coder"][0]) is not None
            for name, spec in cfg.engines.items()
        }
    )
    chosen = coder or cfg.role_engines["coder"] or cfg.default_engine
    out = {"coder": chosen}
    for role in ("qa", "audit"):
        other = next(
            (e for e in cfg.engine_preference if e != chosen and e in cfg.engines and have.get(e)),
            chosen,
        )
        out[role] = cfg.role_engines[role] or other
    return out


def command(
    cfg: Config,
    engine: str,
    role: str,
    *,
    workdir: Path,
    settings: Path | None,
    prompt: str,
    reference_tools: str = "",
    step: str = "",
) -> list[str]:
    """Return the argv of ``engine`` for ``role`` with its placeholders filled in.

    A whole-argument placeholder is replaced by its value (a prompt is never spliced into
    another argument); ``{reference_tools}`` inside an argument becomes ``,<tools>`` when
    the coder has a reference, else nothing. ``{model}`` becomes ``--model <name>`` from the
    engine's ``models`` for ``step`` (default: ``role``), or nothing when none is configured.
    """
    spec = cfg.engines[engine]
    model = spec.models.get(step or role, "")
    values = {
        "{prompt}": prompt,
        "{settings}": str(settings or ""),
        "{workdir}": str(workdir),
        "{max_budget_usd}": cfg.max_budget_usd,
    }
    out = []
    for arg in spec.roles[role]:
        if arg == "{model}":
            out += ["--model", model] if model else []
        elif arg in values:  # a whole-argument placeholder: no substring substitution
            out.append(values[arg])
        else:
            extra = f",{reference_tools}" if reference_tools else ""
            out.append(arg.replace("{reference_tools}", extra))
    return out


def _rule(tool: str, abs_path: Path, is_dir: bool) -> str:
    # Claude permission rules: "//abs/path" is an absolute path, "**" any depth
    return f"{tool}(/{abs_path}{'/**' if is_dir else ''})"


def _read_rules(path: Path, is_dir: bool, keep: Sequence[Path]) -> list[str]:
    """Return the Read deny rules of a private path, leaving out the readable ``keep`` in it.

    A private directory that holds a readable one is denied child by child (the guard hook
    still refuses a child created later).
    """
    if path in keep:
        return []
    inside = [k for k in keep if path in k.parents]
    if not is_dir or not inside or not path.is_dir():
        return [_rule("Read", path, is_dir)]
    return [r for c in sorted(path.iterdir()) for r in _read_rules(c, c.is_dir(), inside)]


def private_paths(cfg: Config) -> list[tuple[Path, bool]]:
    """Return the paths no agent may read or write: hold-out, state, queues, inbox."""
    stage_queues = [(s.queue, False) for s in cfg.stages]
    return [
        (cfg.holdout_dir, True),
        (cfg.state_dir, True),
        (cfg.queue, False),
        (cfg.inbox, False),
        *stage_queues,
    ]


def carve(protected: Sequence[str], writable: Sequence[str], root: Path) -> list[str]:
    """Return ``protected`` without what the step may write (protected wins over writable).

    A protected directory that holds a writable path is replaced by its other children, so
    ``tests/`` stays protected except for ``tests/unit/`` when that is writable.
    """
    out: list[str] = []
    for entry in protected:
        inside = entry.endswith("/") and any(w.startswith(entry) for w in writable)
        if not inside:
            out.append(entry)
            continue
        for child in sorted((root / entry).iterdir()):
            rel = entry + child.name + ("/" if child.is_dir() else "")
            if any(rel.startswith(w) for w in writable):
                continue
            out += carve([rel], writable, root) if child.is_dir() else [rel]
    return out


def settings(
    cfg: Config,
    worktree: Path,
    *,
    writable: Sequence[str],
    guard_config: Path,
    protected: Sequence[str] | None = None,
    deny_read: Sequence[Path] = (),
    bash_roots: Sequence[Path] = (),
    allow_read: Sequence[Path] = (),
) -> dict[str, Any]:
    """Return the Claude settings for one step: deny rules plus the guard hook.

    ``deny_read`` adds private directories for this step (the QA agent's reference repos);
    ``bash_roots`` are directories outside the worktree that Bash arguments may name (the
    coder's reference repository, read with git only); ``allow_read`` are directories inside a
    private one that this step may read (never write).
    """
    protected = list(protected if protected is not None else (*cfg.protected, *cfg.guard_protected))
    private = [*private_paths(cfg), *((p, True) for p in deny_read)]
    deny = []
    for path, is_dir in private:
        deny += [*_read_rules(path, is_dir, allow_read), _rule("Edit", path, is_dir)]
    for entry in protected:
        if entry.startswith("**/"):
            deny.append(f"Edit(/{worktree}/{entry})")
        else:
            deny.append(_rule("Edit", worktree / entry.rstrip("/"), entry.endswith("/")))
    guard = {
        "worktree": str(worktree),
        "writable": list(writable),
        "protected": protected,
        "deny_read": [str(p) for p, _ in private],
        "bash_roots": [str(p) for p in bash_roots],
        "allow_read": [str(p) for p in allow_read],
    }
    guard_config.parent.mkdir(parents=True, exist_ok=True)
    guard_config.write_text(json.dumps(guard, indent=2), encoding="utf-8")
    hook_cmd = " ".join(
        shlex.quote(a) for a in (sys.executable, "-P", str(GUARD), str(guard_config))
    )
    return {
        "permissions": {"deny": deny},
        "hooks": {
            "PreToolUse": [
                {"matcher": GUARDED_TOOLS, "hooks": [{"type": "command", "command": hook_cmd}]}
            ]
        },
    }


def json_text(settings: Mapping[str, Any]) -> str:
    """Return a settings mapping as the JSON text Claude's --settings reads."""
    return json.dumps(settings, indent=2)


def render(cfg: Config, name: str, **values: str) -> str:
    """Return the prompt file ``<name>.txt`` with ``$placeholders`` filled in."""
    text = (cfg.prompts_dir / f"{name}.txt").read_text(encoding="utf-8")
    return Template(text).safe_substitute(values)


def test_deny(cfg: Config) -> list[str]:
    """Return the patterns a QA test may not contain (the word pytest is allowed in tests)."""
    return [p for p in cfg.deny_patterns if p != r"\bpytest\b"]


_ENV_KEY = re.compile(r"^[ \t]*#?[ \t]*(?:export[ \t]+)?([A-Z][A-Z0-9_]*)[ \t]*=", re.MULTILINE)


def env_keys(cfg: Config) -> list[str]:
    """Return the key names of the project's env example files (never their values).

    ``env_key_source`` names a toml file and the dotted key that lists the example files, so
    the agents read the same list the no-hard-coding gate reads; a missing file adds nothing.
    """
    name, dotted = cfg.env_key_source
    source = cfg.repo / name
    if not name or not source.is_file():
        return []
    value: Any = tomllib.loads(source.read_text(encoding="utf-8"))
    for part in dotted.split("."):
        value = value.get(part, {}) if isinstance(value, dict) else {}
    keys: dict[str, None] = {}
    for rel in value if isinstance(value, list) else []:
        example = cfg.repo / str(rel)
        if example.is_file():
            keys |= dict.fromkeys(_ENV_KEY.findall(example.read_text(encoding="utf-8")))
    return list(keys)


def _lint_rule(cfg: Config) -> list[str]:
    """Return the repo's own lint settings for test writers (B-orchestrator-058).

    Writers were told only "keep them lint-clean": 18 lint refusals in 14 tickets, most a line
    over the limit in a comment, docstring or string, or a helper with too many positional
    arguments, which no autofix repairs. The numbers come from ``pyproject.toml``.
    """
    path = cfg.repo / "pyproject.toml"
    try:
        ruff = tomllib.loads(path.read_text(encoding="utf-8")).get("tool", {}).get("ruff", {})
    except (OSError, tomllib.TOMLDecodeError):
        return []
    lint = ruff.get("lint", {})
    width = ruff.get("line-length", 88)
    args = lint.get("pylint", {}).get("max-positional-args", 5)
    ignored: list[str] = next(
        (v for k, v in lint.get("per-file-ignores", {}).items() if k.startswith("tests")), []
    )
    return [
        f"- lint: every line at most {width} characters, comments, docstrings and string "
        "literals included (split a long string into implicitly joined parts, wrap a long "
        "docstring); the formatter shortens code only",
        f"- lint: a function takes at most {args} positional parameters; put the rest after "
        "a bare * (keyword-only) or pass one small dataclass",
        f"- lint rule sets: {', '.join(lint.get('select', []))}; tests may ignore "
        f"{', '.join(ignored) or 'none'}; no unused noqa comments",
    ]


def _no_hardcoding_rule(cfg: Config) -> list[str]:
    """Return the no-hard-coding gate's own rule, from its config (B-orchestrator-054).

    The agents were told only the graph-name rule of two folders, while this gate refuses a
    schema name in any added line under its roots: three coders failed it twice each.
    """
    from tools.ci import no_hardcoding  # noqa: PLC0415 — the gate's own term list

    try:
        s = no_hardcoding.load_settings(cfg.repo)
    except (OSError, ValueError, SystemExit, no_hardcoding.GateConfigError):
        return []  # no gate config (a test repo): the gate itself does not run either
    exact = sorted({t.text for t in s.terms if t.exact})
    words = sorted({t.text for t in s.terms if not t.exact})
    return [
        f"- no-hard-coding gate (every added line under {', '.join(s.roots)}, except "
        f"{', '.join(s.allow_paths)}): a string literal EQUAL to one of these names is refused, "
        "a dict key or a query-result key included; take the name from the typed schema names "
        "(the schema module the graph code already imports) or the config key instead: "
        f"{', '.join(exact)}",
        f"- a string literal that CONTAINS one of these words is refused the same way: "
        f"{', '.join(words)}",
    ]


def rules_text(cfg: Config, top_caller: str = "") -> str:
    """Return the whole rule set as text, by who it binds: one source for every agent prompt.

    The rules of every ticket about the database and libraries come first
    (``rules_real.txt``); a task with a top caller adds the outside-in rules
    (``rules_top_caller.txt``).
    """

    def join(items: Sequence[str], sep: str = ", ") -> str:
        return sep.join(items) or "none"

    outside_in = (
        [render(cfg, "rules_top_caller", top_caller=top_caller).rstrip()] if top_caller else []
    )
    return "\n".join(
        [
            render(cfg, "rules_real", phrases=join(cfg.nonproduction_patterns, "  ")).rstrip(),
            render(cfg, "rules_env", env_keys=join(env_keys(cfg))).rstrip(),
            "Code (the coder; checked by the deny scan, the AST gate and the graph-name gate):",
            f"- allowed paths: {join(cfg.allow)}",
            f"- never changed, even under the allowed paths: {join(cfg.protected)}",
            f"- denied regexes, comments and docstrings included: {join(cfg.deny_patterns, '  ')}"
            " (the word pytest is denied in code but allowed in tests)",
            f"- forbidden calls: {join(cfg.ast_forbidden_calls)}; getattr/setattr/delattr/hasattr "
            "with a non-literal name",
            f"- dunder attributes allowed: {join(cfg.ast_dunder_allow)}; others are refused",
            f"- imports allowed: {join(cfg.import_allow)} (plus memini and the declared "
            "dependencies)",
            f"- imports never allowed, even when a dependency names them: {join(cfg.import_never)}",
            f"- forbidden names: {join(cfg.forbidden_names)}",
            f"- in {join(cfg.graph_name_paths)} a NEW file may not hold a string literal equal to "
            "a name of config/graph_schema.yaml; use the typed names",
            *_no_hardcoding_rule(cfg),
            "Tests (QA; hidden and visible, refused before sealing):",
            *_lint_rule(cfg),
            f"- denied regexes: {join(test_deny(cfg), '  ')}",
            f"- new test_*.py files only, under: {join(cfg.qa_allow)}",
            f"- existing tests under {join(cfg.old_test_paths)} may be edited by the coder when "
            "its change breaks them (reviewed, never deleted or weakened); QA changes no old file",
            *outside_in,
        ]
    )


def agent_models(stdout: str) -> str:
    """Return the models a JSON answer reports (``modelUsage`` keys, comma-joined), or ""."""
    try:
        data = json.loads(stdout)
    except ValueError:
        return ""
    usage = data.get("modelUsage") if isinstance(data, dict) else None
    return ",".join(sorted(str(k) for k in usage)) if isinstance(usage, dict) else ""


def agent_output(stdout: str) -> tuple[str, float | None]:
    """Return an agent's answer text and its cost in USD, if its CLI reported one.

    A JSON answer (``claude -p --output-format json``) yields its ``result`` text and
    ``total_cost_usd``; any other output is returned unchanged, with no cost.
    """
    try:
        data = json.loads(stdout)
    except ValueError:
        return stdout, None
    if not isinstance(data, dict) or not isinstance(data.get("result"), str):
        return stdout, None
    cost = data.get("total_cost_usd")
    return data["result"], float(cost) if isinstance(cost, int | float) else None


def dispute(output: str) -> str | None:
    """Return the reason of the first ``TEST-DISPUTE:`` line, if any."""
    m = DISPUTE.search(output)
    return m.group(1).strip() if m else None


def follow_ups(output: str) -> list[str]:
    """Return every ``FOLLOW-UP:`` proposal in the output."""
    return [m.strip() for m in FOLLOW_UP.findall(output)]
