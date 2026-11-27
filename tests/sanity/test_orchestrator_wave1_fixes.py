"""Wave 1 pipeline fixes (owner 2026-11-27: "1. Formatting check ... 2. Fixed hosts in QA tests
... the rest investigate and fix"). One test per rule; throwaway git repositories and the fake
engine of tests/gates; nothing under test is mocked.
"""

# ruff: noqa: F811
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from tests.gates.test_orchestrator import (  # noqa: F401  (env is a fixture)
    GOOD,
    IMPL,
    ROOT,
    TASK,
    _cfg,
    _coder,
    _plan,
    _prompts,
    _task,
    env,
)
from tests.gates.test_orchestrator_reachability import _git, _no_git_env  # noqa: F401 (autouse)
from tools.orchestrator import config, engine, gates, gitops, moves, pause, pipeline, state


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "x")
    _git(repo, "config", "user.email", "t@example.invalid")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _real_cfg(tmp_path: Path) -> config.Config:
    return config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "state")}, env={})


def test_a_lone_changed_file_is_formatted_with_the_configured_autofix(tmp_path: Path) -> None:
    """B-orchestrator-033: the stripped status listing cut the first path ("rc/..."), so a lone
    modified file was never formatted; the formatter comes from config (autofix)."""
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("x  =  2\n")
    assert gitops.changed_paths(repo) == ["a.py"]
    cfg = _real_cfg(tmp_path)
    assert cfg.autofix
    assert gates.fix_argvs(cfg, "py", ["a.py"]) == [
        [a.replace("{python}", "py") for a in cmd if a != "{files}"] + ["a.py"]
        for cmd in cfg.autofix
    ]


def test_every_agent_is_given_the_env_example_keys_never_their_values(tmp_path: Path) -> None:
    """B-orchestrator-038: the rules name the per-environment keys, read from the env examples
    the no-hard-coding gate lists, so QA and the coder take hosts and the rest from them."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "g.toml").write_text('[a.b]\nfiles = ["x.example"]\n')
    (tmp_path / "x.example").write_text("SOME_URI=proto://h:1\n# OTHER_KEY=v\nnot a key\n")
    cfg = dataclasses.replace(
        _real_cfg(tmp_path), repo=tmp_path, env_key_source=("config/g.toml", "a.b.files")
    )
    assert engine.env_keys(cfg) == ["SOME_URI", "OTHER_KEY"]
    text = engine.rules_text(cfg)
    assert "SOME_URI, OTHER_KEY" in text
    assert "proto://h:1" not in text


def test_a_configured_literal_is_a_slice_gate_finding_the_coder_sees(tmp_path: Path) -> None:
    """B-orchestrator-034: the no-hard-coding CI step was no slice gate, so baseline-07-02's
    literal reached the squash commit's hook after the coder's attempts were spent."""
    cfg = _real_cfg(tmp_path)
    gate = next(g for g in cfg.gates if g.ci_step and "hard-coding" in str(g.ci_step).lower())
    assert "slice" in gate.stages
    assert gates.ci_step_script(ROOT / ".github" / "workflows" / "ci.yml", str(gate.ci_step))
    out = "src/m/x.py:127: literal 'v' is defined in pyproject.toml project.name\n"
    assert gates.gate_findings(out, ["src/m/"]) == ("literal src/m/x.py:127",)


def test_a_slice_that_no_longer_rebases_runs_again_then_fails(tmp_path: Path) -> None:
    """B-orchestrator-035: a rebase conflict releases the task to run on the latest main, at
    most max_coder_attempts times; then it fails as before."""
    cfg = _real_cfg(tmp_path)
    cfg.state_dir.mkdir(parents=True)
    run = object.__new__(pipeline._Run)
    run.cfg, run.task_id = cfg, "T-1"
    st = state.State(cfg)
    st.claim("T-1", "w", ["src/x.py"])
    for _ in range(cfg.max_coder_attempts):
        stop = run._stale()
        assert stop.status == pipeline.RERUN
        st.update("T-1", stop.status, reason=stop.reason)
    assert run._stale().status == pipeline.FAILED


def test_git_housekeeping_files_are_not_watched_as_tampering(tmp_path: Path) -> None:
    """B-orchestrator-036: repack (gc) of a parallel run writes .git/info/refs; the watch saw
    it and rejected baseline-03-07, -03-19 and -06-03. The refs themselves stay watched."""
    repo = _repo(tmp_path)
    info = repo / ".git" / "info"
    _git(repo, "update-server-info")
    assert (info / "refs").is_file()
    cfg = dataclasses.replace(_real_cfg(tmp_path), holdout_dir=tmp_path / "hold")
    run = object.__new__(pipeline._Run)
    run.cfg, run.repo, run.task_id, run.gate_script = cfg, repo, "T-1", tmp_path / "g.py"
    own, _ = run._watch_sets()
    assert info / "exclude" in own
    assert info / "refs" not in own


def test_an_engine_that_did_not_run_stops_on_the_tool_not_as_an_answer(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-orchestrator-037: a usage limit (exit 1, no cost) was read as the agent's answer; the
    QA review became "not a JSON verdict" and baseline-03-09 ended disputed."""
    limit = "You've hit your limit"
    _plan(env, monkeypatch, coder=[{"exit": 1, "stdout": limit}])
    cfg = _cfg(env)
    out = pipeline.run_task(cfg, _task(env))
    assert out.status == pause.WAITING  # owner 2026-11-27: it waits for the reset, no attempt
    assert "did not run (exit 1)" in out.reason
    assert pause.paused(cfg, pause.scope_of(cfg))["cause"] == "engine:down"
    assert {m["task"] for m in moves.open_for(cfg, "devops") if m["kind"] == "tool"} == {TASK}
    assert not [m for m in moves.open_for(cfg, "planner") if m["kind"] == "dispute"]


def test_the_coder_and_qa_prompts_name_what_they_must_not_touch(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner 2026-11-27: "when u send a task/ticket to coder u shoudl tell what he can not touch
    what files". The list comes from the gate's own protected lists and the git dir."""
    _plan(env, monkeypatch, coder=_coder({IMPL: GOOD}))
    cfg = _cfg(env)
    pipeline.run_task(cfg, _task(env))
    # the coder may edit old tests (reviewed), so tests/ is carved out of its list
    must_not = [p for p in cfg.guard_protected if p in ("tools/", ".githooks/", "ledgers/")]
    for role in ("qa", "coder"):
        (prompt, *_) = _prompts(env, role)
        line = next(x for x in prompt.splitlines() if x.startswith("- Never change or create"))
        assert all(p in line for p in cfg.protected)
        assert ".git/" in line
        assert str(cfg.state_dir) not in line
    coder_line = next(
        x for x in _prompts(env, "coder")[0].splitlines() if x.startswith("- Never change")
    )
    assert all(p in coder_line for p in must_not)


def test_each_step_runs_on_its_configured_model_and_the_run_records_it(tmp_path: Path) -> None:
    """Owner 2026-11-27 (model per step): config names a model per step and {model} passes it;
    a step with none gets no flag; the models an answer reports are read for costs.tsv."""
    cfg = _real_cfg(tmp_path)
    models = cfg.engines["claude"].models
    kw: dict[str, Any] = {"workdir": tmp_path, "settings": None, "prompt": "p"}
    for step, role in (("coder", "coder"), ("review", "audit"), ("spec", "qa")):
        argv = engine.command(cfg, "claude", role, step=step, **kw)
        assert argv[argv.index("--model") + 1] == models[step]
        assert "--setting-sources" in argv
        assert "--strict-mcp-config" in argv
    bare = dataclasses.replace(cfg.engines["claude"], models={})
    other = dataclasses.replace(cfg, engines={**cfg.engines, "claude": bare})
    assert "--model" not in engine.command(other, "claude", "coder", **kw)
    answer = '{"result": "ok", "total_cost_usd": 0.1, "modelUsage": {"m-b": {}, "m-a": {}}}'
    assert engine.agent_models(answer) == "m-a,m-b"
    assert engine.agent_models("plain text") == ""
