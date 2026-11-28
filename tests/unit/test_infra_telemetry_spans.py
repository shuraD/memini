"""Hidden acceptance tests of baseline-03-24: telemetry span and recording (TL1, TL2).

Card lines: I87, T91, T92, T88, T90, T21, T22, T36, Q60, Q61, T83.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from memini.infra import telemetry

TIMING_KEY = "MEMINI_LLM_TIMING_FILE"
LOGGER = "memini.infra.telemetry"


class FakeClock:
    """A perf_counter stand-in advancing 1.5 seconds per reading."""

    def __init__(self) -> None:
        self.now = 0.0
        self.calls = 0

    def __call__(self) -> float:
        value = self.now
        self.now += 1.5
        self.calls += 1
        return value


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# I87
def test_i87_each_asset_step_is_profiled_to_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "dir" / "profile.jsonl"
    with telemetry.recording(profile=[path]) as records:
        for step in ("parse", "extract", "store"):
            with telemetry.span(step, asset="a1"):
                pass
        written_before_end = _lines(path)
    assert [r["name"] for r in written_before_end] == ["parse", "extract", "store"]
    for row in written_before_end:
        assert row["asset"] == "a1"
        assert isinstance(row["seconds"], float)
        assert row["seconds"] >= 0
    assert [r["name"] for r in records] == ["parse", "extract", "store"]


# I87 done
def test_i87_done_lines_are_appended_after_existing_content(tmp_path: Path) -> None:
    path = tmp_path / "profile.jsonl"
    path.write_text(json.dumps({"name": "old"}) + "\n", encoding="utf-8")
    with (
        telemetry.recording(profile=[str(path)]),
        telemetry.span("step", asset="a2", where=Path("x")),
    ):
        pass
    rows = _lines(path)
    assert rows[0] == {"name": "old"}
    assert rows[1]["name"] == "step"
    assert rows[1]["asset"] == "a2"
    assert rows[1]["where"] == "x"
    assert len(rows) == 2


# T91
def test_t91_spans_link_to_their_parent_with_self_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(time, "perf_counter", clock)
    with telemetry.recording() as records, telemetry.span("engine.answer", kind="method"):
        with telemetry.span("db.read", kind="query", query="MATCH (n) RETURN n"):
            pass
        with telemetry.span("llm.call", kind="model"):
            pass
    monkeypatch.undo()
    assert [r["name"] for r in records] == ["db.read", "llm.call", "engine.answer"]
    assert [r["kind"] for r in records] == ["query", "model", "method"]
    assert records[0]["query"] == "MATCH (n) RETURN n"
    db, llm, engine = records
    assert len({db["span_id"], llm["span_id"], engine["span_id"]}) == 3
    assert all(isinstance(r["span_id"], int) for r in records)
    assert engine["parent_id"] is None
    assert db["parent_id"] == engine["span_id"]
    assert llm["parent_id"] == engine["span_id"]
    assert [r["depth"] for r in records] == [1, 1, 0]
    assert [r["seconds"] for r in records] == [1.5, 1.5, 7.5]
    assert [r["self_seconds"] for r in records] == [1.5, 1.5, 4.5]


# T91 done
def test_t91_done_nesting_follows_the_context_across_async_tasks() -> None:
    async def step(i: int) -> None:
        with telemetry.span("engine.method", step=i):
            await asyncio.sleep(0)
            with telemetry.span("db.read", step=i):
                await asyncio.sleep(0)

    async def question() -> None:
        with telemetry.span("engine.answer"):
            await asyncio.gather(step(1), step(2))

    with telemetry.recording() as records:
        asyncio.run(question())
    assert len(records) == 5
    by_key = {(r["name"], r.get("step")): r for r in records}
    root = by_key[("engine.answer", None)]
    assert root["parent_id"] is None
    for i in (1, 2):
        method = by_key[("engine.method", i)]
        read = by_key[("db.read", i)]
        assert method["parent_id"] == root["span_id"]
        assert read["parent_id"] == method["span_id"]
        assert (root["depth"], method["depth"], read["depth"]) == (0, 1, 2)


# T92
def test_t92_trace_fields_set_inside_the_block_are_recorded() -> None:
    with (
        telemetry.recording(texts=True) as records,
        telemetry.span("question", route="local") as q,
    ):
        with telemetry.span("llm.call") as call:
            call["provider"] = "provider-a"
            call["model"] = "model-x"
            call["tokens"] = 42
        q["reads"] = [{"query": "q1", "rows": 3}]
        q["answer_text"] = "the answer"
    call_rec, question = records
    assert call_rec["provider"] == "provider-a"
    assert call_rec["model"] == "model-x"
    assert call_rec["tokens"] == 42
    assert isinstance(call_rec["seconds"], float)
    assert question["route"] == "local"
    assert question["reads"] == [{"query": "q1", "rows": 3}]
    assert question["answer_text"] == "the answer"


# T88
def test_t88_texts_true_keeps_exact_texts(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    prompt = "Line one\n  line two é"
    with (
        telemetry.recording(profile=[path], texts=True) as records,
        telemetry.span("llm.call", prompt_text=prompt) as rec,
    ):
        rec["reply_text"] = "reply\n"
    assert records[0]["prompt_text"] == prompt
    assert records[0]["reply_text"] == "reply\n"
    row = _lines(path)[0]
    assert row["prompt_text"] == prompt
    assert row["reply_text"] == "reply\n"


# T88 done
def test_t88_done_texts_false_leaves_text_fields_out(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    with (
        telemetry.recording(profile=[path]) as records,
        telemetry.span("llm.call", prompt_text="p", model="m") as rec,
    ):
        rec["reply_text"] = "r"
    assert "prompt_text" not in records[0]
    assert "reply_text" not in records[0]
    assert records[0]["model"] == "m"
    row = _lines(path)[0]
    assert "prompt_text" not in row
    assert "reply_text" not in row
    assert row["model"] == "m"
    assert rec["prompt_text"] == "p"
    assert rec["reply_text"] == "r"


# T90 and T90 done
def test_t90_records_hold_what_a_call_audit_needs() -> None:
    context = "retrieved passage"
    with telemetry.recording(texts=True) as records:
        with telemetry.span("llm.call", context_text=context, tokens=100):
            pass
        with telemetry.span("llm.call", context_text=context, tokens=9000):
            pass
    assert [r["context_text"] for r in records] == [context, context]
    budget = 4000
    assert [r["tokens"] > budget for r in records] == [False, True]


# T21
def test_t21_record_returned_with_tokens_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    monkeypatch.setattr(time, "perf_counter", clock)
    with telemetry.span("llm.call", model="m") as rec:
        rec["tokens"] = {"in": 10, "out": 5}
    monkeypatch.undo()
    assert rec["name"] == "llm.call"
    assert rec["model"] == "m"
    assert rec["tokens"] == {"in": 10, "out": 5}
    assert rec["seconds"] == 1.5
    assert clock.calls == 2
    assert "error" not in rec


# T21 done
def test_t21_done_span_alone_stores_nothing(tmp_path: Path) -> None:
    with telemetry.span("lonely") as rec:
        pass
    with telemetry.recording() as records:
        pass
    assert records == []
    assert isinstance(rec["seconds"], float)


# T22
def test_t22_each_real_call_appends_a_timing_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "logs" / "calls.jsonl"
    monkeypatch.setenv(TIMING_KEY, str(path))
    before = time.time()
    with telemetry.span(
        "llm.call",
        model="model-x",
        requested_model="model-r",
        tag="answer",
        backend="chain",
        provider="provider-a",
        prompt_text="abcd",
    ) as rec:
        rec["reply_text"] = "xy"
        rec["tokens"] = {"prompt": 7, "completion": 3}
        rec["eval_ms"] = 12.5
    with telemetry.span("llm.call", model="model-x", cached=True):
        pass
    with telemetry.span("stage"):
        pass
    after = time.time()
    rows = _lines(path)
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {
        "time",
        "model",
        "requested_model",
        "tag",
        "prompt_chars",
        "reply_chars",
        "wall_ms",
        "backend",
        "provider",
        "tokens",
        "eval_ms",
    }
    assert before <= row["time"] <= after
    assert row["model"] == "model-x"
    assert row["requested_model"] == "model-r"
    assert row["tag"] == "answer"
    assert row["prompt_chars"] == 4
    assert row["reply_chars"] == 2
    assert row["backend"] == "chain"
    assert row["provider"] == "provider-a"
    assert row["tokens"] == {"prompt": 7, "completion": 3}
    assert row["eval_ms"] == 12.5
    assert row["wall_ms"] == pytest.approx(rec["seconds"] * 1000)


# T22 done
def test_t22_done_timing_write_errors_are_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv(TIMING_KEY, str(blocker / "calls.jsonl"))
    with telemetry.recording() as records, telemetry.span("llm.call", model="m") as rec:
        rec["tokens"] = 5
    assert rec["tokens"] == 5
    assert isinstance(rec["seconds"], float)
    assert records[0]["name"] == "llm.call"
    boom = RuntimeError("step failed")
    with (
        pytest.raises(RuntimeError, match="step failed") as caught,
        telemetry.span("llm.call", model="m"),
    ):
        raise boom
    assert caught.value is boom
    assert blocker.read_text(encoding="utf-8") == "not a directory"


# T36 and T36 done
def test_t36_provider_that_answered_is_named() -> None:
    with (
        telemetry.recording() as records,
        telemetry.span("llm.generate", providers=["p1", "p2"]) as rec,
    ):
        rec["provider"] = "p2"
    assert records[0]["provider"] == "p2"
    assert records[0]["providers"] == ["p1", "p2"]


# Q60
def test_q60_query_timing_per_stage_and_hybrid_own_timing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(time, "perf_counter", clock)
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        telemetry.recording() as records,
        telemetry.span("query", query_timing={}) as q,
    ):
        with telemetry.span("embedding"):
            pass
        with telemetry.span("hybrid", query_timing={}) as h, telemetry.span("graph_search"):
            pass
    monkeypatch.undo()
    assert [r["name"] for r in records] == ["embedding", "graph_search", "hybrid", "query"]
    assert q["query_timing"] == {"embedding": 1.5, "hybrid": 4.5, "total": 10.5}
    assert h["query_timing"] == {"graph_search": 1.5, "total": 4.5}
    assert records[3]["query_timing"]["total"] == 10.5
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    parts = [m.split(" ", 2) for m in messages]
    assert [p[:2] for p in parts] == [
        ["query_timing", "hybrid"],
        ["query_timing", "query"],
    ]
    assert json.loads(parts[0][2]) == h["query_timing"]
    assert json.loads(parts[1][2]) == q["query_timing"]


# Q60 done
def test_q60_done_failed_stage_recorded_and_reraised() -> None:
    boom = ValueError("bad stage")
    with (
        telemetry.recording() as records,
        telemetry.span("query", query_timing={}) as q,
        pytest.raises(ValueError, match="bad stage") as caught,
        telemetry.span("answer") as rec,
    ):
        raise boom
    assert caught.value is boom
    assert rec["error"] == "ValueError"
    assert records[0]["name"] == "answer"
    assert records[0]["error"] == "ValueError"
    assert isinstance(records[0]["seconds"], float)
    assert set(q["query_timing"]) == {"answer", "total"}
    assert q["query_timing"]["answer"] == rec["seconds"]
    assert q["query_timing"]["total"] == q["seconds"]
    assert "error" not in q


# Q61 and Q61 done
def test_q61_tokens_and_cost_logged_per_answer(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    with telemetry.recording(profile=[path]) as records, telemetry.span("answer") as rec:
        rec["tokens"] = 321
        rec["cost"] = 0.0125
    assert records[0]["tokens"] == 321
    assert records[0]["cost"] == 0.0125
    row = _lines(path)[0]
    assert row["tokens"] == 321
    assert row["cost"] == 0.0125


# T83
def test_t83_write_steps_in_other_threads_are_recorded() -> None:
    def write_step(i: int) -> None:
        with telemetry.span("write", step=i):
            pass

    with telemetry.recording() as outer:
        with telemetry.recording() as inner:
            worker = threading.Thread(target=write_step, args=(1,))
            worker.start()
            worker.join()
        write_step(2)
    assert [r["step"] for r in inner] == [1]
    assert [r["step"] for r in outer] == [1, 2]


# T83 done
def test_t83_done_span_after_block_is_not_added() -> None:
    with telemetry.recording() as records, telemetry.span("write", step=1):
        pass
    with telemetry.span("write", step=2):
        pass
    assert [r["step"] for r in records] == [1]
    records[0]["step"] = 99
    with telemetry.recording() as again, telemetry.span("write", step=3) as rec:
        pass
    rec["step"] = 4
    assert again[0]["step"] == 3
