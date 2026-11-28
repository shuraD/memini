"""Acceptance tests for baseline-03-24: telemetry span and recording (I87, T91, T92, T88,
T90, T21, T22, T36, Q60, Q61, T83)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time

import pytest

from memini.infra.telemetry import recording, span

TIMING_KEY = "MEMINI_LLM_TIMING_FILE"
ROW_KEYS = {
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


class Clock:
    """A fake perf_counter advancing ``step`` per reading, starting at 0."""

    def __init__(self, step: float = 1.5) -> None:
        self.step = step
        self.readings = 0

    def __call__(self) -> float:
        value = self.readings * self.step
        self.readings += 1
        return value


@pytest.fixture(autouse=True)
def _no_timing_file(monkeypatch):
    monkeypatch.delenv(TIMING_KEY, raising=False)


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _by_name(records):
    return {r["name"]: r for r in records}


# --- I87 -----------------------------------------------------------------------------


def test_i87_profile_lines_in_finish_order_before_block_ends(tmp_path):
    path = tmp_path / "reports" / "extract_timing_x.jsonl"
    seen_inside = None
    with recording(profile=[path]) as records:
        for step in ("parse", "extract", "store"):
            with span(step, asset="a1"):
                pass
        seen_inside = _lines(path)
    assert [r["name"] for r in seen_inside] == ["parse", "extract", "store"]
    for line in seen_inside:
        assert isinstance(line, dict)
        assert line["asset"] == "a1"
        assert isinstance(line["seconds"], float)
        assert line["seconds"] >= 0
    assert _lines(path) == seen_inside
    assert [r["name"] for r in records] == ["parse", "extract", "store"]


def test_i87_profile_appends_to_existing_content_and_several_paths(tmp_path):
    first = tmp_path / "one.jsonl"
    first.write_text('{"old": 1}\n', encoding="utf-8")
    second = tmp_path / "deep" / "er" / "two.jsonl"
    paths = [str(first), second]
    with recording(profile=paths) as records, span("outer", asset="a2"), span("inner"):
        pass
    one = _lines(first)
    assert one[0] == {"old": 1}
    assert [r["name"] for r in one[1:]] == ["inner", "outer"]
    two = _lines(second)
    assert [r["name"] for r in two] == ["inner", "outer"]
    assert one[1:] == two
    assert len(records) == 2
    assert first.read_text(encoding="utf-8").endswith("\n")


def test_i87_no_recording_stores_nothing_but_record_filled(tmp_path):
    with span("alone", asset="a3") as record:
        pass
    assert record["name"] == "alone"
    assert record["asset"] == "a3"
    assert isinstance(record["seconds"], float)
    assert record["depth"] == 0
    assert record["parent_id"] is None
    assert list(tmp_path.iterdir()) == []


# --- T91 -----------------------------------------------------------------------------


def test_t91_nested_spans_tree_and_self_time(monkeypatch):
    clock = Clock(1.5)
    with recording() as records, monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        with span("Engine.query", kind="method") as outer:
            with span("cypher", kind="query", cypher="MATCH (n) RETURN n"):
                pass
            with span("generate", kind="model_call", provider="p1"):
                pass
    assert clock.readings == 6
    assert [r["name"] for r in records] == ["cypher", "generate", "Engine.query"]
    rec = _by_name(records)
    assert rec["cypher"]["kind"] == "query"
    assert rec["cypher"]["cypher"] == "MATCH (n) RETURN n"
    assert rec["generate"]["provider"] == "p1"
    assert rec["Engine.query"]["kind"] == "method"
    assert rec["cypher"]["seconds"] == pytest.approx(1.5)
    assert rec["generate"]["seconds"] == pytest.approx(1.5)
    assert rec["Engine.query"]["seconds"] == pytest.approx(7.5)
    assert rec["Engine.query"]["self_seconds"] == pytest.approx(4.5)
    assert rec["cypher"]["self_seconds"] == pytest.approx(1.5)
    outer_id = rec["Engine.query"]["span_id"]
    assert rec["Engine.query"]["parent_id"] is None
    assert rec["Engine.query"]["depth"] == 0
    for child in ("cypher", "generate"):
        assert rec[child]["parent_id"] == outer_id
        assert rec[child]["depth"] == 1
    ids = [r["span_id"] for r in records]
    assert all(isinstance(i, int) for i in ids)
    assert len(set(ids)) == 3
    assert outer["span_id"] == outer_id
    assert outer["self_seconds"] == pytest.approx(4.5)


def test_t91_self_time_counts_direct_children_only(monkeypatch):
    clock = Clock(1.5)
    with recording() as records, monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        with span("a"), span("b"), span("c"):
            pass
    rec = _by_name(records)
    assert rec["c"]["seconds"] == pytest.approx(1.5)
    assert rec["b"]["seconds"] == pytest.approx(4.5)
    assert rec["b"]["self_seconds"] == pytest.approx(3.0)
    assert rec["a"]["seconds"] == pytest.approx(7.5)
    assert rec["a"]["self_seconds"] == pytest.approx(3.0)
    assert [rec[n]["depth"] for n in ("a", "b", "c")] == [0, 1, 2]
    assert rec["c"]["parent_id"] == rec["b"]["span_id"]
    assert rec["b"]["parent_id"] == rec["a"]["span_id"]


def test_t91_asyncio_tasks_follow_their_own_context():
    async def worker(i: int) -> None:
        with span(f"task{i}", task=i):
            await asyncio.sleep(0)
            with span(f"leaf{i}", task=i):
                await asyncio.sleep(0)
            await asyncio.sleep(0)

    async def main() -> None:
        with span("outer"):
            await asyncio.gather(worker(1), worker(2))

    with recording() as records:
        asyncio.run(main())
    rec = _by_name(records)
    assert set(rec) == {"outer", "task1", "task2", "leaf1", "leaf2"}
    assert rec["outer"]["depth"] == 0
    for i in (1, 2):
        assert rec[f"task{i}"]["parent_id"] == rec["outer"]["span_id"]
        assert rec[f"task{i}"]["depth"] == 1
        assert rec[f"leaf{i}"]["parent_id"] == rec[f"task{i}"]["span_id"]
        assert rec[f"leaf{i}"]["depth"] == 2
    assert [r["name"] for r in records][-1] == "outer"


def test_t91_new_thread_starts_without_open_span():
    with recording() as records, span("main"):
        t = threading.Thread(target=span_in_thread)
        t.start()
        t.join()
    rec = _by_name(records)
    assert rec["threaded"]["parent_id"] is None
    assert rec["threaded"]["depth"] == 0


def span_in_thread() -> None:
    with span("threaded"):
        pass


# --- T92 -----------------------------------------------------------------------------


def test_t92_fields_set_inside_block_are_recorded():
    with recording(texts=True) as records, span("question", qid="Q01") as q:
        q["route"] = "hybrid"
        q["reads"] = 3
        with span("generate") as call:
            call["provider"] = "prov-a"
            call["model"] = "model-a"
            call["tokens"] = {"prompt": 10, "completion": 5}
        q["answer_text"] = "the answer"
    rec = _by_name(records)
    assert rec["question"]["route"] == "hybrid"
    assert rec["question"]["reads"] == 3
    assert rec["question"]["answer_text"] == "the answer"
    assert rec["question"]["qid"] == "Q01"
    assert rec["generate"]["provider"] == "prov-a"
    assert rec["generate"]["model"] == "model-a"
    assert rec["generate"]["tokens"] == {"prompt": 10, "completion": 5}
    for r in records:
        assert isinstance(r["seconds"], float)


# --- T88 -----------------------------------------------------------------------------


def test_t88_texts_true_keeps_texts_exactly(tmp_path):
    path = tmp_path / "p.jsonl"
    prompt = 'System: be exact\n  ünïcode "quoted"\ttab'
    reply = "line1\nline2  "
    rec_cm = recording(profile=[path], texts=True)
    with rec_cm as records, span("generate", prompt_text=prompt) as r:
        r["reply_text"] = reply
    assert records[0]["prompt_text"] == prompt
    assert records[0]["reply_text"] == reply
    line = _lines(path)[0]
    assert line["prompt_text"] == prompt
    assert line["reply_text"] == reply


def test_t88_texts_false_drops_text_keys_from_copies_only(tmp_path):
    path = tmp_path / "p.jsonl"
    step = span("generate", prompt_text="p", model_note="keep")
    with recording(profile=[path]) as records, step as r:
        r["reply_text"] = "r"
        r["answer_text"] = "a"
        r["texture"] = "kept"
    copy = records[0]
    assert not any(k.endswith("_text") for k in copy)
    assert copy["model_note"] == "keep"
    assert copy["texture"] == "kept"
    line = _lines(path)[0]
    assert not any(k.endswith("_text") for k in line)
    assert line["texture"] == "kept"
    assert r["prompt_text"] == "p"
    assert r["reply_text"] == "r"
    assert r["answer_text"] == "a"


def test_t88_recorded_copy_is_not_the_callers_record():
    with recording(texts=True) as records, span("s") as r:
        pass
    assert records[0] == r
    assert records[0] is not r
    r["later"] = 1
    assert "later" not in records[0]


# --- T90 -----------------------------------------------------------------------------


def test_t90_records_hold_identical_text_and_tokens():
    context = "retrieved chunk " * 40
    with recording(texts=True) as records:
        with span("generate", context_text=context) as a:
            a["tokens"] = 120
        with span("generate", context_text=context) as b:
            b["tokens"] = 9000
    assert len(records) == 2
    assert records[0]["context_text"] == context
    assert records[1]["context_text"] == context
    assert [r["tokens"] for r in records] == [120, 9000]


# --- T21 -----------------------------------------------------------------------------


def test_t21_same_record_holds_tokens_and_seconds(monkeypatch):
    readings = iter([10.0, 12.25])
    with monkeypatch.context() as m:
        m.setattr(time, "perf_counter", lambda: next(readings))
        with span("generate", model="m") as record:
            kept = record
            record["tokens"] = {"prompt": 7, "completion": 3}
    assert kept is record
    assert record["tokens"] == {"prompt": 7, "completion": 3}
    assert record["seconds"] == pytest.approx(2.25)
    assert isinstance(record["seconds"], float)
    assert record["name"] == "generate"
    assert record["model"] == "m"
    assert "error" not in record


def test_t21_yielded_record_starts_as_name_and_fields():
    with span("step", a=1, b="x") as record:
        assert record == {"name": "step", "a": 1, "b": "x"}


def test_t21_clock_read_exactly_twice(monkeypatch):
    clock = Clock(1.0)
    with monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        with span("one"):
            pass
    assert clock.readings == 2


# --- T22 -----------------------------------------------------------------------------


def test_t22_real_model_call_appends_row(tmp_path, monkeypatch):
    path = tmp_path / "missing" / "dir" / "timing.jsonl"
    monkeypatch.setenv(TIMING_KEY, str(path))
    clock = Clock(1.5)
    with monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        with span("generate", model="m-served", tag="answer") as r:
            r["requested_model"] = "m-asked"
            r["prompt_text"] = "abcd"
            r["reply_text"] = "xy"
            r["backend"] = "chain"
            r["provider"] = "prov"
            r["tokens"] = 42
            r["eval_ms"] = 12.5
    rows = _lines(path)
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == ROW_KEYS
    assert row["model"] == "m-served"
    assert row["requested_model"] == "m-asked"
    assert row["tag"] == "answer"
    assert row["prompt_chars"] == 4
    assert row["reply_chars"] == 2
    assert row["wall_ms"] == pytest.approx(1500.0)
    assert row["backend"] == "chain"
    assert row["provider"] == "prov"
    assert row["tokens"] == 42
    assert row["eval_ms"] == 12.5
    assert isinstance(row["time"], (int, float))
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_t22_cached_and_modelless_spans_add_no_row(tmp_path, monkeypatch):
    path = tmp_path / "t" / "timing.jsonl"
    monkeypatch.setenv(TIMING_KEY, str(path))
    with span("generate", model="m1", cached=True):
        pass
    with span("embed"):
        pass
    with span("generate", model="m2", cached=False):
        pass
    with span("generate", model="m3") as r:
        r["prompt_text"] = ["not", "a", "str"]
    rows = _lines(path)
    assert [row["model"] for row in rows] == ["m2", "m3"]
    assert rows[0]["prompt_chars"] == 0
    assert rows[0]["reply_chars"] == 0
    assert rows[0]["requested_model"] is None
    assert rows[1]["prompt_chars"] == 0


def test_t22_env_read_at_finish(tmp_path, monkeypatch):
    path = tmp_path / "late.jsonl"
    with span("generate", model="m"):
        monkeypatch.setenv(TIMING_KEY, str(path))
    assert len(_lines(path)) == 1


def test_t22_empty_env_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(TIMING_KEY, "")
    monkeypatch.chdir(tmp_path)
    with span("generate", model="m"):
        pass
    assert list(tmp_path.iterdir()) == []


def test_t22_row_written_with_recording_open_too(tmp_path, monkeypatch):
    timing = tmp_path / "timing.jsonl"
    monkeypatch.setenv(TIMING_KEY, str(timing))
    with recording(texts=True) as records, span("generate", model="m", prompt_text="hey"):
        pass
    assert len(_lines(timing)) == 1
    assert _lines(timing)[0]["prompt_chars"] == 3
    assert records[0]["model"] == "m"


def test_t22_unwritable_file_is_swallowed(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(TIMING_KEY, str(blocker / "sub" / "timing.jsonl"))
    with recording() as records, span("generate", model="m", tag="t") as r:
        r["tokens"] = 5
    assert set(r) == {
        "name",
        "model",
        "tag",
        "tokens",
        "seconds",
        "span_id",
        "parent_id",
        "depth",
        "self_seconds",
    }
    assert records[0]["tokens"] == 5
    assert isinstance(records[0]["seconds"], float)

    class StepError(Exception):
        pass

    boom = StepError("step failed")
    raises = pytest.raises(StepError)
    with recording() as records2, raises as caught, span("generate", model="m"):
        raise boom
    assert caught.value is boom
    assert records2[0]["error"] == "StepError"


# --- error handling (Q60 done) -------------------------------------------------------


def test_error_sets_class_name_and_reraises():
    err = KeyError("missing")
    with recording() as records, pytest.raises(KeyError) as caught, span("bad") as r:
        raise err
    assert caught.value is err
    assert r["error"] == "KeyError"
    assert isinstance(r["seconds"], float)
    assert records[0]["error"] == "KeyError"
    assert records[0]["name"] == "bad"


# --- T36 -----------------------------------------------------------------------------


def test_t36_provider_set_at_run_time_is_recorded():
    with recording() as records, span("generate", model="m") as r:
        assert "provider" not in r
        r["provider"] = "second-provider"
    assert records[0]["provider"] == "second-provider"


# --- Q60 -----------------------------------------------------------------------------


def test_q60_stage_timing_nested_and_logged(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="memini.infra.telemetry")
    clock = Clock(1.5)
    with recording() as records, monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        with span("query", query_timing={}) as q:
            with span("embedding"):
                pass
            with span("hybrid", query_timing={}) as h, span("graph_search"):
                pass
    assert q["query_timing"] == pytest.approx({"embedding": 1.5, "hybrid": 4.5, "total": 10.5})
    assert h["query_timing"] == pytest.approx({"graph_search": 1.5, "total": 4.5})
    assert set(q["query_timing"]) == {"embedding", "hybrid", "total"}
    rec = _by_name(records)
    assert rec["hybrid"]["query_timing"] == pytest.approx({"graph_search": 1.5, "total": 4.5})
    lines = [
        r
        for r in caplog.records
        if r.name == "memini.infra.telemetry" and r.getMessage().startswith("query_timing ")
    ]
    assert len(lines) == 2
    assert all(r.levelno == logging.INFO for r in lines)
    msgs = [r.getMessage() for r in lines]
    assert msgs[0].startswith("query_timing hybrid ")
    assert msgs[1].startswith("query_timing query ")
    assert json.loads(msgs[0][len("query_timing hybrid ") :]) == pytest.approx(
        {"graph_search": 1.5, "total": 4.5}
    )
    assert json.loads(msgs[1][len("query_timing query ") :]) == pytest.approx(
        {"embedding": 1.5, "hybrid": 4.5, "total": 10.5}
    )


def test_q60_repeated_stage_names_are_summed(monkeypatch):
    clock = Clock(1.5)
    with monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        with span("query", query_timing={}) as q:
            with span("filter"):
                pass
            with span("filter"):
                pass
    assert q["query_timing"] == pytest.approx({"filter": 3.0, "total": 7.5})


def test_q60_failed_stage_still_counts(monkeypatch):
    clock = Clock(1.5)
    with recording() as records, monkeypatch.context() as m:
        m.setattr(time, "perf_counter", clock)
        query = span("query", query_timing={})
        with query as q, pytest.raises(ValueError), span("embedding"):
            raise ValueError("no vector")
    rec = _by_name(records)
    assert rec["embedding"]["error"] == "ValueError"
    assert "error" not in rec["query"]
    assert q["query_timing"] == pytest.approx({"embedding": 1.5, "total": 4.5})


def test_q60_span_without_query_timing_adds_nothing(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="memini.infra.telemetry")
    with span("outer") as o, span("embedding"):
        pass
    assert "query_timing" not in o
    assert not [r for r in caplog.records if r.getMessage().startswith("query_timing")]


# --- Q61 -----------------------------------------------------------------------------


def test_q61_tokens_and_cost_in_copy_and_line(tmp_path):
    path = tmp_path / "cost.jsonl"
    with recording(profile=[path]) as records, span("answer") as r:
        r["tokens"] = {"prompt": 1000, "completion": 200}
        r["cost"] = 0.00123
    assert records[0]["tokens"] == {"prompt": 1000, "completion": 200}
    assert records[0]["cost"] == 0.00123
    line = _lines(path)[0]
    assert line["tokens"] == {"prompt": 1000, "completion": 200}
    assert line["cost"] == 0.00123


def test_q61_non_json_values_written_with_default_str(tmp_path):
    path = tmp_path / "odd.jsonl"
    with recording(profile=[path]), span("answer") as r:
        r["where"] = tmp_path
    assert _lines(path)[0]["where"] == str(tmp_path)


# --- T83 -----------------------------------------------------------------------------


def test_t83_threads_and_nested_recordings():
    def write_step(name: str) -> None:
        with span(name, step="write"):
            pass

    with recording() as outer:
        write_step("s1")
        with recording() as inner:
            t = threading.Thread(target=write_step, args=("s2",))
            t.start()
            t.join()
        write_step("s3")
    write_step("s4")
    assert [r["name"] for r in outer] == ["s1", "s2", "s3"]
    assert [r["name"] for r in inner] == ["s2"]
    for r in outer:
        assert {"span_id", "parent_id", "depth", "self_seconds", "seconds"} <= set(r)


def test_t83_span_finished_after_block_not_added(tmp_path):
    path = tmp_path / "late.jsonl"
    with span("long"), recording(profile=[path]) as records, span("short"):
        pass
    assert [r["name"] for r in records] == ["short"]
    assert [r["name"] for r in _lines(path)] == ["short"]


def test_t83_recording_starts_empty():
    with span("before"):
        pass
    with recording() as records:
        assert records == []
    assert records == []
