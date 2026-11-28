"""Telemetry: timed spans around the steps of a flow, and an in-memory recording of them.

``span`` times one named step and fills its record (call-tree place, self time, the stage
timing of a query and, for a real model call, one row of the timing file named by the
``MEMINI_LLM_TIMING_FILE`` environment key). ``recording`` collects every span finished while
its block is open, in any thread, and appends each one as a JSON line to its profile paths.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TIMING_FILE_KEY = "MEMINI_LLM_TIMING_FILE"
_STAGE_KEY = "query_timing"
_TEXT_SUFFIX = "_text"

_lock = threading.Lock()
_ids = itertools.count(1)


@dataclass
class _OpenSpan:
    """An open span: its record, id, depth and the summed seconds of its finished children."""

    record: dict[str, Any]
    span_id: int
    depth: int
    child_seconds: float = 0.0


@dataclass(eq=False)
class _Recording:
    """An open recording: the list it fills, its profile paths and whether it keeps texts."""

    records: list[dict[str, Any]]
    paths: list[Path]
    texts: bool


_current: ContextVar[_OpenSpan | None] = ContextVar("memini_telemetry_span", default=None)
_recordings: list[_Recording] = []


def _append_line(path: Path, row: dict[str, Any]) -> None:
    """Append ``row`` as one JSON line to ``path`` (parent created); returns nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")


def _text_chars(value: Any) -> int:
    """Count the characters of ``value`` when it is a str; returns 0 for any other value."""
    return len(value) if isinstance(value, str) else 0


def _write_timing_row(record: dict[str, Any]) -> None:
    """Append the timing-file row of a finished real model-call ``record``; returns nothing.

    Any error while building or writing the row is swallowed.
    """
    target = os.environ.get(_TIMING_FILE_KEY)
    if not target or "model" not in record or record.get("cached"):
        return
    try:
        row = {
            "time": time.time(),
            "model": record["model"],
            "requested_model": record.get("requested_model"),
            "tag": record.get("tag"),
            "prompt_chars": _text_chars(record.get("prompt_text")),
            "reply_chars": _text_chars(record.get("reply_text")),
            "wall_ms": record["seconds"] * 1000,
            "backend": record.get("backend"),
            "provider": record.get("provider"),
            "tokens": record.get("tokens"),
            "eval_ms": record.get("eval_ms"),
        }
        _append_line(Path(target), row)
    except Exception:  # the timing log never breaks the step it times
        logger.debug("timing row not written", exc_info=True)


def _publish(record: dict[str, Any]) -> None:
    """Store a copy of the finished ``record`` in every open recording and its profile files."""
    with _lock:
        for rec in _recordings:
            copy = {k: v for k, v in record.items() if rec.texts or not k.endswith(_TEXT_SUFFIX)}
            rec.records.append(copy)
            for path in rec.paths:
                _append_line(path, copy)


def _finish(opened: _OpenSpan, parent: _OpenSpan | None, seconds: float) -> None:
    """Fill the tree keys, self time and stage timing of ``opened`` and publish it; returns None."""
    record = opened.record
    record["seconds"] = seconds
    record["span_id"] = opened.span_id
    record["parent_id"] = parent.span_id if parent is not None else None
    record["depth"] = opened.depth
    record["self_seconds"] = seconds - opened.child_seconds
    if parent is not None:
        with _lock:
            parent.child_seconds += seconds
            stages = parent.record.get(_STAGE_KEY)
            if isinstance(stages, dict):
                stages[record["name"]] = stages.get(record["name"], 0.0) + seconds
    own = record.get(_STAGE_KEY)
    if isinstance(own, dict):
        own["total"] = seconds
        logger.info("query_timing %s %s", record["name"], json.dumps(own, default=str))
    _write_timing_row(record)
    _publish(record)


@contextmanager
def span(name: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Time the step ``name`` with its ``fields`` and yield the span record the step fills in.

    On exit the record holds seconds, span_id, parent_id, depth, self_seconds and, when the
    block raised, error (the exception class name); the exception is re-raised unchanged.
    """
    record: dict[str, Any] = {"name": name, **fields}
    parent = _current.get()
    with _lock:
        span_id = next(_ids)
    opened = _OpenSpan(record, span_id, 0 if parent is None else parent.depth + 1)
    token = _current.set(opened)
    start = time.perf_counter()
    try:
        yield record
    except BaseException as exc:
        record["error"] = type(exc).__name__
        raise
    finally:
        seconds = float(time.perf_counter() - start)
        _current.reset(token)
        _finish(opened, parent, seconds)


@contextmanager
def recording(
    *, profile: Sequence[Any] = (), texts: bool = False
) -> Iterator[list[dict[str, Any]]]:
    """Record the spans of a block (with ``profile`` and ``texts``) and yield the record list.

    Every span finished while the block is open, in any thread, is appended to the list and
    written as one JSON line to each ``profile`` path; ``texts=False`` leaves out *_text keys.
    """
    rec = _Recording([], [Path(p) for p in profile], texts)
    with _lock:
        _recordings.append(rec)
    try:
        yield rec.records
    finally:
        with _lock:
            _recordings.remove(rec)
