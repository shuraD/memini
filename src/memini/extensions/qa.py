"""The QA extension: trace a questions file through the engine and validate the report.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from pathlib import Path

from memini.infra.graph.store import GraphStore


def trace_questions(store: GraphStore, questions: Path, out: Path, *, scope: str) -> Path:
    """Answer each question of ``questions`` in ``scope``, write the trace to ``out``; return it."""
    raise NotImplementedError


def validate_report(report: Path, *, expected: Path | None = None) -> list[str]:
    """Check ``report`` (against ``expected``) and return the problems found."""
    raise NotImplementedError
