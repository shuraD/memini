"""B-orchestrator-019: the ready gate never reads the old code's evidence as inputs on main."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config, enqueue

CFG = config.load_config(Path(__file__).resolve().parents[2], env={})


def test_old_code_evidence_with_nested_parentheses_is_not_an_input() -> None:
    """Card I3's evidence holds "(PROD_HOSTS L75)"; the old file after it is still evidence,
    while the same file named outside the citation is still reported (ticket baseline-02-02)."""
    cite = (
        "I3: refuses a production host (old code: tools/ingest_corpus.py:main:L486-489 "
        "(PROD_HOSTS L75); tools/extract_entities.py:main:L90)"
    )

    def problems(text: str) -> list[str]:
        ticket = enqueue.Ticket("T-1", "src/memini/x.py", (), "-", text)
        return enqueue.inputs_problems(CFG, ticket)

    assert problems(cite) == []
    assert problems(cite + " then edit tools/extract_entities.py") == [
        "file tools/extract_entities.py does not exist on main"
    ]


def test_old_code_evidence_is_not_read_as_cypher() -> None:
    """Ticket baseline-17-03: evidence "(main:C classify)" is no graph label C."""
    text = "Q3: classifies (old code: src/q.py:query L846 (main:C classify))"
    ticket = enqueue.Ticket("T-1", "src/memini/x.py", (), "-", text)
    assert enqueue._names_problems(CFG, ticket, ()) == []
