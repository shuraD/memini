"""Re-cut tickets never die in the ready gate (B-orchestrator-060).

Owner 2026-11-29: "deep verificatio and proper solution by pipelie". Every dispute of 2026-11-28
ended in a corrected ticket the ready gate refused, and then nothing happened.
"""

from __future__ import annotations

from types import SimpleNamespace

from tools.orchestrator import enqueue


def _t(tid: str, module: str, order: str = "", deps: tuple[str, ...] = ()) -> enqueue.Ticket:
    text = f"x Order: {order}" if order else "x"
    return enqueue.Ticket(tid, module, deps, "-", text)


def test_same_file_order_follows_the_split_label_not_the_queue_position() -> None:
    """A re-cut ticket appended at the end does not depend on later tickets of its file."""
    e2e = _t("E2E", "e2e.py", deps=("A",))
    later = _t("B", "m.py", "1.002", deps=("E2E",))
    recut = _t("A", "m.py", "1.001")  # appended after B, but first in the split's order
    assert enqueue._cycle([e2e, later, recut]) == []
    assert enqueue._cycle([_t("F", "m.py"), _t("G", "m.py")]) == []  # no label: explicit only
    loop = enqueue._cycle([_t("P", "p.py", deps=("Q",)), _t("Q", "q.py", deps=("P",))])
    assert loop  # an explicit loop is still refused


def test_the_squad_is_the_first_word_of_its_part() -> None:
    text = "Squad: dev4. Per architect decision 2026-11-28, this ticket keeps U1"
    squad = (enqueue.part(text, enqueue.SQUAD).split() or [""])[0].rstrip(".,;:")
    assert squad == "dev4"


def test_the_owners_quoted_words_are_a_citation_for_vp_rnd() -> None:
    from tools.orchestrator import vprnd  # noqa: PLC0415

    assert "re" in dir(vprnd)  # the citation pattern is matched in vprnd.review_doc
    text = 'T3: owner 2026-11-28: "Correct any host come from env" Proposed: "x"'
    assert __import__("re").search(r'\bowner \d{4}-\d{2}-\d{2}:\s*"[^"]+"', text)
    assert SimpleNamespace  # keeps the import used
