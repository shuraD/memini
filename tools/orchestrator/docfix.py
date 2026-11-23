"""A squad proposes a card fix; the Planner lists what must change; vp-rnd decides.

The card and spec files are the gold source: no tool edits them. ``post`` sends the proposal as
a ``doc_review`` move to the Planner. ``review`` (the Planner's handler) names every place that
carries the card (card files, capability table, queued tickets, specs, slice files) and passes the
proposal to vp-rnd, who applies it everywhere (the owner, if it is hard). ``drift`` finds cards
whose text differs between the squad card and ``VERSIONS.md``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from tools.orchestrator import enqueue, moves, state
from tools.orchestrator.config import Config

_ROW = re.compile(r"^\|\s*([AIQT]\d+)\s*\|\s*([^|]+?)\s*\|", re.MULTILINE)


def _files(cfg: Config) -> list[Path]:
    found = [*cfg.cards_dir.glob("*/CARD.md"), *cfg.cards_dir.glob("*/SPEC.md")]
    found += [cfg.version_file, *cfg.state_dir.glob("queue*.txt")]
    found += cfg.spec_dir.glob("*/*.md") if cfg.spec_dir.exists() else []
    return [p for p in found if p.exists()]


def places(cfg: Config, card: str) -> list[str]:
    """Return ``file:line`` of every line of the documents that names ``card``."""
    word = re.compile(rf"\b{re.escape(card)}\b")
    return [
        f"{path}:{n}"
        for path in _files(cfg)
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if word.search(line)
    ]


def versions(cfg: Config) -> dict[str, str]:
    """Return each ``VERSIONS.md`` line id mapped to its version (the ``##`` section it sits in)."""
    path = cfg.version_file
    found: dict[str, str] = {}
    section = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif row := _ROW.match(line):
            found[row[1]] = section
    return found


def scope_versions(cfg: Config, scope: str, cards: Sequence[str]) -> dict[str, str]:
    """Return card -> version, where an explicit card list IS the scope."""
    found = versions(cfg)
    if not cards:
        return found
    return {**{c: v for c, v in found.items() if v != scope}, **dict.fromkeys(cards, scope)}


def scope_evidence(cfg: Config, scope: str, cards: Sequence[str]) -> str | None:
    """Return the scope's card lines with their old-code evidence (None: unknown or none)."""
    try:
        ids = [c for c, v in scope_versions(cfg, scope, cards).items() if v == scope]
        text = enqueue.card_text(cfg, " ".join(ids))[1] if ids else ""
    except (OSError, KeyError):  # no Version file, or a card id of no capability file
        text = ""
    return text or None


def marked_done(cfg: Config) -> dict[str, str]:
    """Return each ``VERSIONS.md`` line marked done mapped to what the file says did it."""
    path = cfg.version_file
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if _ROW.match(line) and cells[3:4] == ["done"]:
            found[cells[0]] = " ".join(cells[4:6])
    return found


def cards_done(cfg: Config) -> tuple[list[str], list[str], list[str]]:
    """Compare the done marks of ``VERSIONS.md`` with the ``cards_done`` rows of the ops ledger.

    Returns three lists of lines: done and proven by a merge, marked done without proof, proven
    by a merge but not marked done. A proof is a merge whose Verifier found every card line met.
    """
    path = cfg.state_dir / state.OPS_LEDGER
    rows = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    proof: dict[str, str] = {}
    for row in (json.loads(x) for x in rows if x):
        if row["action"] == "cards_done":
            where = f"{row['target']} {row['details']['commit'][:10]}"
            proof.update(dict.fromkeys(row["details"]["cards"], where))
    marked = marked_done(cfg)
    return (
        [f"{c}: {proof[c]}" for c in marked if c in proof],
        [f"{c}: the file says {said}" for c, said in marked.items() if c not in proof],
        [f"{c}: {where}" for c, where in proof.items() if c not in marked],
    )


def drift(cfg: Config) -> list[str]:
    """Return the cards whose text differs between a squad ``CARD.md`` and ``VERSIONS.md``."""
    path = cfg.version_file
    versions = {m[1]: m[2] for m in _ROW.finditer(path.read_text(encoding="utf-8"))}
    return [
        f"{c.id}: CARD.md and VERSIONS.md differ"
        for c in enqueue.cards(cfg).values()
        if c.id in versions and versions[c.id] != c.text
    ]


def _rewrite(path: Path, key: str, edits: dict[int, str]) -> bool:
    """Set cells of the table row whose first cell is ``key``; return True when the file changed."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    out = []
    for line in lines:
        cells = line.rstrip("\n").split("|")
        if len(cells) > max(edits) and cells[1].strip() == key:
            for col, value in edits.items():
                cells[col] = f" {value} "
            line = "|".join(cells) + ("\n" if line.endswith("\n") else "")  # noqa: PLW2901
        out.append(line)
    if out == lines:
        return False
    path.write_text("".join(out), encoding="utf-8")
    return True


def apply(cfg: Config, card: str, text: str, evidence: str = "") -> list[Path]:
    """Set the card's text (and old-code evidence) in every document row; return files changed.

    The squad card and ``VERSIONS.md`` hold the text in column 2; the capability table of the
    area (``archrag.md``...) holds it in column 4 and the evidence in column 6, so a rebuild
    of the cards from the tables writes the same text. Called only by vp-rnd's approval.
    """
    docs = cfg.cards_dir.parent
    changed = [
        p
        for p in (*cfg.cards_dir.glob("*/CARD.md"), cfg.version_file)
        if _rewrite(p, card, {2: text})
    ]
    table = docs / "capabilities" / f"{enqueue.CAPABILITY_FILES[card[0]]}.md"
    edits = {4: text, **({6: f"`{evidence}`"} if evidence else {})}
    if table.exists() and _rewrite(table, card[1:], edits):
        changed.append(table)
    return changed


def post(
    cfg: Config, task: str, *, sender: str, card: str, text: str, why: str, evidence: str = ""
) -> str:
    """Send the proposed text of ``card`` to the Planner (nothing is edited)."""
    if card not in enqueue.cards(cfg):
        msg = f"{card} is not a baseline card line"
        raise ValueError(msg)
    old = enqueue.cards(cfg)[card].text
    return moves.post(
        cfg, task, sender=sender, to="planner", kind="doc_review",
        text=f'{card}: {why} Proposed: "{text}"', card=card, new_text=text, old_text=old,
        evidence=evidence, cites=[int(n) for n in re.findall(r"\bL(\d+)\b", why)],
    )  # fmt: skip


def review(cfg: Config, move: moves.Move) -> str:
    """Planner: list every place that must change and pass the proposal to vp-rnd."""
    p = move["payload"]
    found = places(cfg, p["card"])
    if not found:
        return json.dumps({"approved": False, "reason": f"{p['card']} is in no document"})
    moves.post(
        cfg, move["task"], sender="planner", to="vp-rnd", kind="doc_review",
        text=f"{move['text']} Places to update: {'; '.join(found)}.",
        card=p["card"], new_text=p["new_text"], old_text=p["old_text"],
        evidence=p["evidence"], cites=p["cites"],
    )  # fmt: skip
    return json.dumps({"approved": True, "reason": ""})
