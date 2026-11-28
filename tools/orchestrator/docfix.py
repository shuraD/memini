"""A squad proposes a card fix; the Planner lists what must change; vp-rnd decides.

The card and spec files are the gold source: no tool edits them. ``post`` sends the proposal as
a ``doc_review`` move to the Planner. ``review`` (the Planner's handler) names every place that
carries the card (card files, capability table, queued tickets, specs, slice files) and passes the
proposal to vp-rnd, who applies it everywhere (the owner, if it is hard). ``drift`` finds cards
whose text differs between the squad card and ``VERSIONS.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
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
        text = enqueue.card_text(cfg, " ".join(ids), details=False)[1] if ids else ""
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


def cards_done(
    cfg: Config, needs: Mapping[str, Collection[str]] | None = None
) -> tuple[list[str], list[str], list[str]]:
    """Compare the done marks of ``VERSIONS.md`` with the ``cards_done`` rows of the ops ledger.

    Returns three lists of lines: done and proven by a merge, marked done without proof, proven
    by a merge but not marked done. A proof is a merge whose Verifier found every card line met.
    ``needs`` maps a card to every ticket that serves a part of it (``split.card_tickets``): such
    a card is proven only when all of them merged with it met.
    """
    path = cfg.state_dir / state.OPS_LEDGER
    rows = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    proof: dict[str, str] = {}
    merged: dict[str, set[str]] = {}
    for row in (json.loads(x) for x in rows if x):
        if row["action"] == "cards_done":
            where = f"{row['target']} {row['details']['commit'][:10]}"
            proof.update(dict.fromkeys(row["details"]["cards"], where))
            for c in row["details"]["cards"]:
                merged.setdefault(c, set()).add(row["target"])
    needs = needs or {}
    proof = {c: w for c, w in proof.items() if set(needs.get(c, ())) <= merged[c]}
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


def _column(header: Sequence[str], name: str) -> int | None:
    """Return the index of the header cell that starts with ``name`` (any case), else None."""
    return next(
        (i for i, h in enumerate(header) if h.strip().lower().startswith(name.lower())), None
    )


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


def _table_edits(
    cfg: Config, table: Path, text: str, evidence: str, details: str = ""
) -> dict[int, str]:
    """Return the cell edits (split index -> value) of a capability table, found by header name.

    The header is the row whose first cell is ``#``; its cell names ``cfg.card_column`` and
    ``cfg.evidence_column`` give the columns, so each area file may order its columns freely.
    A table with no header row uses ``card_column_index`` and ``evidence_column_index``.
    """
    for line in table.read_text(encoding="utf-8").splitlines():
        header = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and header[0] == "#":
            wanted = {
                cfg.card_column: text,
                **({cfg.evidence_column: f"`{evidence}`"} if evidence else {}),
                **({cfg.details_column: details} if details else {}),
            }
            edits = {}
            for name, value in wanted.items():
                if (col := _column(header, name)) is None:
                    msg = f"{table} has no column named {name!r}"
                    raise ValueError(msg)
                edits[col + 1] = value  # a split row has an empty cell before the first bar
            return edits
    return {  # no header row: the configured positions
        cfg.card_column_index: text,
        **({cfg.evidence_column_index: f"`{evidence}`"} if evidence else {}),
        **({cfg.details_column_index: details} if details else {}),
    }


def apply(cfg: Config, card: str, text: str, evidence: str = "", details: str = "") -> list[Path]:
    """Set the card's text (and old-code evidence) in every document row; return files changed.

    The squad card and ``VERSIONS.md`` hold the text in column 2; the capability table of the
    area (``archrag.md``...) holds it in its ``capability`` column and the evidence in its
    ``evidence`` column (found by header name, ``card_column`` / ``evidence_column`` in the
    config), so a rebuild of the cards from the tables writes the same text. Called only by
    vp-rnd's approval.
    """
    docs = cfg.cards_dir.parent
    changed = [
        p
        for p in (*cfg.cards_dir.glob("*/CARD.md"), cfg.version_file)
        if _rewrite(p, card, {2: text})
    ]
    table = docs / "capabilities" / f"{enqueue.CAPABILITY_FILES[card[0]]}.md"
    if table.exists() and _rewrite(
        table, card[1:], _table_edits(cfg, table, text, evidence, details)
    ):
        changed.append(table)
    return changed


def post(
    cfg: Config,
    task: str,
    *,
    sender: str,
    card: str,
    text: str,
    why: str,
    evidence: str = "",
    details: str = "",
) -> str:
    """Send the proposed text of ``card`` (and its ``details`` cell) to the Planner (no edit)."""
    if card not in enqueue.cards(cfg):
        msg = f"{card} is not a baseline card line"
        raise ValueError(msg)
    old = enqueue.cards(cfg)[card].text
    return moves.post(
        cfg, task, sender=sender, to="planner", kind="doc_review",
        text=f'{card}: {why} Proposed: "{text}"', card=card, new_text=text, old_text=old,
        evidence=evidence, details=details,
        cites=[int(n) for n in re.findall(r"\bL(\d+)\b", why)],
    )  # fmt: skip


def apply_logged(cfg: Config, move: moves.Move) -> str:
    """Apply the move's card fix to every document, log ``doc_fixed``, check the drift.

    Shared by vp-rnd's approval and the owner's fast path. Returns the review answer JSON;
    a difference left between the documents goes to the owner inbox and is not approved.
    """
    p = move["payload"]
    changed = apply(cfg, p["card"], p["new_text"], p["evidence"], str(p.get("details", "")))
    state.ops_log(
        cfg,
        move["task"],
        "doc_fixed",
        f"{p['card']}: {p['new_text']}",
        files=[str(c) for c in changed],
    )
    left = drift(cfg)
    if left:
        state.inbox_append(cfg, move["task"], "card fix left a difference", 2, "; ".join(left))
    return json.dumps({"approved": not left, "reason": "; ".join(left)})


def _sums(folder: Path, names: Sequence[str]) -> None:
    lines = [f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}" for n in names]
    (folder / "SHA256SUMS").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _would_change(cfg: Config, card: str) -> list[Path]:
    """Return the files :func:`apply` would write for ``card`` (a dry run on copies)."""
    docs = cfg.cards_dir.parent
    table = docs / "capabilities" / f"{enqueue.CAPABILITY_FILES[card[0]]}.md"
    return [
        p
        for p in (*cfg.cards_dir.glob("*/CARD.md"), cfg.version_file, table)
        if p.exists()
        and re.search(
            rf"^\|\s*{re.escape(card if p != table else card[1:])}\s*\|",
            p.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    ]


def apply_owner(cfg: Config, move: moves.Move) -> str:
    """Apply the owner's card fix at once, with before/after copies of the files it changes.

    Copies of every file that holds the card go to ``doc_fix_history/<card>-<UTC>/before``
    before anything is written; the files that changed go to ``.../after``; both folders get a
    ``SHA256SUMS``. Then the shared apply, log and drift check run.
    """
    p = move["payload"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = cfg.doc_fix_history / f"{p['card']}-{stamp}"
    before, after = root / "before", root / "after"
    before.mkdir(parents=True)
    after.mkdir()
    named = {f"{i}-{f.name}": f for i, f in enumerate(_would_change(cfg, p["card"]))}
    for name, src in named.items():
        shutil.copy2(src, before / name)
    (root / "PATHS.txt").write_text(
        "".join(f"{n}\t{f}\n" for n, f in named.items()), encoding="utf-8"
    )
    _sums(before, list(named))
    answer = apply_logged(cfg, move)
    for name, src in named.items():
        shutil.copy2(src, after / name)
    _sums(after, list(named))
    return answer


def review(cfg: Config, move: moves.Move) -> str:
    """Planner: list every place that must change; vp-rnd decides (the owner's fix is applied)."""
    p = move["payload"]
    found = places(cfg, p["card"])
    if not found:
        return json.dumps({"approved": False, "reason": f"{p['card']} is in no document"})
    if cfg.owner_role and move["from"] == cfg.owner_role:
        state.ops_log(cfg, move["task"], "doc_fix_owner", f"{p['card']}: places {'; '.join(found)}")
        return apply_owner(cfg, move)
    moves.post(
        cfg, move["task"], sender="planner", to="vp-rnd", kind="doc_review",
        text=f"{move['text']} Places to update: {'; '.join(found)}.",
        card=p["card"], new_text=p["new_text"], old_text=p["old_text"],
        evidence=p["evidence"], details=p.get("details", ""), cites=p["cites"],
    )  # fmt: skip
    return json.dumps({"approved": True, "reason": ""})
