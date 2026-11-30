"""The ready gate and ``enqueue``: the only way to add a ticket (FLOW-HARD.md D1, D4).

A ticket is one line of a stage queue: ``<id> <module> <deps|-> <sources,...> '<task text>'``.
``problems`` refuses a ticket (no model call) when its line does not parse, its text holds a deny
word, an IP, a host or a home path, a card ID does not exist, is not baseline or belongs to
another area than the target file, a named input does not exist on ``main``, a graph name has no
role in ``names:`` of ``config/graph_schema.yaml`` (the missing roles go to DevOps' inbox), or the
dependencies are not acyclic, or the text lacks its ``Context:``, ``Acceptance:`` or ``Done:``
part (every ticket carries all three), or it names card lines without a
``Top caller: <dotted.module>:<function>`` part (FLOW-HYBRID.md: a card is built as a working path
from a named top caller). ``enqueue`` writes the text from the cards and queues it.
"""

from __future__ import annotations

import ast
import re
import shlex
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tools.orchestrator import agent_inbox, engine, gates, gitops, schedule, stages, state
from tools.orchestrator.config import Config, squad_queue

_FIELDS = 5
_TYPED = "src/memini/infra/graph/schema.py"  # the typed Graph<Group> name classes
_CARD = re.compile(r"\b([AIQT])(\d{1,3})\b(?:\s+to\s+\1(\d{1,3})\b)?")
_ROW = re.compile(r"^\|\s*([AIQT]\d+)\s*\|\s*(.+?)\s*\|\s*(done|not done)\s*\|", re.MULTILINE)
_PATH = re.compile(r"(?<![\w/.-])((?:src|tests|config|deploy|tools)/[\w./-]+\.\w+)")
_ENV = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_TICK = re.compile(r"`([A-Za-z_][\w.]*)(?:\(\))?`")
# citations of the OLD code base (the card evidence added by card_lines, a skeleton row's
# "PORT <old path>"): they name files of the reference repo, not inputs on main (B-orchestrator-019)
# one nesting level: evidence such as "main:L486-489 (PROD_HOSTS L75); other.py:L9" (B-019)
_OLD_CITE = re.compile(r"\(old code: (?:[^()]|\([^()]*\))*\)|\bPORT\s+\S+")
_CYPHER = re.compile(r"[(\[]\w*:`?([A-Za-z_]\w*)")
_PARTS = ("Context", "Acceptance", "Done")
_HOST = "host name: "  # the prefix of gates.text_problems' host finding
TOP_CALLER = "Top caller"  # the optional part ``Top caller: <dotted.module>:<function>``
SKELETON = "Skeleton"  # the part ``Skeleton: <scope>`` of the one ticket that creates the stubs
SQUAD = "Squad"  # the part ``Squad: <role>`` of a ticket the approved split queues
_LABELS = (
    rf"Context|Acceptance|Done|{TOP_CALLER}|{SKELETON}|{SQUAD}|{schedule.ORDER}|Owner words"
    r"|Existing tests that pin this"
    r"|Consumers of \S+"
)
CAPABILITY_FILES = {"A": "archrag", "I": "ingestion", "Q": "query", "T": "tools"}


@dataclass(frozen=True)
class Ticket:
    """One parsed ticket line."""

    id: str
    module: str
    deps: tuple[str, ...]
    sources: str
    text: str


@dataclass(frozen=True)
class Card:
    """One baseline line of a card file, and the squad folder it belongs to."""

    id: str
    text: str
    squad: str
    done: bool = False  # the card file marks the line done: no ticket serves it any more


def part(text: str, label: str) -> str:
    """Return the text of a ticket's ``<label>:`` part (up to the next labelled part), or ``""``."""
    found = re.search(
        rf"(?<![\w-]){label}:\s*(.*?)\s*(?=(?<![\w-])(?:{_LABELS}):|$)", text, re.DOTALL
    )
    return found[1].strip().rstrip(".").strip() if found else ""


def acceptance_items(text: str) -> list[str]:
    """Return the items of a ticket's ``Acceptance:`` part, split on ``;``."""
    return [i.strip() for i in part(text, "Acceptance").split(";") if i.strip()]


def parse(line: str) -> Ticket:
    """Parse a stage-queue line the way the stage reader does; raise ``ValueError`` if it fails."""
    try:
        parts = shlex.split(line)
    except ValueError as exc:
        msg = f"the line does not parse with shell quoting: {exc}"
        raise ValueError(msg) from exc
    if len(parts) < _FIELDS:
        msg = "expected '<id> <module> <deps|-> <sources> <task text>'"
        raise ValueError(msg)
    deps = () if parts[2] == "-" else tuple(d for d in parts[2].split(",") if d)
    return Ticket(parts[0], parts[1], deps, parts[3], " ".join(parts[4:]))


def card_ids(text: str, known: Collection[str] | None = None) -> list[str]:
    """Return the card IDs a text names; ``A24 to A38`` is every known line between them."""
    out: list[str] = []
    for m in _CARD.finditer(text):
        first, last = int(m[2]), int(m[3] or m[2])
        ids = [f"{m[1]}{n}" for n in range(first, last + 1)]
        out += [i for i in ids if known is None or i in known or i in (ids[0], ids[-1])]
    return list(dict.fromkeys(out))


def cards(cfg: Config) -> dict[str, Card]:
    """Return the baseline lines of the Version (``cfg.version_file``, section ``## baseline``).

    Owner 2026-11-29: the Version is the only requirement list; the squad card files are
    retired. A line's squad folder is its owner's: the Version's counts table names each owner's
    folder (``| dev1 llm-tools | ...``); the done flag is the status cell.
    """
    if not cfg.version_file.is_file():
        return {}  # no Version file: no lines (as a missing card folder was)
    body = cfg.version_file.read_text(encoding="utf-8")
    folders = dict(re.findall(r"^\|\s*(\w+)\s+([\w-]+)\s*\|", body, re.MULTILINE))
    section: list[str] = []
    for chunk in re.split(r"^## ", body, flags=re.MULTILINE):
        if chunk.partition("\n")[0].strip() == "baseline":
            section = chunk.splitlines()
    found: dict[str, Card] = {}
    header: list[str] = []
    for row in section:
        if not row.lstrip().startswith("|"):
            continue
        cells = table_cells(row)
        if cells[0].lower() == "line":
            header = [h.lower() for h in cells]
        elif header and re.fullmatch(r"[AIQT]\d+", cells[0]):
            cell = dict(zip(header, cells, strict=False))
            owner = cell.get("squad", "")
            found[cells[0]] = Card(
                cells[0],
                cell["capability"],
                folders.get(owner, owner),
                cell.get("status") == "done",
            )
    return found


def card_text(cfg: Config, ticket_text: str, *, details: bool = True) -> tuple[list[str], str]:
    """Return the ticket's card ids and the one text every agent reads for them.

    The spec QA, the QA, the coder, the audit and the Verifier all get this exact text: per
    card, ``<id>: <card line> (old code: <evidence>)``, then (``details``) every other cell of
    its Version row (how it works, version, graph reads and writes...) on its own indented line.
    Owner 2026-11-27: the requirement is the Version; the old code, when there is one, is
    reference only (B-orchestrator-051: the spec writer saw the headline only and dropped the
    details).
    """
    known = cards(cfg)
    ids = [i for i in card_ids(ticket_text, known) if i in known]
    lines = []
    for i in ids:
        lines.append(f"{i}: {known[i].text} (old code: {evidence(cfg, i)})")
        if details:
            lines += [f"    {h}: {v}" for h, v in capability_row(cfg, i).items()]
    return ids, "\n".join(lines)


_BAR = re.compile(r"(?<!\\)\|")  # a column bar; ``\|`` inside a cell is text


def table_cells(row: str) -> list[str]:
    r"""Return the stripped cells of a markdown table row; an escaped ``\|`` stays in its cell."""
    return [c.strip().replace("\\|", "|") for c in _BAR.split(row.strip().strip("|"))]


def cite_old_paths(cfg: Config, text: str) -> str:
    """Return ``text`` with each bare path that exists only in the old code written as a citation.

    The planner kept naming the old code's files bare (``src/query/archrag_query_engine.py``),
    so the ready gate refused 13 re-cuts for a missing input even after a retry (B-orchestrator-
    060). The pipeline now writes them as ``(old code: <path>)`` before the gate reads the text;
    the gate's rule (a ticket may not ask to change a file main lacks) stays as it was.
    """
    old = cfg.skeleton.old_code
    if old is None:
        return text
    cited = {m.span() for m in _OLD_CITE.finditer(text)}

    def inside(pos: int) -> bool:
        return any(a <= pos < b for a, b in cited)

    out, last = [], 0
    for m in _PATH.finditer(text):
        p = m.group(0)
        if inside(m.start()) or _on_main(cfg, p, path=True) or not (old / p).is_file():
            continue
        out += [text[last : m.start()], f"(old code: {p})"]
        last = m.end()
    return "".join(out) + text[last:]


def version_text(cfg: Config, ticket_text: str) -> str:
    """Return the Version text of a ticket's card lines: each line and its cells, no evidence."""
    known = cards(cfg)
    ids = [i for i in card_ids(ticket_text, known) if i in known]
    return "\n".join(" ".join([known[i].text, *capability_row(cfg, i).values()]) for i in ids)


def capability_row(cfg: Config, card_id: str) -> dict[str, str]:
    """Return the card's Version row as {column header: cell}, without its id, text and evidence.

    The columns are read by the file's own header row, so each capability file orders them
    freely; ``{}`` when the file or the row is missing.
    """
    name = CAPABILITY_FILES.get(card_id[:1], "")
    path = cfg.cards_dir.parent / "capabilities" / f"{name}.md"
    if not name or not path.is_file():
        return {}
    header: list[str] = []
    for row in path.read_text(encoding="utf-8").splitlines():
        if not row.lstrip().startswith("|"):
            continue
        cells = [c.replace("`", "") for c in table_cells(row)]
        if cells[0] == "#":
            header = [h.lower() for h in cells]
        elif header and cells[0] == card_id[1:]:
            skip = ("#", cfg.card_column, cfg.evidence_column)
            return {
                h: " ".join(c.split())
                for h, c in zip(header, cells, strict=False)
                if c and not any(h.startswith(k) for k in skip)
            }
    return {}


# an abbreviation of the capability file's evidence column: "- `E` = `src/x.py` (...)"
_ABBREVIATION = re.compile(r"^- `([^`\s]+)` = `([^`\s]+)`", re.MULTILINE)


def _written_out(text: str, abbreviations: Mapping[str, str]) -> str:
    """Return evidence with each abbreviation (``E:query``, ``P/x.txt``) written out."""
    for short, full in abbreviations.items():
        if short.endswith("/"):
            text = re.sub(rf"(?<![\w/.]){re.escape(short)}", full, text)
        else:
            text = re.sub(rf"(?<![\w/.:]){re.escape(short)}:(?=[A-Za-z_])", f"{full}:", text)
    return text


def evidence(cfg: Config, card_id: str) -> str:
    """Return the old code's ``file:line`` evidence of a card, from ``capabilities/<area>.md``.

    The abbreviations the file lists (a line ``- `<short>` = `<file>```) are written out.
    """
    name = CAPABILITY_FILES[card_id[0]]
    path = cfg.cards_dir.parent / "capabilities" / f"{name}.md"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    abbreviations = dict(_ABBREVIATION.findall(text))
    column = cfg.evidence_column_index - 1  # no header row: the configured position
    for row in text.splitlines():
        cells = table_cells(row)
        if row.lstrip().startswith("|") and cells[0] == "#":  # the header names the column
            column = next(
                (i for i, h in enumerate(cells) if h.lower().startswith(cfg.evidence_column)),
                column,
            )
        elif len(cells) > column and cells[0] == card_id[1:]:
            return _written_out(cells[column].replace("`", ""), abbreviations)
    return ""


def _on_main(cfg: Config, name: str, *, path: bool) -> bool:
    """Return True when a file (or a word) exists on ``main``."""
    if path:
        return bool(gitops.git(cfg.repo, "ls-tree", "main", "--", name, check=False).stdout.strip())
    found = gitops.git(
        cfg.repo,
        "grep",
        "-q",
        "-w",
        "-e",
        name,
        "main",
        "--",
        "src",
        "config",
        "deploy",
        check=False,
    )
    return found.returncode == 0


def _schema(cfg: Config) -> dict[str, Any]:
    text = gitops.out(cfg.repo, "show", "main:config/graph_schema.yaml")
    data = yaml.safe_load(text) or {}
    return data if isinstance(data, dict) else {}


def _typed_fields(cfg: Config) -> dict[str, set[str]]:
    """Return the fields of the typed ``Graph<Group>`` classes on main, by group name."""
    tree = ast.parse(gitops.out(cfg.repo, "show", f"main:{_TYPED}"))
    return {
        node.name.removeprefix("Graph").lower(): {
            s.target.id
            for s in node.body
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
        }
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name.startswith("Graph")
    }


def _names_problems(cfg: Config, ticket: Ticket, needs: Sequence[str]) -> list[str]:
    """Return graph names a ticket needs with no role in ``names:`` or no typed field (D4).

    The ticket that edits the typed classes adds the fields, so it skips the typed-field check.
    """
    text = _OLD_CITE.sub(" ", ticket.text)  # the old code's evidence is no Cypher (B-019)
    names = {g: dict(r or {}) for g, r in (_schema(cfg).get("names") or {}).items()}
    by_name = {str(v): (g, k) for g, r in names.items() for k, v in r.items()}
    named = set(_CYPHER.findall(text)) | set(needs)  # (:Label) and [:TYPE]; prose is not scanned
    out = [
        f"graph name {n} has no role in names: of config/graph_schema.yaml"
        for n in sorted(n for n in named if n not in by_name)
    ]
    wanted = {by_name[n] for n in named if n in by_name}
    for t in _TICK.findall(text):
        group, _, role = t.removeprefix("names.").partition(".")
        if t.startswith("names.") and role in names.get(group, {}):
            wanted.add((group, role))
    if ticket.module == _TYPED:
        return out
    typed = _typed_fields(cfg)
    out += [
        f"role {g}.{k} is in names: but has no field in {_TYPED}"
        for g, k in sorted(wanted)
        if k not in typed.get(g, set())
    ]
    return out


def inputs_problems(cfg: Config, ticket: Ticket) -> list[str]:
    """Return the named inputs that do not exist on ``main`` (D4)."""
    out: list[str] = []
    text = _OLD_CITE.sub(" ", ticket.text)
    # a name the ticket's own Version lines require is not invented (owner 2026-11-28: "one
    # source of true"); a name only the old code shows is still refused
    version = version_text(cfg, ticket.text)
    tests = tuple(cfg.qa_allow)  # the spec stage writes the ticket's tests later (B-060)
    for p in dict.fromkeys(_PATH.findall(text)):
        if p.startswith(tests):
            continue
        if p != ticket.module and p not in version and not _on_main(cfg, p, path=True):
            out.append(f"file {p} does not exist on main")
    for v in dict.fromkeys(_ENV.findall(text)):
        if v not in version and not _on_main(cfg, v, path=False):
            out.append(f"environment variable {v} does not exist on main")
    for t in dict.fromkeys(_TICK.findall(text)):
        if t.startswith("names."):
            group, _, role = t.removeprefix("names.").partition(".")
            if role not in ((_schema(cfg).get("names") or {}).get(group) or {}):
                out.append(f"{t} is not a role in names:")
        elif not _on_main(cfg, t.rsplit(".", 1)[-1], path=False) and t not in ticket.module:
            out.append(f"{t} does not exist on main")
    return out


def _cycle(tickets: Sequence[Ticket]) -> list[str]:
    """Return the ticket ids on a dependency cycle (explicit deps plus same-file order).

    The same-file order is the approved split's ``Order:`` label, as slicing validated it, never
    the place in the queue file: a re-cut ticket appended at the end "depended" on every later
    ticket of its file and closed loops through the E2E tickets (B-orchestrator-060). A ticket
    with no label (a fix ticket) has only its explicit dependencies.
    """
    edges: dict[str, set[str]] = {t.id: set(t.deps) for t in tickets}
    last: dict[str, str] = {}
    labelled = [t for t in tickets if schedule.order_key(t.text)]
    for t in sorted(labelled, key=lambda t: schedule.order_key(t.text)):
        if t.module in last:
            edges[t.id].add(last[t.module])
        last[t.module] = t.id
    state_of: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str]:
        state_of[node] = 1
        stack.append(node)
        for nxt in sorted(edges.get(node, ())):
            if state_of.get(nxt) == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if nxt not in state_of and nxt in edges and (found := visit(nxt)):
                return found
        stack.pop()
        state_of[node] = 2
        return []

    for t in tickets:
        if t.id not in state_of and (found := visit(t.id)):
            return found
    return []


def workers(tickets: Sequence[Ticket]) -> int:
    """Return how many tickets can run at once: the widest level of the dependency graph."""
    level: dict[str, int] = {}
    last: dict[str, str] = {}
    for t in tickets:
        deps = {*t.deps, *([last[t.module]] if t.module in last else [])}
        level[t.id] = 1 + max((level[d] for d in deps if d in level), default=0)
        last[t.module] = t.id
    return max((list(level.values()).count(n) for n in set(level.values())), default=0)


def problems(
    cfg: Config, ticket: Ticket, earlier: Sequence[Ticket] = (), needs: Sequence[str] = ()
) -> list[str]:
    """Return every reason the ready gate refuses ``ticket`` (empty: it is ready)."""
    deny = [p for p in cfg.deny_patterns if p != r"\bpytest\b"]
    found = gates.text_problems(ticket.text, deny)
    top = (part(ticket.text, TOP_CALLER).split() or [""])[0].rstrip(".,;")  # "x:y." is x:y
    if top:  # a module path such as x.app is no host: hosts are looked for outside this value
        rest = re.sub(rf"({TOP_CALLER}:\s*){re.escape(top)}", r"\1", ticket.text, count=1)
        found = [p for p in found if not p.startswith(_HOST)]
        found += [p for p in gates.text_problems(rest, ()) if p.startswith(_HOST)]
    out = [f"text: {p}" for p in found]
    known = cards(cfg)
    ids = card_ids(ticket.text, known)
    squads_text: dict[str, str] = {}
    for cid in ids:
        card = known.get(cid)
        if card is None:
            out.append(f"card {cid} does not exist or is not a baseline line")
            continue
        spec = cfg.cards_dir / card.squad / "SPEC.md"
        squads_text.setdefault(
            card.squad, spec.read_text(encoding="utf-8") if spec.exists() else ""
        )
        # a ticket with a top caller is one path through every layer: it may cross squads
        if not top and ticket.module not in squads_text[card.squad]:
            out.append(
                f"card {cid} belongs to {card.squad}, whose spec does not list {ticket.module}"
            )
    out += [
        f"the ticket has no {label}: part (it needs Context:, Acceptance: and Done:)"
        for label in _PARTS
        if not part(ticket.text, label)
    ]
    squad = (part(ticket.text, SQUAD).split() or [""])[0].rstrip(".,;:")  # the role (B-060)
    if squad and squad_queue(cfg, squad) is None:
        out.append(f"{SQUAD}: {squad} is not a role with a coding queue")
    whole = part(ticket.text, TOP_CALLER).strip()  # the whole value, named in the refusal
    many = (
        len(
            gates.TOP_CALLER.pattern
            and [w for w in whole.replace(",", " ").split() if gates.TOP_CALLER.fullmatch(w)]
        )
        > 1
    )
    if top and (not gates.TOP_CALLER.fullmatch(top) or many):  # exactly one top caller
        out.append(f"{TOP_CALLER}: {whole} is not <dotted.module>:<function>")
    elif not top and any(c in known for c in ids):
        out.append(
            f"the ticket names card lines but has no {TOP_CALLER}: part "
            "(<dotted.module>:<function>)"
        )
    out += _split_row_problems(cfg, ticket, known)
    out += inputs_problems(cfg, ticket)
    out += _names_problems(cfg, ticket, needs)
    cycle = _cycle([*earlier, ticket])
    if cycle:
        out.append("dependencies are not acyclic: " + " -> ".join(cycle))
    return out


def _split_row_problems(cfg: Config, ticket: Ticket, known: Mapping[str, Card]) -> list[str]:
    """Return what a ticket drops of its approved split row (B-orchestrator-065)."""
    from tools.orchestrator import split  # noqa: PLC0415  (split imports enqueue)

    row = split.ticket_row(cfg, ticket.id)
    if row is None:
        return []  # a ticket of no split row (a fix ticket) is not checked
    cards, functions = row
    named = card_ids(ticket.text, known)
    out = []
    if lost := [c for c in cards if c not in named]:
        out.append("the ticket drops card lines of its split row: " + ", ".join(lost))
    if lost := [f for f in functions if f not in ticket.text]:
        out.append("the ticket drops functions of its split row: " + ", ".join(lost))
    return out


def tell_devops(cfg: Config, ticket: Ticket, found: Sequence[str]) -> None:
    """Post the missing graph-name roles of a refused ticket to DevOps' inbox."""
    roles = [p for p in found if "has no role in names:" in p]
    if roles:
        agent_inbox.notify(cfg, "devops", f"{ticket.id} needs roles in names:: " + "; ".join(roles))


def _top_part(top_caller: str) -> str:
    """Return the ``Top caller:`` part of a ticket text (``""`` without a top caller)."""
    return f" {TOP_CALLER}: {top_caller.strip()}." if top_caller.strip() else ""


def card_lines(cfg: Config, ids: Sequence[str]) -> str:
    """Return the card lines of ``ids`` with the old code's evidence, as a ticket names them."""
    known = cards(cfg)
    lines = []
    for cid in ids:
        card = known.get(cid)
        if card is None:
            msg = f"card {cid} does not exist or is not a baseline line"
            raise ValueError(msg)
        ev = evidence(cfg, cid)
        lines.append(f"{cid}: {card.text}" + (f" (old code: {ev})" if ev else ""))
    return " ".join(lines)


def ticket_text(cfg: Config, ids: Sequence[str], top_caller: str = "") -> str:
    """Write a ticket's text from its cards, with the old code's evidence (ticket_cards.txt)."""
    text = engine.render(cfg, "ticket_cards", cards=card_lines(cfg, ids))
    return text.strip() + _top_part(top_caller)


def read_tickets(path: Path) -> list[Ticket]:
    """Return the tickets of a stage queue file, in order."""
    if not path.exists():
        return []
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [parse(x) for x in lines if not x.lstrip().startswith("#")]


def consumers(cfg: Config, name: str) -> list[str]:
    """Return the files of ``src`` and ``tests`` on main that use ``name`` (D3)."""
    found = gitops.git(
        cfg.repo, "grep", "-l", "-w", "-e", name, "main", "--", "src", "tests", check=False
    )
    return sorted(line.removeprefix("main:") for line in found.stdout.splitlines() if line)


def fix_text(
    cfg: Config,
    change: str,
    remove_names: Sequence[str],
    renames: Sequence[str],
    owner_words: str,
    *,
    touches: Sequence[str] = (),
    pinned: Sequence[str] = (),
    context: str = "",
    acceptance: Sequence[str] = (),
    done: str = "",
    top_caller: str = "",
) -> str:
    """Write a structured fix ticket's text and append its consumer list (D3).

    ``context`` (what failed: failing test ids, error text, file), ``acceptance`` (one item per
    entry) and ``done`` (the observable end state) become the ``Context:``, ``Acceptance:`` and
    ``Done:`` parts; the ready gate refuses a ticket without all three. ``top_caller`` becomes
    the ``Top caller:`` part, which a fix that names card lines needs too.

    ``touches`` are names the change adds to or extends and ``pinned`` are test files already
    known to pin it: every existing test that mentions a touched name, or a removed or renamed
    one, is listed as "Existing tests that pin this", and the slice may update exactly those.

    ``renames`` are ``old=new``. The owner's words must carry a date; without them there is no
    ticket. Every removed or renamed name is searched in ``src`` and ``tests`` on main.
    """
    if not re.search(r"\d{4}-\d{2}-\d{2}", owner_words):
        msg = "owner-words must quote the owner and give the date (YYYY-MM-DD)"
        raise ValueError(msg)
    bad = [r for r in renames if r.count("=") != 1 or not all(r.split("="))]
    if bad:
        msg = f"rename must be old=new: {', '.join(bad)}"
        raise ValueError(msg)
    parts = [f"Context: {context.strip().rstrip('.')}."] if context.strip() else []
    parts += [change.strip().rstrip(".") + ".", f'Owner words: "{owner_words.strip()}".']
    if remove_names:
        parts.append("Remove: " + ", ".join(remove_names) + ".")
    if renames:
        parts.append("Rename: " + ", ".join(r.replace("=", " -> ") for r in renames) + ".")
    names = [*remove_names, *(r.split("=")[0] for r in renames)]
    tests = set(pinned)
    for name in names:
        files = consumers(cfg, name)
        parts.append(f"Consumers of {name}: " + (", ".join(files) if files else "none") + ".")
        tests |= {f for f in files if f.startswith("tests/")}
    for name in touches:
        tests |= {f for f in consumers(cfg, name) if f.startswith("tests/")}
    if tests:
        parts.append("Existing tests that pin this: " + ", ".join(sorted(tests)) + ".")
    items = "; ".join(i.strip().rstrip(".").replace(";", ",") for i in acceptance if i.strip())
    if items:
        parts.append(f"Acceptance: {items}.")
    if done.strip():
        parts.append(f"Done: {done.strip().rstrip('.')}.")
    return " ".join(parts) + _top_part(top_caller)


_PINNED = re.compile(r"Existing tests that pin this: ([^.]*\.py(?:, [^.]*\.py)*)\.")


def pinned_tests(text: str) -> list[str]:
    """Return the existing test files a ticket's text lists as pinning its change."""
    found = _PINNED.search(text)
    return found[1].split(", ") if found else []


def enqueue(
    cfg: Config,
    *,
    task_id: str,
    module: str,
    card_list: Sequence[str] = (),
    deps: Sequence[str] = (),
    sources: Sequence[str] = (),
    needs: Sequence[str] = (),
    text: str = "",
    top_caller: str = "",
    dry: bool = False,
) -> tuple[Ticket, list[str]]:
    """Build the ticket (from its cards and ``top_caller``, or the fix ``text``), gate, queue it.

    ``dry``: gate only, queue nothing (a caller checks a whole batch before queuing any of it).
    """
    queue = cfg.stages[0].queue
    earlier = read_tickets(queue)
    if stages.is_withdrawn(cfg, task_id):
        return Ticket(task_id, module, tuple(deps), "", ""), [
            f"{task_id} is withdrawn; withdrawn is final, use a new task id"
        ]
    if any(t.id == task_id for t in earlier):
        return Ticket(task_id, module, tuple(deps), "", ""), [f"{task_id} is already queued"]
    body = text or ticket_text(cfg, card_list, top_caller)
    ticket = Ticket(task_id, module, tuple(deps), ",".join(sources), body)
    found = problems(cfg, ticket, earlier, needs)
    if found:
        tell_devops(cfg, ticket, found)
        state.ops_log(cfg, task_id, "enqueue_refused", "; ".join(found)[:300])
        return ticket, found
    if dry:
        return ticket, []
    line = " ".join(
        shlex.quote(x)
        for x in (ticket.id, module, ",".join(deps) or "-", ticket.sources or "-", ticket.text)
    )
    with state.locked(cfg.state_dir / "locks" / f"queue-{queue.name}.lock"):
        queue.parent.mkdir(parents=True, exist_ok=True)
        with queue.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    origin = f"cards {','.join(card_list)}" if card_list else "a structured fix"
    state.ops_log(cfg, task_id, "enqueue", f"ticket from {origin}", module=module)
    return ticket, []
