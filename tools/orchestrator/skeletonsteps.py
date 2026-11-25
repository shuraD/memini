"""The steps around the skeleton draft: what each runs, what it checks, what the draft is told.

A step is ``[skeleton.step.<name>]`` (its name is its command): the one document it writes, its
prompt (none: a machine step, ``MACHINE``), and the machine check of its document (``CHECKS``).
``[skeleton] steps`` orders the steps the stage runs after the draft; with none configured one
run writes every document, following the ``single_run_rules`` prompts. ``[skeleton] pre_steps``
run before the draft (``pending``): the draft never writes their documents.

Every document a model run writes records the fingerprint of the prompt files it was written
from in a first-line comment (``stamp``). A document whose recorded fingerprint differs from the
current one was written from an older prompt: its step drafts it again from nothing.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from tools.orchestrator import (
    engine,
    flowmerge,
    inventory,
    layout,
    reviewdocs,
    schemadesign,
    schemausage,
    skeleton,
)
from tools.orchestrator.config import Config

LATER_STEPS = "rules_later_steps"  # what the skeleton run is told when later steps write the rest
SKELETON = "skeleton"  # the skeleton draft's own step name (and its document kind)
FLOW = "flow"  # the check of the flow-merge document, which the skeleton follows
_STAMP = re.compile(r"\A<!-- prompt-fingerprint: ([^>]*?) -->\n?")

# a document's check: (config, scope, the document, the skeleton rows, the known card ids)
Check = Callable[[Config, str, Path, Sequence[skeleton.Row], set[str]], list[str]]


def _census(cfg: Config, scope: str, cards: Sequence[str]) -> None:
    schemausage.take(cfg, scope, os.environ, cards)


def _schema(
    cfg: Config, scope: str, doc: Path, rows: Sequence[skeleton.Row], known: set[str]
) -> list[str]:
    del doc  # the census names it
    return schemausage.problems(cfg, scope, rows, known)


def _design(
    cfg: Config, scope: str, doc: Path, rows: Sequence[skeleton.Row], known: set[str]
) -> list[str]:
    del known
    found = schemadesign.problems(
        doc, rows, flow_document(cfg, scope), gateway=cfg.skeleton.store_gateway
    )
    if not doc.is_file() or not schemadesign.is_design(doc):
        return found
    found += schemadesign.modeling_problems(doc)
    inv = inventory.load(cfg)
    if inv is not None:
        found += schemadesign.citation_problems(inv, doc)
    notices: dict[str, list[tuple[str, str]]] = {}
    plans, why = inventory.explain(
        cfg, os.environ, [q.text for q in schemadesign.queries(doc)], notices
    )
    store = next((s for s in cfg.inventory.stores if s.explain), None)
    if store is not None and store.require_plan and why and os.environ.get(store.uri_env):
        found.append(f"the store could not be reached to plan the queries: {why}")
    if store is not None and plans:
        found += schemadesign.plan_problems(
            doc,
            plans,
            store.scan_operators,
            store.product_operators,
            inventory.live_indexes(cfg, os.environ),
            notices=notices,
            deprecated=store.deprecated,
            index_missing=store.index_missing,
        )
    return found


def _design_notes(cfg: Config, scope: str, doc: Path) -> list[str]:
    """Return why the store's query plans were not checked (nothing: they were)."""
    del scope
    if not schemadesign.is_design(doc):
        return []
    _, why = inventory.explain(cfg, os.environ, [])
    live = inventory.live_indexes(cfg, os.environ)
    return ([why] if why else []) + (
        schemadesign.missing_indexes(doc, live) if live is not None else []
    )


def _library(
    cfg: Config, scope: str, doc: Path, rows: Sequence[skeleton.Row], known: set[str]
) -> list[str]:
    del scope, known
    return reviewdocs.library_problems(cfg, doc, rows)


def _reuse(
    cfg: Config, scope: str, doc: Path, rows: Sequence[skeleton.Row], known: set[str]
) -> list[str]:
    del known
    found = reviewdocs.reuse_problems(cfg, doc, rows)
    flow = flow_document(cfg, scope)
    if flow is None:
        return found
    kept = flowmerge.reuse_problems(flow, reviewdocs.findings(doc), rows)
    return found + [f"{flow.name}: {p}" for p in kept]


def _flow(
    cfg: Config, scope: str, doc: Path, rows: Sequence[skeleton.Row], known: set[str]
) -> list[str]:
    del cfg, scope, rows  # the flows come from the functionalities, before any skeleton row
    return flowmerge.problems(doc, known)


def _schema_cells(cfg: Config, scope: str, rows: Sequence[skeleton.Row]) -> None:
    schemausage.write(cfg, scope, rows)


# the machine steps, by name: they write their document with no model call
MACHINE: dict[str, Callable[[Config, str, Sequence[str]], None]] = {"schema-census": _census}
# the machine checks of a document, by the name a step's ``check`` gives
CHECKS: dict[str, Check] = {
    "schema": _schema,
    "schema-design": _design,
    "library": _library,
    "reuse": _reuse,
    FLOW: _flow,
}
# what a check reports besides its problems, by check name: lines that refuse nothing
NOTES: dict[str, Callable[[Config, str, Path], list[str]]] = {
    FLOW: lambda cfg, scope, doc: flowmerge.cheapest_lines(doc),
    "schema-design": _design_notes,
}
# what the machine writes again after a model run of a step with this check (its own cells)
AFTER: dict[str, Callable[[Config, str, Sequence[skeleton.Row]], None]] = {"schema": _schema_cells}


def document_rules(cfg: Config, values: Mapping[str, str]) -> str:
    """Return what the skeleton run is told about the documents after the skeleton.

    With steps configured: that later steps write them. Without: the single run's rules.
    """
    sk = cfg.skeleton
    if sk.steps:
        return engine.render(cfg, LATER_STEPS, steps=", ".join(sk.steps)).strip()
    return "\n\n".join(engine.render(cfg, n, **values).strip() for n in sk.single_run_rules)


def problems(
    cfg: Config,
    scope: str,
    rows: Sequence[skeleton.Row],
    known: set[str],
    only: Sequence[str] = (),
) -> list[str]:
    """Return the problems of the documents the configured steps write (or of ``only`` steps).

    The steps are the pre-steps, then the later steps. Each check runs once, its problems
    prefixed with its document's file name.
    """
    sk = cfg.skeleton
    found: list[str] = []
    done: set[str] = set()
    for name in only or (*sk.pre_steps, *sk.steps):
        step = sk.step[name]
        if not step.check or step.check in done:
            continue
        done.add(step.check)
        doc = sk.doc(step.document, scope)
        found += [f"{doc.name}: {p}" for p in CHECKS[step.check](cfg, scope, doc, rows, known)]
    return found


def notes(cfg: Config, scope: str, only: Sequence[str]) -> list[str]:
    """Return what the checks of the ``only`` steps report besides their problems (``NOTES``)."""
    sk = cfg.skeleton
    docs = {
        sk.step[n].check: sk.doc(sk.step[n].document, scope)
        for n in only
        if sk.step[n].check in NOTES
    }
    return [
        f"{doc.name}: {line}"
        for check, doc in docs.items()
        if doc.is_file()
        for line in NOTES[check](cfg, scope, doc)
    ]


def flows(cfg: Config, scope: str) -> set[str]:
    """Return the flows of the pre-steps' documents (a skeleton design choice is used by them)."""
    sk = cfg.skeleton
    return set[str]().union(
        *(flowmerge.flow_ids(sk.doc(sk.step[n].document, scope)) for n in sk.pre_steps)
    )


def flow_document(cfg: Config, scope: str) -> Path | None:
    """Return the flow-merge document the skeleton follows (None: no flow-merge pre-step is on)."""
    sk = cfg.skeleton
    docs = (sk.doc(sk.step[n].document, scope) for n in sk.pre_steps if sk.step[n].check == FLOW)
    return next(docs, None)


def flow_problems(cfg: Config, scope: str, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return where the skeleton does not follow the flow-merge document (none: no such step)."""
    doc = flow_document(cfg, scope)
    if doc is None:
        return []
    found = flowmerge.skeleton_problems(doc, cfg.skeleton.doc(SKELETON, scope), rows)
    return [f"{doc.name}: {p}" for p in found]


def draft_documents(cfg: Config) -> list[str]:
    """Return the document kinds the skeleton draft writes.

    With later steps the skeleton alone; else every kind but those of the pre-steps.
    """
    sk = cfg.skeleton
    before = {sk.step[n].document for n in sk.pre_steps}
    return [SKELETON] if sk.steps else [k for k in sk.documents if k not in before]


def pending(cfg: Config, scope: str) -> list[str]:
    """Return the pre-steps to run before the draft: their document is missing or stale."""
    sk = cfg.skeleton
    found: list[str] = []
    for name in sk.pre_steps:
        doc, files = sk.doc(sk.step[name].document, scope), prompt_files(cfg, name, "")
        if not doc.is_file() or (files and stale(doc, fingerprint(cfg, files))):
            found.append(name)
    return found


def prompt_files(cfg: Config, step: str, skeleton_prompt: str) -> list[str]:
    """Return the prompt files a run of ``step`` is written from.

    The skeleton draft's own prompt is ``skeleton_prompt``.
    """
    sk = cfg.skeleton
    if step == SKELETON:
        later = [LATER_STEPS] if sk.steps else list(sk.single_run_rules)
        return [skeleton_prompt, layout.PROMPT, *later]
    st = sk.step[step]
    return [n for n in (st.prompt, st.rules) if n]


def fingerprint(cfg: Config, names: Sequence[str]) -> str:
    """Return the fingerprint of prompt files: the first name and a hash of their texts."""
    digest = hashlib.sha256()
    for name in names:
        digest.update((cfg.prompts_dir / f"{name}.txt").read_bytes())
    return f"{names[0]} sha256:{digest.hexdigest()[:16]}"


def recorded(doc: Path) -> str | None:
    """Return the fingerprint a document records (None: none recorded, or no document)."""
    if not doc.is_file():
        return None
    found = _STAMP.match(doc.read_text(encoding="utf-8"))
    return found[1] if found else None


def stamp(doc: Path, value: str) -> None:
    """Record ``value`` as the document's fingerprint (its first line; an older one is replaced)."""
    text = _STAMP.sub("", doc.read_text(encoding="utf-8"), count=1)
    doc.write_text(f"<!-- prompt-fingerprint: {value} -->\n{text}", encoding="utf-8")


def stale(doc: Path, value: str) -> bool:
    """Return True when the document records a fingerprint other than ``value``."""
    old = recorded(doc)
    return old is not None and old != value
