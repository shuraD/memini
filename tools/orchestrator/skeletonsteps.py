"""The steps after the skeleton draft: what each runs, what it checks, what the draft is told.

A step is ``[skeleton.step.<name>]`` (its name is its command): the one document it writes, its
prompt (none: a machine step, ``MACHINE``), and the machine check of its document (``CHECKS``).
``[skeleton] steps`` orders the steps the stage runs; with none configured one run writes every
document, following the ``single_run_rules`` prompts.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence

from tools.orchestrator import engine, schemausage, skeleton
from tools.orchestrator.config import Config

LATER_STEPS = "rules_later_steps"  # what the skeleton run is told when later steps write the rest

Check = Callable[[Config, str, Sequence[skeleton.Row], set[str]], list[str]]


def _census(cfg: Config, scope: str) -> None:
    schemausage.take(cfg, scope, os.environ)


def _schema_cells(cfg: Config, scope: str, rows: Sequence[skeleton.Row]) -> None:
    schemausage.write(cfg, scope, rows)


# the machine steps, by name: they write their document with no model call
MACHINE: dict[str, Callable[[Config, str], None]] = {"schema-census": _census}
# the machine checks of a document, by the name a step's ``check`` gives
CHECKS: dict[str, Check] = {"schema": schemausage.problems}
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

    Each check runs once, its problems prefixed with its document's file name.
    """
    sk = cfg.skeleton
    found: list[str] = []
    done: set[str] = set()
    for name in only or sk.steps:
        step = sk.step[name]
        if not step.check or step.check in done:
            continue
        done.add(step.check)
        doc = sk.doc(step.document, scope).name
        found += [f"{doc}: {p}" for p in CHECKS[step.check](cfg, scope, rows, known)]
    return found
