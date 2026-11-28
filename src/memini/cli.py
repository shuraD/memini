"""The memini command line: one handler per subcommand, each returning a process exit code.

Skeleton (SK-3): every handler is a stub; later tasks build the parser and the handlers.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

from memini.core.archrag import memory
from memini.core.ingest import structure
from memini.core.ingest.extract import extract_scope
from memini.extensions import codegraph, qa
from memini.extensions.codegraph import ingest_code_graph
from memini.infra import runtime
from memini.infra.graph import store as graph_store
from memini.infra.graph.schema import load_schema
from memini.infra.runtime import open_store

_AUTHOR = "cli"
_INCREMENTAL = "incremental"
# The ``mem consolidate`` modes and whether each runs the full rebuild.
_CONSOLIDATE_FULL = {"all": True, _INCREMENTAL: False}


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments ``argv``, run the chosen subcommand and return its exit code."""
    raise NotImplementedError


def ingest(args: argparse.Namespace) -> int:
    """Ingest a file tree into a scope from the parsed ``args`` and return the exit code."""
    raise NotImplementedError


def extract(args: argparse.Namespace) -> int:
    """Extract the entities of the scope's artifacts named in ``args``; return the exit code.

    Reads ``args.scope``, ``args.project``, ``args.only``, ``args.limit``, ``args.force``,
    ``args.stamp_only`` and ``args.relink_only``; a missing attribute takes its default
    (None, None, no selection, no limit, False, False, False). Opens the guarded store,
    runs ``extract_scope`` on the resolved scope, prints its report as one sorted JSON line,
    closes the store (also when ``extract_scope`` raises) and returns 0.
    """
    options = _with_defaults(
        args,
        scope=None,
        project=None,
        only=None,
        limit=None,
        force=False,
        stamp_only=False,
        relink_only=False,
    )
    store, scope = open_store(guard=True, scope=options.scope, project=options.project)
    try:
        report = extract_scope(
            store,
            scope,
            only=tuple(options.only or ()),
            limit=options.limit or 0,
            force=bool(options.force),
            stamp_only=bool(options.stamp_only),
            relink_only=bool(options.relink_only),
        )
    finally:
        store.close()
    print(json.dumps(report, sort_keys=True, default=str))  # noqa: T201 — the CLI's result line
    return 0


def _with_defaults(args: argparse.Namespace, **defaults: object) -> argparse.Namespace:
    """Copy ``args`` and fill each attribute of ``defaults`` it lacks; return the copy.

    An attribute already present in ``args`` keeps its value; ``args`` itself is unchanged.
    """
    filler = argparse.ArgumentParser(add_help=False)
    filler.set_defaults(**defaults)
    return filler.parse_args([], namespace=copy.copy(args))


def admin_reembed(args: argparse.Namespace) -> int:
    """Re-embed every entity of the scope named in ``args`` and return the exit code."""
    raise NotImplementedError


def admin_stats(args: argparse.Namespace) -> int:
    """Print the census of the scope named in ``args`` and return the exit code."""
    raise NotImplementedError


def mem_add(args: argparse.Namespace) -> int:
    """Add the memory units given in ``args`` to a scope and return the exit code."""
    raise NotImplementedError


def mem_update(args: argparse.Namespace) -> int:
    """Supersede the memory unit named in ``args`` with its new text and return the exit code.

    Reads ``args.id``, ``args.text``, ``args.scope`` and ``args.project``. The new text is
    written as one new memory unit through ``ingest_units``; the old unit is kept, marked
    superseded and linked from the new one. On success prints one line with both ids and
    returns 0; when the old id is not in the scope, prints one error line and returns 1.
    """
    names = load_schema().names
    store, scope = runtime.open_store(guard=True, scope=args.scope, project=args.project)
    new_ids = memory.ingest_units(
        store, scope, [{names.properties.summary: args.text}], updated_by=_AUTHOR
    )
    try:
        store.supersede(names.labels.entity, scope, new_ids[0], args.id, updated_by=_AUTHOR)
    except LookupError as error:
        _report_error(f"{args.id}: {error}")
        return 1
    print(f"{new_ids[0]} supersedes {args.id}")  # noqa: T201 — the CLI's result line on stdout
    return 0


def _report_error(message: str) -> None:
    """Write the one-line ``message`` to the standard error stream; returns nothing."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.emit(logging.makeLogRecord({"msg": message, "levelno": logging.ERROR}))


def mem_delete(args: argparse.Namespace) -> int:
    """Forget the memory units selected by ``args`` and return the exit code 0.

    Reads ``args.scope``, ``args.project``, ``args.id``, ``args.where`` (``key=value``
    items), ``args.purge_scope`` and ``args.hard``. Opens the guarded store, forgets by id,
    by the filters or by a whole-scope purge in the resolved scope, prints the counts
    ``forget`` returned as one JSON line and closes the store, also when ``forget`` raises.
    A ``where`` item without ``=`` raises ValueError before any store is opened.
    """
    where = None if args.where is None else _parse_where(args.where)
    store, scope = runtime.open_store(guard=True, scope=args.scope, project=args.project)
    try:
        counts = graph_store.forget(
            store,
            scope,
            node_id=args.id,
            where=where,
            purge_scope=args.purge_scope,
            hard=args.hard,
        )
    finally:
        store.close()
    print(json.dumps(counts))  # noqa: T201 — the CLI's result line on stdout
    return 0


def _parse_where(items: list[str]) -> dict[str, str]:
    """Split each ``key=value`` item of ``items`` on its first ``=``; return the filter dict.

    Values stay strings and a later duplicate key wins. Raises ValueError for an item
    without ``=``.
    """
    filters: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"filter {item!r} is not key=value")
        filters[key] = value
    return filters


def mem_consolidate(args: argparse.Namespace) -> int:
    """Consolidate the hierarchy of the scope named in ``args`` and return the exit code.

    Reads ``args.scope``, ``args.project`` and ``args.mode`` (a missing attribute is None).
    Mode "all" runs the full rebuild, "incremental" or None the incremental update. Opens the
    guarded store through ``runtime.open_store``, runs ``memory.consolidate`` on the resolved
    scope, prints its report as one sorted JSON line and returns 0. Any other mode (an empty
    string included) writes one error line naming it and returns 2 without opening a store.
    """
    options = _with_defaults(args, scope=None, project=None, mode=None)
    mode = _INCREMENTAL if options.mode is None else options.mode
    if mode not in _CONSOLIDATE_FULL:
        _report_error(f"unknown consolidate mode: {mode!r}")
        return 2
    store, scope = runtime.open_store(guard=True, scope=options.scope, project=options.project)
    report = memory.consolidate(store, scope, full=_CONSOLIDATE_FULL[mode])
    print(json.dumps(report, sort_keys=True, default=str))  # noqa: T201 — the CLI's result line
    return 0


def mem_search(args: argparse.Namespace) -> int:
    """Search the memory units of a scope with the query in ``args`` and return the exit code."""
    raise NotImplementedError


def ask(args: argparse.Namespace) -> int:
    """Answer the question in ``args`` from a scope's graph and return the exit code."""
    raise NotImplementedError


def code_ingest(args: argparse.Namespace) -> int:
    """Ingest the code graph file named in ``args`` into a scope and return the exit code 0.

    Reads ``args.graph_json``, ``args.scope``, ``args.project``, ``args.joern_dir`` and
    ``args.judge``. Opens the guarded store, hands the graph file (and the optional second
    export directory) to ``ingest_code_graph`` for the resolved scope, closes the store
    (also when the ingest raises) and prints the ingest report as one JSON line.
    """
    store, scope = open_store(guard=True, scope=args.scope, project=args.project)
    try:
        report = ingest_code_graph(
            store,
            scope,
            Path(args.graph_json),
            joern_dir=None if args.joern_dir is None else Path(args.joern_dir),
            judge=bool(args.judge),
        )
    finally:
        store.close()
    print(json.dumps(report, sort_keys=True, default=str))  # noqa: T201 — the CLI's result line
    return 0


def code_backfill(args: argparse.Namespace) -> int:
    """Backfill a scope's code graph from the file named in ``args``; return the exit code 0 or 2.

    Reads ``args.graph_json``, ``args.scope``, ``args.project`` and ``args.guards``; a missing
    scope, project or guards attribute takes its default (None, None, False). When the graph
    file does not exist, writes one error line naming it to stderr and returns 2 without
    opening a store. Otherwise opens the guarded store, hands the file to
    ``codegraph.backfill_code_graph`` for the resolved scope, closes the store (also when the
    backfill raises), prints the counts as one sorted JSON line and returns 0.
    """
    graph_json = Path(args.graph_json)
    if not graph_json.is_file():
        _report_error(f"missing graph JSON file: {graph_json}")
        return 2
    options = _with_defaults(args, scope=None, project=None, guards=False)
    store, scope = open_store(guard=True, scope=options.scope, project=options.project)
    try:
        counts = codegraph.backfill_code_graph(
            store, scope, graph_json, guards=bool(options.guards)
        )
    finally:
        store.close()
    print(json.dumps(counts, sort_keys=True))  # noqa: T201 — the CLI's result line
    return 0


def code_ask(args: argparse.Namespace) -> int:
    """Answer the code question in ``args`` from the code graph and return the exit code."""
    raise NotImplementedError


def code_validate(args: argparse.Namespace) -> int:
    """Validate the code graph JSON named in ``args`` offline; return the exit code 0 or 2.

    Reads ``args.graph_json``, ``args.question`` and ``args.sample``. When the graph file
    does not exist, writes one error line naming it to stderr and returns 2 without
    analysing. Otherwise calls ``codegraph.analyze_code_graph`` once with no store and no
    scope, prints its result as one JSON document and returns 0.
    """
    graph_json = Path(args.graph_json)
    if not graph_json.is_file():
        _report_error(f"missing graph JSON file: {graph_json}")
        return 2
    analysis = codegraph.analyze_code_graph(
        args.question, store=None, scope=None, graph_json=graph_json, sample=args.sample
    )
    print(json.dumps(analysis, default=str))  # noqa: T201 — the CLI's result on stdout
    return 0


def setup_grammars(args: argparse.Namespace) -> int:
    """Fetch or check the parser grammars listed in ``args`` and return the exit code.

    Reads ``args.languages`` (None or missing means none named) and ``args.check``
    (missing means False), hands them once to ``structure.prefetch_grammars`` and prints
    its status as one sorted-key JSON line. Returns 1 when fetching raises OSError (after
    one ``error`` line on stdout) or, in check mode, when any status value is "missing";
    else 0.
    """
    languages = tuple(getattr(args, "languages", None) or ())
    check = bool(getattr(args, "check", False))
    try:
        status = structure.prefetch_grammars(languages, check=check)
    except OSError as error:
        print(f"error: {error}")  # noqa: T201 — the CLI's result line on stdout
        return 1
    print(json.dumps(status, sort_keys=True))  # noqa: T201 — the CLI's result line on stdout
    if check and any(value == "missing" for value in status.values()):
        return 1
    return 0


def bench(args: argparse.Namespace) -> int:
    """Run the benchmark sections chosen in ``args`` and return the exit code."""
    raise NotImplementedError


def qa_trace(args: argparse.Namespace) -> int:
    """Trace the questions file named in ``args`` into a report and return the exit code."""
    raise NotImplementedError


def qa_validate(args: argparse.Namespace) -> int:
    """Validate the report (and optional expected-facts file) in ``args``; return the exit code.

    Takes ``args.report`` and ``args.expected`` (a path or None). Returns 2 after printing
    the missing path when an input does not exist (the validator is not called); otherwise
    prints each problem from ``qa.validate_report`` on its own line and returns 1 when
    there is any problem, else 0.
    """
    report = Path(args.report)
    expected = None if args.expected is None else Path(args.expected)
    for path in (report, expected):
        if path is not None and not path.exists():
            print(f"missing: {path}")  # noqa: T201 — the CLI's result line on stdout
            return 2
    problems = qa.validate_report(report, expected=expected)
    for problem in problems:
        print(problem)  # noqa: T201 — the CLI's result line on stdout
    return 1 if problems else 0


def hooks(args: argparse.Namespace) -> int:
    """Run the git hook named in ``args`` against the registry and return the exit code."""
    raise NotImplementedError
