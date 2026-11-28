"""SK-3: the approved skeleton (baseline, 172 rows in 27 files) exists as stubs.

AC1: every row's file exists, imports, and holds the function whose def line equals the
row's signature by AST. AC2: every new row raises NotImplementedError and its body is
exactly a docstring then the raise. AC3: the 36 rows already on main are unchanged.
done: no listed file holds a public function the document does not name.
"""

# ruff: noqa: E501  (the sha256 table of the main rows holds long literal lines)

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import pkgutil
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

MAIN = "main"
NEW = "new"

# (file, qualified name, origin, def line of the row)
ROWS_TEXT: dict[str, list[tuple[str, str, str]]] = {
    "src/memini/cli.py": [
        ("main", NEW, "def main(argv: list[str] | None = None) -> int"),
        ("ingest", NEW, "def ingest(args: argparse.Namespace) -> int"),
        ("extract", NEW, "def extract(args: argparse.Namespace) -> int"),
        ("admin_reembed", NEW, "def admin_reembed(args: argparse.Namespace) -> int"),
        ("admin_stats", NEW, "def admin_stats(args: argparse.Namespace) -> int"),
        ("mem_add", NEW, "def mem_add(args: argparse.Namespace) -> int"),
        ("mem_update", NEW, "def mem_update(args: argparse.Namespace) -> int"),
        ("mem_delete", NEW, "def mem_delete(args: argparse.Namespace) -> int"),
        ("mem_consolidate", NEW, "def mem_consolidate(args: argparse.Namespace) -> int"),
        ("mem_search", NEW, "def mem_search(args: argparse.Namespace) -> int"),
        ("ask", NEW, "def ask(args: argparse.Namespace) -> int"),
        ("code_ingest", NEW, "def code_ingest(args: argparse.Namespace) -> int"),
        ("code_backfill", NEW, "def code_backfill(args: argparse.Namespace) -> int"),
        ("code_ask", NEW, "def code_ask(args: argparse.Namespace) -> int"),
        ("code_validate", NEW, "def code_validate(args: argparse.Namespace) -> int"),
        ("setup_grammars", NEW, "def setup_grammars(args: argparse.Namespace) -> int"),
        ("bench", NEW, "def bench(args: argparse.Namespace) -> int"),
        ("qa_trace", NEW, "def qa_trace(args: argparse.Namespace) -> int"),
        ("qa_validate", NEW, "def qa_validate(args: argparse.Namespace) -> int"),
        ("hooks", NEW, "def hooks(args: argparse.Namespace) -> int"),
    ],
    "src/memini/mcp_server.py": [
        ("main", NEW, "def main() -> None"),
        (
            "memini_ask",
            NEW,
            'def memini_ask(question: str, scope: str | None = None, style: str = "chat", '
            "deep: bool = False, roles: bool = False) -> dict[str, Any]",
        ),
        (
            "memini_delete",
            NEW,
            "def memini_delete(unit_id: str | None = None, where: dict[str, Any] | None = None, "
            "purge_scope: bool = False, hard: bool = False, scope: str | None = None) "
            "-> dict[str, int]",
        ),
        ("memini_stats", NEW, "def memini_stats(scope: str | None = None) -> dict[str, Any]"),
        (
            "memini_get_artifact",
            NEW,
            "def memini_get_artifact(artifact_id: str, scope: str | None = None) -> dict[str, Any]",
        ),
        (
            "memini_vector_search",
            NEW,
            "def memini_vector_search(query_text: str, scope: str | None = None, "
            "where: dict[str, Any] | None = None, top_k: int = 10, structural: bool = False, "
            "domain: str | None = None, memory_type: str | None = None) "
            "-> list[dict[str, Any]]",
        ),
        (
            "memini_list_units",
            NEW,
            "def memini_list_units(scope: str | None = None, where: dict[str, Any] | None = None, "
            "fields: list[str] | None = None, limit: int = 1000) -> list[dict[str, Any]]",
        ),
    ],
    "src/memini/infra/flags.py": [
        ("document_authority", MAIN, "def document_authority() -> bool"),
        ("ingestion", MAIN, "def ingestion() -> bool"),
        ("kg_extraction", MAIN, "def kg_extraction() -> bool"),
        ("archrag_index", MAIN, "def archrag_index() -> bool"),
        ("archrag_retrieval", MAIN, "def archrag_retrieval() -> bool"),
    ],
    "src/memini/infra/paths.py": [
        ("config_dir", MAIN, "def config_dir() -> Path"),
        ("schema_file", MAIN, "def schema_file() -> Path"),
        ("prompts_dir", MAIN, "def prompts_dir() -> Path"),
    ],
    "src/memini/infra/runtime.py": [
        (
            "setting",
            NEW,
            "def setting(section: str, key: str, env: str | None, default: Any, "
            "cast: Callable[[str], Any] = str) -> Any",
        ),
        ("refuse_production_host", NEW, "def refuse_production_host(action: str) -> None"),
        (
            "open_store",
            NEW,
            "def open_store(*, guard: bool, scope: str | None = None, project: str | None = None) "
            "-> tuple[GraphStore, str]",
        ),
    ],
    "src/memini/infra/telemetry.py": [
        ("span", NEW, "def span(name: str, **fields: Any) -> Iterator[dict[str, Any]]"),
        (
            "recording",
            NEW,
            "def recording(*, profile: Sequence[Any] = (), texts: bool = False) "
            "-> Iterator[list[dict[str, Any]]]",
        ),
    ],
    "src/memini/infra/graph/schema.py": [
        ("load_schema", MAIN, "def load_schema(path: Path | None = None) -> GraphSchema"),
        ("vector_index_name", MAIN, "def vector_index_name(label: str, prop: str) -> str"),
        (
            "ensure_schema",
            MAIN,
            "def ensure_schema(driver: neo4j.Driver, schema: GraphSchema, dimension: int, "
            "database: str | None = None) -> None",
        ),
    ],
    "src/memini/infra/graph/store.py": [
        ("get_driver", MAIN, "def get_driver() -> neo4j.Driver"),
        ("close_driver", MAIN, "def close_driver() -> None"),
        ("GraphStore.connect", MAIN, "def connect(self) -> GraphStore"),
        ("GraphStore.close", MAIN, "def close(self) -> None"),
        (
            "GraphStore.write",
            MAIN,
            "def write(self, label: str, scope: str, items: Sequence[Mapping[str, Any]], *, "
            "updated_by: str) -> list[str]",
        ),
        (
            "GraphStore.supersede",
            MAIN,
            "def supersede(self, label: str, scope: str, new_id: str, old_id: str, *, "
            "updated_by: str) -> None",
        ),
        (
            "write_vectors",
            MAIN,
            "def write_vectors(driver: neo4j.Driver, label: str, prop: str, scope: str, "
            "vectors: Mapping[str, Sequence[float]], *, database: str | None = None) -> int",
        ),
        (
            "delete",
            MAIN,
            "def delete(driver: neo4j.Driver, scope: str, *, node_id: str | None = None, "
            "hard: bool = False, database: str | None = None) -> int",
        ),
        (
            "search_entities",
            MAIN,
            "def search_entities(driver: neo4j.Driver, index_name: str, scope: str, "
            "vector: Sequence[float], *, top_k: int = 10, level: int | None = None, "
            "domain: str | None = None, database: str | None = None) -> list[tuple[str, float]]",
        ),
        (
            "search_communities",
            MAIN,
            "def search_communities(driver: neo4j.Driver, index_name: str, scope: str, "
            "vector: Sequence[float], *, top_k: int = 10, level: int | None = None, "
            "domain: str | None = None, database: str | None = None) -> list[tuple[str, float]]",
        ),
        (
            "stats",
            MAIN,
            "def stats(driver: neo4j.Driver, scope: str, *, database: str | None = None) "
            "-> dict[str, Any]",
        ),
        (
            "forget",
            NEW,
            "def forget(store: GraphStore, scope: str, *, node_id: str | None = None, "
            "where: Mapping[str, Any] | None = None, purge_scope: bool = False, "
            "hard: bool = False) -> dict[str, int]",
        ),
        (
            "search_units",
            NEW,
            "def search_units(store: GraphStore, scope: str, *, text: str | None = None, "
            "where: Mapping[str, Any] | None = None, fields: Sequence[str] = (), "
            "index: str | None = None, top_k: int = 10) -> list[dict[str, Any]]",
        ),
        (
            "census",
            NEW,
            "def census(store: GraphStore, scope: str, *, all_projects: bool = False) "
            "-> dict[str, Any]",
        ),
        (
            "write_units",
            NEW,
            "def write_units(store: GraphStore, label: str, scope: str, "
            "units: Sequence[Mapping[str, Any]], *, updated_by: str) -> list[str]",
        ),
    ],
    "src/memini/infra/graph/corpus.py": [
        (
            "register_artifact",
            NEW,
            "def register_artifact(store: GraphStore, scope: str, artifact: Mapping[str, Any], "
            "chunk_ids: Sequence[str], *, updated_by: str, "
            "structure: Mapping[str, Any] | None = None) -> str",
        ),
        (
            "compose_artifact",
            NEW,
            "def compose_artifact(store: GraphStore, scope: str, artifact_id: str) "
            "-> dict[str, Any] | None",
        ),
        (
            "select_artifacts",
            NEW,
            "def select_artifacts(store: GraphStore, scope: str, *, only: Sequence[str] = (), "
            "force: bool = False, limit: int = 0) -> list[dict[str, Any]]",
        ),
        (
            "write_links",
            NEW,
            "def write_links(store: GraphStore, scope: str, rel: str, "
            "rows: Sequence[Mapping[str, Any]]) -> int",
        ),
        (
            "read_units",
            NEW,
            "def read_units(store: GraphStore, scope: str, label: str, fields: Sequence[str], *, "
            "where: Mapping[str, Any] | None = None, limit: int = 0) -> list[dict[str, Any]]",
        ),
        (
            "vocabulary",
            NEW,
            "def vocabulary(store: GraphStore, scope: str) -> dict[str, list[str]]",
        ),
        (
            "project_scope",
            NEW,
            "def project_scope(store: GraphStore, *, scope: str | None = None, "
            'project: str | None = None, updated_by: str = "gateway") -> str',
        ),
    ],
    "src/memini/infra/llm/providers.py": [
        (
            "Provider.post",
            NEW,
            "def post(self, path: str, payload: dict[str, Any], *, timeout: float | None = None) "
            "-> dict[str, Any]",
        ),
        ("OpenAICompatible.generate", NEW, "def generate(self, request: Request) -> Reply"),
        ("Gemini.generate", NEW, "def generate(self, request: Request) -> Reply"),
        ("Ollama.generate", NEW, "def generate(self, request: Request) -> Reply"),
        ("Ollama.embed", NEW, "def embed(self, texts: Sequence[str]) -> list[list[float]]"),
        ("Gemini.embed", NEW, "def embed(self, texts: Sequence[str]) -> list[list[float]]"),
        ("load_providers", NEW, "def load_providers(path: Path | None = None) -> list[Provider]"),
    ],
    "src/memini/infra/llm/client.py": [
        (
            "generate",
            NEW,
            'def generate(prompt: str, *, model: str | None = None, tag: str = "", '
            "schema: dict[str, Any] | None = None, temperature: float = 0.0, "
            "timeout: float | None = None) -> Reply",
        ),
        (
            "in_worker",
            NEW,
            "async def in_worker(call: Callable[..., T], /, *args: Any, **kwargs: Any) -> T",
        ),
        (
            "cache_lookup",
            NEW,
            "def cache_lookup(table: str, keys: Sequence[str]) -> dict[str, Any]",
        ),
        ("cache_store", NEW, "def cache_store(table: str, values: Mapping[str, Any]) -> None"),
        ("cache_clear", NEW, "def cache_clear(table: str, *, path: Path | None = None) -> None"),
        ("ProviderChain.generate", NEW, "def generate(self, request: Request) -> Reply"),
        ("classify_error", NEW, "def classify_error(error: Exception) -> str"),
        (
            "embed_whole",
            NEW,
            "def embed_whole(texts: Sequence[str], *, batch: int = 100, fail_open: bool = False) "
            "-> list[list[float] | None]",
        ),
        ("embed_texts", NEW, "def embed_texts(texts: Sequence[str]) -> list[list[float]]"),
        ("embedding_dimension", NEW, "def embedding_dimension() -> int"),
    ],
    "src/memini/infra/llm/json_reply.py": [
        (
            "ask_json",
            NEW,
            "def ask_json(ask: Callable[[str], str], prompt: str, schema: Mapping[str, Any], *, "
            "key: str | None = None) -> JsonResult",
        ),
        (
            "aask_json",
            NEW,
            "async def aask_json(ask: Callable[[str], Awaitable[str]], prompt: str, "
            "schema: Mapping[str, Any], *, key: str | None = None) -> JsonResult",
        ),
        (
            "parse_json",
            NEW,
            "def parse_json(text: str, schema: Mapping[str, Any] | None = None, *, "
            "key: str | None = None) -> JsonResult",
        ),
        (
            "salvage_items",
            NEW,
            "def salvage_items(text: str, key: str | None = None) -> list[Any]",
        ),
        (
            "validate",
            NEW,
            "def validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]",
        ),
    ],
    "src/memini/core/archrag/index.py": [
        (
            "similar_pass",
            MAIN,
            "def similar_pass(gds: Any, scope: str, *, top_k: int = 10, cutoff: float = 0.7, "
            "seed: int = 42) -> None",
        ),
        (
            "leiden_pass",
            MAIN,
            "def leiden_pass(gds: Any, scope: str, level: int, *, "
            "resolutions: Sequence[float] = (4.0, 1.0, 0.25), seed: int = 42) -> None",
        ),
        (
            "grouping_weight",
            MAIN,
            "def grouping_weight(content: float, structure: float, *, mode: str, "
            "blend: float = 0.5) -> float",
        ),
        (
            "nearest_community",
            MAIN,
            "def nearest_community(vector: Sequence[float], "
            "centroids: Mapping[str, Sequence[float]], *, threshold: float = 0.60) -> str | None",
        ),
        (
            "running_mean",
            MAIN,
            "def running_mean(centroid: Sequence[float], size: int, vector: Sequence[float]) "
            "-> list[float]",
        ),
        (
            "consolidation_plan",
            MAIN,
            "def consolidation_plan(*, has_hierarchy: bool, drift: float, unplaced: int, "
            "drift_threshold: float = 0.75) -> Plan",
        ),
        (
            "should_consolidate",
            MAIN,
            "def should_consolidate(*, seconds_since_last: float, writes_since_last: int, "
            "dirty_share: float, max_seconds: float, max_writes: int, "
            "max_dirty_share: float) -> bool",
        ),
        ("coherence", MAIN, "def coherence(vectors: Sequence[Sequence[float]]) -> float"),
        ("density", MAIN, "def density(members: int, internal_edges: int) -> float"),
    ],
    "src/memini/core/archrag/links.py": [
        (
            "sequence_pairs",
            MAIN,
            "def sequence_pairs(entity_ids: Sequence[str]) -> list[tuple[str, str]]",
        ),
        (
            "specific_labels",
            MAIN,
            "def specific_labels(labels_by_artifact: Mapping[str, Iterable[str]], "
            "min_artifacts: int = 2, max_share: float = 0.2) -> set[str]",
        ),
        ("normalise_type", MAIN, "def normalise_type(name: str) -> str"),
        (
            "merge_relations",
            MAIN,
            "def merge_relations(relations: Iterable[Relation], origin_rank: Sequence[str]) "
            "-> list[Relation]",
        ),
        (
            "new_types",
            MAIN,
            "def new_types(types: Iterable[str], vocabulary: Iterable[str]) -> list[str]",
        ),
        (
            "link_all",
            NEW,
            "def link_all(store: GraphStore, scope: str, *, "
            "strategies: Sequence[str] | None = None) -> int",
        ),
        (
            "link_references",
            NEW,
            "def link_references(entities: Sequence[Mapping[str, Any]]) -> list[Relation]",
        ),
        (
            "link_statements",
            NEW,
            "def link_statements(entities: Sequence[Mapping[str, Any]], "
            "texts: Mapping[str, str]) -> list[Relation]",
        ),
        (
            "link_by_labels",
            NEW,
            "def link_by_labels(entities: Sequence[Mapping[str, Any]], "
            "labels_by_artifact: Mapping[str, Sequence[str]], *, threshold: float) "
            "-> list[Relation]",
        ),
        (
            "link_cross_domain",
            NEW,
            "def link_cross_domain(entities: Sequence[Mapping[str, Any]], *, threshold: float) "
            "-> list[Relation]",
        ),
        (
            "confirm_cross_file",
            NEW,
            "def confirm_cross_file(entities: Sequence[Mapping[str, Any]], "
            "texts: Mapping[str, str]) -> list[Relation]",
        ),
        (
            "resolve_code_links",
            NEW,
            "def resolve_code_links(entities: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]",
        ),
        (
            "write_relations",
            NEW,
            "def write_relations(store: GraphStore, scope: str, "
            "relations: Sequence[Relation]) -> int",
        ),
    ],
    "src/memini/core/archrag/memory.py": [
        (
            "ingest_units",
            NEW,
            "def ingest_units(store: GraphStore, scope: str, items: Sequence[Mapping[str, Any]], "
            '*, label: str | None = None, updated_by: str = "api") -> list[str]',
        ),
        (
            "attach_unit",
            NEW,
            "def attach_unit(store: GraphStore, scope: str, unit_id: str, "
            "vector: Sequence[float]) -> str | None",
        ),
        (
            "maybe_consolidate",
            NEW,
            "def maybe_consolidate(store: GraphStore, scope: str) -> bool",
        ),
        (
            "consolidate",
            NEW,
            "def consolidate(store: GraphStore, scope: str, *, full: bool = False) "
            "-> dict[str, Any]",
        ),
        (
            "refresh_community_metrics",
            NEW,
            "def refresh_community_metrics(store: GraphStore, scope: str) -> dict[str, Any]",
        ),
        ("build_hierarchy", NEW, "def build_hierarchy(store: GraphStore, scope: str) -> int"),
        (
            "link_communities",
            NEW,
            "def link_communities(store: GraphStore, scope: str, level: int) -> int",
        ),
        (
            "summarize_communities",
            NEW,
            "def summarize_communities(store: GraphStore, scope: str, *, "
            "level: int | None = None, only_dirty: bool = True) -> int",
        ),
    ],
    "src/memini/core/ingest/tree.py": [
        (
            "ingest_tree",
            NEW,
            "def ingest_tree(store: GraphStore | None, root: Path, scope: str, *, project: str, "
            "limit: int = 0, verify: bool = False, categorize_only: Path | None = None, "
            "retire_reason: str | None = None) -> dict[str, int]",
        ),
        (
            "walk_files",
            NEW,
            "def walk_files(root: Path, *, extensions: Sequence[str], skip_dirs: Sequence[str], "
            "limit: int = 0) -> list[tuple[Path, str]]",
        ),
        ("detect_document", NEW, "def detect_document(text: str, path: str) -> dict[str, str]"),
        ("chunk_text", NEW, "def chunk_text(text: str, max_chars: int = 4000) -> list[str]"),
        (
            "index_artifacts",
            NEW,
            "def index_artifacts(store: GraphStore, scope: str, "
            "artifacts: Sequence[Mapping[str, Any]], *, workers: int = 4) "
            "-> list[dict[str, Any]]",
        ),
    ],
    "src/memini/core/ingest/categorize.py": [
        (
            "categorize_files",
            NEW,
            "def categorize_files(files: Sequence[tuple[Path, str]], "
            "vocabulary: Mapping[str, Sequence[str]], *, retire_reason: str | None = None) "
            "-> list[dict[str, Any]]",
        ),
        ("build_outline", NEW, "def build_outline(text: str, path: str, budget: int) -> str"),
        (
            "generate_persona",
            NEW,
            "def generate_persona(path: str, text: str, domains: Sequence[str]) -> dict[str, Any]",
        ),
        (
            "load_personas",
            NEW,
            "def load_personas(*, retire_reason: str | None = None) -> list[dict[str, Any]]",
        ),
    ],
    "src/memini/core/ingest/structure.py": [
        (
            "parse_structure",
            NEW,
            "def parse_structure(text: str, path: str, *, mode: str | None = None) "
            "-> dict[str, Any] | None",
        ),
        ("parse_python", NEW, "def parse_python(text: str, path: str) -> dict[str, Any]"),
        (
            "parse_javascript",
            NEW,
            "def parse_javascript(text: str, path: str) -> dict[str, Any]",
        ),
        (
            "parse_tree_sitter",
            NEW,
            "def parse_tree_sitter(text: str, path: str) -> dict[str, Any]",
        ),
        ("parse_markup", NEW, "def parse_markup(text: str, path: str) -> dict[str, Any]"),
        (
            "cut_windows",
            NEW,
            "def cut_windows(text: str, file_type: str, budget: int, *, "
            "spans: Sequence[tuple[int, int, int]] = (), structure_aligned: bool = False) "
            "-> list[dict[str, Any]]",
        ),
        (
            "prefetch_grammars",
            NEW,
            "def prefetch_grammars(languages: Sequence[str] = (), *, check: bool = False) "
            "-> dict[str, Any]",
        ),
    ],
    "src/memini/core/ingest/extract.py": [
        (
            "extract_scope",
            NEW,
            "def extract_scope(store: GraphStore, scope: str, *, only: Sequence[str] = (), "
            "limit: int = 0, force: bool = False, stamp_only: bool = False, "
            "relink_only: bool = False) -> dict[str, Any]",
        ),
        (
            "extract_artifact",
            NEW,
            "def extract_artifact(store: GraphStore, scope: str, artifact: Mapping[str, Any], "
            "text: str, persona: Mapping[str, Any], *, drop_fallbacks: bool = False, "
            "chain_kind: str | None = None) -> dict[str, Any]",
        ),
        (
            "extract_entities",
            NEW,
            "async def extract_entities(windows: Sequence[Mapping[str, Any]], "
            "persona: Mapping[str, Any], *, vocabulary: Mapping[str, Sequence[str]], "
            "labels: Sequence[str], parser_entities: Sequence[Mapping[str, Any]] = ()) "
            "-> list[dict[str, Any]]",
        ),
        (
            "store_entities",
            NEW,
            "def store_entities(store: GraphStore, scope: str, artifact_id: str, "
            "entities: Sequence[Mapping[str, Any]], *, updated_by: str, "
            "chain_kind: str | None = None) -> list[str]",
        ),
        (
            "write_code_edges",
            NEW,
            "def write_code_edges(store: GraphStore, scope: str, "
            "edges: Sequence[Mapping[str, Any]]) -> int",
        ),
    ],
    "src/memini/core/ingest/entities.py": [
        (
            "validate_entities",
            NEW,
            "def validate_entities(replies: Sequence[Mapping[str, Any]], artifact_id: str, "
            "source: str) -> list[dict[str, Any]]",
        ),
        (
            "extract_relations",
            NEW,
            "def extract_relations(entities: Sequence[Mapping[str, Any]], "
            "replies: Sequence[Mapping[str, Any]], source: str) -> list[Relation]",
        ),
        (
            "derive_labels",
            NEW,
            "def derive_labels(artifact: Mapping[str, Any], topics: Sequence[str]) -> list[str]",
        ),
        (
            "attribute_text",
            NEW,
            "def attribute_text(entity: Mapping[str, Any], labels: Sequence[str]) -> str",
        ),
        (
            "embed_entities",
            NEW,
            "def embed_entities(entities: Sequence[Mapping[str, Any]], labels: Sequence[str]) "
            "-> list[dict[str, Any]]",
        ),
        ("reembed_scope", NEW, "def reembed_scope(store: GraphStore, scope: str) -> int"),
    ],
    "src/memini/core/query/engine.py": [
        (
            "answer_question",
            NEW,
            "def answer_question(store: GraphStore, question: str, *, scope: str, "
            'mode: str | None = None, style: str = "chat", deep: bool = False, '
            "roles: bool = False, context_only: bool = False, "
            "overrides: Mapping[str, Any] | None = None) -> dict[str, Any]",
        ),
        (
            "classify_question",
            NEW,
            "def classify_question(question: str, vocabulary: Mapping[str, Sequence[str]], *, "
            "use_llm: bool = True) -> dict[str, Any]",
        ),
        (
            "classify_by_keywords",
            NEW,
            "def classify_by_keywords(question: str, vocabulary: Mapping[str, Sequence[str]]) "
            "-> dict[str, Any]",
        ),
        (
            "route_question",
            NEW,
            "def route_question(question: str, params: Mapping[str, Any], *, "
            "forced: str | None = None) -> str",
        ),
    ],
    "src/memini/core/query/retrieve.py": [
        (
            "retrieve",
            NEW,
            "def retrieve(store: GraphStore, scope: str, question: str, "
            "params: Mapping[str, Any], route: str) -> list[dict[str, Any]]",
        ),
        (
            "structured_documents",
            NEW,
            "def structured_documents(store: GraphStore, scope: str, question: str, "
            "params: Mapping[str, Any]) -> list[dict[str, Any]]",
        ),
        (
            "community_members",
            NEW,
            "def community_members(store: GraphStore, scope: str, vector: Sequence[float], "
            "params: Mapping[str, Any]) -> list[dict[str, Any]]",
        ),
        (
            "community_summaries",
            NEW,
            "def community_summaries(store: GraphStore, scope: str, vector: Sequence[float], "
            "params: Mapping[str, Any]) -> list[dict[str, Any]]",
        ),
        (
            "entity_search",
            NEW,
            "def entity_search(store: GraphStore, scope: str, vector: Sequence[float], "
            "params: Mapping[str, Any]) -> list[dict[str, Any]]",
        ),
        (
            "enumerate_units",
            NEW,
            "def enumerate_units(store: GraphStore, scope: str, question: str, "
            "params: Mapping[str, Any]) -> list[dict[str, Any]]",
        ),
    ],
    "src/memini/core/query/answer.py": [
        (
            "filter_results",
            NEW,
            "def filter_results(results: Sequence[Mapping[str, Any]], question: str, *, "
            "route: str) -> list[dict[str, Any]]",
        ),
        (
            "build_context",
            NEW,
            "def build_context(results: Sequence[Mapping[str, Any]], *, route: str) -> str",
        ),
        (
            "generate_answer",
            NEW,
            "def generate_answer(question: str, context: str, "
            "results: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) "
            "-> dict[str, Any]",
        ),
        ("confidence", NEW, "def confidence(results: Sequence[Mapping[str, Any]]) -> float"),
        (
            "render_table",
            NEW,
            "def render_table(question: str, results: Sequence[Mapping[str, Any]]) -> str",
        ),
    ],
    "src/memini/extensions/codegraph.py": [
        (
            "ingest_code_graph",
            NEW,
            "def ingest_code_graph(store: GraphStore, scope: str, graph_json: Path, *, "
            "joern_dir: Path | None = None, judge: bool = False) -> dict[str, Any]",
        ),
        (
            "judge_guards",
            NEW,
            "def judge_guards(store: GraphStore, scope: str, *, limit: int = 0) -> int",
        ),
        (
            "backfill_code_graph",
            NEW,
            "def backfill_code_graph(store: GraphStore, scope: str, graph_json: Path, *, "
            "guards: bool = False) -> dict[str, int]",
        ),
        (
            "analyze_code_graph",
            NEW,
            "def analyze_code_graph(question: str, *, store: GraphStore | None = None, "
            "scope: str | None = None, graph_json: Path | None = None, sample: int = 8) "
            "-> dict[str, Any]",
        ),
    ],
    "src/memini/extensions/bench.py": [
        (
            "run_bench",
            NEW,
            "def run_bench(store: GraphStore, corpus: Path, *, project: str | None = None, "
            'sections: Sequence[str] = ("index", "memory", "query"), limit: int = 200, '
            "engine_questions: Path | None = None) -> dict[str, Any]",
        ),
        (
            "bench_index",
            NEW,
            "def bench_index(store: GraphStore, scope: str, items: Sequence[tuple[str, str]]) "
            "-> dict[str, Any]",
        ),
        (
            "bench_memory",
            NEW,
            "def bench_memory(store: GraphStore, scope: str, items: Sequence[tuple[str, str]], "
            "*, checkpoints: Sequence[int] = (50, 100, 200)) -> dict[str, Any]",
        ),
        (
            "bench_query",
            NEW,
            "def bench_query(store: GraphStore, scope: str, *, "
            "engine_questions: Path | None = None) -> dict[str, Any]",
        ),
        (
            "bench_load",
            NEW,
            "def bench_load(store: GraphStore, scope: str, *, sections: Sequence[str]) "
            "-> dict[str, Any]",
        ),
    ],
    "src/memini/extensions/qa.py": [
        (
            "trace_questions",
            NEW,
            "def trace_questions(store: GraphStore, questions: Path, out: Path, *, scope: str) "
            "-> Path",
        ),
        (
            "validate_report",
            NEW,
            "def validate_report(report: Path, *, expected: Path | None = None) -> list[str]",
        ),
    ],
    "src/memini/extensions/registry.py": [
        ("check_registry", NEW, "def check_registry(path: Path | None = None) -> list[str]"),
        (
            "guard_commit",
            NEW,
            "def guard_commit(hook: str, message_file: Path | None = None) -> int",
        ),
    ],
}

ROWS: list[tuple[str, str, str, str]] = [
    (file, qual, origin, sig) for file, rows in ROWS_TEXT.items() for qual, origin, sig in rows
]
NEW_ROWS = [row for row in ROWS if row[2] == NEW]
# the new rows a later ticket has implemented (no longer stubs): baseline-01-08 (setting),
# baseline-01-06 (write_links), baseline-01-02 (maybe_consolidate),
# baseline-03-14 (parse_python), baseline-17-05 (classify_by_keywords).
# They stay in NEW_ROWS; only the stub-only checks skip them.
_BUILT_FILE = Path(__file__).with_name("skeleton_built.txt")
_BUILT_ROWS = (
    {
        (x.split(" ", 1)[0], x.split(" ", 1)[1])
        for x in _BUILT_FILE.read_text(encoding="utf-8").splitlines()
        if " " in x
    }
    if _BUILT_FILE.is_file()
    else set()
)
IMPLEMENTED = frozenset(
    {
        ("src/memini/infra/runtime.py", "setting"),
        ("src/memini/infra/graph/corpus.py", "write_links"),
        ("src/memini/core/archrag/memory.py", "maybe_consolidate"),
        ("src/memini/core/ingest/structure.py", "parse_python"),
        ("src/memini/core/query/engine.py", "classify_by_keywords"),
        ("src/memini/infra/graph/corpus.py", "project_scope"),
    }
    # B-orchestrator-048: the merge step lists every row a merged ticket built
    | (_BUILT_ROWS & {(row[0], row[1]) for row in NEW_ROWS})
)
IMPLEMENTED_ROWS = [row for row in NEW_ROWS if (row[0], row[1]) in IMPLEMENTED]
STUB_ROWS = [row for row in NEW_ROWS if (row[0], row[1]) not in IMPLEMENTED]
MAIN_ROWS = [row for row in ROWS if row[2] == MAIN]

NEW_CLASSES = {
    "src/memini/infra/llm/providers.py": ("Provider", "OpenAICompatible", "Gemini", "Ollama"),
    "src/memini/infra/llm/client.py": ("ProviderChain",),
}

FORBIDDEN_DECORATORS = {"property", "staticmethod", "classmethod"}


def _module_name(file: str) -> str:
    return file.removeprefix("src/").removesuffix(".py").replace("/", ".")


def _tree(file: str) -> ast.Module:
    path = ROOT / file
    assert path.is_file(), f"{file} does not exist"
    return ast.parse(path.read_text(encoding="utf-8"), filename=file)


def _find(file: str, qual: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    tree = _tree(file)
    body: list[ast.stmt] = tree.body
    *owners, name = qual.split(".")
    for owner in owners:
        classes = [n for n in body if isinstance(n, ast.ClassDef) and n.name == owner]
        assert classes, f"{file}: class {owner} not found"
        body = classes[0].body
    found = [
        n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ]
    assert found, f"{file}: {qual} not found"
    return found[0]


def _row_node(sig: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    node = ast.parse(sig + ":\n    ...\n").body[0]
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    return node


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = set()
    for deco in node.decorator_list:
        target = deco.func if isinstance(deco, ast.Call) else deco
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _resolve(file: str, qual: str) -> Any:
    return pkgutil.resolve_name(f"{_module_name(file)}:{qual}")


def _ids(rows: list[tuple[str, str, str, str]]) -> list[str]:
    return [f"{file.removeprefix('src/memini/')}::{qual}" for file, qual, _, _ in rows]


# --- counts of the document --------------------------------------------------------------


def test_document_counts() -> None:
    assert len(ROWS) == 172
    assert len(ROWS_TEXT) == 27
    assert len(NEW_ROWS) == 136
    assert len(IMPLEMENTED_ROWS) == len(IMPLEMENTED)
    assert len(STUB_ROWS) + len(IMPLEMENTED_ROWS) == len(NEW_ROWS)
    assert len(MAIN_ROWS) == 36


# --- AC1: every file exists, imports, and holds the row with the exact signature ---------


@pytest.mark.parametrize("file", sorted(ROWS_TEXT))
def test_file_exists_and_imports(file: str) -> None:
    assert (ROOT / file).is_file(), f"{file} is missing"
    module = pkgutil.resolve_name(_module_name(file))
    assert module.__name__ == _module_name(file)


@pytest.mark.parametrize(("file", "qual", "origin", "sig"), ROWS, ids=_ids(ROWS))
def test_signature_matches_row(file: str, qual: str, origin: str, sig: str) -> None:
    node = _find(file, qual)
    row = _row_node(sig)
    assert type(node) is type(row), f"{qual}: async-ness differs from the row"
    assert node.name == row.name
    assert ast.dump(node.args) == ast.dump(row.args), f"{qual}: arguments differ from the row"
    assert node.returns is not None, f"{qual}: missing return annotation"
    assert row.returns is not None
    assert ast.dump(node.returns) == ast.dump(row.returns), f"{qual}: return annotation differs"
    assert not (_decorator_names(node) & FORBIDDEN_DECORATORS), f"{qual}: forbidden decorator"


@pytest.mark.parametrize(("file", "qual", "origin", "sig"), ROWS, ids=_ids(ROWS))
def test_row_resolves_at_runtime(file: str, qual: str, origin: str, sig: str) -> None:
    obj = _resolve(file, qual)
    assert callable(obj)
    if "." in qual:
        owner_name, method = qual.split(".")
        owner = _resolve(file, owner_name)
        assert inspect.isclass(owner)
        raw = inspect.getattr_static(owner, method)
        assert inspect.isfunction(raw), f"{qual} must be a plain method"


# --- done: no public function the document does not name -------------------------------


@pytest.mark.parametrize("file", sorted(ROWS_TEXT))
def test_no_unlisted_public_function(file: str) -> None:
    tree = _tree(file)
    named = {qual for qual, _, _ in ROWS_TEXT[file]}
    public = {
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
    }
    assert public <= named, f"{file}: unlisted public functions {sorted(public - named)}"


@pytest.mark.parametrize(
    ("file", "cls"),
    [(file, cls) for file, classes in NEW_CLASSES.items() for cls in classes]
    + [("src/memini/infra/graph/store.py", "GraphStore")],
)
def test_classes_hold_only_listed_public_methods(file: str, cls: str) -> None:
    tree = _tree(file)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    assert classes, f"{file}: class {cls} not found"
    named = {qual.split(".")[1] for qual, _, _ in ROWS_TEXT[file] if qual.startswith(cls + ".")}
    public = {
        n.name
        for n in classes[0].body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
    }
    assert public <= named, f"{cls}: unlisted public methods {sorted(public - named)}"


# --- AC2: every new row is a stub -------------------------------------------------------


def _is_not_implemented_raise(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Raise) or stmt.cause is not None or stmt.exc is None:
        return False
    exc = stmt.exc
    if isinstance(exc, ast.Call):
        exc = exc.func
    return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"


@pytest.mark.parametrize(("file", "qual", "origin", "sig"), STUB_ROWS, ids=_ids(STUB_ROWS))
def test_new_body_is_docstring_then_raise(file: str, qual: str, origin: str, sig: str) -> None:
    node = _find(file, qual)
    assert len(node.body) == 2, f"{qual}: body must be exactly a docstring and the raise"
    doc, raise_stmt = node.body
    assert isinstance(doc, ast.Expr)
    assert isinstance(doc.value, ast.Constant)
    assert isinstance(doc.value.value, str)
    first_line = doc.value.value.strip().splitlines()[0].strip() if doc.value.value.strip() else ""
    assert first_line, f"{qual}: docstring has no functionality line"
    assert _is_not_implemented_raise(raise_stmt), f"{qual}: must raise NotImplementedError"


def _call_args(func: Any, is_method: bool) -> tuple[list[Any], dict[str, Any]]:
    sig = inspect.signature(func)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    params = list(sig.parameters.values())
    if is_method:
        args.append(None)  # self
        params = params[1:]
    for p in params:
        if p.default is not inspect.Parameter.empty:
            continue
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            args.append(None)
        elif p.kind is p.KEYWORD_ONLY:
            kwargs[p.name] = None
    return args, kwargs


def _drive(result: Any) -> None:
    if inspect.iscoroutine(result):
        asyncio.run(result)
    elif hasattr(result, "__enter__"):
        with result:
            pass
    elif inspect.isasyncgen(result):
        asyncio.run(result.__anext__())
    elif hasattr(result, "__next__"):
        next(result)


@pytest.mark.parametrize(("file", "qual", "origin", "sig"), STUB_ROWS, ids=_ids(STUB_ROWS))
def test_new_row_raises_not_implemented(file: str, qual: str, origin: str, sig: str) -> None:
    func = _resolve(file, qual)
    is_method = "." in qual
    args, kwargs = _call_args(func, is_method)
    with pytest.raises(NotImplementedError):
        _drive(func(*args, **kwargs))


@pytest.mark.parametrize(
    ("file", "qual", "origin", "sig"), IMPLEMENTED_ROWS, ids=_ids(IMPLEMENTED_ROWS)
)
def test_implemented_row_is_no_longer_a_stub(file: str, qual: str, origin: str, sig: str) -> None:
    node = _find(file, qual)
    row = _row_node(sig)
    assert type(node) is type(row), f"{qual}: async-ness differs from the row"
    assert node.name == row.name
    assert ast.dump(node.args) == ast.dump(row.args), f"{qual}: arguments differ from the row"
    assert node.returns is not None and row.returns is not None
    assert ast.dump(node.returns) == ast.dump(row.returns), f"{qual}: return annotation differs"
    doc = ast.get_docstring(node)
    assert doc and doc.strip().splitlines()[0].strip(), f"{qual}: no functionality line"
    assert not any(
        isinstance(stmt, ast.Raise) and _is_not_implemented_raise(stmt) for stmt in ast.walk(node)
    ), f"{qual}: still raises NotImplementedError"


# --- AC3: the rows on main are unchanged -------------------------------------------------

# sha256 of ast.dump(def node) of each row as it is on main (decorators, docstring, body).
MAIN_BODY_SHA256: dict[str, str] = {
    "src/memini/infra/flags.py::document_authority": "eeb367a27ee339d598e3850d8cdae79a83c23d7db1a0aa54c9b324b307c64335",
    "src/memini/infra/flags.py::ingestion": "d5f392ebb2f72790d9b6fa5909824b04d0c14aadf947431adb095932abe2405a",
    "src/memini/infra/flags.py::kg_extraction": "71a9e63a2f0348c8e3117e27091d614befb00217c4040fdfee54785868bdc5a9",
    "src/memini/infra/flags.py::archrag_index": "e4f1629fe974d7ebe3557b217d6388ca79d5dd85ee5c09f9dfdba6becbeea167",
    "src/memini/infra/flags.py::archrag_retrieval": "c46178e710505bd00fcbbbc7b99542c47786ac6c1f6eb9cfb7ee98127a08625e",
    "src/memini/infra/paths.py::config_dir": "8b25802e04c15b2269796c9e87874f83ddf6d54715a1d2795191fbada5831333",
    "src/memini/infra/paths.py::schema_file": "378cbd24194ef2ec492bf37ef6c63dad17be15af3837b1d1449e26e8e1b5787c",
    "src/memini/infra/paths.py::prompts_dir": "6b8deca40e10c02883e3540023d6a1b9f94110860d6211553d2a7ffe9dbc2297",
    "src/memini/infra/graph/schema.py::load_schema": "d97b377716a464dd43ce34e78ba51c316af06940fd0cde24760c42cf0b2da885",
    "src/memini/infra/graph/schema.py::vector_index_name": "f03f07a55b10a1aaf7107ddb338a50c0c022437c39eb1a28250cd6a56776b1d7",
    "src/memini/infra/graph/schema.py::ensure_schema": "aee97941ca6ae2b4cae4f7c670bccb177d3451b6268ddd55135b345e0a05d764",
    "src/memini/infra/graph/store.py::get_driver": "3ab7c2f053ac30b8fe75e7d842bee2d8c2a7e39fd42bb5eaee5ef6d20ee0a5f8",
    "src/memini/infra/graph/store.py::close_driver": "2facc8061e9ea4fdef5bb275f7686a5a373f2c22231613f17123d48b02f94d54",
    "src/memini/infra/graph/store.py::GraphStore.connect": "34a220d5ad3e9d4c731eab95c532309054d846fc38013259bcf413cbe790a8d4",
    "src/memini/infra/graph/store.py::GraphStore.close": "39c6df15aa269d018fd7782761067f9f9a7dc1924781c9f64345011353cb6294",
    "src/memini/infra/graph/store.py::GraphStore.write": "b9bb27ae7465a2952edf532f792f6133ea923fe88c1880c82b42721a3b7fe562",
    "src/memini/infra/graph/store.py::GraphStore.supersede": "7e3aa0e8043142bb43399a47aaa79599d6741ac71ce4a801d8c8e80e4b1ea83f",
    "src/memini/infra/graph/store.py::write_vectors": "16a40fbaa34affb8eb473d9b38d844cc67e47fcc87ee2984872c6a2d4065b47d",
    "src/memini/infra/graph/store.py::delete": "77caa79162e482ae74a0b3b9ba7f2e6accceb0cab2359780161e95b631806c83",
    "src/memini/infra/graph/store.py::search_entities": "7fe5c7136bc7a182725ef9b8d293750b87dec1a6a432da45a706c6555ddf0ec8",
    "src/memini/infra/graph/store.py::search_communities": "55fb267b3ef390ac7c4135c7746de0f2289d8a4cc1b949e0dae53c05d67b739c",
    "src/memini/infra/graph/store.py::stats": "a1529f0197395a79ed5525a69e361213b2284037f2d3781cb6d69c58b423d546",
    "src/memini/core/archrag/index.py::similar_pass": "db5e86557ddf36f236148495e5d3ebda845761e323f9b9ffa4157f42506dc982",
    "src/memini/core/archrag/index.py::leiden_pass": "185c25216828af28b53daf6bdef31b3556b47303adb1678fbb6a7391a3bf2e71",
    "src/memini/core/archrag/index.py::grouping_weight": "cf34e6d2047cdc52dd321852913be66affb4e2777873ce2a625df7364fed334b",
    "src/memini/core/archrag/index.py::nearest_community": "9cbc3d210d59a36a470d317d31e1db48047a96970c9ac16671b7382d95128b5d",
    "src/memini/core/archrag/index.py::running_mean": "ccd6351fa2c94779273599c5c4aa2523e5942374f970f563c52ef5c5dcd9666d",
    "src/memini/core/archrag/index.py::consolidation_plan": "fa3384ed38a7ba0f3a40f256a4aa65660e810951d3b6f24b2c2b4c33399dcf17",
    "src/memini/core/archrag/index.py::should_consolidate": "4baa795e3d74f54ccfacf16eec6aa2df77224f3b43bb2409e5732e6c79ebd745",
    "src/memini/core/archrag/index.py::coherence": "97a73410d6d14876efc1bad55958363235c7aac8bd799c91d1be582e5af1622b",
    "src/memini/core/archrag/index.py::density": "80421e26d8dfa0b4228f1478685cf9962470a7e50a9f57448a2d448639360680",
    "src/memini/core/archrag/links.py::sequence_pairs": "38d21ff7f4fa235653e2b000c992e8d32df3ea5bcb17f86994e4b4e8656ac6e5",
    "src/memini/core/archrag/links.py::specific_labels": "b140b2b4bdc5c0be4d1fd439342ad82ea83f0353ad2de334863451bb974f98d5",
    "src/memini/core/archrag/links.py::normalise_type": "7dd4f15d3662e1503f8c3976cc81f12daa78c870a92bef5fcbd2bf77845a440d",
    "src/memini/core/archrag/links.py::merge_relations": "1c21c0c917f731647bb68bef3f48edc6f96603eb4a6f953afa6aadcf986ca97e",
    "src/memini/core/archrag/links.py::new_types": "bd76d0cd61135897886bc5bd295894058227d5cd8fc607f7b8f94125b3ced1fa",
}


def _main_key(file: str, qual: str) -> str:
    return f"{file}::{qual}"


def _raises_not_implemented(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.stmt) and _is_not_implemented_raise(sub) for sub in ast.walk(node)
    )


@pytest.mark.parametrize(("file", "qual", "origin", "sig"), MAIN_ROWS, ids=_ids(MAIN_ROWS))
def test_main_row_is_not_a_stub(file: str, qual: str, origin: str, sig: str) -> None:
    node = _find(file, qual)
    assert not _raises_not_implemented(node), f"{qual}: a main row must not raise NIE"
    real = [
        s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    assert real, f"{qual}: a main row must keep its body"


@pytest.mark.parametrize(("file", "qual", "origin", "sig"), MAIN_ROWS, ids=_ids(MAIN_ROWS))
def test_main_row_body_unchanged(file: str, qual: str, origin: str, sig: str) -> None:
    node = _find(file, qual)
    digest = hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()
    assert digest == MAIN_BODY_SHA256[_main_key(file, qual)], f"{qual}: body changed"
