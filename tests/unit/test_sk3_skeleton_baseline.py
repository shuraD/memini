# ruff: noqa: E501
"""Hidden acceptance tests of SK-3: the stubs of the approved skeleton document ``baseline``.

Source: ``01-SKELETON-baseline.md`` (172 function rows in 27 files). Every row is copied below as
``<id> <file> <qualified name> <def line>``; the tests compare it with the code the way the
orchestrator's machine comparison does (arguments, annotations, defaults and return annotation
by AST, spacing ignored; property, staticmethod and classmethod count as a difference; a public
function of a listed file that the document does not name is a difference).

AC1: every row exists in the code with its exact signature.
AC2: every function this task adds raises NotImplementedError when called (and its body is a
     docstring whose first line states its functionality, then the raise).
AC3: no function body that was on main changed.
done: the machine comparison reports no difference (the document marks no row APPROVED-FIX).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import pkgutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from memini.core.archrag import index, links

ROOT = Path(__file__).resolve().parents[2]

ROWS_TEXT = """
X01 src/memini/cli.py main def main(argv: list[str] | None = None) -> int
X02 src/memini/cli.py ingest def ingest(args: argparse.Namespace) -> int
X03 src/memini/cli.py extract def extract(args: argparse.Namespace) -> int
X04 src/memini/cli.py admin_reembed def admin_reembed(args: argparse.Namespace) -> int
X05 src/memini/cli.py admin_stats def admin_stats(args: argparse.Namespace) -> int
X06 src/memini/cli.py mem_add def mem_add(args: argparse.Namespace) -> int
X07 src/memini/cli.py mem_update def mem_update(args: argparse.Namespace) -> int
X08 src/memini/cli.py mem_delete def mem_delete(args: argparse.Namespace) -> int
X09 src/memini/cli.py mem_consolidate def mem_consolidate(args: argparse.Namespace) -> int
X20 src/memini/cli.py mem_search def mem_search(args: argparse.Namespace) -> int
X10 src/memini/cli.py ask def ask(args: argparse.Namespace) -> int
X11 src/memini/cli.py code_ingest def code_ingest(args: argparse.Namespace) -> int
X12 src/memini/cli.py code_backfill def code_backfill(args: argparse.Namespace) -> int
X13 src/memini/cli.py code_ask def code_ask(args: argparse.Namespace) -> int
X14 src/memini/cli.py code_validate def code_validate(args: argparse.Namespace) -> int
X15 src/memini/cli.py setup_grammars def setup_grammars(args: argparse.Namespace) -> int
X16 src/memini/cli.py bench def bench(args: argparse.Namespace) -> int
X17 src/memini/cli.py qa_trace def qa_trace(args: argparse.Namespace) -> int
X18 src/memini/cli.py qa_validate def qa_validate(args: argparse.Namespace) -> int
X19 src/memini/cli.py hooks def hooks(args: argparse.Namespace) -> int
M01 src/memini/mcp_server.py main def main() -> None
M02 src/memini/mcp_server.py memini_ask def memini_ask(question: str, scope: str | None = None, style: str = "chat", deep: bool = False, roles: bool = False) -> dict[str, Any]
M03 src/memini/mcp_server.py memini_delete def memini_delete(unit_id: str | None = None, where: dict[str, Any] | None = None, purge_scope: bool = False, hard: bool = False, scope: str | None = None) -> dict[str, int]
M04 src/memini/mcp_server.py memini_stats def memini_stats(scope: str | None = None) -> dict[str, Any]
M05 src/memini/mcp_server.py memini_get_artifact def memini_get_artifact(artifact_id: str, scope: str | None = None) -> dict[str, Any]
M06 src/memini/mcp_server.py memini_vector_search def memini_vector_search(query_text: str, scope: str | None = None, where: dict[str, Any] | None = None, top_k: int = 10, structural: bool = False, domain: str | None = None, memory_type: str | None = None) -> list[dict[str, Any]]
M07 src/memini/mcp_server.py memini_list_units def memini_list_units(scope: str | None = None, where: dict[str, Any] | None = None, fields: list[str] | None = None, limit: int = 1000) -> list[dict[str, Any]]
FL1 src/memini/infra/flags.py document_authority def document_authority() -> bool
FL2 src/memini/infra/flags.py ingestion def ingestion() -> bool
FL3 src/memini/infra/flags.py kg_extraction def kg_extraction() -> bool
FL4 src/memini/infra/flags.py archrag_index def archrag_index() -> bool
FL5 src/memini/infra/flags.py archrag_retrieval def archrag_retrieval() -> bool
PA1 src/memini/infra/paths.py config_dir def config_dir() -> Path
PA2 src/memini/infra/paths.py schema_file def schema_file() -> Path
PA3 src/memini/infra/paths.py prompts_dir def prompts_dir() -> Path
S01 src/memini/infra/runtime.py setting def setting(section: str, key: str, env: str | None, default: Any, cast: Callable[[str], Any] = str) -> Any
S02 src/memini/infra/runtime.py refuse_production_host def refuse_production_host(action: str) -> None
S03 src/memini/infra/runtime.py open_store def open_store(*, guard: bool, scope: str | None = None, project: str | None = None) -> tuple[GraphStore, str]
TL1 src/memini/infra/telemetry.py span def span(name: str, **fields: Any) -> Iterator[dict[str, Any]]
TL2 src/memini/infra/telemetry.py recording def recording(*, profile: Sequence[Any] = (), texts: bool = False) -> Iterator[list[dict[str, Any]]]
SC1 src/memini/infra/graph/schema.py load_schema def load_schema(path: Path | None = None) -> GraphSchema
SC2 src/memini/infra/graph/schema.py vector_index_name def vector_index_name(label: str, prop: str) -> str
SC3 src/memini/infra/graph/schema.py ensure_schema def ensure_schema(driver: neo4j.Driver, schema: GraphSchema, dimension: int, database: str | None = None) -> None
ST1 src/memini/infra/graph/store.py get_driver def get_driver() -> neo4j.Driver
ST2 src/memini/infra/graph/store.py close_driver def close_driver() -> None
ST3 src/memini/infra/graph/store.py GraphStore.connect def connect(self) -> GraphStore
ST4 src/memini/infra/graph/store.py GraphStore.close def close(self) -> None
ST5 src/memini/infra/graph/store.py GraphStore.write def write(self, label: str, scope: str, items: Sequence[Mapping[str, Any]], *, updated_by: str) -> list[str]
ST6 src/memini/infra/graph/store.py GraphStore.supersede def supersede(self, label: str, scope: str, new_id: str, old_id: str, *, updated_by: str) -> None
ST7 src/memini/infra/graph/store.py write_vectors def write_vectors(driver: neo4j.Driver, label: str, prop: str, scope: str, vectors: Mapping[str, Sequence[float]], *, database: str | None = None) -> int
ST8 src/memini/infra/graph/store.py delete def delete(driver: neo4j.Driver, scope: str, *, node_id: str | None = None, hard: bool = False, database: str | None = None) -> int
ST9 src/memini/infra/graph/store.py search_entities def search_entities(driver: neo4j.Driver, index_name: str, scope: str, vector: Sequence[float], *, top_k: int = 10, level: int | None = None, domain: str | None = None, database: str | None = None) -> list[tuple[str, float]]
ST10 src/memini/infra/graph/store.py search_communities def search_communities(driver: neo4j.Driver, index_name: str, scope: str, vector: Sequence[float], *, top_k: int = 10, level: int | None = None, domain: str | None = None, database: str | None = None) -> list[tuple[str, float]]
ST11 src/memini/infra/graph/store.py stats def stats(driver: neo4j.Driver, scope: str, *, database: str | None = None) -> dict[str, Any]
ST13 src/memini/infra/graph/store.py forget def forget(store: GraphStore, scope: str, *, node_id: str | None = None, where: Mapping[str, Any] | None = None, purge_scope: bool = False, hard: bool = False) -> dict[str, int]
ST14 src/memini/infra/graph/store.py search_units def search_units(store: GraphStore, scope: str, *, text: str | None = None, where: Mapping[str, Any] | None = None, fields: Sequence[str] = (), index: str | None = None, top_k: int = 10) -> list[dict[str, Any]]
ST15 src/memini/infra/graph/store.py census def census(store: GraphStore, scope: str, *, all_projects: bool = False) -> dict[str, Any]
ST16 src/memini/infra/graph/store.py write_units def write_units(store: GraphStore, label: str, scope: str, units: Sequence[Mapping[str, Any]], *, updated_by: str) -> list[str]
CP1 src/memini/infra/graph/corpus.py register_artifact def register_artifact(store: GraphStore, scope: str, artifact: Mapping[str, Any], chunk_ids: Sequence[str], *, updated_by: str, structure: Mapping[str, Any] | None = None) -> str
CP2 src/memini/infra/graph/corpus.py compose_artifact def compose_artifact(store: GraphStore, scope: str, artifact_id: str) -> dict[str, Any] | None
CP3 src/memini/infra/graph/corpus.py select_artifacts def select_artifacts(store: GraphStore, scope: str, *, only: Sequence[str] = (), force: bool = False, limit: int = 0) -> list[dict[str, Any]]
CP4 src/memini/infra/graph/corpus.py write_links def write_links(store: GraphStore, scope: str, rel: str, rows: Sequence[Mapping[str, Any]]) -> int
CP5 src/memini/infra/graph/corpus.py read_units def read_units(store: GraphStore, scope: str, label: str, fields: Sequence[str], *, where: Mapping[str, Any] | None = None, limit: int = 0) -> list[dict[str, Any]]
CP6 src/memini/infra/graph/corpus.py vocabulary def vocabulary(store: GraphStore, scope: str) -> dict[str, list[str]]
CP7 src/memini/infra/graph/corpus.py project_scope def project_scope(store: GraphStore, *, scope: str | None = None, project: str | None = None, updated_by: str = "gateway") -> str
P01 src/memini/infra/llm/providers.py Provider.post def post(self, path: str, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]
P02 src/memini/infra/llm/providers.py OpenAICompatible.generate def generate(self, request: Request) -> Reply
P03 src/memini/infra/llm/providers.py Gemini.generate def generate(self, request: Request) -> Reply
P04 src/memini/infra/llm/providers.py Ollama.generate def generate(self, request: Request) -> Reply
P05 src/memini/infra/llm/providers.py Ollama.embed def embed(self, texts: Sequence[str]) -> list[list[float]]
P06 src/memini/infra/llm/providers.py Gemini.embed def embed(self, texts: Sequence[str]) -> list[list[float]]
P07 src/memini/infra/llm/providers.py load_providers def load_providers(path: Path | None = None) -> list[Provider]
G1 src/memini/infra/llm/client.py generate def generate(prompt: str, *, model: str | None = None, tag: str = "", schema: dict[str, Any] | None = None, temperature: float = 0.0, timeout: float | None = None) -> Reply
G2 src/memini/infra/llm/client.py in_worker async def in_worker(call: Callable[..., T], /, *args: Any, **kwargs: Any) -> T
G3 src/memini/infra/llm/client.py cache_lookup def cache_lookup(table: str, keys: Sequence[str]) -> dict[str, Any]
G4 src/memini/infra/llm/client.py cache_store def cache_store(table: str, values: Mapping[str, Any]) -> None
G5 src/memini/infra/llm/client.py cache_clear def cache_clear(table: str, *, path: Path | None = None) -> None
G6 src/memini/infra/llm/client.py ProviderChain.generate def generate(self, request: Request) -> Reply
G7 src/memini/infra/llm/client.py classify_error def classify_error(error: Exception) -> str
E1 src/memini/infra/llm/client.py embed_whole def embed_whole(texts: Sequence[str], *, batch: int = 100, fail_open: bool = False) -> list[list[float] | None]
E2 src/memini/infra/llm/client.py embed_texts def embed_texts(texts: Sequence[str]) -> list[list[float]]
E3 src/memini/infra/llm/client.py embedding_dimension def embedding_dimension() -> int
J1 src/memini/infra/llm/json_reply.py ask_json def ask_json(ask: Callable[[str], str], prompt: str, schema: Mapping[str, Any], *, key: str | None = None) -> JsonResult
J2 src/memini/infra/llm/json_reply.py aask_json async def aask_json(ask: Callable[[str], Awaitable[str]], prompt: str, schema: Mapping[str, Any], *, key: str | None = None) -> JsonResult
J3 src/memini/infra/llm/json_reply.py parse_json def parse_json(text: str, schema: Mapping[str, Any] | None = None, *, key: str | None = None) -> JsonResult
J4 src/memini/infra/llm/json_reply.py salvage_items def salvage_items(text: str, key: str | None = None) -> list[Any]
J5 src/memini/infra/llm/json_reply.py validate def validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]
IX1 src/memini/core/archrag/index.py similar_pass def similar_pass(gds: Any, scope: str, *, top_k: int = 10, cutoff: float = 0.7, seed: int = 42) -> None
IX2 src/memini/core/archrag/index.py leiden_pass def leiden_pass(gds: Any, scope: str, level: int, *, resolutions: Sequence[float] = (4.0, 1.0, 0.25), seed: int = 42) -> None
IX3 src/memini/core/archrag/index.py grouping_weight def grouping_weight(content: float, structure: float, *, mode: str, blend: float = 0.5) -> float
IX4 src/memini/core/archrag/index.py nearest_community def nearest_community(vector: Sequence[float], centroids: Mapping[str, Sequence[float]], *, threshold: float = 0.60) -> str | None
IX5 src/memini/core/archrag/index.py running_mean def running_mean(centroid: Sequence[float], size: int, vector: Sequence[float]) -> list[float]
IX6 src/memini/core/archrag/index.py consolidation_plan def consolidation_plan(*, has_hierarchy: bool, drift: float, unplaced: int, drift_threshold: float = 0.75) -> Plan
IX7 src/memini/core/archrag/index.py should_consolidate def should_consolidate(*, seconds_since_last: float, writes_since_last: int, dirty_share: float, max_seconds: float, max_writes: int, max_dirty_share: float) -> bool
IX8 src/memini/core/archrag/index.py coherence def coherence(vectors: Sequence[Sequence[float]]) -> float
IX9 src/memini/core/archrag/index.py density def density(members: int, internal_edges: int) -> float
LN1 src/memini/core/archrag/links.py sequence_pairs def sequence_pairs(entity_ids: Sequence[str]) -> list[tuple[str, str]]
LN2 src/memini/core/archrag/links.py specific_labels def specific_labels(labels_by_artifact: Mapping[str, Iterable[str]], min_artifacts: int = 2, max_share: float = 0.2) -> set[str]
LN3 src/memini/core/archrag/links.py normalise_type def normalise_type(name: str) -> str
LN4 src/memini/core/archrag/links.py merge_relations def merge_relations(relations: Iterable[Relation], origin_rank: Sequence[str]) -> list[Relation]
LN5 src/memini/core/archrag/links.py new_types def new_types(types: Iterable[str], vocabulary: Iterable[str]) -> list[str]
LK1 src/memini/core/archrag/links.py link_all def link_all(store: GraphStore, scope: str, *, strategies: Sequence[str] | None = None) -> int
LK2 src/memini/core/archrag/links.py link_references def link_references(entities: Sequence[Mapping[str, Any]]) -> list[Relation]
LK3 src/memini/core/archrag/links.py link_statements def link_statements(entities: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> list[Relation]
LK4 src/memini/core/archrag/links.py link_by_labels def link_by_labels(entities: Sequence[Mapping[str, Any]], labels_by_artifact: Mapping[str, Sequence[str]], *, threshold: float) -> list[Relation]
LK5 src/memini/core/archrag/links.py link_cross_domain def link_cross_domain(entities: Sequence[Mapping[str, Any]], *, threshold: float) -> list[Relation]
LK6 src/memini/core/archrag/links.py confirm_cross_file def confirm_cross_file(entities: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> list[Relation]
LK7 src/memini/core/archrag/links.py resolve_code_links def resolve_code_links(entities: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]
LK8 src/memini/core/archrag/links.py write_relations def write_relations(store: GraphStore, scope: str, relations: Sequence[Relation]) -> int
U1 src/memini/core/archrag/memory.py ingest_units def ingest_units(store: GraphStore, scope: str, items: Sequence[Mapping[str, Any]], *, label: str | None = None, updated_by: str = "api") -> list[str]
H5 src/memini/core/archrag/memory.py attach_unit def attach_unit(store: GraphStore, scope: str, unit_id: str, vector: Sequence[float]) -> str | None
H6 src/memini/core/archrag/memory.py maybe_consolidate def maybe_consolidate(store: GraphStore, scope: str) -> bool
H1 src/memini/core/archrag/memory.py consolidate def consolidate(store: GraphStore, scope: str, *, full: bool = False) -> dict[str, Any]
H7 src/memini/core/archrag/memory.py refresh_community_metrics def refresh_community_metrics(store: GraphStore, scope: str) -> dict[str, Any]
H2 src/memini/core/archrag/memory.py build_hierarchy def build_hierarchy(store: GraphStore, scope: str) -> int
H3 src/memini/core/archrag/memory.py link_communities def link_communities(store: GraphStore, scope: str, level: int) -> int
H4 src/memini/core/archrag/memory.py summarize_communities def summarize_communities(store: GraphStore, scope: str, *, level: int | None = None, only_dirty: bool = True) -> int
T1 src/memini/core/ingest/tree.py ingest_tree def ingest_tree(store: GraphStore | None, root: Path, scope: str, *, project: str, limit: int = 0, verify: bool = False, categorize_only: Path | None = None, retire_reason: str | None = None) -> dict[str, int]
T2 src/memini/core/ingest/tree.py walk_files def walk_files(root: Path, *, extensions: Sequence[str], skip_dirs: Sequence[str], limit: int = 0) -> list[tuple[Path, str]]
T3 src/memini/core/ingest/tree.py detect_document def detect_document(text: str, path: str) -> dict[str, str]
T4 src/memini/core/ingest/tree.py chunk_text def chunk_text(text: str, max_chars: int = 4000) -> list[str]
T5 src/memini/core/ingest/tree.py index_artifacts def index_artifacts(store: GraphStore, scope: str, artifacts: Sequence[Mapping[str, Any]], *, workers: int = 4) -> list[dict[str, Any]]
K1 src/memini/core/ingest/categorize.py categorize_files def categorize_files(files: Sequence[tuple[Path, str]], vocabulary: Mapping[str, Sequence[str]], *, retire_reason: str | None = None) -> list[dict[str, Any]]
K2 src/memini/core/ingest/categorize.py build_outline def build_outline(text: str, path: str, budget: int) -> str
K3 src/memini/core/ingest/categorize.py generate_persona def generate_persona(path: str, text: str, domains: Sequence[str]) -> dict[str, Any]
K4 src/memini/core/ingest/categorize.py load_personas def load_personas(*, retire_reason: str | None = None) -> list[dict[str, Any]]
SP1 src/memini/core/ingest/structure.py parse_structure def parse_structure(text: str, path: str, *, mode: str | None = None) -> dict[str, Any] | None
SP2 src/memini/core/ingest/structure.py parse_python def parse_python(text: str, path: str) -> dict[str, Any]
SP3 src/memini/core/ingest/structure.py parse_javascript def parse_javascript(text: str, path: str) -> dict[str, Any]
SP4 src/memini/core/ingest/structure.py parse_tree_sitter def parse_tree_sitter(text: str, path: str) -> dict[str, Any]
SP7 src/memini/core/ingest/structure.py parse_markup def parse_markup(text: str, path: str) -> dict[str, Any]
SP5 src/memini/core/ingest/structure.py cut_windows def cut_windows(text: str, file_type: str, budget: int, *, spans: Sequence[tuple[int, int, int]] = (), structure_aligned: bool = False) -> list[dict[str, Any]]
SP6 src/memini/core/ingest/structure.py prefetch_grammars def prefetch_grammars(languages: Sequence[str] = (), *, check: bool = False) -> dict[str, Any]
EX1 src/memini/core/ingest/extract.py extract_scope def extract_scope(store: GraphStore, scope: str, *, only: Sequence[str] = (), limit: int = 0, force: bool = False, stamp_only: bool = False, relink_only: bool = False) -> dict[str, Any]
EX5 src/memini/core/ingest/extract.py extract_artifact def extract_artifact(store: GraphStore, scope: str, artifact: Mapping[str, Any], text: str, persona: Mapping[str, Any], *, drop_fallbacks: bool = False, chain_kind: str | None = None) -> dict[str, Any]
EX2 src/memini/core/ingest/extract.py extract_entities async def extract_entities(windows: Sequence[Mapping[str, Any]], persona: Mapping[str, Any], *, vocabulary: Mapping[str, Sequence[str]], labels: Sequence[str], parser_entities: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]
EX3 src/memini/core/ingest/extract.py store_entities def store_entities(store: GraphStore, scope: str, artifact_id: str, entities: Sequence[Mapping[str, Any]], *, updated_by: str, chain_kind: str | None = None) -> list[str]
EX4 src/memini/core/ingest/extract.py write_code_edges def write_code_edges(store: GraphStore, scope: str, edges: Sequence[Mapping[str, Any]]) -> int
EN1 src/memini/core/ingest/entities.py validate_entities def validate_entities(replies: Sequence[Mapping[str, Any]], artifact_id: str, source: str) -> list[dict[str, Any]]
EN2 src/memini/core/ingest/entities.py extract_relations def extract_relations(entities: Sequence[Mapping[str, Any]], replies: Sequence[Mapping[str, Any]], source: str) -> list[Relation]
EN3 src/memini/core/ingest/entities.py derive_labels def derive_labels(artifact: Mapping[str, Any], topics: Sequence[str]) -> list[str]
EN4 src/memini/core/ingest/entities.py attribute_text def attribute_text(entity: Mapping[str, Any], labels: Sequence[str]) -> str
EN5 src/memini/core/ingest/entities.py embed_entities def embed_entities(entities: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> list[dict[str, Any]]
EN6 src/memini/core/ingest/entities.py reembed_scope def reembed_scope(store: GraphStore, scope: str) -> int
QE1 src/memini/core/query/engine.py answer_question def answer_question(store: GraphStore, question: str, *, scope: str, mode: str | None = None, style: str = "chat", deep: bool = False, roles: bool = False, context_only: bool = False, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]
QE2 src/memini/core/query/engine.py classify_question def classify_question(question: str, vocabulary: Mapping[str, Sequence[str]], *, use_llm: bool = True) -> dict[str, Any]
QE3 src/memini/core/query/engine.py classify_by_keywords def classify_by_keywords(question: str, vocabulary: Mapping[str, Sequence[str]]) -> dict[str, Any]
QE4 src/memini/core/query/engine.py route_question def route_question(question: str, params: Mapping[str, Any], *, forced: str | None = None) -> str
R1 src/memini/core/query/retrieve.py retrieve def retrieve(store: GraphStore, scope: str, question: str, params: Mapping[str, Any], route: str) -> list[dict[str, Any]]
R2 src/memini/core/query/retrieve.py structured_documents def structured_documents(store: GraphStore, scope: str, question: str, params: Mapping[str, Any]) -> list[dict[str, Any]]
R3 src/memini/core/query/retrieve.py community_members def community_members(store: GraphStore, scope: str, vector: Sequence[float], params: Mapping[str, Any]) -> list[dict[str, Any]]
R4 src/memini/core/query/retrieve.py community_summaries def community_summaries(store: GraphStore, scope: str, vector: Sequence[float], params: Mapping[str, Any]) -> list[dict[str, Any]]
R5 src/memini/core/query/retrieve.py entity_search def entity_search(store: GraphStore, scope: str, vector: Sequence[float], params: Mapping[str, Any]) -> list[dict[str, Any]]
R6 src/memini/core/query/retrieve.py enumerate_units def enumerate_units(store: GraphStore, scope: str, question: str, params: Mapping[str, Any]) -> list[dict[str, Any]]
AN1 src/memini/core/query/answer.py filter_results def filter_results(results: Sequence[Mapping[str, Any]], question: str, *, route: str) -> list[dict[str, Any]]
AN2 src/memini/core/query/answer.py build_context def build_context(results: Sequence[Mapping[str, Any]], *, route: str) -> str
AN3 src/memini/core/query/answer.py generate_answer def generate_answer(question: str, context: str, results: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> dict[str, Any]
AN4 src/memini/core/query/answer.py confidence def confidence(results: Sequence[Mapping[str, Any]]) -> float
AN5 src/memini/core/query/answer.py render_table def render_table(question: str, results: Sequence[Mapping[str, Any]]) -> str
CG1 src/memini/extensions/codegraph.py ingest_code_graph def ingest_code_graph(store: GraphStore, scope: str, graph_json: Path, *, joern_dir: Path | None = None, judge: bool = False) -> dict[str, Any]
CG2 src/memini/extensions/codegraph.py judge_guards def judge_guards(store: GraphStore, scope: str, *, limit: int = 0) -> int
CG3 src/memini/extensions/codegraph.py backfill_code_graph def backfill_code_graph(store: GraphStore, scope: str, graph_json: Path, *, guards: bool = False) -> dict[str, int]
CG4 src/memini/extensions/codegraph.py analyze_code_graph def analyze_code_graph(question: str, *, store: GraphStore | None = None, scope: str | None = None, graph_json: Path | None = None, sample: int = 8) -> dict[str, Any]
B1 src/memini/extensions/bench.py run_bench def run_bench(store: GraphStore, corpus: Path, *, project: str | None = None, sections: Sequence[str] = ("index", "memory", "query"), limit: int = 200, engine_questions: Path | None = None) -> dict[str, Any]
B2 src/memini/extensions/bench.py bench_index def bench_index(store: GraphStore, scope: str, items: Sequence[tuple[str, str]]) -> dict[str, Any]
B3 src/memini/extensions/bench.py bench_memory def bench_memory(store: GraphStore, scope: str, items: Sequence[tuple[str, str]], *, checkpoints: Sequence[int] = (50, 100, 200)) -> dict[str, Any]
B4 src/memini/extensions/bench.py bench_query def bench_query(store: GraphStore, scope: str, *, engine_questions: Path | None = None) -> dict[str, Any]
B5 src/memini/extensions/bench.py bench_load def bench_load(store: GraphStore, scope: str, *, sections: Sequence[str]) -> dict[str, Any]
QA1 src/memini/extensions/qa.py trace_questions def trace_questions(store: GraphStore, questions: Path, out: Path, *, scope: str) -> Path
QA2 src/memini/extensions/qa.py validate_report def validate_report(report: Path, *, expected: Path | None = None) -> list[str]
RG1 src/memini/extensions/registry.py check_registry def check_registry(path: Path | None = None) -> list[str]
RG2 src/memini/extensions/registry.py guard_commit def guard_commit(hook: str, message_file: Path | None = None) -> int
"""

# the rows whose function is on main (their bodies must not change)
_MAIN_COUNTS = {"FL": 5, "PA": 3, "SC": 3, "ST": 11, "IX": 9, "LN": 5}
ON_MAIN = frozenset(f"{p}{i}" for p, n in _MAIN_COUNTS.items() for i in range(1, n + 1))

_KINDS = {"property", "cached_property", "staticmethod", "classmethod"}
_Def = ast.FunctionDef | ast.AsyncFunctionDef


def _rows() -> list[tuple[str, str, str, str]]:
    rows = []
    for line in ROWS_TEXT.strip().splitlines():
        ident, file, name, signature = line.split(" ", 3)
        rows.append((ident, file, name, signature))
    return rows


ROWS = _rows()
BY_ID = {r[0]: r for r in ROWS}
NEW_IDS = [r[0] for r in ROWS if r[0] not in ON_MAIN]
# the new rows a later ticket has implemented (no longer stubs): baseline-01-08 (S01 setting),
# baseline-01-06 (CP4 write_links), baseline-01-02 (H6 maybe_consolidate),
# baseline-03-14 (SP2 parse_python), baseline-17-05 (QE3 classify_by_keywords),
# baseline-02-03 (CP7 project_scope), baseline-14-02 (ST14 search_units).
# They stay in NEW_IDS; only the stub-only checks skip them.
# B-orchestrator-048: the merge step lists every row a merged ticket built in skeleton_built.txt
_BUILT_FILE = Path(__file__).with_name("skeleton_built.txt")
_BUILT = (
    {tuple(x.split(" ", 1)) for x in _BUILT_FILE.read_text(encoding="utf-8").splitlines() if x}
    if _BUILT_FILE.is_file()
    else set()
)
_BY_ROW = {(r[1], r[2]): r[0] for r in ROWS}
IMPLEMENTED = frozenset(
    {"S01", "CP4", "H6", "SP2", "QE3", "CP7", "ST14"}
    | {_BY_ROW[k] for k in _BUILT if k in _BY_ROW and _BY_ROW[k] in NEW_IDS}
)
STUB_IDS = [i for i in NEW_IDS if i not in IMPLEMENTED]
FILES = list(dict.fromkeys(r[1] for r in ROWS))


def _defs(tree: ast.AST, prefix: str = "") -> dict[str, _Def]:
    found: dict[str, _Def] = {}
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, _Def):
            found[prefix + node.name] = node
        elif isinstance(node, ast.ClassDef):
            found.update(_defs(node, f"{prefix}{node.name}."))
    return found


def _contract(node: _Def) -> str:
    returns = ast.dump(node.returns) if node.returns else ""
    kinds = sorted({ast.unparse(d).rpartition(".")[2] for d in node.decorator_list} & _KINDS)
    return f"{kinds} {type(node).__name__} {ast.dump(node.args)} -> {returns}"


def _wanted(signature: str) -> _Def:
    node = ast.parse(signature + ": ...").body[0]
    assert isinstance(node, _Def)
    return node


def _code_defs(file: str) -> dict[str, _Def]:
    path = ROOT / file
    assert path.is_file(), f"{file}: the file is missing"
    return _defs(ast.parse(path.read_text(encoding="utf-8")))


def _module(file: str) -> str:
    return file.removeprefix("src/").removesuffix(".py").replace("/", ".")


def _function(ident: str) -> Any:
    _, file, name, _ = BY_ID[ident]
    return pkgutil.resolve_name(f"{_module(file)}:{name}")


def _is_stub(node: _Def) -> bool:
    body = node.body
    if len(body) != 2:
        return False
    first, second = body
    doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
    if not (doc and isinstance(first.value.value, str)):  # type: ignore[union-attr]
        return False
    if not isinstance(second, ast.Raise) or second.exc is None:
        return False
    exc = second.exc.func if isinstance(second.exc, ast.Call) else second.exc
    return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"


def _differences() -> list[str]:
    """The machine comparison: every difference between the rows and the code."""
    found: list[str] = []
    for file in FILES:
        mine = {r[2]: r for r in ROWS if r[1] == file}
        path = ROOT / file
        if not path.is_file():
            found.append(f"{file}: the file is missing ({len(mine)} functions)")
            continue
        try:
            defs = _defs(ast.parse(path.read_text(encoding="utf-8")))
        except SyntaxError as exc:
            found.append(f"{file}: the file does not parse: {exc}")
            continue
        for name, (ident, _, _, signature) in mine.items():
            if name not in defs:
                found.append(f"{ident} {file} {name}: the function is missing")
            elif _contract(_wanted(signature)) != _contract(defs[name]):
                found.append(f"{ident} {file} {name}: the signature differs")
        found += [
            f"{file} {name}: a public function the document does not name"
            for name in defs
            if name not in mine and not any(p.startswith("_") for p in name.split("."))
        ]
    return found


def test_rows_copied_from_the_document() -> None:
    assert len(ROWS) == 172
    assert len(FILES) == 27
    assert len(BY_ID) == 172
    assert len(ON_MAIN) == 36
    assert set(BY_ID) >= ON_MAIN


# AC1: every row of the document exists in the code with its exact signature.
@pytest.mark.parametrize("ident", [r[0] for r in ROWS])
def test_ac1_row_exists_with_exact_signature(ident: str) -> None:
    _, file, name, signature = BY_ID[ident]
    defs = _code_defs(file)
    assert name in defs, f"{ident}: {file} has no {name}"
    assert _contract(defs[name]) == _contract(_wanted(signature)), (
        f"{ident}: {name} differs from `{signature}`"
    )


# AC1: a method row is a method of its class, and every file of the document imports.
@pytest.mark.parametrize("file", FILES)
def test_ac1_every_file_imports_and_holds_its_functions(file: str) -> None:
    for ident, f, name, _ in ROWS:
        if f != file:
            continue
        fn = _function(ident)
        assert callable(fn), f"{ident}: {name} is not callable"
        if "." in name:
            cls = _function(ident).__qualname__
            assert cls == name, f"{ident}: {name} is defined as {cls}"


def _call_args(fn: Any) -> tuple[list[Any], dict[str, Any]]:
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for p in inspect.signature(fn).parameters.values():
        if p.default is not inspect.Parameter.empty:
            continue
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            args.append(None)
        elif p.kind is p.KEYWORD_ONLY:
            kwargs[p.name] = None
    return args, kwargs


def _drive(fn: Any) -> None:
    args, kwargs = _call_args(fn)
    result = fn(*args, **kwargs)
    if inspect.iscoroutine(result):
        asyncio.run(result)
    elif isinstance(result, contextlib.AbstractContextManager):
        with result:
            pass
    elif isinstance(result, Iterator):
        next(result)


# AC2: every function this task adds raises NotImplementedError when called.
@pytest.mark.parametrize("ident", STUB_IDS)
def test_ac2_new_function_raises_not_implemented(ident: str) -> None:
    fn = _function(ident)
    with pytest.raises(NotImplementedError):
        _drive(fn)


# AC2: the body of every added function is its docstring (functionality line first), then the raise.
@pytest.mark.parametrize("ident", STUB_IDS)
def test_ac2_new_function_body_is_docstring_then_raise(ident: str) -> None:
    _, file, name, _ = BY_ID[ident]
    node = _code_defs(file)[name]
    doc = ast.get_docstring(node)
    assert doc, f"{ident}: {name} has no docstring"
    first = doc.strip().splitlines()[0].strip()
    assert len(first.split()) >= 3, f"{ident}: docstring first line is not a functionality line"
    assert _is_stub(node), f"{ident}: {name} body is not only the docstring and the raise"


# AC3: no function body that was on main changed: still real code, not a stub.
@pytest.mark.parametrize("ident", sorted(ON_MAIN))
def test_ac3_main_function_is_not_a_stub(ident: str) -> None:
    _, file, name, _ = BY_ID[ident]
    node = _code_defs(file)[name]
    assert not _is_stub(node), f"{ident}: {name} on main was replaced by a stub"
    assert not any(
        isinstance(n, ast.Raise)
        and n.exc is not None
        and "NotImplementedError" in ast.unparse(n.exc)
        for n in ast.walk(node)
    ), f"{ident}: {name} on main now raises NotImplementedError"


# An implemented row keeps its docstring and is real code: not a stub, no NotImplementedError.
@pytest.mark.parametrize("ident", sorted(IMPLEMENTED))
def test_implemented_row_is_no_longer_a_stub(ident: str) -> None:
    assert ident in NEW_IDS, f"{ident}: not a new row of the skeleton"
    _, file, name, signature = BY_ID[ident]
    node = _code_defs(file)[name]
    assert _contract(node) == _contract(_wanted(signature)), (
        f"{ident}: {name} differs from the frozen `{signature}`"
    )
    doc = ast.get_docstring(node)
    assert doc, f"{ident}: {name} has no docstring"
    assert len(doc.strip().splitlines()[0].split()) >= 3, f"{ident}: no functionality line"
    assert not _is_stub(node), f"{ident}: {name} is still a stub"
    assert not any(
        isinstance(n, ast.Raise)
        and n.exc is not None
        and "NotImplementedError" in ast.unparse(n.exc)
        for n in ast.walk(node)
    ), f"{ident}: {name} still raises NotImplementedError"


# AC3: the pure functions on main still behave as on main.
def test_ac3_main_pure_functions_behave_as_before() -> None:
    assert index.density(4, 3) == 0.5
    assert index.density(1, 0) == 0.0
    assert index.running_mean([1.0, 3.0], 1, [3.0, 5.0]) == [2.0, 4.0]
    assert index.running_mean([9.0], 0, [2.0]) == [2.0]
    assert index.coherence([]) == 0.0
    assert index.coherence([[1.0, 0.0]]) == 1.0
    assert index.should_consolidate(
        seconds_since_last=0.0,
        writes_since_last=5,
        dirty_share=0.0,
        max_seconds=10.0,
        max_writes=5,
        max_dirty_share=1.0,
    )
    assert links.sequence_pairs(["a", "a", "b", "a", "b"]) == [("a", "b"), ("b", "a")]
    assert links.normalise_type(" a-b  c ") == "A_B_C"
    assert links.specific_labels({"x": ["l", "l"], "y": ["l"], "z": []}, 2, 1.0) == {"l"}


# AC3: the flags and paths on main still answer without raising.
@pytest.mark.parametrize("ident", ["FL1", "FL2", "FL3", "FL4", "FL5", "PA1", "PA2", "PA3"])
def test_ac3_main_flags_and_paths_still_answer(ident: str) -> None:
    value = _function(ident)()
    assert isinstance(value, bool | Path)


# done: the machine comparison of the document with the code reports no difference
# (the document marks no row as changed by an approved fix, so none is excused).
def test_done_machine_comparison_reports_no_difference() -> None:
    assert _differences() == []
