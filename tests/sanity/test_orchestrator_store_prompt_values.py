"""The schema-design prompt takes the store's language and examples from the configured store.
Pure: configuration only, no store connection, no engine run.
"""

from __future__ import annotations

import re
from pathlib import Path

from tools.orchestrator import config, engine, skeletonstage

ROOT = Path(__file__).resolve().parents[2]
OTHER = {
    "inventory": {
        "stores": {
            "other": {
                "uri_env": "X_URI",
                "connect": "m:c",
                "run": "r",
                "query_language": "Zorblang",
                "capabilities_hint": "a zorb scan",
            }
        }
    },
    "schema_census": {"store": "other"},
}


def _values(cfg: config.Config) -> dict[str, str]:
    """Return the shared prompt values of the first skeleton document of a scope."""
    own = [next(iter(cfg.skeleton.documents))]
    return skeletonstage._values(cfg, "scope", [], skeletonstage.KIND, own)


def _prompt(cfg: config.Config) -> str:
    """Return the schema design prompt rendered with the shared values."""
    return engine.render(cfg, "architect_schema_design", **_values(cfg))


def test_store_language_and_hint_reach_the_prompt_values() -> None:
    """Rule: the query language and capability hint of the store named in [schema_census] store
    are the prompt values; a config naming another store shows its language and hint instead."""
    cfg = config.load_config(ROOT)
    store = next(s for s in cfg.inventory.stores if s.name == cfg.census.store)
    assert store.query_language
    assert _values(cfg)["store_language"] == store.query_language
    assert _values(cfg)["store_capabilities_hint"] == store.capabilities_hint
    other = config.load_config(ROOT, overrides=OTHER)
    assert _values(other)["store_language"] == "Zorblang"
    assert _values(other)["store_capabilities_hint"] == "a zorb scan"


def test_prompt_has_no_unfilled_store_placeholder_or_hard_coded_language() -> None:
    """Rule: the rendered schema design prompt leaves no `$store_` placeholder and, for a config
    naming another store, holds the store's own language and none of this project's store words."""
    cfg = config.load_config(ROOT)
    assert "$store_" not in _prompt(cfg)
    other = _prompt(config.load_config(ROOT, overrides=OTHER))
    assert "$store_" not in other
    assert "Zorblang" in other
    assert not re.search(r"\b(cypher|unwind|merge on)\b", other, re.IGNORECASE)
