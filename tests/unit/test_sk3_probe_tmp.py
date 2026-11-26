"""SK-3 AC3: the pure rows already on main still answer as they did on main.

density, running_mean, coherence, should_consolidate, sequence_pairs, normalise_type and
specific_labels return their main values; the flags and paths answer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from memini.core.archrag import index, links
from memini.infra import flags, paths


def test_density_answers_as_on_main() -> None:
    assert index.density(4, 3) == pytest.approx(0.5)
    assert index.density(1, 0) == 0.0


def test_running_mean_answers_as_on_main() -> None:
    assert index.running_mean([1.0, 3.0], 1, [3.0, 5.0]) == pytest.approx([2.0, 4.0])
    assert index.running_mean([9.0], 0, [2.0]) == [2.0]


def test_coherence_answers_as_on_main() -> None:
    assert index.coherence([]) == 0.0
    assert index.coherence([[1.0, 0.0]]) == 1.0
    assert index.coherence([[1.0, 0.0], [2.0, 0.0]]) == pytest.approx(1.0)
    assert index.coherence([[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(0.0)


def test_should_consolidate_answers_as_on_main() -> None:
    limits = {"max_seconds": 10.0, "max_writes": 5, "max_dirty_share": 0.5}
    assert not index.should_consolidate(
        seconds_since_last=1.0, writes_since_last=1, dirty_share=0.1, **limits
    )
    assert index.should_consolidate(
        seconds_since_last=1.0, writes_since_last=5, dirty_share=0.1, **limits
    )


def test_sequence_pairs_answers_as_on_main() -> None:
    assert links.sequence_pairs(["a", "b", "b", "c", "a", "b"]) == [
        ("a", "b"),
        ("b", "c"),
        ("c", "a"),
    ]


def test_normalise_type_answers_as_on_main() -> None:
    assert links.normalise_type("  depends on-x_ ") == "DEPENDS_ON_X"


def test_specific_labels_answers_as_on_main() -> None:
    labels: dict[str, list[str]] = {
        "a0": ["x", "x", "w"],
        "a1": ["x", "w"],
        "a2": ["w"],
    }
    labels.update({f"a{i}": [f"solo{i}"] for i in range(3, 10)})
    assert links.specific_labels(labels) == {"x"}


def test_flags_and_paths_answer() -> None:
    for answer in (
        flags.document_authority(),
        flags.ingestion(),
        flags.kg_extraction(),
        flags.archrag_index(),
        flags.archrag_retrieval(),
    ):
        assert isinstance(answer, bool)
    assert isinstance(paths.config_dir(), Path)
    assert paths.schema_file() == paths.config_dir() / "graph_schema.yaml"
    assert paths.prompts_dir() == paths.config_dir() / "prompts"
