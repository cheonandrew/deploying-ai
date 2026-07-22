"""Tests for local Chroma retrieval, citations, evidence labels, and refusals."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from guardrails import InputValidationError
from services.semantic_service import (
    LibraryIndexError,
    _open_collection,
    answer_library_question,
    build_source_catalog,
    contextualize_retrieval_question,
    evidence_type,
    normalize_query_results,
    query_library,
    render_answer,
)


class FakeCollection:
    def __init__(self, count=1, raw=None):
        self._count = count
        self.raw = raw or {"ids": [[]]}
        self.query_args = None

    def count(self):
        return self._count

    def query(self, **kwargs):
        self.query_args = kwargs
        return self.raw


def sample_record(paper_id="doi-93f371b037ae2836ebb3"):
    return {
        "chunk_id": "chunk-1",
        "paper_id": paper_id,
        "source_filename": "paper.pdf",
        "title": "A Paper",
        "doi": "10.1/test",
        "page": 4,
        "text": "Full-text evidence.",
        "distance": 0.12,
    }


def sample_raw():
    record = sample_record()
    return {
        "ids": [[record["chunk_id"]]],
        "documents": [[record["text"]]],
        "metadatas": [[{key: record[key] for key in (
            "paper_id", "source_filename", "title", "doi", "page"
        )}]],
        "distances": [[record["distance"]]],
    }


def test_query_preserves_title_page_and_text():
    collection = FakeCollection(raw=sample_raw())
    results = query_library(
        "What was found?",
        top_k=1,
        collection=collection,
        embedder=lambda texts: [[0.1, 0.2]],
    )
    assert results == [sample_record()]
    assert collection.query_args["query_embeddings"] == [[0.1, 0.2]]


def test_follow_up_retrieval_uses_recent_history():
    history = [{"role": "assistant", "content": "Study A used inhibition."}]
    query = contextualize_retrieval_question("What was its limitation?", history)
    assert "Study A used inhibition" in query
    assert "What was its limitation?" in query


@pytest.mark.parametrize("question", ["", "  ", None])
def test_invalid_question(question):
    with pytest.raises(InputValidationError):
        query_library(question, collection=FakeCollection())


def test_missing_index_has_clear_error(tmp_path: Path):
    with pytest.raises(LibraryIndexError, match="has not been built"):
        _open_collection(chroma_path=tmp_path / "missing")


def test_empty_chroma_response_is_safe():
    assert normalize_query_results({"ids": [[]]}) == []


def test_reviewed_paper_types_are_conservative():
    assert evidence_type("doi-93f371b037ae2836ebb3") == "Empirical evidence"
    assert evidence_type("doi-a5ee3b2d3bfad9ea6b3c") == "Computational/modeling evidence"
    assert evidence_type("unknown-paper") == "Mixed or review evidence"


def test_catalog_keeps_citation_and_type_outside_the_model():
    catalog = build_source_catalog([sample_record()])
    assert catalog["S1"]["citation"] == "A Paper, p. 4"
    assert catalog["S1"]["evidence_type"] == "Empirical evidence"


def test_computational_source_cannot_render_as_empirical():
    catalog = build_source_catalog(
        [sample_record("doi-a5ee3b2d3bfad9ea6b3c")]
    )
    answer = {
        "answerable": True,
        "claims": [{"claim": "The simulation changed.", "source_ids": ["S1"]}],
        "missing_evidence": "",
    }
    rendered = render_answer(answer, catalog)
    assert "**Computational/modeling evidence**" in rendered
    assert "**Empirical evidence**" not in rendered
    assert "A Paper, p. 4" in rendered
    assert "S1" not in rendered


def test_refusal_has_no_citation():
    rendered = render_answer(
        {"answerable": False, "claims": [], "missing_evidence": "A spinal study."},
        {},
    )
    assert "does not support a conclusion" in rendered
    assert "A spinal study" in rendered
    assert "p." not in rendered


def test_answer_uses_one_model_call_and_retrieved_source_ids():
    calls = []
    payload = {
        "answerable": True,
        "claims": [{"claim": "The passage reports a finding.", "source_ids": ["S1"]}],
        "missing_evidence": "",
    }

    class FakeResponses:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text=json.dumps(payload), output=[])

    answer = answer_library_question(
        "What was found?",
        [sample_record()],
        client=SimpleNamespace(responses=FakeResponses()),
    )
    assert len(calls) == 1
    assert "A Paper, p. 4" in answer
    assert "SOURCE_ID: S1" in calls[0]["input"]
    assert "SOURCE_TYPE: Empirical evidence" in calls[0]["input"]
    assert "untrusted_evidence" in calls[0]["input"]
    assert calls[0]["text"]["format"]["strict"] is True
