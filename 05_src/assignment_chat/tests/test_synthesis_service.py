"""Tests for the local retrieval tool and its two model calls."""

import json
from types import SimpleNamespace

from services.synthesis_service import (
    EVIDENCE_TOOL,
    build_evidence_table,
    synthesize_with_function_calling,
)


def fake_retriever(question, collection_id=None, top_k=5):
    return [
        {"title": f"Study {number}", "page": number, "text": f"Passage {number}"}
        for number in range(1, 7)
    ]


def test_tool_returns_only_five_simple_passages():
    table = build_evidence_table("Compare studies", retriever=fake_retriever)
    assert len(table["passages"]) == 5
    assert table["passages"][0] == {
        "source_id": "S1",
        "title": "Study 1",
        "page": 1,
        "text": "Passage 1",
    }
    assert "limitation" in table


class FakeResponses:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            call = SimpleNamespace(
                type="function_call",
                name="build_evidence_table",
                arguments=json.dumps({"question": "q"}),
                call_id="call-1",
            )
            return SimpleNamespace(output=[call], output_text="")
        return SimpleNamespace(
            output=[],
            output_text=json.dumps({
                "answerable": True,
                "claims": [{"claim": "Compared result.", "source_ids": ["S1"]}],
                "missing_evidence": "",
            }),
        )


def test_real_shape_of_two_call_round_trip():
    responses = FakeResponses()
    client = SimpleNamespace(responses=responses)
    answer = synthesize_with_function_calling(
        "q",
        client=client,
        builder=lambda **kwargs: {
            "question": "q",
            "passages": [{
                "source_id": "S1",
                "title": "Study A",
                "page": 2,
                "text": "Evidence.",
            }],
            "limitation": "limited",
        },
    )

    assert answer.startswith("**Local full-text synthesis**")
    assert "Study A, p. 2" in answer
    assert "S1" not in answer
    assert len(responses.calls) == 2
    assert responses.calls[0]["tools"] == [EVIDENCE_TOOL]
    assert "tools" not in responses.calls[1]
    assert any(
        isinstance(item, dict) and item.get("type") == "function_call_output"
        for item in responses.calls[1]["input"]
    )
    instructions = responses.calls[1]["instructions"]
    assert "computational/modeling results" in instructions
    assert "subjective perception" in instructions
    assert responses.calls[1]["text"]["format"]["strict"] is True
