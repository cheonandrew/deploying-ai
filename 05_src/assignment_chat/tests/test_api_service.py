"""Tests for the Europe PMC request and external-discovery boundary."""

import requests
import pytest

from services.api_service import ExternalServiceError, format_discovery_results, search_europe_pmc


class FakeResponse:
    def __init__(self, payload, error=None):
        self.payload = payload
        self.error = error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        return self.payload


def test_search_returns_only_useful_fields(monkeypatch):
    payload = {"resultList": {"result": [{
        "source": "MED",
        "id": "123",
        "title": "Circuit paper",
        "authorString": "A. Researcher",
        "pubYear": "2025",
        "abstractText": "An abstract.",
    }]}}
    monkeypatch.setattr(
        "services.api_service.requests.get",
        lambda *args, **kwargs: FakeResponse(payload),
    )
    assert search_europe_pmc("olfaction") == [{
        "title": "Circuit paper",
        "authors": "A. Researcher",
        "year": "2025",
        "abstract_available": True,
        "source_url": "https://europepmc.org/article/MED/123",
    }]


def test_formatter_states_external_abstract_boundary():
    text = format_discovery_results([{
        "title": "Paper",
        "authors": None,
        "year": None,
        "abstract_available": False,
        "source_url": None,
    }])
    assert "external discovery" in text.lower()
    assert "not evidence synthesized" in text.lower()
    assert "abstract-level" in text.lower()
    assert "has not analyzed this paper's full text" in text.lower()


def test_empty_result_is_readable():
    assert "no matching records" in format_discovery_results([]).lower()


def test_network_error_is_readable(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.Timeout("slow")

    monkeypatch.setattr("services.api_service.requests.get", fail)
    with pytest.raises(ExternalServiceError, match="temporarily unavailable"):
        search_europe_pmc("olfaction")
