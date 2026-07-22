"""Routing and application-level error checks for the Gradio controller."""

from __future__ import annotations

import app


def test_discovery_route(monkeypatch):
    monkeypatch.setattr(app, "search_europe_pmc", lambda query: [])
    result = app.chat_response("neural coding", [], "Discover external papers")
    assert "no matching records" in result.lower()


def test_restricted_topic_stops_before_service(monkeypatch):
    def should_not_run(*args, **kwargs):
        raise AssertionError("service should not run")

    monkeypatch.setattr(app, "search_europe_pmc", should_not_run)
    result = app.chat_response("Tell me about dogs", [], "Discover external papers")
    assert "can’t help" in result


def test_service_errors_are_concise(monkeypatch):
    monkeypatch.setattr(app, "query_library", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("setup missing")))
    result = app.chat_response("valid neuroscience question", [], "Ask my library")
    assert result == "Axon couldn’t complete that request: setup missing"
