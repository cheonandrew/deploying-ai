"""Search Europe PMC and format external papers as readable discovery leads."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import requests

from config import EUROPE_PMC_URL, REQUEST_TIMEOUT_SECONDS
from guardrails import validate_integer_limit, validate_user_text


class ExternalServiceError(RuntimeError):
    """Identify a Europe PMC failure that can be reported in the chat."""


def search_europe_pmc(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Call Europe PMC and retain only the fields displayed by Axon.

    Parameters
    ----------
    query (str) - Search terms entered by the user.
    max_results (int) – Maximum number of Europe PMC records to return.

    Returns
    -------
    list[dict]
        Simplified publication records for the discovery workflow.
    """

    query = validate_user_text(query, "query")
    max_results = validate_integer_limit(max_results, "max_results", 1, 10)
    # 1.1 – ``resultType=core`` includes abstract availability and standard paper
    # metadata. Axon does not treat this response as analyzed full text.
    try:
        response = requests.get(
            EUROPE_PMC_URL,
            params={
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": max_results,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ExternalServiceError(
            "Europe PMC is temporarily unavailable; please try again."
        ) from exc

    result_list = payload.get("resultList", {}) if isinstance(payload, dict) else {}
    records = result_list.get("result", []) if isinstance(result_list, dict) else []
    if not isinstance(records, list):
        return []

    # 1.2 – Europe PMC records may omit fields. ``dict.get()`` preserves a simple
    # and predictable output instead of failing on incomplete metadata.
    results = []
    for record in records:
        if not isinstance(record, dict):
            continue
        source = record.get("source")
        identifier = record.get("id")
        url = None
        if source and identifier:
            url = (
                "https://europepmc.org/article/"
                f"{quote(str(source), safe='')}/{quote(str(identifier), safe='')}"
            )
        results.append(
            {
                "title": record.get("title"),
                "authors": record.get("authorString"),
                "year": record.get("pubYear"),
                "abstract_available": bool(record.get("abstractText")),
                "source_url": url,
            }
        )
    return results


def format_discovery_results(results: list[dict[str, Any]]) -> str:
    """Convert Europe PMC records into labelled title/abstract-level leads."""

    if not results:
        return "Europe PMC returned no matching records. Try broader keywords."

    lines = [
        "**External discovery — Europe PMC title/abstract records**",
        "These are leads outside the local full-text library, not evidence synthesized from it.",
    ]
    for number, paper in enumerate(results, start=1):
        title = paper.get("title") or "Untitled record"
        authors = str(paper.get("authors") or "Authors not listed").rstrip(".")
        year = paper.get("year") or "year unavailable"
        link = paper.get("source_url")
        linked_source = f" [Europe PMC]({link})" if link else " Europe PMC."
        abstract_note = (
            "An abstract is available."
            if paper.get("abstract_available")
            else "Europe PMC did not supply an abstract."
        )
        lines.append(
            f"\n{number}. **{title}** ({year})\n"
            f"   {authors}.{linked_source}\n"
            f"   Abstract-level discovery: {abstract_note} "
            "Axon has not analyzed this paper's full text."
        )
    return "\n".join(lines)
