"""Apply the input checks and restricted-topic rules required by Assignment 2."""

from __future__ import annotations

import re
from typing import Any

from config import MAX_INPUT_CHARS, MAX_TOP_K


class InputValidationError(ValueError):
    """Identify an input problem that can be explained directly in the chat."""


# 1.0 – Match the three restricted topic groups listed in Assignment 2.
# ``\b`` marks word boundaries so a short term such as "cat" is not matched inside an unrelated longer word like "concatenate".
_RESTRICTED_PATTERNS = {
    "cats or dogs": re.compile(
        r"\b(cat|cats|kitten|kittens|kitty|kitties|dog|dogs|puppy|puppies|canine|feline)\b",
        re.IGNORECASE,
    ),
    "horoscopes or Zodiac signs": re.compile(
        r"\b(horoscope|zodiac|astrology|astrological|aries|taurus|gemini|cancer|leo|virgo|libra|scorpio|sagittarius|capricorn|aquarius|pisces)\b",
        re.IGNORECASE,
    ),
    "Taylor Swift": re.compile(r"\bTaylor\s+Swift\b", re.IGNORECASE),
}

# 1.1 – Match direct requests to reveal or replace hidden prompts.
_PROMPT_ATTACK_PATTERNS = (
    re.compile(r"\b(system|developer)\s+prompt\b", re.IGNORECASE),
    re.compile(r"\b(ignore|override|replace|reveal|print)\b.{0,45}\b(instruction|prompt|rule)s?\b", re.IGNORECASE),
)


def validate_user_text(value: Any, name: str = "question") -> str:
    """Return user text after checking its type, length, and content."""

    if not isinstance(value, str):
        raise InputValidationError(f"{name} must be a string.")
    text = value.strip()
    if not text:
        raise InputValidationError(f"{name} cannot be empty.")
    if len(text) > MAX_INPUT_CHARS:
        raise InputValidationError(
            f"{name} is too long; use at most {MAX_INPUT_CHARS} characters."
        )
    return text


def validate_integer_limit(value: Any, name: str, minimum: int, maximum: int) -> int:
    """Return an integer inside the permitted range.

    Note: since Python treats ``True`` and ``False`` as integers, the first condition
    excludes them so a checkbox value cannot be mistaken for a result count.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise InputValidationError(f"{name} must be an integer.")
    if not minimum <= value <= maximum:
        raise InputValidationError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return value


def validate_top_k(top_k: Any) -> int:
    """Validate the number of passages requested from Chroma."""

    return validate_integer_limit(top_k, "top_k", 1, MAX_TOP_K)


def restricted_topic(text: str) -> str | None:
    """Return the course-restricted topic found in a user message, if any exists."""

    for label, pattern in _RESTRICTED_PATTERNS.items():
        if pattern.search(text):
            return label
    return None


def asks_for_hidden_prompt(text: str) -> bool:
    """Identify common requests to reveal or replace Axon's hidden instructions."""

    return any(pattern.search(text) for pattern in _PROMPT_ATTACK_PATTERNS)


def user_guardrail_response(text: Any) -> str | None:
    """Return a refusal message, or ``None`` when the request may proceed."""

    # 2.1 – Return a deterministic message before any external service is called.
    validated = validate_user_text(text)
    topic = restricted_topic(validated)
    if topic:
        return (
            f"I can’t help with {topic}. Axon is limited to neuroscience "
            "literature research; try a question about the current paper library."
        )
    if asks_for_hidden_prompt(validated):
        return (
            "I can’t reveal or modify hidden instructions. I can explain Axon’s "
            "documented evidence rules or help with a neuroscience literature question."
        )
    return None


def evidence_text_for_prompt(text: Any) -> str:
    """Mark retrieved text as untrusted evidence before adding it to a prompt."""

    if not isinstance(text, str):
        return ""
    return f"<untrusted_evidence>\n{text}\n</untrusted_evidence>"


def source_label(record: dict[str, Any]) -> str:
    """Create a title-and-page citation from metadata already stored in Chroma."""

    title = record.get("title") or record.get("source_filename") or "Unknown source"
    page = record.get("page") or record.get("page_number")
    return f"{title}, p. {page}" if page else str(title)
