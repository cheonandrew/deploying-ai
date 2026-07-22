"""Create the OpenAI-compatible client shared by Axon's model services."""

from __future__ import annotations

import os
from typing import Any

from openai import OpenAI

from config import GATEWAY_BASE_URL, require_openai_credentials, using_gateway


def get_openai_client() -> OpenAI:
    """Create either the course-gateway client or a direct OpenAI client."""

    require_openai_credentials()
    if using_gateway():
        # Note: the course gateway reads the real credential from ``x-api-key``.
        # The OpenAI client still requires an ``api_key`` argument, so it receives a placeholder rather than the course key.
        return OpenAI(
            base_url=GATEWAY_BASE_URL,
            api_key="any value",
            default_headers={"x-api-key": os.environ["API_GATEWAY_KEY"]},
        )
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def response_text(response: Any) -> str:
    """Read the text produced by a Responses API call."""

    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return "Axon could not produce a text response from the model."
