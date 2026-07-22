"""Build the Gradio chat interface and direct each message to a respective Axon service."""

from __future__ import annotations

from typing import Any

import gradio as gr

from config import COLLECTION_DISPLAY_NAME
from guardrails import InputValidationError, user_guardrail_response
from services.api_service import ExternalServiceError, format_discovery_results, search_europe_pmc
from services.synthesis_service import synthesize_with_function_calling
from services.semantic_service import (
    LibraryIndexError,
    answer_library_question,
    contextualize_retrieval_question,
    query_library,
)


MODES = (
    "Ask my library", # Service 1
    "Synthesize my library", # Service 2
    "Discover external papers", # Service 3
)


def chat_response(
    message: str,
    history: list[dict[str, Any]],
    mode: str,
) -> str:
    """Validate the query, run the selected service, and return its response.

    ``history`` contains earlier messages shown in the Gradio chat. The local services use a portion of this list to parse follow-up questions.
    """

    try:
        # 1.1 – Apply Assignment 2 guardrails before calling Chroma, a model, or Europe PMC. A blocked message therefore never reaches another service.
        refusal = user_guardrail_response(message)
        if refusal:
            return refusal
        if mode not in MODES:
            raise InputValidationError("Choose one of Axon's available workflows.")
        if mode == "Discover external papers":
            return format_discovery_results(search_europe_pmc(message))

        # 1.2 – Add recent history to the Chroma search when a question refers to an earlier turn (e.g., "What method did that study use?").
        if mode == "Ask my library":
            retrieval_question = contextualize_retrieval_question(message, history)
            retrieved = query_library(retrieval_question)
            return answer_library_question(message, retrieved, history=history)

        if mode == "Synthesize my library":
            return synthesize_with_function_calling(message, history=history)

        raise InputValidationError("Choose one of Axon's available workflows.")
    except (InputValidationError, LibraryIndexError, ExternalServiceError, RuntimeError) as exc:
        return f"Axon couldn’t complete that request: {exc}"
    except Exception:
        return (
            "Axon couldn’t complete that request because a service returned an "
            "unexpected response. Check the setup and try again."
        )


def build_app() -> gr.Blocks:
    """Build the shared Gradio chat and its three-choice workflow selector."""

    with gr.Blocks(title="Axon neuroscience literature workspace") as demo:
        gr.Markdown(
            "# Axon\n"
            "A neuroscience research librarian for querying, comparing, and "
            "discovering literature beyond your local collection.\n\n"
            f"**Current local collection:** {COLLECTION_DISPLAY_NAME}  \n"
            "Local answers are sourced from your Zotero corpus (PDF full text). Europe PMC results are external abstract-level discovery leads."
        )
        mode = gr.Radio(MODES, value=MODES[0], label="Workflow")
        # 2.1 – `additional_inputs` sends the selected workflow to `chat_response` after Gradio supplies the message and chat history.
        gr.ChatInterface(
            fn=chat_response,
            additional_inputs=[mode],
            examples=[
                ["What evidence links the current collection to contextual odor memory?", MODES[0]],
                ["Compare how studies manipulate top-down olfactory pathways.", MODES[1]],
                ["Recent hippocampal–olfactory circuit studies", MODES[2]],
            ],
            title="Talk with Axon",
            description=(
                "Axon preserves this conversation as context. Select a workflow so the "
                "evidence boundary stays explicit."
            ),
            flagging_mode="never",
        )
    return demo


demo = build_app()


if __name__ == "__main__":
    demo.launch()
