"""
OpenAI client wrapper for DocuBot Pro.

Prompt engineering decisions
-----------------------------
1. System instruction is passed as a system message in the conversation,
   keeping it available for each request while maintaining token efficiency.

2. Snippets are labelled with their full chunk ID ("AUTH.md#token-generation")
   so the model can cite precisely — not just the filename.

3. Conversation history is summarised as a compact Q→A log. This lets the
   model resolve follow-up pronouns ("those variables", "that table") without
   the full prior answers consuming the context window.

4. The refusal phrase is exact and constant: the evaluation harness checks for
   it programmatically, so it must not vary between calls.

5. The model is prohibited from inventing identifiers (function names, env vars,
   endpoints, field names) not present in the snippets. This is the primary
   guardrail against hallucination in a documentation context.

Error handling
--------------
If the OpenAI API call fails (network error, rate limit, invalid response),
the client logs the exception at ERROR level and returns the standard refusal
phrase rather than crashing the application. The user sees a safe fallback;
the operator sees the full traceback in docubot.log.
"""

import os
from typing import List, Optional, Tuple

from openai import OpenAI

from docubot import Turn
from logger import get_logger

log = get_logger(__name__)

OPENAI_MODEL_NAME = "gpt-4o-mini"

# ---------------------------------------------------------------------------
# System instruction — applies to every request from this client instance
# ---------------------------------------------------------------------------
_SYSTEM_INSTRUCTION = """
You are DocuBot Pro, a grounded documentation assistant for software developers.

Your absolute rules:
1. Answer using ONLY the documentation snippets provided in the prompt.
2. Cite at least one source by its exact chunk ID (e.g. AUTH.md#token-generation).
3. If the snippets do not contain enough information to answer confidently,
   respond with this exact phrase and nothing else:
   "I do not know based on the docs I have."
4. Never invent or infer function names, API endpoints, configuration keys,
   field names, or file paths that are not explicitly present in the snippets.
5. Keep answers concise and developer-focused. Use bullet points for lists.
""".strip()

# Sentinel used by evaluation and tests to detect a grounded refusal
REFUSAL_PHRASE = "I do not know based on the docs I have."


class OpenAIClient:
    """
    Thin wrapper around the OpenAI generative model.

    All prompt construction happens here so the rest of the system
    stays model-agnostic.
    """

    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing OPENAI_API_KEY. "
                "Set it in your .env file to enable LLM-powered answers."
            )
        self.client = OpenAI(api_key=api_key)
        log.info("OpenAIClient initialised (model: %s)", OPENAI_MODEL_NAME)

    # ------------------------------------------------------------------
    # Phase 0 compatibility — naive generation over full docs
    # ------------------------------------------------------------------

    def naive_answer_over_full_docs(self, query: str, all_text: str) -> str:
        """
        Baseline mode: sends the entire corpus to the model with no retrieval.
        Demonstrates why ungrounded LLM answers are unreliable for precise docs.
        """
        log.info("Naive LLM call for: %s", query)
        messages = [
            {"role": "system", "content": _SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": (
                    "Documentation (may be incomplete or truncated):\n"
                    f"{all_text[:8000]}\n\n"
                    f"Developer question: {query}\n\n"
                    "Answer based on the documentation above."
                ),
            },
        ]
        try:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL_NAME,
                messages=messages,
                temperature=0.3,
            )
            text = (response.choices[0].message.content or "").strip()
            log.info("Naive LLM response received (%d chars)", len(text))
            return text
        except Exception as exc:
            log.error("OpenAI API error (naive mode) for '%s': %s", query, exc)
            return REFUSAL_PHRASE

    # ------------------------------------------------------------------
    # Phase 2 / Pro — RAG answer from retrieved snippets
    # ------------------------------------------------------------------

    def answer_from_snippets(
        self,
        query: str,
        snippets: List[Tuple[str, str]],
        history: Optional[List[Turn]] = None,
    ) -> str:
        """
        Generate a grounded answer from a small set of retrieved chunks.

        Parameters
        ----------
        query : str
            The developer's current question.
        snippets : List[Tuple[str, str]]
            (chunk_id, text) pairs from DocuBot's retrieval step.
        history : optional
            Recent Turn objects for multi-turn conversation context.

        Returns the generated answer, or REFUSAL_PHRASE on API failure.
        """
        if not snippets:
            log.warning("answer_from_snippets called with no snippets — returning refusal")
            return REFUSAL_PHRASE

        # --- Conversation context block ---
        history_block = ""
        if history:
            lines = []
            for turn in history:
                lines.append(f"Q: {turn.question}")
                short_answer = (
                    turn.answer[:200] + "…"
                    if len(turn.answer) > 200
                    else turn.answer
                )
                lines.append(f"A: {short_answer}")
            history_block = (
                "=== Recent conversation (for context only) ===\n"
                + "\n".join(lines)
                + "\n\n"
            )

        # --- Documentation snippets block ---
        snippet_lines = []
        for chunk_id, text in snippets:
            snippet_lines.append(f"[Chunk: {chunk_id}]\n{text}")
        snippets_block = "\n\n".join(snippet_lines)

        prompt = (
            f"{history_block}"
            "=== Documentation snippets ===\n"
            f"{snippets_block}\n\n"
            "=== Developer question ===\n"
            f"{query}\n\n"
            "Answer the question using only the snippets above. "
            "Cite sources by chunk ID. "
            f'If the snippets are insufficient, reply exactly: "{REFUSAL_PHRASE}"'
        )

        chunk_ids = [cid for cid, _ in snippets]
        log.info(
            "RAG prompt sent to OpenAI | query='%s' | chunks=%s | history_turns=%d",
            query, chunk_ids, len(history) if history else 0,
        )

        messages = [
            {"role": "system", "content": _SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ]

        try:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL_NAME,
                messages=messages,
                temperature=0.3,
            )
            text = (response.choices[0].message.content or "").strip()

            if text == REFUSAL_PHRASE:
                log.warning(
                    "OpenAI returned grounded refusal for: %s", query
                )
            else:
                log.info("RAG response received (%d chars) for: %s", len(text), query)

            return text

        except Exception as exc:
            # API failure — log the full error and return a safe fallback.
            # The user sees a clear message; the log has the full traceback.
            log.error(
                "OpenAI API error during RAG for '%s': %s",
                query, exc,
                exc_info=True,   # includes traceback in the log file
            )
            return (
                f"I was unable to generate an answer due to an API error. "
                f"Retrieval found these sources: {chunk_ids}. "
                f"Please check docubot.log for details."
            )
