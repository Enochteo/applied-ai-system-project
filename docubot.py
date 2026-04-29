"""
DocuBot Pro — core engine.

What changed from the prototype
--------------------------------
Prototype                     | DocuBot Pro
------------------------------|------------------------------------------
Keyword word-count scoring    | TF-IDF scoring (retrieval.py)
Paragraph splitting           | Section-aware heading-based chunking
No conversation memory        | Last N turns passed as LLM context
No confidence signal          | Query term coverage → High/Medium/Low/None
Raw string answers            | Structured BotResponse with sources list
Single confidence threshold   | Three-tier system with graded refusals
No logging                    | Full audit trail in docubot.log
No error handling             | Graceful recovery from file/API failures

Confidence thresholds (query term coverage)
-------------------------------------------
  HIGH   ≥ 0.60  — answer is likely precise and complete
  MEDIUM ≥ 0.30  — relevant but may miss some nuance
  LOW    ≥ 0.15  — weakly related; user should verify
  NONE   < 0.15  — system refuses rather than guessing
"""

import os
import glob
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from chunker import chunk_document
from retrieval import TFIDFIndex, RetrievalResult
from logger import get_logger

log = get_logger(__name__)

# ------------------------------------------------------------------
# Confidence thresholds
# ------------------------------------------------------------------
_HIGH   = 0.60
_MEDIUM = 0.30
_MIN    = 0.15  # below this → refuse


# ------------------------------------------------------------------
# Data classes for structured output
# ------------------------------------------------------------------

@dataclass
class Source:
    """One retrieved document section used to construct an answer."""
    chunk_id: str       # "AUTH.md#token-generation"
    filename: str       # "AUTH.md"
    section: str        # "token-generation"
    snippet: str        # first ~400 chars of the chunk
    coverage: float     # query term coverage for this chunk (0.0–1.0)


@dataclass
class BotResponse:
    """Everything DocuBot returns for a single question."""
    answer: str
    sources: List[Source]
    confidence: str         # "high" | "medium" | "low" | "none"
    confidence_score: float # raw coverage of the top chunk
    refused: bool = False   # True when the system declined to answer


@dataclass
class Turn:
    """One question-answer exchange kept in conversation history."""
    question: str
    answer: str
    source_ids: List[str] = field(default_factory=list)


# ------------------------------------------------------------------
# Main class
# ------------------------------------------------------------------

class DocuBot:
    """
    DocuBot Pro — grounded documentation Q&A assistant.

    Parameters
    ----------
    docs_folder : str
        Directory containing .md / .txt documentation files.
    llm_client : optional
        A GeminiClient instance. When present, answers are generated via
        RAG. When absent, answers are raw retrieved chunks.
    history_turns : int
        Number of past Q&A turns passed to the LLM as conversation context.

    Quick start
    -----------
        bot = DocuBot(docs_folder="docs", llm_client=client)
        resp = bot.ask("How do I generate an auth token?")
        print(resp.answer)                    # synthesised answer
        print(resp.confidence)                # "high"
        print(resp.sources[0].chunk_id)       # "AUTH.md#token-generation"
    """

    def __init__(
        self,
        docs_folder: str = "docs",
        llm_client=None,
        history_turns: int = 3,
    ) -> None:
        self.docs_folder = docs_folder
        self.llm_client = llm_client
        self.history_turns = history_turns
        self._history: List[Turn] = []

        raw_docs = self._load_documents()
        self._all_chunks: List[Tuple[str, str]] = self._build_chunks(raw_docs)
        self.index = TFIDFIndex(self._all_chunks)

        n_files = len(raw_docs)
        n_chunks = len(self._all_chunks)
        log.info("Index built: %d document(s), %d sections", n_files, n_chunks)

    # ------------------------------------------------------------------
    # Document loading and chunking
    # ------------------------------------------------------------------

    def _load_documents(self) -> List[Tuple[str, str]]:
        docs = []
        pattern = os.path.join(self.docs_folder, "*.*")

        for path in glob.glob(pattern):
            if not path.endswith((".md", ".txt")):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                filename = os.path.basename(path)
                docs.append((filename, text))
                log.info("Loaded document: %s (%d chars)", filename, len(text))
            except OSError as exc:
                # Log the failure but continue — a missing file shouldn't
                # crash the whole system.
                log.error("Could not read %s: %s", path, exc)

        if not docs:
            log.warning(
                "No documents found in '%s' — using built-in fallback corpus",
                self.docs_folder,
            )
            from dataset import FALLBACK_DOCS
            docs = list(FALLBACK_DOCS.items())

        return docs

    def _build_chunks(
        self, docs: List[Tuple[str, str]]
    ) -> List[Tuple[str, str]]:
        chunks = []
        for filename, text in docs:
            doc_chunks = chunk_document(filename, text)
            chunks.extend(doc_chunks)
            log.debug(
                "Chunked %s → %d sections: %s",
                filename,
                len(doc_chunks),
                [cid for cid, _ in doc_chunks],
            )
        return chunks

    # ------------------------------------------------------------------
    # Retrieval (public — also used by evaluation.py)
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 4) -> List[RetrievalResult]:
        """Return top_k RetrievalResult objects from the TF-IDF index."""
        results = self.index.retrieve(query, top_k=top_k)
        log.debug(
            "Retrieve '%s' → %d results: %s",
            query,
            len(results),
            [(r.chunk_id, f"{r.score:.4f}", f"{r.coverage:.0%}") for r in results],
        )
        return results

    # ------------------------------------------------------------------
    # Confidence classification
    # ------------------------------------------------------------------

    @staticmethod
    def _confidence(coverage: float) -> str:
        if coverage >= _HIGH:
            return "high"
        if coverage >= _MEDIUM:
            return "medium"
        if coverage >= _MIN:
            return "low"
        return "none"

    # ------------------------------------------------------------------
    # Public answer interface
    # ------------------------------------------------------------------

    def ask(self, query: str, top_k: int = 4) -> BotResponse:
        """
        Answer a question. Uses RAG when an LLM client is available;
        otherwise returns formatted retrieved chunks directly.
        """
        log.info("Query: %s", query)
        if self.llm_client:
            return self._rag(query, top_k)
        return self._retrieval_only(query, top_k)

    # ------------------------------------------------------------------
    # Answer modes
    # ------------------------------------------------------------------

    def _retrieval_only(self, query: str, top_k: int) -> BotResponse:
        raw = self.retrieve(query, top_k)

        if not raw:
            log.warning("REFUSAL — no chunks matched query: %s", query)
            return BotResponse(
                answer="I do not have enough information in the docs to answer this.",
                sources=[], confidence="none", confidence_score=0.0, refused=True,
            )

        top_cov = raw[0].coverage
        conf = self._confidence(top_cov)

        if conf == "none":
            log.warning(
                "GUARDRAIL triggered — coverage %.0f%% below threshold (%.0f%%) for: %s",
                top_cov * 100, _MIN * 100, query,
            )
            return BotResponse(
                answer=(
                    "I do not have enough evidence in the docs to answer this confidently. "
                    "Try rephrasing or check the docs directly."
                ),
                sources=[], confidence="none", confidence_score=top_cov, refused=True,
            )

        sources = [self._make_source(r) for r in raw]
        parts = [f"[{s.chunk_id}]\n{s.snippet}" for s in sources]
        answer = "\n\n---\n\n".join(parts)

        log.info(
            "Retrieval-only answer | confidence=%s (%.0f%%) | sources=%s",
            conf, top_cov * 100, [s.chunk_id for s in sources],
        )
        self._record_turn(query, answer, [s.chunk_id for s in sources])
        return BotResponse(
            answer=answer, sources=sources,
            confidence=conf, confidence_score=top_cov,
        )

    def _rag(self, query: str, top_k: int) -> BotResponse:
        raw = self.retrieve(query, top_k)

        if not raw:
            log.warning("RAG REFUSAL — no chunks matched query: %s", query)
            return BotResponse(
                answer="I do not know based on the docs I have.",
                sources=[], confidence="none", confidence_score=0.0, refused=True,
            )

        top_cov = raw[0].coverage
        conf = self._confidence(top_cov)

        if conf == "none":
            log.warning(
                "RAG GUARDRAIL triggered — coverage %.0f%% below threshold (%.0f%%) for: %s",
                top_cov * 100, _MIN * 100, query,
            )
            return BotResponse(
                answer=(
                    "I do not have enough relevant documentation to answer this question. "
                    "The docs may not cover this topic, or try using different keywords."
                ),
                sources=[], confidence="none", confidence_score=top_cov, refused=True,
            )

        sources = [self._make_source(r) for r in raw]
        snippets = [(s.chunk_id, s.snippet) for s in sources]
        history = self._history[-self.history_turns :]

        log.info(
            "RAG call | confidence=%s (%.0f%%) | snippets=%s",
            conf, top_cov * 100, [s.chunk_id for s in sources],
        )

        answer = self.llm_client.answer_from_snippets(
            query, snippets, history=history
        )

        log.info("RAG answer received (%d chars)", len(answer))
        self._record_turn(query, answer, [s.chunk_id for s in sources])
        return BotResponse(
            answer=answer, sources=sources,
            confidence=conf, confidence_score=top_cov,
        )

    # ------------------------------------------------------------------
    # Conversation history
    # ------------------------------------------------------------------

    def clear_history(self) -> None:
        """Reset the conversation so previous turns no longer influence answers."""
        log.info("Conversation history cleared (%d turns discarded)", len(self._history))
        self._history.clear()

    def history_summary(self) -> List[dict]:
        """Return a lightweight summary of the conversation so far."""
        return [
            {"question": t.question, "sources": t.source_ids}
            for t in self._history
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_source(r: RetrievalResult) -> Source:
        parts = r.chunk_id.split("#", 1)
        filename = parts[0]
        section = parts[1] if len(parts) > 1 else "unknown"
        snippet = r.text[:400] + ("..." if len(r.text) > 400 else "")
        return Source(
            chunk_id=r.chunk_id,
            filename=filename,
            section=section,
            snippet=snippet,
            coverage=r.coverage,
        )

    def _record_turn(
        self, question: str, answer: str, source_ids: List[str]
    ) -> None:
        self._history.append(Turn(question, answer, source_ids))

    # ------------------------------------------------------------------
    # Backward-compatibility helpers (used by Phase 0 naive mode)
    # ------------------------------------------------------------------

    def full_corpus_text(self) -> str:
        """Concatenate all chunk texts — used by naive LLM mode."""
        return "\n\n".join(text for _, text in self._all_chunks)

    def answer_retrieval_only(self, query: str, top_k: int = 3) -> str:
        resp = self._retrieval_only(query, top_k)
        return resp.answer

    def answer_rag(self, query: str, top_k: int = 3) -> str:
        resp = self._rag(query, top_k)
        return resp.answer
