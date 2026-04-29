"""
TF-IDF retrieval engine for DocuBot Pro.

Built entirely from stdlib (math, re, collections) — no ML frameworks required.
This keeps the scoring logic transparent: every number in every result can be
traced back to a formula a developer can read in this file.

Scoring formula
---------------
For each token t in the query and candidate chunk d:

    TF(t, d)  = count(t in d) / total_tokens(d)
    IDF(t)    = log((N + 1) / (df(t) + 1)) + 1     [Laplace-smoothed]
    Score(d)  = Σ TF(t, d) × IDF(t)

The smoothed IDF ensures common tokens get lower weight without zeroing out.

Confidence signal
-----------------
Query term coverage = |{query tokens} ∩ {chunk tokens}| / |{query tokens}|
This is a 0–1 ratio that is more interpretable than the raw TF-IDF float
and is used by DocuBot to label answers High / Medium / Low / None.
"""

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, NamedTuple, Tuple


class RetrievalResult(NamedTuple):
    score: float        # TF-IDF relevance score
    coverage: float     # query term coverage (0.0–1.0)
    chunk_id: str       # e.g. "AUTH.md#token-generation"
    text: str           # full chunk text


def tokenize(text: str) -> List[str]:
    """
    Lowercase and extract alphanumeric tokens (underscores included so
    identifiers like AUTH_SECRET_KEY stay intact as single tokens).
    """
    return re.findall(r"\b[a-z0-9_]+\b", text.lower())


class TFIDFIndex:
    """
    Inverted TF-IDF index over a list of (chunk_id, text) pairs.

    Usage
    -----
        index = TFIDFIndex(chunks)          # chunks: List[Tuple[str, str]]
        results = index.retrieve(query)     # List[RetrievalResult]
    """

    def __init__(self, chunks: List[Tuple[str, str]]) -> None:
        self.chunks = chunks
        self._n = len(chunks)
        self._token_counts: List[Counter] = []
        self._doc_freq: Dict[str, int] = defaultdict(int)
        self._build()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        for _, text in self.chunks:
            counts = Counter(tokenize(text))
            self._token_counts.append(counts)
            for token in counts:
                self._doc_freq[token] += 1

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _idf(self, token: str) -> float:
        df = self._doc_freq.get(token, 0)
        return math.log((self._n + 1) / (df + 1)) + 1

    def _tfidf_score(self, query_tokens: List[str], chunk_idx: int) -> float:
        counts = self._token_counts[chunk_idx]
        total = sum(counts.values()) or 1
        return sum((counts[t] / total) * self._idf(t) for t in query_tokens)

    def _query_coverage(self, query_tokens: List[str], chunk_idx: int) -> float:
        """Fraction of unique query tokens that appear at least once in this chunk."""
        unique_q = set(query_tokens)
        if not unique_q:
            return 0.0
        chunk_vocab = set(self._token_counts[chunk_idx].keys())
        return len(unique_q & chunk_vocab) / len(unique_q)

    # ------------------------------------------------------------------
    # Public retrieval interface
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """
        Return the top_k most relevant chunks for *query*, sorted by
        TF-IDF score descending. Chunks with score == 0 are excluded.
        """
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        results: List[RetrievalResult] = []
        for i, (chunk_id, text) in enumerate(self.chunks):
            score = self._tfidf_score(q_tokens, i)
            if score > 0:
                cov = self._query_coverage(q_tokens, i)
                results.append(RetrievalResult(score, cov, chunk_id, text))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
