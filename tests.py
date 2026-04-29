"""
DocuBot Pro — automated test suite.

Run with:
    python3 tests.py          # all tests, verbose output
    python3 tests.py -v       # same (verbose is default here)

No extra packages required — uses stdlib unittest only.
No OpenAI API key required — LLM-dependent paths are tested with a mock.

Test groups
-----------
  TestTokenizer           tokenize() correctness
  TestChunker             section-aware Markdown splitting
  TestTFIDFIndex          scoring, ranking, and coverage logic
  TestDocuBotConfidence   threshold boundaries (High / Medium / Low / None)
  TestDocuBotGuardrails   refusal fires below threshold; passes above it
  TestDocuBotSources      source objects have correct shape
  TestDocuBotHistory      conversation history recording and clearing
  TestDocuBotFallback     graceful behaviour when docs/ folder is absent
  TestRAGWithMock         RAG pipeline with a mock LLM (no real API call)
  TestEvaluationMetrics   Hit@k, Precision@k, MRR arithmetic
  TestEvaluationIntegration end-to-end quality on the sample query set
  TestLLMClientNoKey      OpenAIClient raises cleanly without an API key
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# ── resolve imports from project root ──────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from chunker import chunk_document
from retrieval import tokenize, TFIDFIndex, RetrievalResult
from docubot import DocuBot, BotResponse


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

def _make_bot(extra_docs=None):
    """Return a DocuBot using FALLBACK_DOCS (no docs/ folder needed)."""
    from dataset import FALLBACK_DOCS
    docs = list(FALLBACK_DOCS.items())
    if extra_docs:
        docs.extend(extra_docs)

    bot = DocuBot.__new__(DocuBot)
    bot.docs_folder = "nonexistent_folder"
    bot.llm_client = None
    bot.history_turns = 3
    bot._history = []

    from chunker import chunk_document
    chunks = []
    for fname, text in docs:
        chunks.extend(chunk_document(fname, text))
    bot._all_chunks = chunks

    from retrieval import TFIDFIndex
    bot.index = TFIDFIndex(bot._all_chunks)
    return bot


class _MockLLMClient:
    """Fake LLM that returns a predictable answer without calling any API."""
    def answer_from_snippets(self, query, snippets, history=None):
        chunk_ids = [cid for cid, _ in snippets]
        return f"Mock answer. Sources used: {chunk_ids}"


# ══════════════════════════════════════════════════════════════════
# 1. Tokenizer
# ══════════════════════════════════════════════════════════════════

class TestTokenizer(unittest.TestCase):

    def test_lowercases_input(self):
        self.assertEqual(tokenize("Hello World"), ["hello", "world"])

    def test_strips_punctuation(self):
        result = tokenize("token, please!")
        self.assertNotIn("token,", result)
        self.assertIn("token", result)

    def test_preserves_underscores_in_identifiers(self):
        # AUTH_SECRET_KEY should stay as one token, not split at _
        result = tokenize("AUTH_SECRET_KEY")
        self.assertIn("auth_secret_key", result)

    def test_numbers_included(self):
        result = tokenize("python3 version 3601")
        self.assertIn("python3", result)
        self.assertIn("3601", result)

    def test_empty_string_returns_empty_list(self):
        self.assertEqual(tokenize(""), [])

    def test_whitespace_only_returns_empty(self):
        self.assertEqual(tokenize("   \n\t  "), [])


# ══════════════════════════════════════════════════════════════════
# 2. Chunker
# ══════════════════════════════════════════════════════════════════

class TestChunker(unittest.TestCase):

    def test_single_heading_produces_one_chunk(self):
        text = "# Introduction\nSome content here."
        chunks = chunk_document("DOC.md", text)
        self.assertEqual(len(chunks), 1)

    def test_two_headings_produce_two_chunks(self):
        text = "# Section A\nContent A.\n\n## Section B\nContent B."
        chunks = chunk_document("DOC.md", text)
        self.assertEqual(len(chunks), 2)

    def test_chunk_id_contains_filename(self):
        text = "# Token Generation\nTokens are signed."
        chunks = chunk_document("AUTH.md", text)
        chunk_id = chunks[0][0]
        self.assertTrue(chunk_id.startswith("AUTH.md#"))

    def test_chunk_id_slug_is_lowercase(self):
        text = "## Token Generation\nContent."
        chunks = chunk_document("AUTH.md", text)
        _, slug = chunks[0][0].split("#", 1)
        self.assertEqual(slug, slug.lower())

    def test_chunk_id_slug_has_no_spaces(self):
        text = "## My Long Section Name\nContent."
        chunks = chunk_document("F.md", text)
        _, slug = chunks[0][0].split("#", 1)
        self.assertNotIn(" ", slug)

    def test_no_headings_returns_single_chunk(self):
        text = "Just some plain text.\nNo headings at all."
        chunks = chunk_document("PLAIN.md", text)
        self.assertEqual(len(chunks), 1)

    def test_empty_document_does_not_crash(self):
        chunks = chunk_document("EMPTY.md", "")
        # Either empty list or single chunk — must not raise
        self.assertIsInstance(chunks, list)

    def test_chunk_text_preserves_heading(self):
        text = "## Overview\nThis is the overview section."
        chunks = chunk_document("DOC.md", text)
        self.assertIn("Overview", chunks[0][1])


# ══════════════════════════════════════════════════════════════════
# 3. TF-IDF Index
# ══════════════════════════════════════════════════════════════════

class TestTFIDFIndex(unittest.TestCase):

    CHUNKS = [
        ("A.md#intro",    "authentication tokens are signed with a secret key"),
        ("B.md#database", "the users table contains user_id email password_hash"),
        ("C.md#setup",    "install dependencies with pip and set environment variables"),
    ]

    def setUp(self):
        self.index = TFIDFIndex(self.CHUNKS)

    def test_exact_match_returns_result(self):
        results = self.index.retrieve("authentication tokens")
        self.assertGreater(len(results), 0)

    def test_no_matching_tokens_returns_empty(self):
        results = self.index.retrieve("kubernetes pods networking ingress")
        self.assertEqual(len(results), 0)

    def test_top_k_limits_results(self):
        results = self.index.retrieve("the", top_k=1)
        self.assertLessEqual(len(results), 1)

    def test_better_match_ranks_first(self):
        # "authentication tokens secret" hits A.md strongly
        results = self.index.retrieve("authentication tokens secret")
        self.assertEqual(results[0].chunk_id, "A.md#intro")

    def test_coverage_all_tokens_present(self):
        # All query tokens in the chunk → coverage = 1.0
        results = self.index.retrieve("authentication tokens")
        top = results[0]
        self.assertEqual(top.coverage, 1.0)

    def test_coverage_partial(self):
        # "authentication xyz" — "authentication" present, "xyz" absent → ~0.5
        results = self.index.retrieve("authentication xyz")
        top = results[0]
        self.assertAlmostEqual(top.coverage, 0.5, places=1)

    def test_coverage_no_overlap(self):
        # No query tokens match → no results (coverage irrelevant, but no results)
        results = self.index.retrieve("quantum entanglement photon")
        self.assertEqual(len(results), 0)

    def test_result_is_named_tuple(self):
        results = self.index.retrieve("email users")
        self.assertIsInstance(results[0], RetrievalResult)

    def test_scores_are_positive(self):
        results = self.index.retrieve("users database")
        for r in results:
            self.assertGreater(r.score, 0.0)


# ══════════════════════════════════════════════════════════════════
# 4. Confidence gate boundaries
# ══════════════════════════════════════════════════════════════════

class TestDocuBotConfidence(unittest.TestCase):

    def setUp(self):
        self.bot = _make_bot()

    def test_high_above_threshold(self):
        self.assertEqual(self.bot._confidence(0.70), "high")

    def test_high_at_exact_boundary(self):
        self.assertEqual(self.bot._confidence(0.60), "high")

    def test_medium_above_threshold(self):
        self.assertEqual(self.bot._confidence(0.45), "medium")

    def test_medium_at_exact_boundary(self):
        self.assertEqual(self.bot._confidence(0.30), "medium")

    def test_low_above_threshold(self):
        self.assertEqual(self.bot._confidence(0.20), "low")

    def test_low_at_exact_boundary(self):
        self.assertEqual(self.bot._confidence(0.15), "low")

    def test_none_below_threshold(self):
        self.assertEqual(self.bot._confidence(0.14), "none")

    def test_none_at_zero(self):
        self.assertEqual(self.bot._confidence(0.0), "none")


# ══════════════════════════════════════════════════════════════════
# 5. Guardrails — refusal logic
# ══════════════════════════════════════════════════════════════════

class TestDocuBotGuardrails(unittest.TestCase):

    def setUp(self):
        self.bot = _make_bot()

    def test_in_scope_query_not_refused(self):
        resp = self.bot.ask("Where is the auth token generated?")
        self.assertFalse(resp.refused)

    def test_out_of_scope_query_refused(self):
        resp = self.bot.ask("Is there any Stripe payment processing integration?")
        self.assertTrue(resp.refused)

    def test_refused_response_has_no_sources(self):
        resp = self.bot.ask("Kubernetes ingress controller configuration")
        if resp.refused:
            self.assertEqual(len(resp.sources), 0)

    def test_refused_confidence_is_none(self):
        resp = self.bot.ask("Stripe payment checkout webhook")
        if resp.refused:
            self.assertEqual(resp.confidence, "none")

    def test_refused_flag_type_is_bool(self):
        resp = self.bot.ask("anything at all")
        self.assertIsInstance(resp.refused, bool)

    def test_response_is_botresponse(self):
        resp = self.bot.ask("how do I connect to the database?")
        self.assertIsInstance(resp, BotResponse)


# ══════════════════════════════════════════════════════════════════
# 6. Source objects
# ══════════════════════════════════════════════════════════════════

class TestDocuBotSources(unittest.TestCase):

    def setUp(self):
        self.bot = _make_bot()

    def test_in_scope_has_sources(self):
        resp = self.bot.ask("users table fields")
        self.assertGreater(len(resp.sources), 0)

    def test_source_chunk_id_contains_hash(self):
        resp = self.bot.ask("auth token environment variables")
        for src in resp.sources:
            self.assertIn("#", src.chunk_id)

    def test_source_filename_matches_chunk_id_prefix(self):
        resp = self.bot.ask("database connection setup")
        for src in resp.sources:
            expected_file = src.chunk_id.split("#")[0]
            self.assertEqual(src.filename, expected_file)

    def test_source_coverage_between_0_and_1(self):
        resp = self.bot.ask("auth token generation")
        for src in resp.sources:
            self.assertGreaterEqual(src.coverage, 0.0)
            self.assertLessEqual(src.coverage, 1.0)

    def test_source_snippet_is_string(self):
        resp = self.bot.ask("users table")
        for src in resp.sources:
            self.assertIsInstance(src.snippet, str)


# ══════════════════════════════════════════════════════════════════
# 7. Conversation history
# ══════════════════════════════════════════════════════════════════

class TestDocuBotHistory(unittest.TestCase):

    def setUp(self):
        self.bot = _make_bot()

    def test_history_empty_on_start(self):
        self.assertEqual(len(self.bot._history), 0)

    def test_ask_records_one_turn(self):
        self.bot.ask("how does authentication work?")
        self.assertEqual(len(self.bot._history), 1)

    def test_two_asks_record_two_turns(self):
        self.bot.ask("how does authentication work?")
        self.bot.ask("which fields are in the users table?")
        self.assertEqual(len(self.bot._history), 2)

    def test_clear_history_empties_list(self):
        self.bot.ask("how does authentication work?")
        self.bot.clear_history()
        self.assertEqual(len(self.bot._history), 0)

    def test_history_summary_returns_list(self):
        self.bot.ask("how does auth work?")
        summary = self.bot.history_summary()
        self.assertIsInstance(summary, list)

    def test_history_summary_contains_question(self):
        q = "what env vars are needed?"
        self.bot.ask(q)
        summary = self.bot.history_summary()
        self.assertEqual(summary[0]["question"], q)


# ══════════════════════════════════════════════════════════════════
# 8. Fallback docs (no docs/ folder)
# ══════════════════════════════════════════════════════════════════

class TestDocuBotFallback(unittest.TestCase):

    def test_bot_initialises_without_docs_folder(self):
        """DocuBot must start up even when docs_folder doesn't exist."""
        bot = DocuBot(docs_folder="this_folder_does_not_exist")
        self.assertGreater(len(bot._all_chunks), 0)

    def test_fallback_bot_can_answer_auth_question(self):
        bot = DocuBot(docs_folder="this_folder_does_not_exist")
        resp = bot.ask("where is the auth token generated?")
        self.assertIsInstance(resp, BotResponse)


# ══════════════════════════════════════════════════════════════════
# 9. RAG pipeline with mock LLM
# ══════════════════════════════════════════════════════════════════

class TestRAGWithMock(unittest.TestCase):

    def setUp(self):
        self.bot = _make_bot()
        self.bot.llm_client = _MockLLMClient()

    def test_rag_answer_is_string(self):
        resp = self.bot.ask("how do I generate an auth token?")
        self.assertIsInstance(resp.answer, str)

    def test_rag_answer_not_empty(self):
        resp = self.bot.ask("how do I generate an auth token?")
        self.assertGreater(len(resp.answer), 0)

    def test_rag_answer_contains_mock_text(self):
        resp = self.bot.ask("users table fields")
        if not resp.refused:
            self.assertIn("Mock answer", resp.answer)

    def test_rag_out_of_scope_still_refused(self):
        # Guardrail must fire before the (mock) LLM is called
        resp = self.bot.ask("Stripe payment processing checkout")
        self.assertTrue(resp.refused)
        self.assertNotIn("Mock answer", resp.answer)

    def test_rag_sources_passed_to_llm(self):
        """Verify retrieved chunk IDs appear in the mock answer (proving
        the real chunks were passed to the LLM, not ignored)."""
        resp = self.bot.ask("database connection setup")
        if not resp.refused:
            source_ids = [s.chunk_id for s in resp.sources]
            # The mock returns the chunk IDs it received
            for cid in source_ids:
                self.assertIn(cid, resp.answer)

    def test_history_used_in_followup(self):
        self.bot.ask("what environment variables are required?")
        # Second ask should still return a valid BotResponse
        resp = self.bot.ask("what happens if the key is missing?")
        self.assertIsInstance(resp, BotResponse)


# ══════════════════════════════════════════════════════════════════
# 10. Evaluation metric arithmetic
# ══════════════════════════════════════════════════════════════════

class TestEvaluationMetrics(unittest.TestCase):
    """Tests the metric calculations in evaluate_retrieval() directly."""

    def test_hit_rate_all_hits(self):
        """All queries hit → hit_rate = 1.0"""
        from evaluation import evaluate_retrieval
        bot = _make_bot()
        metrics = evaluate_retrieval(bot, top_k=5)
        self.assertEqual(metrics["hit_rate"], 1.0)

    def test_mrr_positive(self):
        from evaluation import evaluate_retrieval
        bot = _make_bot()
        metrics = evaluate_retrieval(bot, top_k=5)
        self.assertGreater(metrics["mrr"], 0.0)

    def test_mean_precision_between_0_and_1(self):
        from evaluation import evaluate_retrieval
        bot = _make_bot()
        metrics = evaluate_retrieval(bot, top_k=5)
        self.assertGreaterEqual(metrics["mean_precision_at_k"], 0.0)
        self.assertLessEqual(metrics["mean_precision_at_k"], 1.0)

    def test_metrics_dict_has_required_keys(self):
        from evaluation import evaluate_retrieval
        bot = _make_bot()
        metrics = evaluate_retrieval(bot, top_k=5)
        for key in ("hit_rate", "mean_precision_at_k", "mrr",
                    "queries_evaluated", "details"):
            self.assertIn(key, metrics)

    def test_details_length_matches_sample_queries(self):
        from evaluation import evaluate_retrieval
        from dataset import SAMPLE_QUERIES
        bot = _make_bot()
        metrics = evaluate_retrieval(bot, top_k=5)
        self.assertEqual(len(metrics["details"]), len(SAMPLE_QUERIES))

    def test_expected_files_lookup(self):
        from evaluation import expected_files_for_query
        self.assertIn("AUTH.md", expected_files_for_query("auth token generation"))
        self.assertIn("DATABASE.md", expected_files_for_query("database connection"))

    def test_query_without_ground_truth_has_none_hit(self):
        from evaluation import evaluate_retrieval
        bot = _make_bot()
        metrics = evaluate_retrieval(bot, top_k=5)
        # The "payment processing" query has no ground truth → hit=None
        no_gt = [d for d in metrics["details"] if d["hit"] is None]
        self.assertGreater(len(no_gt), 0)


# ══════════════════════════════════════════════════════════════════
# 11. End-to-end integration on real docs
# ══════════════════════════════════════════════════════════════════

class TestEvaluationIntegration(unittest.TestCase):
    """Runs retrieval against the actual docs/ folder."""

    @classmethod
    def setUpClass(cls):
        docs_path = os.path.join(ROOT, "docs")
        if not os.path.isdir(docs_path):
            raise unittest.SkipTest("docs/ folder not found — skipping integration tests")
        cls.bot = DocuBot(docs_folder=docs_path)

    def test_index_has_chunks(self):
        self.assertGreater(len(self.bot._all_chunks), 0)

    def test_auth_question_retrieves_auth_doc(self):
        results = self.bot.retrieve("auth token generation", top_k=5)
        files = [r.chunk_id.split("#")[0] for r in results]
        self.assertIn("AUTH.md", files)

    def test_database_question_retrieves_database_doc(self):
        results = self.bot.retrieve("users table fields", top_k=5)
        files = [r.chunk_id.split("#")[0] for r in results]
        self.assertIn("DATABASE.md", files)

    def test_api_question_retrieves_api_doc(self):
        results = self.bot.retrieve("endpoint list users", top_k=5)
        files = [r.chunk_id.split("#")[0] for r in results]
        self.assertIn("API_REFERENCE.md", files)

    def test_hit_rate_is_100_percent(self):
        from evaluation import evaluate_retrieval
        metrics = evaluate_retrieval(self.bot, top_k=5)
        self.assertEqual(metrics["hit_rate"], 1.0,
                         msg=f"Hit rate was {metrics['hit_rate']:.0%}, expected 100%")

    def test_mrr_above_0_5(self):
        from evaluation import evaluate_retrieval
        metrics = evaluate_retrieval(self.bot, top_k=5)
        self.assertGreater(metrics["mrr"], 0.5,
                           msg=f"MRR was {metrics['mrr']:.3f}, expected > 0.5")


# ══════════════════════════════════════════════════════════════════
# 12. LLM client — no API key
# ══════════════════════════════════════════════════════════════════

class TestLLMClientNoKey(unittest.TestCase):

    def test_raises_runtime_error_without_api_key(self):
        """OpenAIClient must raise RuntimeError, not crash silently."""
        from llm_client import OpenAIClient
        with patch.dict(os.environ, {}, clear=True):
            # Remove OPENAI_API_KEY if it happens to be set
            os.environ.pop("OPENAI_API_KEY", None)
            with self.assertRaises(RuntimeError):
                OpenAIClient()

    def test_refusal_phrase_is_non_empty_string(self):
        from llm_client import REFUSAL_PHRASE
        self.assertIsInstance(REFUSAL_PHRASE, str)
        self.assertGreater(len(REFUSAL_PHRASE), 0)


# ══════════════════════════════════════════════════════════════════
# Runner — coloured summary
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(sys.modules[__name__])

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    total  = result.testsRun
    passed = total - len(result.failures) - len(result.errors) - len(result.skipped)
    failed = len(result.failures) + len(result.errors)

    print()
    print("=" * 60)
    print(f"  RESULTS:  {passed}/{total} tests passed", end="")
    if failed:
        print(f"  |  {failed} FAILED")
    else:
        print("  ✓")
    print("=" * 60)

    sys.exit(0 if result.wasSuccessful() else 1)
