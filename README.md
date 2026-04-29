# DocuBot Pro

A developer documentation assistant that retrieves the most relevant sections of your docs, generates a cited answer, and refuses to guess when evidence is insufficient.

**AI features:** Retrieval-Augmented Generation (RAG) · Automated reliability testing

---

## Architecture Overview

![Data Flow](assets/data_flow.svg)
![Architecture](assets/architecture.svg)

The system runs in three stages:

1. **Index** — `chunker.py` splits every `.md`/`.txt` file at Markdown headings into named sections (`AUTH.md#token-generation`). `retrieval.py` builds a TF-IDF index over all 40 sections.
2. **Retrieve + Gate** — `docubot.py` scores chunks against the query using TF-IDF, then checks _query term coverage_ (what fraction of the query's words appear in the top chunk). Below 15% → refuse before calling the LLM.
3. **Generate** — `llm_client.py` sends only the retrieved chunks to OpenAI with strict instructions: cite sources by chunk ID, never invent identifiers, use a fixed refusal phrase when evidence is insufficient. Every step is logged to `docubot.log`.

---

## Video Walkthrough

https://www.loom.com/share/85e410b970b74ad1bf64cdf686c9ff04

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your OpenAI API key (only needed for RAG/conversation mode)
cp .env.example .env
# edit .env → OPENAI_API_KEY=your_key_here

# 3. Run
python3 main.py

# 4. Run tests (no API key needed)
python3 tests.py          # → 71/71 passed

# 5. Run retrieval evaluation (no API key needed)
python3 evaluation.py     # → Hit@k 100%  MRR 0.762
```

---

## Sample Interactions

**In-scope question (Medium confidence):**

```
Query: Which fields are stored in the users table?

[MEDIUM CONFIDENCE]
[DATABASE.md#database-guide]  coverage 38%
[AUTH.md#token-generation]    coverage 50%

# Database Guide
This document describes the database layer...
```

**Out-of-scope question (guardrail fires):**

```
Query: Is there any mention of payment processing or Stripe?

[WARNING] GUARDRAIL triggered — coverage 14% below threshold (15%)
I do not have enough evidence in the docs to answer this confidently.
```

The LLM is never called. The refusal is logged to `docubot.log`.

**Multi-turn conversation:**

```
You:  What environment variables does the auth system need?
Bot:  [MEDIUM CONFIDENCE] AUTH_SECRET_KEY, TOKEN_LIFETIME_SECONDS
      Sources: AUTH.md#environment-variables, SETUP.md#environment-variables

You:  What happens if AUTH_SECRET_KEY is missing?
Bot:  [MEDIUM CONFIDENCE] Authentication will fail.
      Sources: SETUP.md#6-troubleshooting
```

The follow-up omits "auth" but still resolves correctly because the prior turn is passed as conversation context.

---

## Design Decisions

| Decision                      | Why                                                                                   | Trade-off                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| TF-IDF over raw word counts   | Down-weights common words; rare identifiers like `AUTH_SECRET_KEY` score higher       | Can't match synonyms — "sign in" ≠ "authenticate"                     |
| Heading-based chunking        | Headings are the author's own topic boundaries; chunks are self-contained and citable | Answers spanning two sections may miss half the evidence              |
| Coverage as confidence signal | 0–100% fraction is intuitive and explainable vs. a raw float                          | A chunk can have high coverage but still be the wrong section         |
| Confidence gate before LLM    | Prevents hallucination when docs don't contain the answer                             | 15% threshold was hand-tuned on 8 queries — not a real validation set |
| Stdlib-only retrieval         | Zero extra dependencies; every line is auditable                                      | Would bottleneck at 100k+ chunks (upgrade path: `scikit-learn`)       |

---

## Testing Summary

**71/71 automated tests passed** across 12 groups — tokenizer, chunker, TF-IDF scoring, confidence thresholds, guardrails, RAG pipeline (mock LLM, no API key needed), conversation history, and end-to-end retrieval.

**Retrieval evaluation on labelled queries:**

```
Hit@k  100%  — right file found in top-5 every time
P@k     51%  — half of returned chunks are from the wrong file
MRR    0.762 — right file is typically 1st or 2nd
```

**What worked:** The confidence gate blocked every out-of-scope test case. The mock-LLM tests confirmed retrieved chunk IDs are actually passed into the RAG prompt. Logging made every wrong retrieval immediately traceable.

**What didn't:** Mean Precision@k is only 51% — TF-IDF over-ranks chunks from the same file that share even one query token. Vocabulary mismatch ("permission" → `require_auth`) causes rank-2 misses. Common English words inflate coverage scores for out-of-scope queries, putting them near the refusal boundary.

**Key lesson:** 71/71 passing is not the same as working well. Unit tests verify each function's spec; the evaluation harness revealed the 51% precision problem that no unit test could catch.

---

## Reflection

**Limitations and biases:**
The system is biased toward users who already know the docs' vocabulary — TF-IDF can only match exact words, not intent. The 15% confidence threshold was tuned on 8 queries (a training set, not a validation set). The chunker assumes well-formatted Markdown; messy real-world docs produce poor chunks. The ground-truth labels in `evaluation.py` reflect one person's judgment of what "correct" means.

**Misuse risks:**

- _False authority_ — answers look authoritative because they cite real file names, even at Low confidence. Mitigation: confidence labels are displayed on every response; retrieval-only mode keeps every byte traceable.
- _Sensitive document exposure_ — DocuBot indexes everything in `docs/`. Mitigation: it is a local single-user CLI with no network access; deploying it as a shared service without access controls would be misuse.
- _Confidence laundering_ — "Medium confidence" could be misread as "probably correct." Mitigation: the README explains coverage is a retrieval signal, not a correctness probability.

**What surprised me during testing:**
All 71 tests passed on the first full run — but Precision@k was still only 51%. The clean pass hid a real quality problem. The gap between "tests green" and "system works well" was the most important thing testing revealed. I also didn't expect common words like "how" and "do" to push clearly out-of-scope queries above the refusal threshold.

**Collaboration with AI (Claude Code):**
The AI was helpful when it suggested splitting docs at heading boundaries instead of blank lines. The reasoning was specific — headings are the author's own topic divisions, not arbitrary formatting — and the change produced a measurable improvement in retrieval quality.

The AI made a clear error in `evaluation.py`, writing `from dataset import SAMPLE_QUERIES, EXPECTED_SOURCES` when `EXPECTED_SOURCES` had never been defined in `dataset.py` — it lived in `evaluation.py` itself. The code would have crashed at runtime. The IDE caught it immediately, but it was a reminder that AI-generated imports and function references are claims about the codebase that need verification, not facts.

---

## Project Structure

```
├── main.py           CLI entry point
├── docubot.py        Core engine — retrieval, confidence gate, conversation history
├── chunker.py        Section-aware Markdown chunker
├── retrieval.py      TF-IDF index (stdlib only)
├── llm_client.py     OpenAI client with grounding prompts
├── evaluation.py     Hit@k · Precision@k · MRR harness
├── tests.py          71 automated tests (no API key needed)
├── logger.py         Rotating file log + console warnings
├── dataset.py        Sample queries and fallback corpus
├── model_card.md     Full design, failure cases, responsible-use guide
├── assets/           SVG system diagrams
└── docs/             AUTH.md  API_REFERENCE.md  DATABASE.md  SETUP.md
```

**Requirements:** Python 3.9+ · `pip install -r requirements.txt` · OpenAI API key for RAG mode only
