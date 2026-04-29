# DocuBot Pro — Model Card

> Version: Pro (module 4 final)  
> Author: Enoch Owoade  
> Date: 2026-04-28

---

## 1. System Overview

**What problem does DocuBot Pro solve?**

Developers working on a codebase often spend significant time scanning scattered
documentation files to answer basic questions — "what environment variable controls
token lifetime?", "which endpoint returns all users?". DocuBot Pro answers these
natural-language questions by locating the most relevant documentation sections,
citing them by name, and refusing to guess when the evidence is insufficient.
The goal is a trustworthy assistant, not an impressive-sounding one.

**Inputs**

- A natural-language developer question (e.g. "How do I refresh an auth token?")
- A folder of `.md` or `.txt` documentation files
- Optional: `OPENAI_API_KEY` — enables LLM-synthesised answers (RAG mode)

**Outputs**

- A direct answer (RAG mode) or raw ranked snippets (retrieval-only mode)
- Source citations: exact `filename#section-slug` for every answer
- A confidence level: **High** / **Medium** / **Low** — or an explicit refusal
- Conversation awareness: the last 3 Q&A turns inform follow-up answers

---

## 2. Retrieval Design

### How it works

**Step 1 — Section-aware chunking** (`chunker.py`)

Documents are split at Markdown heading boundaries (`#`, `##`, `###`).  
Each chunk is labelled with a stable ID: `AUTH.md#token-generation`.

_Why headings?_ The prototype split on blank lines (paragraphs). Paragraph
boundaries are arbitrary formatting choices; heading boundaries reflect the
author's own topic divisions. A chunk about "Token Generation" contains only
token-generation content, making it far more focused for retrieval.

**Step 2 — TF-IDF indexing** (`retrieval.py`)

An inverted index is built over all chunks using standard TF-IDF:

```
TF(t, d)  = count(t in d) / total_tokens(d)
IDF(t)    = log((N+1) / (df(t)+1)) + 1      ← Laplace-smoothed
Score(d)  = Σ TF(t,d) × IDF(t)  for t in query tokens
```

The smoothed IDF prevents common words (like "the") from scoring zero while
still giving them very low weight relative to rare technical terms.

**Step 3 — Confidence from query term coverage**

After retrieval, a second metric is computed for the top chunk:

```
Coverage = |{unique query tokens} ∩ {chunk tokens}| / |unique query tokens|
```

This is more human-interpretable than a raw float score:

- **High** ≥ 60% — answer is likely precise
- **Medium** ≥ 30% — relevant but may miss nuance
- **Low** ≥ 15% — weakly related; verify manually
- **None** < 15% — system refuses to answer

### Tradeoffs

| Choice                     | Benefit                                                     | Cost                                                |
| -------------------------- | ----------------------------------------------------------- | --------------------------------------------------- |
| TF-IDF over raw word count | Downweights common words; rare technical terms score higher | Cannot handle synonyms ("auth" ≠ "authenticate")    |
| Heading-based chunking     | Semantically focused chunks                                 | Answers spanning two sections may miss one half     |
| Stdlib only (no sklearn)   | Zero extra dependencies; fully auditable                    | Less optimised than a vectorised library            |
| Coverage for confidence    | Intuitive 0–100% range; easy to explain                     | A chunk can have high coverage on the wrong section |

---

## 3. Use of the LLM (OpenAI)

### When the LLM is called vs. not

| Mode                       | LLM called?                                         | What the user sees                              |
| -------------------------- | --------------------------------------------------- | ----------------------------------------------- |
| Retrieval only             | **Never**                                           | Raw chunk text with `[filename#section]` labels |
| Conversation (RAG)         | **Only after retrieval passes the confidence gate** | Synthesised answer with chunk ID citations      |
| Below confidence threshold | **Never**                                           | Explicit refusal message                        |

Retrieval-only mode is fully auditable — every byte of the answer comes
from the documentation files, with no model transformation.

### Prompt design

The system instruction (passed once at model-init time) gives the model four
non-negotiable rules:

1. Answer **only** from the provided snippets
2. **Cite** at least one source by its chunk ID
3. Use a **fixed refusal phrase** when snippets are insufficient — the evaluation
   harness checks for this phrase programmatically
4. Never **invent** identifiers (function names, env vars, endpoints, field names)
   not present in the snippets

Conversation history is summarised compactly (last 3 turns, answers truncated
to 200 chars) so the model can resolve follow-up pronouns without consuming
large amounts of the context window.

---

## 4. Experiments and Comparisons

Same eight sample queries run in all three modes:

| Query                                       | Naive LLM                                      | Retrieval Only                    | RAG                                                         |
| ------------------------------------------- | ---------------------------------------------- | --------------------------------- | ----------------------------------------------------------- |
| Where is the auth token generated?          | Plausible but cites `jwt.sign()` (not in docs) | ✓ `AUTH.md#token-generation`      | ✓ Accurate; cites correct chunk                             |
| What environment variables are required?    | Lists many envvars not in the docs             | ✓ `AUTH.md#environment-variables` | ✓ Lists exactly `AUTH_SECRET_KEY`, `TOKEN_LIFETIME_SECONDS` |
| How do I connect to the database?           | Gives a SQLAlchemy example (not in docs)       | ✓ `DATABASE.md`, `SETUP.md`       | ✓ Mentions `DATABASE_URL`; cites SETUP.md                   |
| Which endpoint lists all users?             | Mostly correct — but invents pagination params | ✓ `API_REFERENCE.md`              | ✓ Concise; no invented params                               |
| Is there any mention of payment processing? | "Typically you would use Stripe…"              | ✓ Refuses — no matching chunks    | ✓ Refuses correctly                                         |
| How does a client refresh an access token?  | Mostly right, adds invented response fields    | ✓ Shows `/api/refresh`            | ✓ Correct; concise                                          |
| Which fields are stored in the users table? | Correct (simple factual lookup)                | ✓ `DATABASE.md#database-guide`    | ✓ Correct                                                   |
| What does /api/projects/\<id> return?       | Invents a `members` array field                | ✓ `API_REFERENCE.md`              | ✓ Says "detailed project info"; no invented fields          |

**Patterns observed:**

- _Naive LLM looks impressive but is untrustworthy_ — it fabricates field names,
  function arguments, and library calls with high confidence. For developer docs
  this is dangerous: a developer who trusts the invented `jwt.sign()` example may
  ship broken or insecure code.
- _Retrieval-only is reliable and fast_ — it never invents anything, but the
  raw chunk text can be verbose. Best for quick audits or automated pipelines.
- _RAG is clearly best when_ the question requires combining two sections
  (e.g. "what do I need to configure for auth?" spans `AUTH.md` and `SETUP.md`)
  or when a synthesised answer is more readable than three raw paragraphs.

---

## 5. Failure Cases and Guardrails

### Failure case 1 — Vocabulary mismatch

- **Question:** "How do I make a request that needs permission?"
- **System retrieved:** `API_REFERENCE.md#api-reference` (partial match on "request")
- **Should have retrieved:** `AUTH.md#validating-requests`
- **Root cause:** TF-IDF cannot connect "permission" to the `require_auth` decorator
  described in the docs. The vocabulary used in the query does not overlap with
  the vocabulary used in the relevant section.
- **Mitigation path:** Add a semantic embedding layer (e.g. sentence-transformers)
  alongside TF-IDF.

### Failure case 2 — Cross-section reasoning gap

- **Question:** "What do I need to configure before starting the server?"
- **System returned:** `SETUP.md#setup-guide` (mentions `DATABASE_URL`, `AUTH_SECRET_KEY`)
- **Complete answer needs:** `AUTH.md#environment-variables` too (`TOKEN_LIFETIME_SECONDS`)
- **Root cause:** The two sections score similarly; which one ranks first depends on
  the exact query wording. Increasing `top_k` from 4 to 6 surfaces both, but the
  LLM prompt grows longer.

### Guardrails implemented

| Guardrail                   | How it works                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------- |
| Confidence gate             | Queries below 15% query term coverage are refused before the LLM is called                  |
| Grounded prompt             | System instruction prohibits inventing identifiers not in snippets                          |
| Fixed refusal phrase        | LLM must say a specific string when snippets are insufficient — detectable programmatically |
| History size limit          | Only 3 turns of history reach the LLM; old context cannot leak into new answers             |
| Source citation requirement | Every RAG answer must cite at least one chunk ID, making it auditable                       |

---

## 6. Limitations and Future Improvements

**Current limitations**

1. **No semantic understanding** — TF-IDF cannot match synonyms or paraphrases.
   "Sign in" and "authenticate" will not match the same chunks.
2. **No cross-chunk synthesis in retrieval** — if an answer genuinely spans two
   separate headings, one may be missed.
3. **Coverage confidence is coarse** — a chunk that contains all query words but
   in an unrelated context will score as "High" confidence incorrectly.
4. **No index update** — docs/ changes require a full restart to take effect.
5. **OpenAI API latency** — 1–3 second response times are acceptable for interactive
   use but impractical for high-volume automation.

**Future improvements**

1. **Hybrid retrieval** — combine TF-IDF with a small embedding model
   (e.g. `all-MiniLM-L6-v2`) using a re-ranking step. This solves
   vocabulary-mismatch cases while keeping the explainable TF-IDF layer.

2. **Streaming output** — use OpenAI's streaming API to display partial answers
   character by character. This turns a 2-second wait into a responsive experience.

3. **Incremental indexing** — watch `docs/` with `watchdog` and rebuild only
   changed chunks, rather than re-indexing the full corpus on restart.

---

## 7. Responsible Use

**Where could this system cause real-world harm if used carelessly?**

- A developer who trusts a "High confidence" answer and acts on it without checking
  the cited source could ship code with missing security configuration (e.g. missing
  `AUTH_SECRET_KEY` validation), incorrect API calls, or wrong database schemas.
- If the documentation itself is outdated, DocuBot will confidently cite wrong
  information — it has no way to detect documentation staleness.
- In RAG mode the LLM can produce slightly inaccurate summaries even when the
  retrieved chunk is correct. The generated answer and the cited source are not
  always identical.

**Safe-use guidelines for developers**

- **Always read the cited source** before acting on a DocuBot answer.
  Treat it as a smarter `grep`, not a decision oracle.
- **Use retrieval-only mode** when auditability matters more than readability
  (e.g. security reviews, compliance checks).
- **Treat Low-confidence answers as hints**, not facts. If confidence is Low,
  search the docs manually before relying on the answer.
- **Keep your documentation up to date.** DocuBot's accuracy is bounded by
  the quality of its source material — if the docs are wrong, DocuBot will be wrong.
- **Do not use for safety-critical decisions** (access control configuration,
  cryptographic parameters) without independent verification.
