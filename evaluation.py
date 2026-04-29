"""
Retrieval evaluation harness for DocuBot Pro.

Metrics
-------
Hit@k
    1 if any expected file appears among the top-k retrieved chunks.
    Answers the question: "Did the system find something relevant?"

Mean Precision@k
    (# relevant chunks in top-k) / k, averaged across queries.
    Answers: "How much of what it returned was actually useful?"

MRR  (Mean Reciprocal Rank)
    1 / rank_of_first_relevant_chunk, averaged across queries.
    Answers: "How quickly did the correct source appear?"
    MRR = 1.0 means the right file was always #1; 0.5 means it was usually #2.

All three metrics are standard in information retrieval. Together they give a
richer picture than hit rate alone — a system can have a high hit rate but
poor MRR if it buries the right answer at rank 4 every time.
"""

from dataset import SAMPLE_QUERIES
from logger import get_logger

log = get_logger(__name__)

# Ground-truth map: query substring → filenames expected in retrieval results
EXPECTED_SOURCES = {
    "auth token": ["AUTH.md"],
    "environment variables": ["AUTH.md"],
    "database": ["DATABASE.md"],
    "users": ["API_REFERENCE.md"],
    "projects": ["API_REFERENCE.md"],
    "refresh": ["AUTH.md"],
    "users table": ["DATABASE.md"],
}


# ------------------------------------------------------------------
# Ground-truth lookup
# ------------------------------------------------------------------

def expected_files_for_query(query: str) -> list:
    """
    Return the list of filenames expected to appear in retrieval results
    for this query. Matching is by substring of the query text.
    """
    q = query.lower()
    seen = set()
    files = []
    for key, fnames in EXPECTED_SOURCES.items():
        if key in q:
            for f in fnames:
                if f not in seen:
                    seen.add(f)
                    files.append(f)
    return files


# ------------------------------------------------------------------
# Core evaluation
# ------------------------------------------------------------------

def evaluate_retrieval(bot, top_k: int = 5) -> dict:
    """
    Run bot.retrieve() against all SAMPLE_QUERIES and compute metrics.

    Returns a dict with keys:
        hit_rate              float in [0, 1]
        mean_precision_at_k   float in [0, 1]
        mrr                   float in [0, 1]
        queries_evaluated     int  (queries with ground-truth labels)
        details               list of per-query result dicts
    """
    log.info(
        "Evaluation started | top_k=%d | queries=%d", top_k, len(SAMPLE_QUERIES)
    )
    results = []
    total_hit = 0
    total_precision = 0.0
    total_mrr = 0.0
    n_labelled = 0

    for query in SAMPLE_QUERIES:
        expected = expected_files_for_query(query)
        raw = bot.retrieve(query, top_k=top_k)

        # Extract just the filename part from chunk IDs like "AUTH.md#section"
        retrieved_files = [r.chunk_id.split("#")[0] for r in raw]

        if not expected:
            # No ground truth for this query — record but exclude from metrics
            results.append({
                "query": query,
                "expected": expected,
                "retrieved": retrieved_files,
                "hit": None,
                "precision_at_k": None,
                "mrr": None,
            })
            continue

        n_labelled += 1

        # Hit@k
        hit = any(f in retrieved_files for f in expected)
        if hit:
            total_hit += 1

        # Precision@k
        relevant = sum(1 for f in retrieved_files if f in expected)
        p_at_k = relevant / len(retrieved_files) if retrieved_files else 0.0
        total_precision += p_at_k

        # MRR
        mrr = 0.0
        for rank, f in enumerate(retrieved_files, start=1):
            if f in expected:
                mrr = 1.0 / rank
                break
        total_mrr += mrr

        log.info(
            "Query eval | hit=%s P@k=%.2f MRR=%.2f | '%s'",
            hit, p_at_k, mrr, query,
        )
        results.append({
            "query": query,
            "expected": expected,
            "retrieved": retrieved_files,
            "hit": hit,
            "precision_at_k": round(p_at_k, 3),
            "mrr": round(mrr, 3),
        })

    denom = n_labelled or 1
    metrics = {
        "hit_rate": round(total_hit / denom, 3),
        "mean_precision_at_k": round(total_precision / denom, 3),
        "mrr": round(total_mrr / denom, 3),
        "queries_evaluated": n_labelled,
        "details": results,
    }
    log.info(
        "Evaluation complete | Hit@k=%.0f%% P@k=%.0f%% MRR=%.3f",
        metrics["hit_rate"] * 100,
        metrics["mean_precision_at_k"] * 100,
        metrics["mrr"],
    )
    return metrics


# ------------------------------------------------------------------
# Pretty printing
# ------------------------------------------------------------------

def print_eval_results(metrics: dict) -> None:
    """Print a human-readable evaluation report."""
    w = 54
    print()
    print("=" * w)
    print("  DocuBot Pro — Retrieval Evaluation")
    print("=" * w)
    print(f"  Queries with ground truth : {metrics['queries_evaluated']}")
    print(f"  Hit@k                     : {metrics['hit_rate']:.0%}")
    print(f"  Mean Precision@k          : {metrics['mean_precision_at_k']:.0%}")
    print(f"  MRR                       : {metrics['mrr']:.3f}")
    print("=" * w)
    print()

    for item in metrics["details"]:
        if item["hit"] is None:
            continue
        mark = "✓" if item["hit"] else "✗"
        query_display = item["query"][:58]
        print(f"  {mark}  {query_display}")
        print(f"       expected  : {item['expected']}")
        print(f"       retrieved : {item['retrieved']}")
        print(
            f"       P@k={item['precision_at_k']}  "
            f"MRR={item['mrr']}"
        )
        print()


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    from docubot import DocuBot

    print("Initialising DocuBot Pro...")
    bot = DocuBot()
    metrics = evaluate_retrieval(bot)
    print_eval_results(metrics)
