import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from eval.golden_set import load_golden_set, mrr, recall_at_k
from search import hybrid_search, keyword_search, search

K = 5
CANDIDATE_LIMIT = 20
USER_ID = 1

COMPARISON_FILE = PROJECT_ROOT / "eval" / "comparison.md"


def get_source_list(results):
    return [result[1] for result in results]


def run_vector_search(question):
    return search(
        question,
        limit=K,
        user_id=USER_ID,
    )


def run_keyword_search(question, language):
    config = "english" if language == "EN" else "simple"

    return keyword_search(
        question,
        k=K,
        config=config,
        user_id=USER_ID,
    )


def run_hybrid_search(question):
    return hybrid_search(
        question,
        limit=K,
        candidate_limit=CANDIDATE_LIMIT,
        user_id=USER_ID,
    )


def evaluate_method(items, retrieval_function):
    source_results = []
    expected = []

    for item in items:
        if item.expected_source is None:
            continue

        retrieved = retrieval_function(item)
        source_results.append(get_source_list(retrieved))
        expected.append(item.expected_source)

    recall = recall_at_k(source_results, expected, K)
    mean_reciprocal_rank = mrr(source_results, expected)

    hits = sum(
        source in results[:K] for results, source in zip(source_results, expected)
    )

    return {
        "results": source_results,
        "recall": recall,
        "mrr": mean_reciprocal_rank,
        "hits": hits,
        "total": len(expected),
    }


def write_comparison(metrics, total_questions):
    lines = [
        "# Retrieval Comparison",
        "",
        f"Golden Set: {total_questions} questions.",
        "Unanswerable questions are excluded from retrieval metrics.",
        f"Answerable questions: {metrics['Vector']['total']}.",
        f"Evaluation cutoff: Top-{K}.",
        "",
        "## Source-Level Retrieval Metrics",
        "",
        "| Method | Recall@5 | Source-level MRR | Hits |",
        "|---|---:|---:|---:|",
    ]

    for method in ("Vector", "Keyword", "Hybrid"):
        result = metrics[method]
        lines.append(
            f"| {method} Search | "
            f"{result['recall']:.2%} | "
            f"{result['mrr']:.4f} | "
            f"{result['hits']}/{result['total']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Recall@5 measures whether the expected document appears in the first five results.",
            "- Source-level MRR measures the reciprocal rank of the first result from the expected document.",
            "- A document match does not guarantee that the retrieved chunk contains the correct answer.",
            "- Multiple chunks from the same document can make source-level ranking look better than actual answer retrieval.",
            "",
            "These metrics evaluate document-level retrieval, not exact answer-chunk retrieval or answer correctness.",
            "",
            "## Evaluation Limitation",
            "",
            "Exact answer-chunk Recall@k and MRR require chunk-level relevance labels.",
            "They are not calculated by this evaluation script.",
            "See `errors.md` for the manually investigated Hybrid retrieval cases.",
        ]
    )

    COMPARISON_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main():
    items = load_golden_set()

    print("=" * 70)
    print("RETRIEVAL METRICS EVALUATION")
    print("=" * 70)

    answerable_count = sum(item.expected_source is not None for item in items)
    unanswerable_count = len(items) - answerable_count

    print(f"Total questions: {len(items)}")
    print(f"Answerable questions: {answerable_count}")
    print(f"Unanswerable questions: {unanswerable_count}")

    metrics = {}

    metrics["Vector"] = evaluate_method(
        items,
        lambda item: run_vector_search(item.question),
    )

    metrics["Keyword"] = evaluate_method(
        items,
        lambda item: run_keyword_search(item.question, item.language),
    )

    metrics["Hybrid"] = evaluate_method(
        items,
        lambda item: run_hybrid_search(item.question),
    )

    print("\n" + "=" * 70)
    print("SOURCE-LEVEL RETRIEVAL COMPARISON")
    print("=" * 70)
    print(f"{'Method':<15}{'Recall@5':<15}{'MRR':<12}{'Hits':<10}")

    for method in ("Vector", "Keyword", "Hybrid"):
        result = metrics[method]

        print(
            f"{method:<15}"
            f"{result['recall']:<15.2%}"
            f"{result['mrr']:<12.4f}"
            f"{result['hits']}/{result['total']}"
        )

    write_comparison(metrics, len(items))

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)
    print(f"Comparison report: {COMPARISON_FILE.relative_to(PROJECT_ROOT)}")
    print("Manual error analysis preserved: eval/errors.md")


if __name__ == "__main__":
    main()
