import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval_quality import (
    K_VALUES,
    evaluate_question,
    load_questions,
)

from search import hybrid_search, search

CANDIDATE_LIMIT = 20


def evaluate_retrieval_system(
    questions: list[dict],
    retrieval_function,
    system_name: str,
) -> dict:
    totals = {
        k: {
            "hits": 0,
            "recall": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
        }
        for k in K_VALUES
    }

    print(f"\n{'=' * 100}")
    print(f"{system_name.upper()} EVALUATION")
    print("=" * 100)

    for index, test_case in enumerate(questions, start=1):
        question = test_case["question"]
        expected_chunks = test_case["expected_chunks"]

        results = retrieval_function(question)

        print(f"\n[{index}/{len(questions)}] {question}")

        if results:
            content, source, page, distance = results[0]

            print(f"Top result: {source}, page {page}")
            print(f"Vector distance: {distance:.6f}")
            print(f"Content: {content[:180]}")
        else:
            print("Top result: No results")

        for k in K_VALUES:
            metrics = evaluate_question(
                expected_chunks,
                results,
                k,
            )

            totals[k]["hits"] += int(metrics["hit"])
            totals[k]["recall"] += metrics["recall"]
            totals[k]["precision"] += metrics["precision"]
            totals[k]["mrr"] += metrics["mrr"]

    question_count = len(questions)

    for k in K_VALUES:
        for metric in ("recall", "precision", "mrr"):
            totals[k][metric] /= question_count

        totals[k]["hit_rate"] = totals[k]["hits"] / question_count

    return totals


def print_comparison(
    vector_metrics: dict,
    hybrid_metrics: dict,
) -> None:
    print("\n" + "=" * 100)
    print("VECTOR SEARCH VS HYBRID SEARCH")
    print("=" * 100)

    header = (
        f"{'K':<5}"
        f"{'System':<12}"
        f"{'Hit Rate':<14}"
        f"{'Recall':<14}"
        f"{'Precision':<14}"
        f"{'MRR':<14}"
    )

    print(header)
    print("-" * len(header))

    for k in K_VALUES:
        for system_name, metrics in (
            ("Vector", vector_metrics),
            ("Hybrid", hybrid_metrics),
        ):
            result = metrics[k]

            print(
                f"{k:<5}"
                f"{system_name:<12}"
                f"{result['hit_rate']:<14.2%}"
                f"{result['recall']:<14.2%}"
                f"{result['precision']:<14.2%}"
                f"{result['mrr']:<14.4f}"
            )

        print("-" * len(header))


def main() -> None:
    questions = load_questions()

    print(f"Questions: {len(questions)}")
    print(f"K values: {K_VALUES}")
    print(f"Hybrid candidate limit: {CANDIDATE_LIMIT}")

    vector_metrics = evaluate_retrieval_system(
        questions=questions,
        retrieval_function=lambda question: search(
            question,
            limit=CANDIDATE_LIMIT,
            user_id=1,
        ),
        system_name="Vector Search",
    )

    hybrid_metrics = evaluate_retrieval_system(
        questions=questions,
        retrieval_function=lambda question: hybrid_search(
            question,
            limit=CANDIDATE_LIMIT,
            candidate_limit=CANDIDATE_LIMIT,
            user_id=1,
        ),
        system_name="Hybrid Search",
    )

    print_comparison(
        vector_metrics,
        hybrid_metrics,
    )


if __name__ == "__main__":
    main()
