import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from search import search

QUESTIONS_FILE = PROJECT_ROOT / "notes" / "questions.json"
K_VALUES = (3, 5, 8)


def normalize_text(value: str) -> str:
    """Normalize case and whitespace for reliable text matching."""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def is_relevant(result: tuple, expected_chunks: list[dict]) -> bool:
    content, source, page, _distance = result
    normalized_content = normalize_text(content)

    for expected in expected_chunks:
        expected_text = normalize_text(expected["match_text"])

        if (
            source == expected["source"]
            and page == expected["page"]
            and expected_text in normalized_content
        ):
            return True

    return False


def evaluate_question(
    expected_chunks: list[dict],
    results: list[tuple],
    k: int,
) -> dict:
    retrieved = results[:k]

    relevant_results = [
        result for result in retrieved if is_relevant(result, expected_chunks)
    ]

    expected_count = len(expected_chunks)
    recall = len(relevant_results) / expected_count if expected_count else 0.0

    precision = len(relevant_results) / len(retrieved) if retrieved else 0.0

    reciprocal_rank = 0.0

    for rank, result in enumerate(retrieved, start=1):
        if is_relevant(result, expected_chunks):
            reciprocal_rank = 1.0 / rank
            break

    return {
        "hit": bool(relevant_results),
        "recall": recall,
        "precision": precision,
        "mrr": reciprocal_rank,
    }


def main() -> None:
    questions = load_questions()

    totals = {
        k: {
            "hits": 0,
            "recall": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
        }
        for k in K_VALUES
    }

    relevant_distances = []
    irrelevant_distances = []

    print(f"Questions: {len(questions)}")
    print(f"K values: {K_VALUES}")
    print("=" * 100)

    for index, test_case in enumerate(questions, start=1):
        question = test_case["question"]
        expected_chunks = test_case["expected_chunks"]

        results = search(question, limit=max(K_VALUES), user_id=1)

        print(f"\n[{index}/{len(questions)}] {question}")

        for rank, result in enumerate(results, start=1):
            content, source, page, distance = result
            relevant = is_relevant(result, expected_chunks)

            if relevant:
                relevant_distances.append(distance)
                status = "CORRECT"
            else:
                irrelevant_distances.append(distance)
                status = "OTHER"

            print(
                f"  {rank}. [{status}] {source} | page={page} | distance={distance:.4f}"
            )
            print(f"     {content[:140].replace(chr(10), ' ')}")

        row = []

        for k in K_VALUES:
            metrics = evaluate_question(expected_chunks, results, k)

            totals[k]["hits"] += int(metrics["hit"])
            totals[k]["recall"] += metrics["recall"]
            totals[k]["precision"] += metrics["precision"]
            totals[k]["mrr"] += metrics["mrr"]

            row.append(
                f"K={k}: {'YES' if metrics['hit'] else 'NO'} "
                f"(Recall={metrics['recall']:.0%})"
            )

        print("  " + " | ".join(row))

    print("\n" + "=" * 100)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 100)

    question_count = len(questions)

    print(f"\n{'K':<8}{'Hit Rate':<15}{'Recall':<15}{'Precision':<15}{'MRR':<10}")

    for k in K_VALUES:
        values = totals[k]

        hit_rate = values["hits"] / question_count
        recall = values["recall"] / question_count
        precision = values["precision"] / question_count
        mrr = values["mrr"] / question_count

        print(f"{k:<8}{hit_rate:<15.2%}{recall:<15.2%}{precision:<15.2%}{mrr:<10.4f}")

    print("\nDISTANCE ANALYSIS")
    print("=" * 100)

    if relevant_distances:
        print(
            f"Correct chunks: {len(relevant_distances)} | "
            f"Min: {min(relevant_distances):.4f} | "
            f"Max: {max(relevant_distances):.4f} | "
            f"Average: {sum(relevant_distances) / len(relevant_distances):.4f}"
        )

    if irrelevant_distances:
        print(
            f"Other chunks: {len(irrelevant_distances)} | "
            f"Min: {min(irrelevant_distances):.4f} | "
            f"Max: {max(irrelevant_distances):.4f} | "
            f"Average: {sum(irrelevant_distances) / len(irrelevant_distances):.4f}"
        )


if __name__ == "__main__":
    main()
