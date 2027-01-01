import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_FILE = PROJECT_ROOT / "eval" / "golden.json"


class GoldenItem(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=5)
    language: Literal["AZ", "TR", "EN"]
    expected_source: str | None
    expected_page: int | None
    reference_answer: str | None

    @model_validator(mode="after")
    def validate_answerability(self):
        fields = (
            self.expected_source,
            self.expected_page,
            self.reference_answer,
        )

        if self.expected_source is None:
            if any(value is not None for value in fields[1:]):
                raise ValueError(
                    "Unanswerable questions must have null page and answer."
                )
        else:
            if self.expected_page is None or self.expected_page < 1:
                raise ValueError(
                    "Answerable questions must have a valid expected_page."
                )

            if not self.reference_answer:
                raise ValueError("Answerable questions must have a reference_answer.")

        return self


def load_golden_set() -> list[GoldenItem]:
    raw_data = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))

    items = [GoldenItem.model_validate(item) for item in raw_data]

    ids = [item.id for item in items]

    if len(ids) != len(set(ids)):
        raise ValueError("Golden Set contains duplicate IDs.")

    return items


def recall_at_k(
    results: list[list[str]],
    expected: list[str | None],
    k: int,
) -> float:
    if k < 1:
        raise ValueError("k must be at least 1.")

    if len(results) != len(expected):
        raise ValueError(
            "results and expected must contain the same number of questions."
        )

    answerable_indices = [
        index for index, source in enumerate(expected) if source is not None
    ]

    if not answerable_indices:
        raise ValueError("Recall@k requires at least one answerable question.")

    hits = sum(expected[index] in results[index][:k] for index in answerable_indices)

    return hits / len(answerable_indices)


def evaluate_retrieval_system(retrieval_function, items, k=5):
    results = []
    expected = []

    for item in items:
        if item.expected_source is None:
            continue

        retrieved = retrieval_function(item.question)

        sources = [result[1] for result in retrieved]

        results.append(sources)
        expected.append(item.expected_source)

    score = recall_at_k(results, expected, k)

    return {
        "recall_at_k": score,
        "hits": round(score * len(expected)),
        "total": len(expected),
    }


def main():
    from search import hybrid_search, search

    items = load_golden_set()

    answerable = sum(item.expected_source is not None for item in items)
    unanswerable = len(items) - answerable

    print("=" * 65)
    print("GOLDEN SET VALIDATION")
    print("=" * 65)
    print(f"Total questions: {len(items)}")
    print(f"Answerable: {answerable}")
    print(f"Unanswerable: {unanswerable}")

    print("\nLanguage distribution:")
    for language in ("AZ", "TR", "EN"):
        count = sum(item.language == language for item in items)
        print(f"{language}: {count}")

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION")
    print("=" * 65)

    vector_result = evaluate_retrieval_system(
        retrieval_function=lambda question: search(
            question,
            limit=5,
            user_id=1,
        ),
        items=items,
        k=5,
    )

    hybrid_result = evaluate_retrieval_system(
        retrieval_function=lambda question: hybrid_search(
            question,
            limit=5,
            candidate_limit=20,
            user_id=1,
        ),
        items=items,
        k=5,
    )

    print(
        f"Vector Search Recall@5: "
        f"{vector_result['recall_at_k']:.2%} "
        f"({vector_result['hits']}/{vector_result['total']})"
    )

    print(
        f"Hybrid Search Recall@5: "
        f"{hybrid_result['recall_at_k']:.2%} "
        f"({hybrid_result['hits']}/{hybrid_result['total']})"
    )


if __name__ == "__main__":
    main()
