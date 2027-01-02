import json
import re
import unicodedata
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
    expected_evidence: list[str] | None = None

    @model_validator(mode="after")
    def validate_answerability(self):
        fields = (
            self.expected_source,
            self.expected_page,
            self.reference_answer,
            self.expected_evidence,
        )

        if self.expected_source is None:
            if any(value is not None for value in fields[1:]):
                raise ValueError(
                    "Unanswerable questions must have null page, answer, and evidence."
                )
        else:
            if self.expected_page is None or self.expected_page < 1:
                raise ValueError(
                    "Answerable questions must have a valid expected_page."
                )

            if not self.reference_answer:
                raise ValueError("Answerable questions must have a reference_answer.")

            if not self.expected_evidence:
                raise ValueError("Answerable questions must have expected_evidence.")

            if any(not phrase.strip() for phrase in self.expected_evidence):
                raise ValueError("Evidence phrases cannot be empty.")

        return self


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def has_expected_evidence(
    content: str,
    expected_evidence: list[str] | None,
) -> bool:
    if not expected_evidence:
        return False

    normalized_content = normalize_text(content)

    return all(
        normalize_text(phrase) in normalized_content for phrase in expected_evidence
    )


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


def mrr(
    results: list[list[str]],
    expected: list[str | None],
) -> float:
    if len(results) != len(expected):
        raise ValueError(
            "results and expected must contain the same number of questions."
        )

    answerable_indices = [
        index for index, source in enumerate(expected) if source is not None
    ]

    if not answerable_indices:
        raise ValueError("MRR requires at least one answerable question.")

    reciprocal_ranks = []

    for index in answerable_indices:
        expected_source = expected[index]
        ranked_sources = results[index]

        if expected_source in ranked_sources:
            rank = ranked_sources.index(expected_source) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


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


if __name__ == "__main__":
    items = load_golden_set()

    print(f"Golden Set loaded: {len(items)} questions")
    print(f"Answerable: {sum(item.expected_source is not None for item in items)}")
    print(f"Unanswerable: {sum(item.expected_source is None for item in items)}")
    print(
        "Questions with evidence:",
        sum(bool(item.expected_evidence) for item in items),
    )
