import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_FILE = PROJECT_ROOT / "eval" / "golden.json"

QuestionType = Literal[
    "simple",
    "multi_doc",
    "numeric",
    "multilingual",
    "unanswerable",
]
QuestionSplit = Literal["train", "test"]


class GoldenItem(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=5)
    language: Literal["AZ", "TR", "EN"]
    type: QuestionType
    split: QuestionSplit = "train"
    expected_source: str | list[str] | None
    expected_page: int | list[int] | None
    reference_answer: str | None
    expected_evidence: list[str] | None = None

    @model_validator(mode="after")
    def validate_answerability(self):
        if self.expected_source is None:
            if any(
                value is not None
                for value in (
                    self.expected_page,
                    self.reference_answer,
                    self.expected_evidence,
                )
            ):
                raise ValueError(
                    "Unanswerable questions must have null page, answer, and evidence."
                )

            if self.type != "unanswerable":
                raise ValueError(
                    "Questions without an expected source must have type='unanswerable'."
                )

            return self

        if self.type == "unanswerable":
            raise ValueError("Answerable questions cannot have type='unanswerable'.")

        sources = (
            self.expected_source
            if isinstance(self.expected_source, list)
            else [self.expected_source]
        )

        pages = (
            self.expected_page
            if isinstance(self.expected_page, list)
            else [self.expected_page]
        )

        if not sources or any(not source.strip() for source in sources):
            raise ValueError("Expected sources cannot be empty.")

        if len(sources) != len(set(sources)):
            raise ValueError("Expected sources cannot contain duplicates.")

        if len(pages) != len(sources):
            raise ValueError(
                "The number of expected pages must match the number of sources."
            )

        if any(page is None or page < 1 for page in pages):
            raise ValueError("Every expected page must be at least 1.")

        if len(sources) > 1 and self.type != "multi_doc":
            raise ValueError(
                "Questions with multiple sources must have type='multi_doc'."
            )

        if len(sources) == 1 and self.type == "multi_doc":
            raise ValueError("Multi-document questions must have at least two sources.")

        if not self.reference_answer:
            raise ValueError("Answerable questions must have a reference_answer.")

        if not self.expected_evidence:
            raise ValueError("Answerable questions must have expected_evidence.")

        if any(not phrase.strip() for phrase in self.expected_evidence):
            raise ValueError("Evidence phrases cannot be empty.")

        return self


def get_expected_sources(
    expected: str | list[str] | None,
) -> list[str]:
    if expected is None:
        return []

    return expected if isinstance(expected, list) else [expected]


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


def load_golden_set(split: QuestionSplit | None = None) -> list[GoldenItem]:
    raw_data = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))

    items = [GoldenItem.model_validate(item) for item in raw_data]

    ids = [item.id for item in items]

    if len(ids) != len(set(ids)):
        raise ValueError("Golden Set contains duplicate IDs.")

    if split is not None:
        items = [item for item in items if item.split == split]

    return items


def recall_at_k(
    results: list[list[str]],
    expected: list[str | list[str] | None],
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

    hits = 0

    for index in answerable_indices:
        required_sources = set(get_expected_sources(expected[index]))
        retrieved_sources = set(results[index][:k])

        if required_sources.issubset(retrieved_sources):
            hits += 1

    return hits / len(answerable_indices)


def mrr(
    results: list[list[str]],
    expected: list[str | list[str] | None],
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
        required_sources = get_expected_sources(expected[index])
        ranked_sources = results[index]

        if not all(source in ranked_sources for source in required_sources):
            reciprocal_ranks.append(0.0)
            continue

        last_required_rank = max(
            ranked_sources.index(source) + 1 for source in required_sources
        )

        reciprocal_ranks.append(1 / last_required_rank)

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

    if not expected:
        return {
            "recall_at_k": None,
            "hits": 0,
            "total": 0,
        }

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
