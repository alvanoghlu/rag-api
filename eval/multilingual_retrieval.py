import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search import search

QUESTIONS_PATH = ROOT / "notes" / "multilingual_questions.json"
OUTPUT_PATH = ROOT / "notes" / "multilingual.md"
TOP_K = 5


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def evaluate_question(question: dict) -> dict:
    results = search(question["question"], limit=1000, user_id=1)

    multilingual_results = [
        result for result in results if str(result[1]).startswith("multilingual_")
    ]

    expected_source = question["expected_source"]
    expected_match = normalize(question["match_text"])

    expected_rank = None

    for rank, result in enumerate(multilingual_results, start=1):
        content, source = result[0], result[1]

        if source == expected_source and expected_match in normalize(content):
            expected_rank = rank
            break

    return {
        **question,
        "rank": expected_rank,
        "hit": expected_rank is not None and expected_rank <= TOP_K,
        "top_source": (
            multilingual_results[0][1]
            if multilingual_results
            else "No multilingual result"
        ),
    }


def build_markdown(results: list[dict]) -> str:
    groups = defaultdict(list)

    for result in results:
        pair = (
            result["question_language"],
            result["document_language"],
        )
        groups[pair].append(result)

    total_hits = sum(result["hit"] for result in results)
    total_questions = len(results)

    lines = [
        "# Multilingual RAG Retrieval Evaluation",
        "",
        "## Overall result",
        "",
        f"- Questions: {total_questions}",
        f"- Top-{TOP_K} hits: {total_hits}",
        (
            f"- Overall Hit@{TOP_K}: {total_hits / total_questions:.1%}"
            if total_questions
            else f"- Overall Hit@{TOP_K}: N/A"
        ),
        "",
        "## Results by language pair",
        "",
        "| Question language | Document language | Questions | Top-5 hits | Hit rate |",
        "|---|---|---:|---:|---:|",
    ]

    pair_rates = {}

    for pair in sorted(groups):
        group = groups[pair]
        hits = sum(item["hit"] for item in group)
        rate = hits / len(group)
        pair_rates[pair] = rate

        lines.append(f"| {pair[0]} | {pair[1]} | {len(group)} | {hits} | {rate:.1%} |")

    lines.extend(["", "## Weakest observed language pair", ""])

    weakest_rate = min(pair_rates.values())

    if weakest_rate >= 1.0:
        lines.append(
            "No weakest language pair was identified: "
            "all tested language pairs achieved 100% Hit@5."
        )
    else:
        weakest_pairs = [
            pair for pair, rate in pair_rates.items() if rate == weakest_rate
        ]

        for pair in weakest_pairs:
            group = groups[pair]
            hits = sum(item["hit"] for item in group)

            lines.append(
                f"- **{pair[0]} → {pair[1]}**: "
                f"{hits}/{len(group)} ({weakest_rate:.1%} Hit@{TOP_K})."
            )

    lines.extend(
        [
            "",
            (
                "Results are based on the current test sample. "
                "Pairs with few questions should not be treated as a "
                "conclusive language-level benchmark."
            ),
            "",
            "## Individual questions",
            "",
            "| # | Question language | Target language | Rank | Hit@5 | Question |",
            "|---:|---|---|---:|---|---|",
        ]
    )

    for index, result in enumerate(results, start=1):
        rank = str(result["rank"]) if result["rank"] is not None else "Not found"
        hit = "Yes" if result["hit"] else "No"
        question = result["question"].replace("|", "\\|")

        lines.append(
            f"| {index} | {result['question_language']} | "
            f"{result['document_language']} | {rank} | {hit} | "
            f"{question} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    questions = load_questions()

    if len(questions) != 15:
        raise RuntimeError(f"Expected 15 questions, found {len(questions)}.")

    language_counts = defaultdict(int)

    for question in questions:
        language_counts[question["question_language"]] += 1

    for language in ("AZ", "TR", "EN"):
        if language_counts[language] != 5:
            raise RuntimeError(
                f"Expected 5 {language} questions, found {language_counts[language]}."
            )

    results = []

    for index, question in enumerate(questions, start=1):
        result = evaluate_question(question)
        results.append(result)

        rank = str(result["rank"]) if result["rank"] is not None else "Not found"

        print(
            f"{index:02d}. {result['question_language']} -> "
            f"{result['document_language']} | "
            f"rank={rank} | "
            f"Hit@5={result['hit']} | "
            f"target={result['expected_source']}"
        )

    markdown = build_markdown(results)
    OUTPUT_PATH.write_text(markdown, encoding="utf-8")

    print(f"\nEvaluation report saved to: {OUTPUT_PATH}")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
