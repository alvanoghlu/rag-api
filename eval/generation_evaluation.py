import argparse
import json
import re
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from eval.golden_set import GoldenItem, load_golden_set
from eval.judge import judge
from language import get_abstention_answer
from search import hybrid_search

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "eval"

RESULTS_FILE = EVAL_DIR / "generation_results.json"
MANUAL_FILE = EVAL_DIR / "manual_faithfulness.json"
REPORT_FILE = EVAL_DIR / "generation.md"

USER_ID = 1
RETRIEVAL_LIMIT = 10
FAITHFULNESS_SAMPLE_SIZE = 10

LANGUAGE_SAMPLE_COUNTS = {
    "AZ": 4,
    "TR": 3,
    "EN": 3,
}


def normalize_answer(answer: str) -> str:
    normalized = answer.strip().lower()
    normalized = re.sub(r"[.!?؟]+$", "", normalized)
    return normalized


def is_abstention(answer: str, language: str) -> bool:
    expected = get_abstention_answer(language)

    return normalize_answer(answer) == normalize_answer(expected)


def select_faithfulness_items(
    items: list[GoldenItem],
) -> list[GoldenItem]:
    answerable_by_language = {
        language: [
            item
            for item in items
            if item.language == language and item.expected_source is not None
        ]
        for language in LANGUAGE_SAMPLE_COUNTS
    }

    selected = []

    for language, count in LANGUAGE_SAMPLE_COUNTS.items():
        available = answerable_by_language[language]

        if len(available) < count:
            raise ValueError(
                f"Not enough answerable {language} questions "
                f"for the faithfulness sample."
            )

        selected.extend(available[:count])

    return selected


def calculate_metrics(
    results: list[dict],
) -> dict:
    total = len(results)

    if total == 0:
        raise ValueError("Cannot calculate metrics without results.")

    answerable = [item for item in results if item["expected_source"] is not None]
    unanswerable = [item for item in results if item["expected_source"] is None]

    successful = [item for item in results if item["status"] == "success"]

    correct_answerability = sum(item["answerability_correct"] for item in successful)

    false_abstentions = sum(
        item["expected_source"] is not None and item["abstained"] for item in successful
    )

    false_answers = sum(
        item["expected_source"] is None and not item["abstained"] for item in successful
    )

    source_hits = sum(
        item["expected_source"] in item["sources"]
        for item in successful
        if item["expected_source"] is not None
    )

    page_hits = sum(
        any(
            source["source"] == item["expected_source"]
            and source["page"] == item["expected_page"]
            for source in item["returned_sources"]
        )
        for item in successful
        if item["expected_source"] is not None
    )

    answerable_success_count = sum(item["status"] == "success" for item in answerable)

    unanswerable_success_count = sum(
        item["status"] == "success" for item in unanswerable
    )

    return {
        "total": total,
        "successful": len(successful),
        "failed": total - len(successful),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answerability_accuracy": correct_answerability / len(successful)
        if successful
        else 0.0,
        "abstention_rate": sum(item["abstained"] for item in successful)
        / len(successful)
        if successful
        else 0.0,
        "false_abstentions": false_abstentions,
        "false_answers": false_answers,
        "source_hit_rate": source_hits / answerable_success_count
        if answerable_success_count
        else 0.0,
        "expected_page_hit_rate": page_hits / answerable_success_count
        if answerable_success_count
        else 0.0,
        "answerable_success_count": answerable_success_count,
        "unanswerable_success_count": unanswerable_success_count,
    }


def calculate_agreement(
    manual_cases: list[dict],
) -> dict:
    labelled = [
        item
        for item in manual_cases
        if isinstance(item.get("manual_faithful"), bool)
        and isinstance(item.get("judge_faithful"), bool)
    ]

    if not labelled:
        return {
            "labelled": 0,
            "agreement": None,
            "agreements": 0,
            "disagreements": 0,
        }

    agreements = sum(
        item["manual_faithful"] == item["judge_faithful"] for item in labelled
    )

    return {
        "labelled": len(labelled),
        "agreement": agreements / len(labelled),
        "agreements": agreements,
        "disagreements": len(labelled) - agreements,
    }


def evaluate_question(item: GoldenItem) -> dict:
    import rag

    retrieved_results = hybrid_search(
        item.question,
        limit=RETRIEVAL_LIMIT,
        user_id=USER_ID,
    )

    filtered_results = rag.filter_by_distance(retrieved_results)
    context = rag.build_context(filtered_results)

    # Reuse the exact retrieval results in the production RAG pipeline.
    with patch("rag.search", return_value=retrieved_results):
        rag_result = rag.answer(
            item.question,
            user_id=USER_ID,
        )

    answer = rag_result["answer"]
    returned_sources = rag_result["sources"]
    abstained = is_abstention(answer, item.language)

    answerability_correct = (
        not abstained if item.expected_source is not None else abstained
    )

    return {
        "id": item.id,
        "question": item.question,
        "language": item.language,
        "expected_source": item.expected_source,
        "expected_page": item.expected_page,
        "reference_answer": item.reference_answer,
        "answer": answer,
        "sources": [source["source"] for source in returned_sources],
        "returned_sources": returned_sources,
        "context": context,
        "abstained": abstained,
        "answerability_correct": answerability_correct,
        "status": "success",
        "error": None,
    }


def run_generation(items: list[GoldenItem]) -> list[dict]:
    results = []

    for index, item in enumerate(items, start=1):
        print(f"[{index}/{len(items)}] Evaluating {item.id}...")

        try:
            result = evaluate_question(item)

        except Exception as error:  # noqa: BLE001
            result = {
                "id": item.id,
                "question": item.question,
                "language": item.language,
                "expected_source": item.expected_source,
                "expected_page": item.expected_page,
                "reference_answer": item.reference_answer,
                "answer": None,
                "sources": [],
                "returned_sources": [],
                "context": "",
                "abstained": None,
                "answerability_correct": False,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }

            print(f"  ERROR: {result['error']}")

        results.append(result)

    return results


def run_faithfulness_judge(
    results: list[dict],
    items: list[GoldenItem],
) -> list[dict]:
    selected_items = select_faithfulness_items(items)
    results_by_id = {result["id"]: result for result in results}

    manual_cases = []

    for item in selected_items:
        result = results_by_id[item.id]

        judge_faithful = None
        judge_reason = None
        judge_status = "skipped"

        if result["status"] != "success":
            judge_status = "generation_error"

        elif not result["context"].strip():
            judge_status = "empty_context"

        else:
            try:
                judgement = judge(
                    context=result["context"],
                    answer=result["answer"],
                )

                judge_faithful = judgement.faithful
                judge_reason = judgement.reason
                judge_status = "success"

            except Exception as error:  # noqa: BLE001
                judge_status = "error"
                judge_reason = f"{type(error).__name__}: {error}"

        manual_cases.append(
            {
                "id": item.id,
                "language": item.language,
                "question": item.question,
                "context": result["context"],
                "answer": result["answer"],
                "judge_status": judge_status,
                "judge_faithful": judge_faithful,
                "judge_reason": judge_reason,
                "manual_faithful": None,
                "manual_reason": "",
            }
        )

        print(f"  Judge {item.id}: {judge_status}")

    return manual_cases


def preserve_manual_labels(
    new_cases: list[dict],
) -> list[dict]:
    if not MANUAL_FILE.exists():
        return new_cases

    previous_data = json.loads(MANUAL_FILE.read_text(encoding="utf-8"))

    previous_by_id = {item["id"]: item for item in previous_data}

    for case in new_cases:
        previous = previous_by_id.get(case["id"])

        if previous is None:
            continue

        case["manual_faithful"] = previous.get("manual_faithful")
        case["manual_reason"] = previous.get("manual_reason", "")

    return new_cases


def write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_report(
    results: list[dict],
    manual_cases: list[dict],
) -> None:
    metrics = calculate_metrics(results)
    agreement = calculate_agreement(manual_cases)

    language_counts = Counter(item["language"] for item in results)

    judge_success = [item for item in manual_cases if item["judge_status"] == "success"]

    judge_faithful_count = sum(item["judge_faithful"] is True for item in judge_success)

    judge_unfaithful_count = sum(
        item["judge_faithful"] is False for item in judge_success
    )

    lines = [
        "# Generation Evaluation",
        "",
        "## Dataset",
        "",
        f"- Total questions: {metrics['total']}",
        f"- Answerable questions: {metrics['answerable']}",
        f"- Unanswerable questions: {metrics['unanswerable']}",
        f"- Languages: {dict(language_counts)}",
        "",
        "## Generation Metrics",
        "",
        f"- Successful requests: {metrics['successful']}",
        f"- Failed requests: {metrics['failed']}",
        f"- Answerability accuracy: {metrics['answerability_accuracy']:.2%}",
        f"- Abstention rate: {metrics['abstention_rate']:.2%}",
        f"- False abstentions: {metrics['false_abstentions']}",
        f"- False answers: {metrics['false_answers']}",
        f"- Source hit rate: {metrics['source_hit_rate']:.2%}",
        f"- Expected page hit rate: {metrics['expected_page_hit_rate']:.2%}",
        "",
        "## Faithfulness Evaluation",
        "",
        f"- Selected sample: {len(manual_cases)}",
        f"- Successful judge evaluations: {len(judge_success)}",
        f"- Judge faithful: {judge_faithful_count}",
        f"- Judge unfaithful: {judge_unfaithful_count}",
        "",
        "## Manual Agreement",
        "",
    ]

    if agreement["agreement"] is None:
        lines.append(
            "Manual labels are pending. Complete "
            "`manual_faithfulness.json` and run the agreement command."
        )
    else:
        lines.extend(
            [
                f"- Manually labelled cases: {agreement['labelled']}",
                f"- Agreement: {agreement['agreement']:.2%}",
                f"- Agreements: {agreement['agreements']}",
                f"- Disagreements: {agreement['disagreements']}",
            ]
        )

    lines.extend(
        [
            "",
            "## Failed Requests",
            "",
        ]
    )

    failures = [item for item in results if item["status"] != "success"]

    if failures:
        for item in failures:
            lines.append(f"- **{item['id']}**: {item['error']}")
    else:
        lines.append("No failed requests.")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "- Answerability accuracy measures whether the system "
                "answered answerable questions and abstained on unanswerable ones."
            ),
            "- False abstention means the system refused an answerable question.",
            "- False answer means the system answered an unanswerable question.",
            "- Source hit rate checks whether the expected source was returned.",
            (
                "- Expected page hit rate checks whether the expected source and page "
                "were both returned."
            ),
            (
                "- Faithfulness is evaluated against the retrieved context, "
                "not external knowledge."
            ),
            "- Manual agreement is meaningful only after independent human review.",
            "",
        ]
    )

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_evaluation() -> None:
    items = load_golden_set()

    print(f"Loaded {len(items)} Golden Set questions.")

    results = run_generation(items)

    print("\nRunning faithfulness judge on 10 selected questions...")
    manual_cases = run_faithfulness_judge(results, items)

    manual_cases = preserve_manual_labels(manual_cases)

    write_json(RESULTS_FILE, results)
    write_json(MANUAL_FILE, manual_cases)
    write_report(results, manual_cases)

    print("\nEvaluation completed.")
    print(f"Results: {RESULTS_FILE}")
    print(f"Manual review: {MANUAL_FILE}")
    print(f"Report: {REPORT_FILE}")


def run_agreement_only() -> None:
    if not RESULTS_FILE.exists() or not MANUAL_FILE.exists():
        raise FileNotFoundError("Run the full evaluation before calculating agreement.")

    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))

    manual_cases = json.loads(MANUAL_FILE.read_text(encoding="utf-8"))

    write_report(results, manual_cases)

    agreement = calculate_agreement(manual_cases)

    if agreement["agreement"] is None:
        print("No manual labels found. Update manual_faithfulness.json first.")
        return

    print(f"Manual labels: {agreement['labelled']}")
    print(f"Agreements: {agreement['agreements']}")
    print(f"Disagreements: {agreement['disagreements']}")
    print(f"Agreement: {agreement['agreement']:.2%}")
    print(f"Updated report: {REPORT_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG generation and faithfulness."
    )

    parser.add_argument(
        "--agreement-only",
        action="store_true",
        help="Calculate agreement using existing manual labels.",
    )

    args = parser.parse_args()

    if args.agreement_only:
        run_agreement_only()
    else:
        run_evaluation()


if __name__ == "__main__":
    main()
