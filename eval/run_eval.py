import argparse
import inspect
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import chunking
import llm
import rag
from eval.golden_set import GoldenItem, load_golden_set, mrr, recall_at_k
from eval.judge import judge
from language import get_abstention_answer
from search import hybrid_search

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_LIMIT = 20
DEFAULT_USER_ID = 1

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def normalize_answer(answer: str) -> str:
    normalized = answer.strip().lower()
    return re.sub(r"[.!?؟]+$", "", normalized)


def is_abstention(answer: str, language: str) -> bool:
    expected = get_abstention_answer(language)
    return normalize_answer(answer) == normalize_answer(expected)


def get_chunking_config() -> dict:
    signature = inspect.signature(chunking.chunk_text)

    return {
        "size": signature.parameters["size"].default,
        "overlap": signature.parameters["overlap"].default,
        "unit": "characters",
    }


def build_config(
    top_k: int,
    candidate_limit: int,
    user_id: int,
    retrieval_only: bool,
) -> dict:
    return {
        "top_k": top_k,
        "candidate_limit": candidate_limit,
        "user_id": user_id,
        "chunking": get_chunking_config(),
        "prompt_version": rag.PROMPT_PATH.name,
        "model": llm.MODEL_NAME,
        "max_distance": rag.MAX_DISTANCE,
        "retrieval_only": retrieval_only,
    }


def retrieve(
    item: GoldenItem,
    top_k: int,
    candidate_limit: int,
    user_id: int,
) -> list:
    return hybrid_search(
        item.question,
        limit=top_k,
        candidate_limit=candidate_limit,
        user_id=user_id,
    )


def evaluate_retrieval(
    items: list[GoldenItem],
    top_k: int,
    candidate_limit: int,
    user_id: int,
) -> list[dict]:
    results = []

    for index, item in enumerate(items, start=1):
        print(f"[{index}/{len(items)}] Retrieval: {item.id}")

        started_at = time.perf_counter()

        try:
            retrieved = retrieve(
                item=item,
                top_k=top_k,
                candidate_limit=candidate_limit,
                user_id=user_id,
            )

            latency_ms = (time.perf_counter() - started_at) * 1000

            results.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "language": item.language,
                    "expected_source": item.expected_source,
                    "expected_page": item.expected_page,
                    "retrieved_sources": [result[1] for result in retrieved],
                    "retrieved_pages": [
                        {
                            "source": result[1],
                            "page": result[2],
                        }
                        for result in retrieved
                    ],
                    "retrieval_status": "success",
                    "generation_status": "not_run",
                    "judge_status": "not_run",
                    "latency_ms": round(latency_ms, 2),
                    "error": None,
                }
            )

        except Exception as error:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started_at) * 1000

            results.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "language": item.language,
                    "expected_source": item.expected_source,
                    "expected_page": item.expected_page,
                    "retrieved_sources": [],
                    "retrieved_pages": [],
                    "retrieval_status": "error",
                    "generation_status": "not_run",
                    "judge_status": "not_run",
                    "latency_ms": round(latency_ms, 2),
                    "error": f"{type(error).__name__}: {error}",
                }
            )

            print(f"  ERROR: {type(error).__name__}: {error}")

        results[-1]["answer"] = None
        results[-1]["context"] = ""
        results[-1]["abstained"] = None
        results[-1]["judge_faithful"] = None
        results[-1]["judge_reason"] = None

    return results


def evaluate_generation(
    item: GoldenItem,
    result: dict,
    top_k: int,
    user_id: int,
) -> None:
    retrieved = retrieve(
        item=item,
        top_k=top_k,
        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
        user_id=user_id,
    )

    filtered = rag.filter_by_distance(retrieved)
    context = rag.build_context(filtered)

    result["context"] = context

    # RAG pipeline eyni retrieval nəticələrini yenidən istifadə edir.
    with patch("rag.search", return_value=retrieved):
        rag_result = rag.answer(
            item.question,
            k=top_k,
            user_id=user_id,
        )

    answer = rag_result["answer"]
    returned_sources = rag_result["sources"]
    abstained = is_abstention(answer, item.language)

    result["answer"] = answer
    result["returned_sources"] = returned_sources
    result["abstained"] = abstained
    result["answerability_correct"] = (
        not abstained if item.expected_source is not None else abstained
    )
    result["generation_status"] = "success"


def evaluate_judge(result: dict) -> None:
    if result["abstained"]:
        result["judge_status"] = "skipped_abstention"
        return

    context = result["context"]

    if not context.strip():
        result["judge_status"] = "skipped_empty_context"
        return

    try:
        judgement = judge(
            context=context,
            answer=result["answer"],
        )

        result["judge_status"] = "success"
        result["judge_faithful"] = judgement.faithful
        result["judge_reason"] = judgement.reason

    except Exception as error:  # noqa: BLE001
        result["judge_status"] = "error"
        result["judge_reason"] = f"{type(error).__name__}: {error}"


def run_full_evaluation(
    items: list[GoldenItem],
    top_k: int,
    candidate_limit: int,
    user_id: int,
) -> list[dict]:
    results = []

    for index, item in enumerate(items, start=1):
        print(f"[{index}/{len(items)}] Full evaluation: {item.id}")

        started_at = time.perf_counter()

        result = {
            "id": item.id,
            "question": item.question,
            "language": item.language,
            "expected_source": item.expected_source,
            "expected_page": item.expected_page,
            "retrieved_sources": [],
            "retrieved_pages": [],
            "returned_sources": [],
            "answer": None,
            "context": "",
            "retrieval_status": "not_run",
            "generation_status": "not_run",
            "judge_status": "not_run",
            "abstained": None,
            "answerability_correct": None,
            "judge_faithful": None,
            "judge_reason": None,
            "latency_ms": None,
            "error": None,
        }

        try:
            retrieved = retrieve(
                item=item,
                top_k=top_k,
                candidate_limit=candidate_limit,
                user_id=user_id,
            )

            result["retrieval_status"] = "success"
            result["retrieved_sources"] = [row[1] for row in retrieved]
            result["retrieved_pages"] = [
                {"source": row[1], "page": row[2]} for row in retrieved
            ]

            filtered = rag.filter_by_distance(retrieved)
            context = rag.build_context(filtered)
            result["context"] = context

            with patch("rag.search", return_value=retrieved):
                rag_result = rag.answer(
                    item.question,
                    k=top_k,
                    user_id=user_id,
                )

            answer = rag_result["answer"]
            returned_sources = rag_result["sources"]
            abstained = is_abstention(answer, item.language)

            result["answer"] = answer
            result["returned_sources"] = returned_sources
            result["abstained"] = abstained
            result["answerability_correct"] = (
                not abstained if item.expected_source is not None else abstained
            )
            result["generation_status"] = "success"

            evaluate_judge(result)

        except Exception as error:  # noqa: BLE001
            result["error"] = f"{type(error).__name__}: {error}"

            if result["retrieval_status"] == "not_run":
                result["retrieval_status"] = "error"
            elif result["generation_status"] == "not_run":
                result["generation_status"] = "error"
            elif result["judge_status"] == "not_run":
                result["judge_status"] = "not_run"

            print(f"  ERROR: {result['error']}")

        result["latency_ms"] = round(
            (time.perf_counter() - started_at) * 1000,
            2,
        )

        results.append(result)

        print(
            f"  Retrieval={result['retrieval_status']} | "
            f"Generation={result['generation_status']} | "
            f"Judge={result['judge_status']} | "
            f"Latency={result['latency_ms']} ms"
        )

    return results


def calculate_retrieval_metrics(
    results: list[dict],
    top_k: int,
) -> dict:
    answerable = [result for result in results if result["expected_source"] is not None]

    if not answerable:
        return {
            "answerable_questions": 0,
            "recall_at_k": None,
            "mrr": None,
            "retrieval_success_rate": 0.0,
        }

    source_lists = [item["retrieved_sources"] for item in answerable]
    expected_sources = [item["expected_source"] for item in answerable]

    successful = sum(item["retrieval_status"] == "success" for item in answerable)

    return {
        "answerable_questions": len(answerable),
        "recall_at_k": recall_at_k(source_lists, expected_sources, top_k),
        "mrr": mrr(source_lists, expected_sources),
        "retrieval_success_rate": successful / len(answerable),
    }


def calculate_full_metrics(results: list[dict], top_k: int) -> dict:
    retrieval_metrics = calculate_retrieval_metrics(results, top_k)

    generation_success = [
        item for item in results if item["generation_status"] == "success"
    ]

    judge_success = [item for item in results if item["judge_status"] == "success"]

    answerable = [
        item for item in generation_success if item["expected_source"] is not None
    ]

    unanswerable = [
        item for item in generation_success if item["expected_source"] is None
    ]

    total_latency = [
        item["latency_ms"] for item in results if item["latency_ms"] is not None
    ]

    faithful_count = sum(item["judge_faithful"] is True for item in judge_success)

    return {
        **retrieval_metrics,
        "total_questions": len(results),
        "generation_success": len(generation_success),
        "generation_errors": len(results) - len(generation_success),
        "judge_success": len(judge_success),
        "judge_errors": sum(item["judge_status"] == "error" for item in results),
        "judge_skipped": sum(
            item["judge_status"].startswith("skipped") for item in results
        ),
        "faithfulness_rate": (
            faithful_count / len(judge_success) if judge_success else None
        ),
        "faithful_count": faithful_count,
        "unfaithful_count": len(judge_success) - faithful_count,
        "abstention_rate": (
            sum(item["abstained"] for item in generation_success)
            / len(generation_success)
            if generation_success
            else None
        ),
        "false_abstentions": sum(item["abstained"] for item in answerable),
        "false_answers": sum(not item["abstained"] for item in unanswerable),
        "answerability_accuracy": (
            sum(item["answerability_correct"] for item in generation_success)
            / len(generation_success)
            if generation_success
            else None
        ),
        "average_latency_ms": (
            sum(total_latency) / len(total_latency) if total_latency else None
        ),
        "latency_scope": "retrieval + generation + judge",
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def format_percentage(value) -> str:
    return "N/A" if value is None else f"{value:.2%}"


def format_number(value, decimals: int = 4) -> str:
    return "N/A" if value is None else f"{value:.{decimals}f}"


def build_report(
    run_id: str,
    config: dict,
    metrics: dict,
    results: list[dict],
) -> str:
    retrieval_only = config["retrieval_only"]

    lines = [
        "# RAG Evaluation Report",
        "",
        f"- Run ID: `{run_id}`",
        f"- Created at: `{datetime.now().astimezone().isoformat()}`",
        f"- Mode: `{'retrieval-only' if retrieval_only else 'full'}`",
        "",
        "## Configuration",
        "",
        f"- Top-k: {config['top_k']}",
        f"- Candidate limit: {config['candidate_limit']}",
        f"- Chunk size: {config['chunking']['size']} characters",
        f"- Chunk overlap: {config['chunking']['overlap']} characters",
        f"- Prompt: `{config['prompt_version']}`",
        f"- Model: `{config['model']}`",
        f"- Max distance: {config['max_distance']}",
        "",
        "## Metrics",
        "",
        f"- Answerable questions: {metrics['answerable_questions']}",
        f"- Recall@{config['top_k']}: {format_percentage(metrics['recall_at_k'])}",
        f"- MRR: {format_number(metrics['mrr'])}",
    ]

    if retrieval_only:
        latencies = [
            item["latency_ms"] for item in results if item["latency_ms"] is not None
        ]

        average_latency = sum(latencies) / len(latencies) if latencies else None

        lines.extend(
            [
                f"- Average retrieval latency: {format_number(average_latency, 2)} ms",
                f"- Retrieval success rate: {format_percentage(metrics['retrieval_success_rate'])}",
                "",
                "Generation and Judge were not executed.",
            ]
        )

    else:
        lines.extend(
            [
                f"- Faithfulness: {format_percentage(metrics['faithfulness_rate'])}",
                f"- Judge successful: {metrics['judge_success']}",
                f"- Judge errors: {metrics['judge_errors']}",
                f"- Judge skipped: {metrics['judge_skipped']}",
                f"- Abstention rate: {format_percentage(metrics['abstention_rate'])}",
                f"- False abstentions: {metrics['false_abstentions']}",
                f"- False answers: {metrics['false_answers']}",
                f"- Answerability accuracy: {format_percentage(metrics['answerability_accuracy'])}",
                f"- Average end-to-end latency: {format_number(metrics['average_latency_ms'], 2)} ms",
                f"- Generation errors: {metrics['generation_errors']}",
            ]
        )

    failures = [
        item
        for item in results
        if item["retrieval_status"] == "error"
        or item["generation_status"] == "error"
        or item["judge_status"] == "error"
    ]

    lines.extend(["", "## Errors", ""])

    if failures:
        for item in failures:
            lines.append(
                f"- **{item['id']}** — "
                f"Retrieval: {item['retrieval_status']}; "
                f"Generation: {item['generation_status']}; "
                f"Judge: {item['judge_status']}; "
                f"Error: {item['error'] or item['judge_reason']}"
            )
    else:
        lines.append("No errors.")

    lines.extend(
        [
            "",
            "## Metric Notes",
            "",
            "- Recall@k and MRR are document/source-level metrics.",
            "- They do not measure exact chunk-level relevance.",
            "- Faithfulness is calculated only from successful Judge evaluations.",
            "- Abstentions and empty contexts are excluded from Judge scoring.",
            "- Full-mode latency includes retrieval, generation, and Judge.",
            "",
        ]
    )

    return "\n".join(lines)


def save_run(
    results: list[dict],
    config: dict,
    metrics: dict,
    retrieval_only: bool,
) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")

    payload = {
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "config": config,
        "metrics": metrics,
        "results": results,
    }

    json_path = RESULTS_DIR / f"{run_id}.json"
    markdown_path = RESULTS_DIR / f"{run_id}.md"

    write_json(json_path, payload)

    report = build_report(
        run_id=run_id,
        config=config,
        metrics=metrics,
        results=results,
    )

    markdown_path.write_text(report + "\n", encoding="utf-8")

    return json_path, markdown_path


def run_evaluation(
    retrieval_only: bool,
    top_k: int,
    candidate_limit: int,
    user_id: int,
) -> None:
    items = load_golden_set()

    print("=" * 70)
    print("RAG EVALUATION")
    print("=" * 70)
    print(f"Questions: {len(items)}")
    print(f"Mode: {'retrieval-only' if retrieval_only else 'full'}")
    print(f"Top-k: {top_k}")
    print(f"Candidate limit: {candidate_limit}")

    config = build_config(
        top_k=top_k,
        candidate_limit=candidate_limit,
        user_id=user_id,
        retrieval_only=retrieval_only,
    )

    if retrieval_only:
        results = evaluate_retrieval(
            items=items,
            top_k=top_k,
            candidate_limit=candidate_limit,
            user_id=user_id,
        )

        metrics = calculate_retrieval_metrics(results, top_k)

        latencies = [
            item["latency_ms"] for item in results if item["latency_ms"] is not None
        ]

        metrics["average_retrieval_latency_ms"] = (
            sum(latencies) / len(latencies) if latencies else None
        )

    else:
        results = run_full_evaluation(
            items=items,
            top_k=top_k,
            candidate_limit=candidate_limit,
            user_id=user_id,
        )

        metrics = calculate_full_metrics(results, top_k)

    json_path, markdown_path = save_run(
        results=results,
        config=config,
        metrics=metrics,
        retrieval_only=retrieval_only,
    )

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Recall@{top_k}: {format_percentage(metrics['recall_at_k'])}")
    print(f"MRR: {format_number(metrics['mrr'])}")

    if not retrieval_only:
        print(f"Faithfulness: {format_percentage(metrics['faithfulness_rate'])}")
        print(f"Abstention rate: {format_percentage(metrics['abstention_rate'])}")
        print(f"Average latency: {format_number(metrics['average_latency_ms'], 2)} ms")

    else:
        print(
            "Average retrieval latency: "
            f"{format_number(metrics['average_retrieval_latency_ms'], 2)} ms"
        )

    print(f"\nJSON: {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Report: {markdown_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated RAG evaluation.")

    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval metrics without generation or Judge.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of retrieved results. Default: 5.",
    )

    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=DEFAULT_CANDIDATE_LIMIT,
        help="Candidate pool size for hybrid retrieval. Default: 20.",
    )

    parser.add_argument(
        "--user-id",
        type=int,
        default=DEFAULT_USER_ID,
        help="User ID for retrieval. Default: 1.",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    if args.candidate_limit < args.top_k:
        parser.error("--candidate-limit must be greater than or equal to --top-k.")

    if args.user_id < 1:
        parser.error("--user-id must be at least 1.")

    run_evaluation(
        retrieval_only=args.retrieval_only,
        top_k=args.top_k,
        candidate_limit=args.candidate_limit,
        user_id=args.user_id,
    )


if __name__ == "__main__":
    main()
