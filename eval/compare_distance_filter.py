import argparse
from contextlib import ExitStack
from unittest.mock import patch

import rag
from eval import run_eval as evaluator
from eval.golden_set import load_golden_set


def run_experiment(
    mode: str,
    top_k: int,
    candidate_limit: int,
    user_id: int,
) -> None:
    no_filter = mode == "no-filter"

    config = evaluator.build_config(
        top_k=top_k,
        candidate_limit=candidate_limit,
        user_id=user_id,
        retrieval_only=False,
    )

    config["distance_filter_mode"] = "disabled" if no_filter else "enabled"
    config["max_distance"] = None if no_filter else rag.MAX_DISTANCE

    items = load_golden_set()

    print("\n" + "=" * 70)
    print(f"DISTANCE FILTER EXPERIMENT: {mode.upper()}")
    print("=" * 70)
    print(f"Questions: {len(items)}")
    print(f"Top-k: {top_k}")
    print(f"Candidate limit: {candidate_limit}")
    print(f"Distance filter: {'DISABLED' if no_filter else rag.MAX_DISTANCE}")

    with ExitStack() as stack:
        if no_filter:
            # Disable filtering inside rag.answer().
            stack.enter_context(
                patch.object(
                    rag,
                    "filter_by_distance",
                    side_effect=lambda results: results,
                )
            )

            # Also disable filtering if run_eval imported the function directly.
            if hasattr(evaluator, "filter_by_distance"):
                stack.enter_context(
                    patch.object(
                        evaluator,
                        "filter_by_distance",
                        side_effect=lambda results: results,
                    )
                )

        results = evaluator.run_full_evaluation(
            items=items,
            top_k=top_k,
            candidate_limit=candidate_limit,
            user_id=user_id,
        )

    metrics = evaluator.calculate_full_metrics(results, top_k)

    json_path, markdown_path = evaluator.save_run(
        results=results,
        config=config,
        metrics=metrics,
        retrieval_only=False,
    )

    print("\n" + "-" * 70)
    print(f"RESULT: {mode.upper()}")
    print("-" * 70)
    print(f"Recall@{top_k}: {evaluator.format_percentage(metrics['recall_at_k'])}")
    print(f"MRR: {evaluator.format_number(metrics['mrr'])}")
    print(f"Faithfulness: {evaluator.format_percentage(metrics['faithfulness_rate'])}")
    print(f"False abstentions: {metrics['false_abstentions']}")
    print(f"False answers: {metrics['false_answers']}")
    print(
        "Answerability accuracy: "
        f"{evaluator.format_percentage(metrics['answerability_accuracy'])}"
    )
    print(f"Generation errors: {metrics['generation_errors']}")
    print(f"Judge errors: {metrics['judge_errors']}")
    print(
        f"Average latency: {evaluator.format_number(metrics['average_latency_ms'], 2)} ms"
    )

    print(f"\nJSON: {json_path.relative_to(evaluator.PROJECT_ROOT)}")
    print(f"Report: {markdown_path.relative_to(evaluator.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare RAG evaluation with and without distance filtering."
    )

    parser.add_argument(
        "--mode",
        choices=["both", "baseline", "no-filter"],
        default="both",
    )

    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-limit", type=int, default=5)
    parser.add_argument("--user-id", type=int, default=1)

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    if args.candidate_limit < args.top_k:
        parser.error("--candidate-limit must be >= --top-k.")

    if args.user_id < 1:
        parser.error("--user-id must be at least 1.")

    modes = ["baseline", "no-filter"] if args.mode == "both" else [args.mode]

    for mode in modes:
        run_experiment(
            mode=mode,
            top_k=args.top_k,
            candidate_limit=args.candidate_limit,
            user_id=args.user_id,
        )


if __name__ == "__main__":
    main()
