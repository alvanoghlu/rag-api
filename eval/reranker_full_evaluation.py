import json
import time
from datetime import datetime
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder

from eval.golden_set import has_expected_evidence, load_golden_set
from search import hybrid_search

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

USER_ID = 1
TOP_K = 5
CANDIDATE_LIMIT = 20
BATCH_SIZE = 2

RESULTS_DIR = Path("eval/results")


def is_relevant(candidate, item):
    """Check whether a candidate matches the expected source and page."""
    if item.expected_source is None:
        return False

    if isinstance(candidate, dict):
        source = candidate["source"]
        page = candidate["page"]
    else:
        source = candidate[1]
        page = candidate[2]

    return source == item.expected_source and page == item.expected_page


def is_evidence_relevant(candidate, item):
    """Check whether one candidate contains all expected evidence phrases."""
    if not item.expected_evidence:
        return False

    if isinstance(candidate, dict):
        content = candidate["content"]
    else:
        content = candidate[0]

    return has_expected_evidence(content, item.expected_evidence)


def calculate_metrics(results, items, method):
    answerable_items = [item for item in items if item.expected_source is not None]

    source_recalls = []
    source_reciprocal_ranks = []

    evidence_recalls = []
    evidence_reciprocal_ranks = []

    for item in answerable_items:
        candidates = results[item.id][method][:TOP_K]

        source_ranks = [
            rank
            for rank, candidate in enumerate(candidates, start=1)
            if is_relevant(candidate, item)
        ]

        evidence_ranks = [
            rank
            for rank, candidate in enumerate(candidates, start=1)
            if is_evidence_relevant(candidate, item)
        ]

        source_recalls.append(1.0 if source_ranks else 0.0)
        source_reciprocal_ranks.append(1.0 / source_ranks[0] if source_ranks else 0.0)

        evidence_recalls.append(1.0 if evidence_ranks else 0.0)
        evidence_reciprocal_ranks.append(
            1.0 / evidence_ranks[0] if evidence_ranks else 0.0
        )

    total = len(answerable_items)

    if total == 0:
        raise ValueError("At least one answerable question is required.")

    return {
        "answerable_questions": total,
        "source_page_recall_at_5": round(sum(source_recalls) / total, 4),
        "source_page_mrr": round(sum(source_reciprocal_ranks) / total, 4),
        "evidence_recall_at_5": round(sum(evidence_recalls) / total, 4),
        "evidence_mrr": round(sum(evidence_reciprocal_ranks) / total, 4),
        "source_page_hits": sum(source_recalls),
        "evidence_hits": sum(evidence_recalls),
    }


def serialize_candidates(candidates):
    serialized = []

    for candidate, score in candidates:
        content, source, page, distance = candidate[:4]

        serialized.append(
            {
                "source": source,
                "page": page,
                "distance": (float(distance) if distance is not None else None),
                "reranker_score": (float(score) if score is not None else None),
                "content": content,
            }
        )

    return serialized


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    items = load_golden_set()

    print("=" * 75)
    print("FULL RERANKER EVALUATION")
    print("=" * 75)

    print("Questions:", len(items))
    print("GPU:", torch.cuda.get_device_name(0))

    model_path = snapshot_download(
        repo_id=MODEL_NAME,
        local_files_only=True,
    )

    model = CrossEncoder(
        str(model_path),
        device="cuda",
        model_kwargs={"torch_dtype": torch.float16},
        max_length=512,
    )

    print("Reranker loaded:", model.model.device)

    results = {}
    retrieval_latencies = []
    reranking_latencies = []

    for index, item in enumerate(items, start=1):
        print(f"\n[{index}/{len(items)}] {item.id} ({item.language})")

        start = time.perf_counter()

        candidates = hybrid_search(
            item.question,
            limit=CANDIDATE_LIMIT,
            candidate_limit=CANDIDATE_LIMIT,
            user_id=USER_ID,
        )

        retrieval_time = time.perf_counter() - start
        retrieval_latencies.append(retrieval_time)

        if candidates:
            pairs = [(item.question, candidate[0]) for candidate in candidates]

            start = time.perf_counter()

            scores = model.predict(
                pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
            )

            reranking_time = time.perf_counter() - start
            reranking_latencies.append(reranking_time)

            ranked = sorted(
                zip(candidates, scores),
                key=lambda pair: float(pair[1]),
                reverse=True,
            )

            baseline = candidates[:TOP_K]
            reranked = ranked[:TOP_K]

        else:
            baseline = []
            reranked = []
            reranking_latencies.append(0.0)

        baseline_serialized = serialize_candidates(
            [(candidate, None) for candidate in baseline]
        )

        reranked_serialized = serialize_candidates(reranked)

        results[item.id] = {
            "question": item.question,
            "language": item.language,
            "expected_source": item.expected_source,
            "expected_page": item.expected_page,
            "expected_evidence": item.expected_evidence,
            "baseline": baseline_serialized,
            "reranked": reranked_serialized,
            "candidate_count": len(candidates),
        }

        baseline_source_match = any(
            is_relevant(candidate, item) for candidate in baseline
        )

        reranker_source_match = any(
            is_relevant(candidate, item) for candidate, score in reranked
        )

        baseline_evidence_match = any(
            is_evidence_relevant(candidate, item) for candidate in baseline
        )

        reranker_evidence_match = any(
            is_evidence_relevant(candidate, item) for candidate, score in reranked
        )

        print("Candidates:", len(candidates))
        print("Baseline expected page in Top 5:", baseline_source_match)
        print("Reranker expected page in Top 5:", reranker_source_match)
        print("Baseline exact evidence in Top 5:", baseline_evidence_match)
        print("Reranker exact evidence in Top 5:", reranker_evidence_match)

        if reranked:
            top_candidate, top_score = reranked[0]
            print(
                "Reranker Top 1:",
                top_candidate[1],
                "page",
                top_candidate[2],
            )
            print("Top 1 score:", round(float(top_score), 6))

    baseline_metrics = calculate_metrics(
        results,
        items,
        "baseline",
    )

    reranker_metrics = calculate_metrics(
        results,
        items,
        "reranked",
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "run_id": timestamp,
        "model": MODEL_NAME,
        "device": str(model.model.device),
        "top_k": TOP_K,
        "candidate_limit": CANDIDATE_LIMIT,
        "batch_size": BATCH_SIZE,
        "total_questions": len(items),
        "baseline_metrics": baseline_metrics,
        "reranker_metrics": reranker_metrics,
        "average_retrieval_latency_ms": round(
            sum(retrieval_latencies) / len(retrieval_latencies) * 1000,
            2,
        ),
        "average_reranking_latency_ms": round(
            sum(reranking_latencies) / len(reranking_latencies) * 1000,
            2,
        ),
        "results": results,
        "metric_note": (
            "Source/page metrics check expected source and page. "
            "Evidence metrics require all expected evidence phrases "
            "to appear in the same retrieved chunk. "
            "Evidence metrics are stricter than source/page metrics."
        ),
    }

    json_path = RESULTS_DIR / f"reranker_{timestamp}.json"
    md_path = RESULTS_DIR / f"reranker_{timestamp}.md"

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    markdown = [
        "# Full Reranker Evaluation",
        "",
        f"- Run ID: {timestamp}",
        f"- Model: {MODEL_NAME}",
        f"- Questions: {len(items)}",
        f"- Candidate limit: {CANDIDATE_LIMIT}",
        f"- Top K: {TOP_K}",
        "",
        "## Metrics",
        "",
        "| Metric | Hybrid Search | Reranker |",
        "|---|---:|---:|",
        (
            f"| Source/Page Recall@5 | "
            f"{baseline_metrics['source_page_recall_at_5']:.2%} "
            f"| {reranker_metrics['source_page_recall_at_5']:.2%} |"
        ),
        (
            f"| Source/Page MRR | "
            f"{baseline_metrics['source_page_mrr']:.4f} "
            f"| {reranker_metrics['source_page_mrr']:.4f} |"
        ),
        (
            f"| Evidence Recall@5 | "
            f"{baseline_metrics['evidence_recall_at_5']:.2%} "
            f"| {reranker_metrics['evidence_recall_at_5']:.2%} |"
        ),
        (
            f"| Evidence MRR | "
            f"{baseline_metrics['evidence_mrr']:.4f} "
            f"| {reranker_metrics['evidence_mrr']:.4f} |"
        ),
        "",
        "## Latency",
        "",
        f"- Average retrieval: {report['average_retrieval_latency_ms']} ms",
        f"- Average reranking: {report['average_reranking_latency_ms']} ms",
        "",
        "## Metric definitions",
        "",
        "- Source/Page metrics: expected source and page matching.",
        (
            "- Evidence metrics: all expected evidence phrases must appear "
            "in the same chunk."
        ),
        "",
        "## Per-question results",
        "",
    ]

    for item in items:
        result = results[item.id]

        baseline_evidence = any(
            is_evidence_relevant(candidate, item) for candidate in result["baseline"]
        )

        reranked_evidence = any(
            is_evidence_relevant(candidate, item) for candidate in result["reranked"]
        )

        markdown.extend(
            [
                f"### {item.id}",
                "",
                f"Question: {item.question}",
                "",
                (f"Expected: {item.expected_source}, page {item.expected_page}"),
                "",
                f"Expected evidence: {item.expected_evidence}",
                "",
                f"- Hybrid Search evidence hit: {baseline_evidence}",
                f"- Reranker evidence hit: {reranked_evidence}",
                "",
                "**Hybrid Search Top 5**",
                "",
            ]
        )

        for rank, candidate in enumerate(result["baseline"], start=1):
            markdown.append(
                f"{rank}. {candidate['source']} p.{candidate['page']} "
                f"— {candidate['content'][:180]}"
            )

        markdown.extend(
            [
                "",
                "**Reranker Top 5**",
                "",
            ]
        )

        for rank, candidate in enumerate(result["reranked"], start=1):
            markdown.append(
                f"{rank}. Score {candidate['reranker_score']:.6f} — "
                f"{candidate['source']} p.{candidate['page']} "
                f"— {candidate['content'][:180]}"
            )

        markdown.append("")

    md_path.write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    print("\nHybrid Search:")
    print(baseline_metrics)

    print("\nReranker:")
    print(reranker_metrics)

    print(
        "\nAverage retrieval latency:",
        report["average_retrieval_latency_ms"],
        "ms",
    )

    print(
        "Average reranking latency:",
        report["average_reranking_latency_ms"],
        "ms",
    )

    print("\nSaved:")
    print(json_path)
    print(md_path)

    print(
        "\nGPU memory:",
        round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        "GB",
    )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
