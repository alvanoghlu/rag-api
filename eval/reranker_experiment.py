import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder

from eval.golden_set import load_golden_set
from search import hybrid_search

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
USER_ID = 1

TOP_K = 5
CANDIDATE_LIMIT = 20

TARGET_IDS = {"AZ06", "AZ08", "TR08", "EN05"}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("=" * 75)
    print("BGE RERANKER EXPERIMENT")
    print("=" * 75)

    print("\nGPU:", torch.cuda.get_device_name(0))

    model_path = snapshot_download(
        repo_id=MODEL_NAME,
        local_files_only=True,
    )

    print("\nLoading reranker on GPU...")

    model = CrossEncoder(
        str(model_path),
        device="cuda",
        model_kwargs={"torch_dtype": torch.float16},
        max_length=512,
    )

    print("Model loaded:", model.model.device)

    golden_items = load_golden_set()
    selected_items = [item for item in golden_items if item.id in TARGET_IDS]

    if len(selected_items) != len(TARGET_IDS):
        found = {item.id for item in selected_items}
        missing = TARGET_IDS - found
        raise RuntimeError(f"Golden Set questions not found: {missing}")

    report_lines = []

    for item in selected_items:
        print("\n" + "=" * 75)
        print(f"QUESTION: {item.id}")
        print("=" * 75)

        print("Question:", item.question)
        print("Expected source:", item.expected_source)
        print("Expected page:", item.expected_page)

        candidates = hybrid_search(
            item.question,
            limit=CANDIDATE_LIMIT,
            candidate_limit=CANDIDATE_LIMIT,
            user_id=USER_ID,
        )

        if not candidates:
            print("No candidates retrieved.")
            continue

        pairs = [(item.question, candidate[0]) for candidate in candidates]

        scores = model.predict(
            pairs,
            batch_size=2,
            show_progress_bar=False,
        )

        ranked_candidates = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )

        baseline_top_k = candidates[:TOP_K]
        reranked_top_k = ranked_candidates[:TOP_K]

        print(f"\nCandidate pool size: {len(candidates)}")

        print("\n--- BASELINE: HYBRID SEARCH TOP 5 ---")

        for rank, candidate in enumerate(baseline_top_k, start=1):
            content, source, page, distance = candidate[:4]

            expected_match = (
                source == item.expected_source and page == item.expected_page
            )

            print(f"\nRank: {rank}")
            print("Expected source/page match:", expected_match)
            print("Source:", source)
            print("Page:", page)
            print("Vector distance:", round(float(distance), 6))
            print("Content:", content[:350].replace("\n", " "))

        print("\n--- RERANKER: NEW TOP 5 ---")

        for rank, (candidate, score) in enumerate(
            reranked_top_k,
            start=1,
        ):
            content, source, page, distance = candidate[:4]

            expected_match = (
                source == item.expected_source and page == item.expected_page
            )

            print(f"\nRank: {rank}")
            print("Reranker score:", round(float(score), 6))
            print("Expected source/page match:", expected_match)
            print("Source:", source)
            print("Page:", page)
            print("Vector distance:", round(float(distance), 6))
            print("Content:", content[:350].replace("\n", " "))

        report_lines.append(
            {
                "id": item.id,
                "baseline": baseline_top_k,
                "reranked": reranked_top_k,
                "expected_source": item.expected_source,
                "expected_page": item.expected_page,
            }
        )

    print("\n" + "=" * 75)
    print("EXPERIMENT SUMMARY")
    print("=" * 75)

    for result in report_lines:
        expected_source = result["expected_source"]
        expected_page = result["expected_page"]

        baseline_match = any(
            candidate[1] == expected_source and candidate[2] == expected_page
            for candidate in result["baseline"]
        )

        reranked_match = any(
            candidate[0][1] == expected_source and candidate[0][2] == expected_page
            for candidate in result["reranked"]
        )

        print(f"{result['id']}: Baseline={baseline_match}, Reranker={reranked_match}")

    print(
        "\nGPU memory allocated:",
        round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        "GB",
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
