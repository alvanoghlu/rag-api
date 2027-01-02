from eval import run_eval
from eval.golden_set import GoldenItem


def test_is_abstention_for_all_supported_languages():
    assert run_eval.is_abstention("Bilmirəm.", "AZ")
    assert run_eval.is_abstention("Bilmiyorum.", "TR")
    assert run_eval.is_abstention("I don't know.", "EN")


def test_is_abstention_rejects_normal_answer():
    assert not run_eval.is_abstention(
        "Employees can work remotely.",
        "EN",
    )


def test_build_result_metadata_preserves_type_and_split():
    item = GoldenItem(
        id="TEST01",
        question="What is the minimum password length?",
        language="EN",
        type="numeric",
        split="test",
        expected_source="security_policy.pdf",
        expected_page=1,
        reference_answer="14 characters.",
        expected_evidence=["minimum 14 characters"],
    )

    metadata = run_eval.build_result_metadata(item)

    assert metadata["id"] == "TEST01"
    assert metadata["type"] == "numeric"
    assert metadata["split"] == "test"
    assert metadata["language"] == "EN"


def test_calculate_retrieval_metrics():
    results = [
        {
            "expected_source": "handbook.pdf",
            "retrieved_sources": [
                "handbook.pdf",
                "policy.pdf",
            ],
            "retrieval_status": "success",
            "type": "simple",
        },
        {
            "expected_source": "policy.pdf",
            "retrieved_sources": [
                "faq.pdf",
                "policy.pdf",
            ],
            "retrieval_status": "success",
            "type": "numeric",
        },
        {
            "expected_source": None,
            "retrieved_sources": ["other.pdf"],
            "retrieval_status": "success",
            "type": "unanswerable",
        },
    ]

    metrics = run_eval.calculate_retrieval_metrics(results, top_k=2)

    assert metrics["answerable_questions"] == 2
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 0.75
    assert metrics["retrieval_success_rate"] == 1.0

    assert metrics["by_type"]["simple"]["recall_at_k"] == 1.0
    assert metrics["by_type"]["numeric"]["recall_at_k"] == 1.0
    assert metrics["by_type"]["unanswerable"]["recall_at_k"] is None


def test_calculate_retrieval_metrics_with_failed_retrieval():
    results = [
        {
            "expected_source": "handbook.pdf",
            "retrieved_sources": [],
            "retrieval_status": "error",
            "type": "simple",
        },
        {
            "expected_source": "policy.pdf",
            "retrieved_sources": ["policy.pdf"],
            "retrieval_status": "success",
            "type": "numeric",
        },
    ]

    metrics = run_eval.calculate_retrieval_metrics(results, top_k=5)

    assert metrics["recall_at_k"] == 0.5
    assert metrics["mrr"] == 0.5
    assert metrics["retrieval_success_rate"] == 0.5


def test_calculate_retrieval_metrics_requires_all_multi_doc_sources():
    results = [
        {
            "expected_source": ["policy.pdf", "handbook.pdf"],
            "retrieved_sources": ["policy.pdf", "faq.pdf"],
            "retrieval_status": "success",
            "type": "multi_doc",
        },
        {
            "expected_source": ["policy.pdf", "handbook.pdf"],
            "retrieved_sources": [
                "policy.pdf",
                "handbook.pdf",
            ],
            "retrieval_status": "success",
            "type": "multi_doc",
        },
    ]

    metrics = run_eval.calculate_retrieval_metrics(results, top_k=2)

    assert metrics["recall_at_k"] == 0.5
    assert metrics["mrr"] == 0.25
    assert metrics["by_type"]["multi_doc"]["recall_at_k"] == 0.5


def test_calculate_full_metrics():
    results = [
        {
            "expected_source": "handbook.pdf",
            "retrieved_sources": ["handbook.pdf"],
            "retrieval_status": "success",
            "generation_status": "success",
            "judge_status": "success",
            "judge_faithful": True,
            "abstained": False,
            "answerability_correct": True,
            "latency_ms": 1000.0,
            "type": "simple",
        },
        {
            "expected_source": None,
            "retrieved_sources": [],
            "retrieval_status": "success",
            "generation_status": "success",
            "judge_status": "skipped_abstention",
            "judge_faithful": None,
            "abstained": True,
            "answerability_correct": True,
            "latency_ms": 500.0,
            "type": "unanswerable",
        },
    ]

    metrics = run_eval.calculate_full_metrics(results, top_k=5)

    assert metrics["total_questions"] == 2
    assert metrics["generation_success"] == 2
    assert metrics["judge_success"] == 1
    assert metrics["faithfulness_rate"] == 1.0
    assert metrics["abstention_rate"] == 0.5
    assert metrics["answerability_accuracy"] == 1.0
    assert metrics["average_latency_ms"] == 750.0
    assert metrics["judge_skipped"] == 1

    assert metrics["by_type"]["simple"]["answerability_accuracy"] == 1.0
    assert metrics["by_type"]["unanswerable"]["answerability_accuracy"] == 1.0


def test_build_config_contains_experiment_parameters(monkeypatch):
    monkeypatch.setattr(
        run_eval,
        "get_chunking_config",
        lambda: {
            "size": 500,
            "overlap": 50,
            "unit": "characters",
        },
    )

    config = run_eval.build_config(
        top_k=5,
        candidate_limit=20,
        user_id=1,
        retrieval_only=True,
        split="train",
    )

    assert config["top_k"] == 5
    assert config["candidate_limit"] == 20
    assert config["user_id"] == 1
    assert config["chunking"]["size"] == 500
    assert config["chunking"]["overlap"] == 50
    assert config["prompt_version"] == run_eval.rag.PROMPT_PATH.name
    assert config["model"] == run_eval.llm.MODEL_NAME
    assert config["retrieval_only"] is True
    assert config["split"] == "train"


def test_format_percentage_handles_none():
    assert run_eval.format_percentage(None) == "N/A"
    assert run_eval.format_percentage(0.75) == "75.00%"


def test_format_number_handles_none():
    assert run_eval.format_number(None) == "N/A"
    assert run_eval.format_number(0.123456) == "0.1235"


def test_build_report_contains_type_metrics():
    results = [
        {
            "id": "Q1",
            "type": "simple",
            "split": "train",
            "retrieval_status": "success",
            "generation_status": "not_run",
            "judge_status": "not_run",
            "error": None,
            "judge_reason": None,
        }
    ]

    config = {
        "retrieval_only": True,
        "split": "train",
        "top_k": 5,
        "candidate_limit": 20,
        "chunking": {"size": 500, "overlap": 50},
        "prompt_version": "rag_v3.txt",
        "model": "test-model",
        "max_distance": 0.48,
    }

    metrics = {
        "answerable_questions": 1,
        "recall_at_k": 1.0,
        "mrr": 1.0,
        "retrieval_success_rate": 1.0,
        "average_retrieval_latency_ms": 10.0,
        "by_type": {
            "simple": {
                "total_questions": 1,
                "answerable_questions": 1,
                "recall_at_k": 1.0,
                "mrr": 1.0,
                "retrieval_success_rate": 1.0,
            }
        },
    }

    report = run_eval.build_report(
        run_id="test-run",
        config=config,
        metrics=metrics,
        results=results,
    )

    assert "Metrics by Question Type" in report
    assert "simple" in report
    assert "Dataset split: `train`" in report
