import pytest

from eval.generation_evaluation import (
    calculate_agreement,
    calculate_metrics,
    is_abstention,
    normalize_answer,
)


def test_normalize_answer_removes_trailing_punctuation():
    assert normalize_answer("Bilmirəm.") == "bilmirəm"


@pytest.mark.parametrize(
    ("answer", "language"),
    [
        ("Bilmirəm.", "AZ"),
        ("Bilmiyorum.", "TR"),
        ("I don't know.", "EN"),
    ],
)
def test_is_abstention_detects_supported_languages(answer, language):
    assert is_abstention(answer, language) is True


def test_is_abstention_rejects_normal_answer():
    assert (
        is_abstention(
            "Employees receive 20 days of annual leave.",
            "EN",
        )
        is False
    )


def test_calculate_metrics():
    results = [
        {
            "expected_source": "policy.pdf",
            "expected_page": 1,
            "sources": ["policy.pdf"],
            "returned_sources": [{"source": "policy.pdf", "page": 1}],
            "status": "success",
            "abstained": False,
            "answerability_correct": True,
        },
        {
            "expected_source": None,
            "expected_page": None,
            "sources": [],
            "returned_sources": [],
            "status": "success",
            "abstained": True,
            "answerability_correct": True,
        },
        {
            "expected_source": "handbook.pdf",
            "expected_page": 2,
            "sources": [],
            "returned_sources": [],
            "status": "success",
            "abstained": True,
            "answerability_correct": False,
        },
        {
            "expected_source": None,
            "expected_page": None,
            "sources": [],
            "returned_sources": [],
            "status": "error",
            "abstained": None,
            "answerability_correct": False,
        },
    ]

    metrics = calculate_metrics(results)

    assert metrics["total"] == 4
    assert metrics["successful"] == 3
    assert metrics["failed"] == 1
    assert metrics["answerable"] == 2
    assert metrics["unanswerable"] == 2
    assert metrics["false_abstentions"] == 1
    assert metrics["false_answers"] == 0
    assert metrics["source_hit_rate"] == 0.5
    assert metrics["expected_page_hit_rate"] == 0.5
    assert metrics["answerability_accuracy"] == pytest.approx(2 / 3)


def test_calculate_metrics_rejects_empty_results():
    with pytest.raises(ValueError, match="without results"):
        calculate_metrics([])


def test_calculate_agreement():
    cases = [
        {
            "manual_faithful": True,
            "judge_faithful": True,
        },
        {
            "manual_faithful": False,
            "judge_faithful": False,
        },
        {
            "manual_faithful": True,
            "judge_faithful": False,
        },
        {
            "manual_faithful": None,
            "judge_faithful": True,
        },
    ]

    agreement = calculate_agreement(cases)

    assert agreement["labelled"] == 3
    assert agreement["agreements"] == 2
    assert agreement["disagreements"] == 1
    assert agreement["agreement"] == pytest.approx(2 / 3)


def test_calculate_agreement_returns_pending_when_no_labels():
    agreement = calculate_agreement(
        [
            {
                "manual_faithful": None,
                "judge_faithful": True,
            }
        ]
    )

    assert agreement["labelled"] == 0
    assert agreement["agreement"] is None
