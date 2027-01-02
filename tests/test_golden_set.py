import pytest

from eval.golden_set import (
    GoldenItem,
    load_golden_set,
    mrr,
    recall_at_k,
)


def test_recall_at_k_all_questions_hit():
    results = [
        ["a.pdf", "b.pdf"],
        ["b.pdf", "c.pdf"],
        ["c.pdf", "a.pdf"],
    ]
    expected = ["a.pdf", "b.pdf", "c.pdf"]

    assert recall_at_k(results, expected, k=2) == 1.0


def test_recall_at_k_no_questions_hit():
    results = [
        ["x.pdf", "y.pdf"],
        ["x.pdf", "z.pdf"],
        ["y.pdf", "z.pdf"],
    ]
    expected = ["a.pdf", "b.pdf", "c.pdf"]

    assert recall_at_k(results, expected, k=2) == 0.0


def test_recall_at_k_half_questions_hit():
    results = [
        ["a.pdf", "x.pdf"],
        ["x.pdf", "y.pdf"],
        ["c.pdf", "z.pdf"],
        ["x.pdf", "y.pdf"],
    ]
    expected = ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]

    assert recall_at_k(results, expected, k=2) == 0.5


def test_recall_at_k_excludes_unanswerable_questions():
    results = [
        ["a.pdf", "b.pdf"],
        ["x.pdf", "y.pdf"],
        ["c.pdf", "d.pdf"],
    ]
    expected = ["a.pdf", None, "c.pdf"]

    assert recall_at_k(results, expected, k=2) == 1.0


def test_golden_set_has_30_questions_and_25_answerable():
    items = load_golden_set()

    assert len(items) == 30
    assert sum(item.expected_source is not None for item in items) == 25
    assert sum(item.expected_source is None for item in items) == 5


def test_golden_set_has_10_questions_per_language():
    items = load_golden_set()

    for language in ("AZ", "TR", "EN"):
        assert sum(item.language == language for item in items) == 10


def test_unanswerable_item_requires_null_page_and_answer():
    with pytest.raises(ValueError):
        GoldenItem(
            id="INVALID",
            question="What is the answer to this question?",
            language="EN",
            expected_source=None,
            expected_page=1,
            reference_answer=None,
            expected_evidence=None,
        )


def test_answerable_item_requires_evidence():
    with pytest.raises(ValueError):
        GoldenItem(
            id="INVALID",
            question="What is the answer to this question?",
            language="EN",
            expected_source="policy.pdf",
            expected_page=1,
            reference_answer="The answer is 14.",
            expected_evidence=None,
        )


def test_answerable_item_accepts_multiple_evidence_phrases():
    item = GoldenItem(
        id="VALID",
        question="What should an employee do?",
        language="EN",
        expected_source="policy.pdf",
        expected_page=1,
        reference_answer="Deny the request and report it.",
        expected_evidence=[
            "requests must be denied",
            "reported to IT Security",
        ],
    )

    assert len(item.expected_evidence) == 2


def test_recall_at_k_rejects_invalid_k():
    with pytest.raises(ValueError, match="k must be at least 1"):
        recall_at_k([["a.pdf"]], ["a.pdf"], k=0)


def test_recall_at_k_rejects_different_list_lengths():
    with pytest.raises(ValueError, match="same number"):
        recall_at_k([["a.pdf"]], ["a.pdf", "b.pdf"], k=5)


def test_mrr_first_position():
    results = [["a.pdf", "b.pdf"]]
    expected = ["a.pdf"]

    assert mrr(results, expected) == 1.0


def test_mrr_second_position():
    results = [["b.pdf", "a.pdf"]]
    expected = ["a.pdf"]

    assert mrr(results, expected) == 0.5


def test_mrr_not_found():
    results = [["b.pdf", "c.pdf"]]
    expected = ["a.pdf"]

    assert mrr(results, expected) == 0.0


def test_mrr_excludes_unanswerable_questions():
    results = [
        ["a.pdf", "b.pdf"],
        ["x.pdf", "y.pdf"],
        ["a.pdf", "c.pdf"],
    ]
    expected = ["a.pdf", None, "c.pdf"]

    assert mrr(results, expected) == 0.75


def test_mrr_rejects_different_list_lengths():
    with pytest.raises(ValueError, match="same number"):
        mrr([["a.pdf"]], ["a.pdf", "b.pdf"])


def test_mrr_rejects_empty_answerable_set():
    with pytest.raises(ValueError, match="at least one answerable"):
        mrr([["a.pdf"]], [None])
