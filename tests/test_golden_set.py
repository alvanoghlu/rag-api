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


def test_golden_set_has_100_questions():
    items = load_golden_set()

    assert len(items) == 100
    assert sum(item.expected_source is not None for item in items) == 76
    assert sum(item.expected_source is None for item in items) == 24


def test_golden_set_has_balanced_languages():
    items = load_golden_set()

    counts = {
        language: sum(item.language == language for item in items)
        for language in ("AZ", "TR", "EN")
    }

    assert counts == {"AZ": 33, "TR": 33, "EN": 34}


def test_golden_set_has_expected_type_distribution():
    items = load_golden_set()

    counts = {
        question_type: sum(item.type == question_type for item in items)
        for question_type in (
            "simple",
            "multi_doc",
            "numeric",
            "multilingual",
            "unanswerable",
        )
    }

    assert counts == {
        "simple": 10,
        "multi_doc": 14,
        "numeric": 36,
        "multilingual": 16,
        "unanswerable": 24,
    }


def test_golden_set_has_80_train_and_20_test_questions():
    items = load_golden_set()

    assert sum(item.split == "train" for item in items) == 80
    assert sum(item.split == "test" for item in items) == 20


def test_load_golden_set_train_split():
    items = load_golden_set(split="train")

    assert len(items) == 80
    assert all(item.split == "train" for item in items)


def test_load_golden_set_test_split():
    items = load_golden_set(split="test")

    assert len(items) == 20
    assert all(item.split == "test" for item in items)


def test_unanswerable_item_requires_null_page_and_answer():
    with pytest.raises(ValueError):
        GoldenItem(
            id="INVALID",
            question="What is the answer to this question?",
            type="unanswerable",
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
            type="simple",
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
        type="simple",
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


def test_multi_document_recall_requires_all_sources():
    results = [
        ["policy.pdf", "handbook.pdf", "faq.pdf"],
        ["policy.pdf", "faq.pdf"],
    ]
    expected = [
        ["policy.pdf", "handbook.pdf"],
        ["policy.pdf", "handbook.pdf"],
    ]

    assert recall_at_k(results, expected, k=2) == 0.5


def test_multi_document_mrr_uses_last_required_rank():
    results = [
        ["policy.pdf", "faq.pdf", "handbook.pdf"],
        ["handbook.pdf", "policy.pdf"],
    ]
    expected = [
        ["policy.pdf", "handbook.pdf"],
        ["policy.pdf", "handbook.pdf"],
    ]

    assert mrr(results, expected) == 0.41666666666666663


def test_multi_document_mrr_returns_zero_when_source_missing():
    results = [["policy.pdf", "faq.pdf"]]
    expected = [["policy.pdf", "handbook.pdf"]]

    assert mrr(results, expected) == 0.0


def test_golden_item_accepts_multiple_sources_and_pages():
    item = GoldenItem(
        id="MULTI01",
        question="How do leave requests and payroll dates work?",
        language="EN",
        type="multi_doc",
        split="train",
        expected_source=[
            "company_policy.pdf",
            "employee_handbook.pdf",
        ],
        expected_page=[1, 2],
        reference_answer="Leave requests require advance notice and payroll is paid monthly.",
        expected_evidence=[
            "at least 10 working days in advance",
            "last business day each month",
        ],
    )

    assert len(item.expected_source) == 2
    assert len(item.expected_page) == 2


def test_multi_document_item_rejects_mismatched_pages():
    with pytest.raises(ValueError, match="number of expected pages"):
        GoldenItem(
            id="INVALID_MULTI",
            question="How do leave requests and payroll dates work?",
            language="EN",
            type="multi_doc",
            expected_source=["policy.pdf", "handbook.pdf"],
            expected_page=[1],
            reference_answer="Example answer.",
            expected_evidence=["some evidence"],
        )


def test_multi_document_item_requires_multi_doc_type():
    with pytest.raises(ValueError, match="multiple sources"):
        GoldenItem(
            id="INVALID_TYPE",
            question="How do leave requests and payroll dates work?",
            language="EN",
            type="simple",
            expected_source=["policy.pdf", "handbook.pdf"],
            expected_page=[1, 2],
            reference_answer="Example answer.",
            expected_evidence=["some evidence"],
        )


def test_golden_item_requires_unanswerable_type():
    with pytest.raises(ValueError, match="unanswerable"):
        GoldenItem(
            id="INVALID_UNANSWERABLE",
            question="What is the company's annual bonus amount?",
            language="EN",
            type="simple",
            expected_source=None,
            expected_page=None,
            reference_answer=None,
            expected_evidence=None,
        )
