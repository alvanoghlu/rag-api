import json

import pytest

from rag import (
    ABSTENTION_ANSWER,
    MAX_DISTANCE,
    answer,
    build_context,
    load_system_prompt,
    validate_sources,
)


def test_build_context():
    results = [("Employees can work remotely.", "company_policy.pdf", 3, 0.25)]

    context = build_context(results)

    assert "<context>" in context
    assert '<chunk source="company_policy.pdf" page="3">' in context
    assert "Employees can work remotely." in context
    assert "</context>" in context


def test_build_context_escapes_xml_characters():
    results = [("A < B & C > D", "policy.pdf", 1, 0.2)]

    context = build_context(results)

    assert "A &lt; B &amp; C &gt; D" in context


def test_load_system_prompt():
    prompt = load_system_prompt()

    assert "ONLY" in prompt
    assert "I don't know." in prompt
    assert "JSON" in prompt


def test_validate_sources_accepts_only_retrieved_sources():
    from schemas import GeneratedSource

    results = [
        ("FAQ content", "faq.pdf", 1, 0.2),
        ("Handbook content", "employee_handbook.pdf", 2, 0.3),
    ]

    generated_sources = [
        GeneratedSource(source="faq.pdf", page=1),
        GeneratedSource(source="fake.pdf", page=99),
        GeneratedSource(source="employee_handbook.pdf", page=2),
    ]

    validated = validate_sources(generated_sources, results)

    assert validated == [
        {"source": "faq.pdf", "page": 1},
        {"source": "employee_handbook.pdf", "page": 2},
    ]


def test_validate_sources_removes_duplicates():
    from schemas import GeneratedSource

    results = [("FAQ content", "faq.pdf", 1, 0.2)]

    generated_sources = [
        GeneratedSource(source="faq.pdf", page=1),
        GeneratedSource(source="faq.pdf", page=1),
    ]

    assert validate_sources(generated_sources, results) == [
        {"source": "faq.pdf", "page": 1},
    ]


def test_answer_returns_generated_answer_and_validated_sources(monkeypatch):
    fake_results = [
        ("Remote work up to 2 days.", "faq.pdf", 1, 0.2),
        ("Remote work requires approval.", "company_policy.pdf", 1, 0.3),
        ("Another FAQ detail.", "faq.pdf", 1, 0.4),
    ]

    def fake_search(question, limit, document_id=None, *, user_id):
        assert user_id == 2
        return fake_results[:limit]

    def fake_ask_gemini(system_prompt, user_prompt):
        assert "ONLY" in system_prompt
        assert "Remote work up to 2 days." in user_prompt

        return json.dumps(
            {
                "answer": "Employees can work remotely up to two days per week.",
                "sources": [
                    {"source": "faq.pdf", "page": 1},
                    {"source": "fake.pdf", "page": 99},
                ],
            }
        )

    monkeypatch.setattr("rag.search", fake_search)
    monkeypatch.setattr("rag.ask_gemini", fake_ask_gemini)

    result = answer("Remote work rules?", k=3, user_id=2)

    assert result["answer"] == ("Employees can work remotely up to two days per week.")
    assert result["sources"] == [{"source": "faq.pdf", "page": 1}]


def test_answer_passes_user_and_document_ids_to_search(monkeypatch):
    captured = {}

    def fake_search(question, limit, document_id=None, *, user_id):
        captured["question"] = question
        captured["limit"] = limit
        captured["document_id"] = document_id
        captured["user_id"] = user_id

        return [("Annual leave is 20 days.", "company_policy.pdf", 1, 0.2)]

    def fake_ask_gemini(system_prompt, user_prompt):
        return json.dumps(
            {
                "answer": "Annual leave is 20 days.",
                "sources": [{"source": "company_policy.pdf", "page": 1}],
            }
        )

    monkeypatch.setattr("rag.search", fake_search)
    monkeypatch.setattr("rag.ask_gemini", fake_ask_gemini)

    answer(
        "What is annual leave?",
        k=5,
        document_id=12,
        user_id=9,
    )

    assert captured == {
        "question": "What is annual leave?",
        "limit": 5,
        "document_id": 12,
        "user_id": 9,
    }


def test_answer_rejects_invalid_json_from_llm(monkeypatch):
    fake_results = [
        ("Remote work requires approval.", "company_policy.pdf", 1, 0.3),
    ]

    monkeypatch.setattr(
        "rag.search",
        lambda *args, **kwargs: fake_results,
    )
    monkeypatch.setattr(
        "rag.ask_gemini",
        lambda system_prompt, user_prompt: "not json",
    )

    with pytest.raises(ValueError):
        answer("Remote work rules?", user_id=1)


def test_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer("   ", user_id=1)


def test_answer_rejects_invalid_user_id():
    with pytest.raises(ValueError, match="user_id must be a positive integer"):
        answer("Test question", user_id=0)


def test_answer_rejects_invalid_k():
    with pytest.raises(ValueError, match="k must be at least 1"):
        answer("Test question", k=0, user_id=1)


def test_answer_rejects_invalid_document_id():
    with pytest.raises(ValueError, match="document_id must be a positive integer"):
        answer("Test question", document_id=0, user_id=1)


def test_answer_abstains_when_distance_exceeds_threshold(monkeypatch):
    fake_results = [
        ("Unrelated content.", "employee_handbook.pdf", 2, MAX_DISTANCE + 0.01),
    ]

    def fail_if_called(*args, **kwargs):
        pytest.fail("Gemini must not be called for irrelevant results.")

    monkeypatch.setattr(
        "rag.search",
        lambda *args, **kwargs: fake_results,
    )
    monkeypatch.setattr("rag.ask_gemini", fail_if_called)

    result = answer("What is the company's annual revenue?", user_id=1)

    assert result == {
        "answer": ABSTENTION_ANSWER,
        "sources": [],
    }


def test_answer_calls_llm_when_distance_equals_threshold(monkeypatch):
    fake_results = [
        ("Relevant content.", "company_policy.pdf", 1, MAX_DISTANCE),
    ]

    def fake_ask_gemini(system_prompt, user_prompt):
        return json.dumps(
            {
                "answer": "Test answer.",
                "sources": [{"source": "company_policy.pdf", "page": 1}],
            }
        )

    monkeypatch.setattr(
        "rag.search",
        lambda *args, **kwargs: fake_results,
    )
    monkeypatch.setattr("rag.ask_gemini", fake_ask_gemini)

    result = answer("Test question", user_id=1)

    assert result["answer"] == "Test answer."
    assert result["sources"] == [{"source": "company_policy.pdf", "page": 1}]


def test_answer_abstains_when_search_returns_no_results(monkeypatch):
    def fail_if_called(*args, **kwargs):
        pytest.fail("Gemini must not be called when retrieval returns no results.")

    monkeypatch.setattr(
        "rag.search",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr("rag.ask_gemini", fail_if_called)

    result = answer("What is the company's annual revenue?", user_id=1)

    assert result == {
        "answer": ABSTENTION_ANSWER,
        "sources": [],
    }


def test_build_user_prompt_includes_question_language():
    from rag import build_user_prompt

    prompt = build_user_prompt(
        question="İllik məzuniyyət neçə iş günüdür?",
        context="<context>Annual leave is 24 days.</context>",
        question_language="AZ",
    )

    assert "Question language: Azerbaijani (AZ)." in prompt
    assert "İllik məzuniyyət neçə iş günüdür?" in prompt
    assert "Annual leave is 24 days." in prompt


def test_answer_uses_question_language_in_prompt(monkeypatch):
    captured = {}

    fake_results = [
        ("Annual leave is 24 working days.", "policy.pdf", 1, 0.2),
    ]

    def fake_ask_gemini(system_prompt, user_prompt):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt

        return json.dumps(
            {
                "answer": "İllik məzuniyyət 24 iş günüdür.",
                "sources": [{"source": "policy.pdf", "page": 1}],
            }
        )

    monkeypatch.setattr(
        "rag.search",
        lambda *args, **kwargs: fake_results,
    )
    monkeypatch.setattr("rag.ask_gemini", fake_ask_gemini)

    result = answer("İllik məzuniyyət neçə iş günüdür?", user_id=1)

    assert "Question language: Azerbaijani (AZ)." in captured["user_prompt"]
    assert result["answer"] == "İllik məzuniyyət 24 iş günüdür."


def test_answer_uses_localized_abstention(monkeypatch):
    monkeypatch.setattr(
        "rag.search",
        lambda *args, **kwargs: [],
    )

    result = answer("İllik məzuniyyət neçə iş günüdür?", user_id=1)

    assert result == {
        "answer": "Bilmirəm.",
        "sources": [],
    }
