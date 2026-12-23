import pytest

from rag import answer, build_context, load_system_prompt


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


def test_answer_returns_generated_answer_and_sources(monkeypatch):
    fake_results = [
        ("Remote work up to 2 days.", "faq.pdf", 1, 0.2),
        ("Remote work requires approval.", "company_policy.pdf", 1, 0.3),
        ("Another FAQ detail.", "faq.pdf", 1, 0.4),
    ]

    def fake_search(question, limit):
        return fake_results[:limit]

    def fake_ask_gemini(system_prompt, user_prompt):
        assert "ONLY" in system_prompt
        assert "Remote work up to 2 days." in user_prompt
        return "Employees can work remotely up to two days per week."

    monkeypatch.setattr("rag.search", fake_search)
    monkeypatch.setattr("rag.ask_gemini", fake_ask_gemini)

    result = answer("Remote work rules?", k=3)

    assert result["answer"] == ("Employees can work remotely up to two days per week.")

    assert result["sources"] == [
        {"source": "faq.pdf", "page": 1},
        {"source": "company_policy.pdf", "page": 1},
    ]


def test_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer("   ")


def test_answer_rejects_invalid_k():
    with pytest.raises(ValueError, match="k must be at least 1"):
        answer("Test question", k=0)
