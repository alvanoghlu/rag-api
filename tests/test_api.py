from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def test_ask_returns_answer_and_sources(monkeypatch):
    def fake_answer(question, document_id=None, *, user_id):
        assert document_id is None
        assert user_id == 2

        return {
            "answer": "Employees can work remotely with manager approval.",
            "sources": [{"source": "company_policy.pdf", "page": 2}],
        }

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={
            "question": "What are the remote work rules?",
            "user_id": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Employees can work remotely with manager approval."
    )
    assert len(response.json()["sources"]) == 1


def test_ask_passes_user_id_and_document_id(monkeypatch):
    captured = {}

    def fake_answer(question, document_id=None, *, user_id):
        captured["question"] = question
        captured["document_id"] = document_id
        captured["user_id"] = user_id

        return {
            "answer": "Annual leave is 20 days.",
            "sources": [{"source": "company_policy.pdf", "page": 1}],
        }

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={
            "question": "What is annual leave?",
            "document_id": 1,
            "user_id": 8,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "question": "What is annual leave?",
        "document_id": 1,
        "user_id": 8,
    }


def test_ask_rejects_missing_user_id():
    response = client.post(
        "/ask",
        json={"question": "What are the remote work rules?"},
    )

    assert response.status_code == 422


def test_ask_rejects_non_positive_user_id():
    response = client.post(
        "/ask",
        json={
            "question": "What are the remote work rules?",
            "user_id": 0,
        },
    )

    assert response.status_code == 422


def test_ask_rejects_short_question():
    response = client.post(
        "/ask",
        json={
            "question": "Hi",
            "user_id": 1,
        },
    )

    assert response.status_code == 422


def test_ask_rejects_non_positive_document_id():
    response = client.post(
        "/ask",
        json={
            "question": "What is annual leave?",
            "document_id": 0,
            "user_id": 1,
        },
    )

    assert response.status_code == 422


def test_ask_returns_502_when_rag_fails(monkeypatch):
    def fake_answer(question, document_id=None, *, user_id):
        raise RuntimeError("LLM service unavailable.")

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={
            "question": "What are the remote work rules?",
            "user_id": 1,
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == ("The RAG answer generation service failed.")
