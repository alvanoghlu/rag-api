from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def test_ask_returns_answer_and_sources(monkeypatch):
    def fake_answer(question, document_id=None):
        assert document_id is None

        return {
            "answer": "Employees can work remotely with manager approval.",
            "sources": [
                {
                    "source": "company_policy.pdf",
                    "page": 2,
                }
            ],
        }

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={"question": "What are the remote work rules?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Employees can work remotely with manager approval."
    )
    assert len(response.json()["sources"]) == 1


def test_ask_passes_document_id(monkeypatch):
    captured = {}

    def fake_answer(question, document_id=None):
        captured["question"] = question
        captured["document_id"] = document_id

        return {
            "answer": "Annual leave is 20 days.",
            "sources": [
                {
                    "source": "company_policy.pdf",
                    "page": 1,
                }
            ],
        }

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={
            "question": "What is annual leave?",
            "document_id": 1,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "question": "What is annual leave?",
        "document_id": 1,
    }


def test_ask_rejects_short_question():
    response = client.post(
        "/ask",
        json={"question": "Hi"},
    )

    assert response.status_code == 422


def test_ask_rejects_non_positive_document_id():
    response = client.post(
        "/ask",
        json={
            "question": "What is annual leave?",
            "document_id": 0,
        },
    )

    assert response.status_code == 422


def test_ask_returns_502_when_rag_fails(monkeypatch):
    def fake_answer(question, document_id=None):
        raise RuntimeError("LLM service unavailable.")

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={"question": "What are the remote work rules?"},
    )

    assert response.status_code == 502
