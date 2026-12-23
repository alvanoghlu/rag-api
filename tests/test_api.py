from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def test_ask_returns_answer_and_sources(monkeypatch):
    def fake_answer(question):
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


def test_ask_rejects_short_question():
    response = client.post(
        "/ask",
        json={"question": "Hi"},
    )

    assert response.status_code == 422


def test_ask_returns_502_when_rag_fails(monkeypatch):
    def fake_answer(question):
        raise RuntimeError("LLM service unavailable.")

    monkeypatch.setattr(main, "run_rag_answer", fake_answer)

    response = client.post(
        "/ask",
        json={"question": "What are the remote work rules?"},
    )

    assert response.status_code == 502
