import pytest

from search import hybrid_search, reciprocal_rank_fusion


@pytest.mark.parametrize(
    ("question", "expected_config"),
    [
        ("Şirkətdə əməkdaşlar neçə gün işləyə bilər?", "simple"),
        ("Çalışanlar haftada kaç gün çalışabilir?", "simple"),
        ("How many days can employees work remotely?", "english"),
    ],
)
def test_hybrid_search_selects_language_config(
    monkeypatch,
    question,
    expected_config,
):
    captured = {}

    monkeypatch.setattr(
        "search.embed",
        lambda texts: [[0.1, 0.2, 0.3]],
    )

    monkeypatch.setattr(
        "search._vector_search",
        lambda **kwargs: [
            ("Vector result", "policy.pdf", 1, 0.2),
        ],
    )

    def fake_keyword_search(**kwargs):
        captured["config"] = kwargs["config"]

        return [
            ("Keyword result", "faq.pdf", 2, 0.8, 0.3),
        ]

    monkeypatch.setattr(
        "search._keyword_search",
        fake_keyword_search,
    )

    results = hybrid_search(
        question,
        limit=5,
        candidate_limit=10,
        user_id=1,
    )

    assert captured["config"] == expected_config
    assert len(results) == 2


def test_hybrid_search_preserves_vector_distance(monkeypatch):
    monkeypatch.setattr(
        "search.embed",
        lambda texts: [[0.1, 0.2, 0.3]],
    )

    monkeypatch.setattr(
        "search._vector_search",
        lambda **kwargs: [
            ("Shared content", "policy.pdf", 1, 0.25),
        ],
    )

    monkeypatch.setattr(
        "search._keyword_search",
        lambda **kwargs: [
            ("Shared content", "policy.pdf", 1, 0.9, 0.25),
        ],
    )

    results = hybrid_search(
        "What is the policy?",
        user_id=1,
    )

    assert len(results[0]) == 4
    assert results[0][0] == "Shared content"
    assert results[0][3] == pytest.approx(0.25)


def test_rrf_uses_best_available_vector_distance():
    vector_results = [
        ("A", "doc.pdf", 1, 0.3),
    ]

    keyword_results = [
        ("A", "doc.pdf", 1, 0.9, 0.2),
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    assert results[0][3] == pytest.approx(0.2)


def test_hybrid_search_rejects_empty_query():
    with pytest.raises(ValueError, match="Query cannot be empty"):
        hybrid_search("   ", user_id=1)


def test_hybrid_search_rejects_invalid_candidate_limit():
    with pytest.raises(ValueError, match="limit must be at least 1"):
        hybrid_search(
            "Test query",
            candidate_limit=0,
            user_id=1,
        )
