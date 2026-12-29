import pytest

from mini_retriever import chunk_text, cosine, top_k


def test_chunk_text_splits_words():
    text = "one two three four five"

    result = chunk_text(text, chunk_size=2)

    assert result == [
        "one two",
        "three four",
        "five",
    ]


def test_chunk_text_handles_empty_text():
    assert chunk_text("") == []


def test_cosine_identical_vectors():
    result = cosine([1, 0, 0], [1, 0, 0])

    assert result == pytest.approx(1.0)


def test_cosine_orthogonal_vectors():
    result = cosine([1, 0, 0], [0, 1, 0])

    assert result == pytest.approx(0.0)


def test_cosine_rejects_different_dimensions():
    with pytest.raises(ValueError):
        cosine([1, 0], [1, 0, 0])


def test_top_k_returns_most_similar_items():
    query_vec = [1, 0, 0]

    items = [
        {"text": "A", "embedding": [0, 1, 0]},
        {"text": "B", "embedding": [1, 0, 0]},
        {"text": "C", "embedding": [0.8, 0.6, 0]},
    ]

    result = top_k(query_vec, items, k=2)

    assert [item["text"] for item in result] == ["B", "C"]
    assert result[0]["score"] == pytest.approx(1.0)


def test_top_k_rejects_zero_k():
    with pytest.raises(ValueError):
        top_k([1, 0, 0], [], k=0)


def test_cosine_rejects_zero_vector():
    with pytest.raises(ValueError):
        cosine([0, 0, 0], [1, 0, 0])
