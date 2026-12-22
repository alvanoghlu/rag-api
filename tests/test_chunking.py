import pytest

from chunking import chunk_text


def test_empty_text():
    assert chunk_text("") == []


def test_short_text():
    result = chunk_text("Hello world", size=500)

    assert result == ["Hello world"]


def test_overlap():
    result = chunk_text(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        size=10,
        overlap=3,
    )

    assert result[0][-3:] == result[1][:3]


def test_last_chunk_is_not_lost():
    result = chunk_text(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        size=10,
        overlap=3,
    )

    assert result[-1] == "VWXYZ"


def test_overlap_greater_than_or_equal_to_size():
    with pytest.raises(ValueError):
        chunk_text("Hello world", size=10, overlap=10)
