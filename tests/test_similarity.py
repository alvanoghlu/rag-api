import numpy as np
import pytest

from similarity import cosine_similarity, dot_similarity


def test_same_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([1.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_opposite_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_orthogonal_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_normalized_dot_equals_cosine():
    a = np.array([3.0, 4.0])
    b = np.array([4.0, 3.0])

    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)

    assert dot_similarity(a, b) == pytest.approx(cosine_similarity(a, b))


def test_zero_vector_raises_error():
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 0.0])

    with pytest.raises(ValueError):
        cosine_similarity(a, b)
