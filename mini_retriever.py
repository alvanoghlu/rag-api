import math


def chunk_text(text: str, chunk_size: int = 50) -> list[str]:
    """Split text into chunks containing at most chunk_size words."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    words = text.split()

    return [
        " ".join(words[index : index + chunk_size])
        for index in range(0, len(words), chunk_size)
    ]


def cosine(vec_a: list[float], vec_b: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same dimensions")

    if not vec_a:
        raise ValueError("Vectors must not be empty")

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Zero vectors are not supported")

    return dot_product / (norm_a * norm_b)


def top_k(
    query_vec: list[float],
    items: list[dict],
    k: int,
) -> list[dict]:
    """Return the k most similar items, ranked by cosine similarity."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    scored_items = []

    for item in items:
        score = cosine(query_vec, item["embedding"])

        scored_items.append(
            {
                **item,
                "score": score,
            }
        )

    scored_items.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return scored_items[:k]
