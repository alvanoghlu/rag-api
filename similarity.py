from itertools import combinations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Zero vectors are not allowed.")

    return float(dot_product / (norm_a * norm_b))


def dot_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def main():
    from embed import embed

    texts = [
        "Mənim maaşım nə vaxt veriləcək?",
        "Əmək haqqı hansı tarixdə ödənilir?",
        "I want to know my salary payment date.",
        "Sabah iş müsahibəm var.",
        "I have a job interview tomorrow.",
        "Bu gün hava çox soyuqdur.",
        "Tomorrow will be very cold.",
        "Yağış nə vaxt başlayacaq?",
        "Bu gün dadlı pizza yedim.",
        "I would like to order a delicious pizza.",
    ]

    embeddings = embed(texts)

    scores = []

    for i, j in combinations(range(len(texts)), 2):
        score = cosine_similarity(embeddings[i], embeddings[j])
        scores.append((score, texts[i], texts[j]))

    scores.sort(reverse=True)

    print("\nTOP 3 MOST SIMILAR PAIRS\n")

    for score, text_a, text_b in scores[:3]:
        print(f"Similarity: {score:.4f}")
        print(f"Text A: {text_a}")
        print(f"Text B: {text_b}")
        print("-" * 60)

    normalized_embeddings = embed(
        texts,
        normalize_embeddings=True,
    )

    a = normalized_embeddings[0]
    b = normalized_embeddings[1]

    cosine_score = cosine_similarity(a, b)
    dot_score = dot_similarity(a, b)

    print("\nNORMALIZED VECTOR COMPARISON")
    print("Cosine Similarity:", cosine_score)
    print("Dot Product:", dot_score)


if __name__ == "__main__":
    main()
