import psycopg
from pgvector.psycopg import register_vector

from embed import embed

DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/ragdb"


def search(query: str, limit: int = 5):
    query_embedding = embed([query])[0]

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT content, source, page,
                       embedding <=> %s AS distance
                FROM chunks
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_embedding, query_embedding, limit),
            )

            results = cursor.fetchall()

    return results


if __name__ == "__main__":
    question = "What are the rules for remote work?"

    results = search(question)

    for index, result in enumerate(results, start=1):
        content, source, page, distance = result

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"Distance: {distance:.4f}")
        print(f"Content: {content[:300]}")
