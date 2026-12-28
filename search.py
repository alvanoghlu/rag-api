import psycopg
from pgvector.psycopg import register_vector

from database import DATABASE_URL
from embed import embed


def search(
    query: str,
    limit: int = 5,
    document_id: int | None = None,
):
    query_embedding = embed([query])[0]

    sql = """
        SELECT content, source, page,
               embedding <=> %s AS distance
        FROM chunks
    """

    params = [query_embedding]

    if document_id is not None:
        sql += " WHERE document_id = %s"
        params.append(document_id)

    sql += """
        ORDER BY embedding <=> %s
        LIMIT %s
    """

    params.extend([query_embedding, limit])

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            cursor.execute(sql, tuple(params))
            results = cursor.fetchall()

    return results


if __name__ == "__main__":
    question = "What are the rules for remote work?"

    results = search(question, document_id=1)

    for index, result in enumerate(results, start=1):
        content, source, page, distance = result

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"Distance: {distance:.4f}")
        print(f"Content: {content[:300]}")
