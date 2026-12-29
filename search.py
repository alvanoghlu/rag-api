import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from database import DATABASE_URL
from embed import embed
from language import detect_language


def _validate_user_id(user_id: int) -> None:
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
        raise ValueError("user_id must be a positive integer.")


def _validate_search_parameters(
    limit: int,
    document_id: int | None,
) -> None:
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    if document_id is not None and document_id < 1:
        raise ValueError("document_id must be a positive integer.")


def _vector_search(
    query_embedding: list,
    limit: int,
    document_id: int | None,
    user_id: int,
) -> list:
    sql = """
        SELECT
            c.content,
            c.source,
            c.page,
            c.embedding <=> %s AS distance
        FROM chunks AS c
        JOIN documents AS d
            ON d.id = c.document_id
        WHERE (
            d.owner_id = %s
            OR d.access_level = 'public'
        )
        AND c.embedding IS NOT NULL
    """

    params = [query_embedding, user_id]

    if document_id is not None:
        sql += " AND c.document_id = %s"
        params.append(document_id)

    sql += """
        ORDER BY c.embedding <=> %s
        LIMIT %s
    """

    params.extend([query_embedding, limit])

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            cursor.execute(sql, tuple(params))
            return cursor.fetchall()


def search(
    query: str,
    limit: int = 5,
    document_id: int | None = None,
    *,
    user_id: int,
):
    _validate_user_id(user_id)
    _validate_search_parameters(limit, document_id)

    query_embedding = embed([query])[0]

    return _vector_search(
        query_embedding=query_embedding,
        limit=limit,
        document_id=document_id,
        user_id=user_id,
    )


def _keyword_search(
    query: str,
    query_embedding: list,
    k: int,
    document_id: int | None,
    config: str,
    user_id: int,
) -> list:
    if hasattr(query_embedding, "tolist"):
        query_embedding = query_embedding.tolist()

    query_embedding = Vector(query_embedding)

    tsv_column = "tsv" if config == "simple" else "tsv_english"

    sql = f"""
        WITH search_query AS (
            SELECT to_tsquery(
                %s,
                replace(
                    plainto_tsquery(%s, %s)::text,
                    ' & ',
                    ' | '
                )
            ) AS tsquery
        )
        SELECT
            c.content,
            c.source,
            c.page,
            ts_rank(c.{tsv_column}, search_query.tsquery) AS rank,
            c.embedding <=> %s AS distance
        FROM chunks AS c
        JOIN documents AS d
            ON d.id = c.document_id
        CROSS JOIN search_query
        WHERE c.{tsv_column} @@ search_query.tsquery
          AND c.embedding IS NOT NULL
          AND (
              d.owner_id = %s
              OR d.access_level = 'public'
          )
    """

    params = [
        config,
        config,
        query,
        query_embedding,
        user_id,
    ]

    if document_id is not None:
        sql += " AND c.document_id = %s"
        params.append(document_id)

    sql += """
        ORDER BY rank DESC
        LIMIT %s
    """

    params.append(k)

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            cursor.execute(sql, tuple(params))
            return cursor.fetchall()


def keyword_search(
    query: str,
    k: int = 5,
    document_id: int | None = None,
    config: str = "simple",
    *,
    user_id: int,
):
    _validate_user_id(user_id)
    _validate_search_parameters(k, document_id)

    if config not in {"simple", "english"}:
        raise ValueError("Unsupported text search configuration.")

    query_embedding = embed([query])[0]

    return _keyword_search(
        query=query,
        query_embedding=query_embedding,
        k=k,
        document_id=document_id,
        config=config,
        user_id=user_id,
    )


def reciprocal_rank_fusion(
    vector_results: list,
    keyword_results: list,
    k: int = 60,
):
    if k < 1:
        raise ValueError("RRF k must be at least 1.")

    scores = {}
    documents = {}
    distances = {}

    for results in (vector_results, keyword_results):
        for rank, result in enumerate(results, start=1):
            content, source, page = result[:3]
            document_key = (content, source, page)

            scores[document_key] = scores.get(document_key, 0.0) + 1.0 / (k + rank)

            documents[document_key] = (content, source, page)

            if len(result) >= 5:
                distance = result[4]
            else:
                distance = result[3]

            if distance is not None:
                previous_distance = distances.get(document_key)

                if previous_distance is None or distance < previous_distance:
                    distances[document_key] = distance

    ranked_documents = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        (
            *documents[document_key],
            distances.get(document_key),
        )
        for document_key, score in ranked_documents
    ]


def hybrid_search(
    query: str,
    limit: int = 5,
    document_id: int | None = None,
    candidate_limit: int = 20,
    *,
    user_id: int,
):
    _validate_user_id(user_id)
    _validate_search_parameters(limit, document_id)
    _validate_search_parameters(candidate_limit, document_id)

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    query = query.strip()

    query_embedding = embed([query])[0]

    question_language = detect_language(query)

    keyword_config = "english" if question_language == "EN" else "simple"

    vector_results = _vector_search(
        query_embedding=query_embedding,
        limit=candidate_limit,
        document_id=document_id,
        user_id=user_id,
    )

    keyword_results = _keyword_search(
        query=query,
        query_embedding=query_embedding,
        k=candidate_limit,
        document_id=document_id,
        config=keyword_config,
        user_id=user_id,
    )

    fused_results = reciprocal_rank_fusion(
        vector_results=vector_results,
        keyword_results=keyword_results,
    )

    return fused_results[:limit]


if __name__ == "__main__":
    question = "What are the rules for remote work?"

    results = hybrid_search(
        question,
        limit=5,
        document_id=1,
        user_id=1,
    )

    for index, result in enumerate(results, start=1):
        content, source, page, distance = result

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"Vector distance: {distance}")
        print(f"Content: {content[:300]}")
