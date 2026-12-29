import psycopg
from pgvector.psycopg import register_vector

from database import DATABASE_URL
from embed import embed


def _validate_user_id(user_id: int) -> None:
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
        raise ValueError("user_id must be a positive integer.")


def search(
    query: str,
    limit: int = 5,
    document_id: int | None = None,
    *,
    user_id: int,
):
    _validate_user_id(user_id)

    if limit < 1:
        raise ValueError("limit must be at least 1.")

    if document_id is not None and document_id < 1:
        raise ValueError("document_id must be a positive integer.")

    query_embedding = embed([query])[0]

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
            results = cursor.fetchall()

    return results


def keyword_search(
    query: str,
    k: int = 5,
    document_id: int | None = None,
    config: str = "simple",
    *,
    user_id: int,
):
    _validate_user_id(user_id)

    if k < 1:
        raise ValueError("k must be at least 1.")

    if document_id is not None and document_id < 1:
        raise ValueError("document_id must be a positive integer.")

    if config not in {"simple", "english"}:
        raise ValueError("Unsupported text search configuration.")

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
            ts_rank(c.{tsv_column}, search_query.tsquery) AS rank
        FROM chunks AS c
        JOIN documents AS d
            ON d.id = c.document_id
        CROSS JOIN search_query
        WHERE c.{tsv_column} @@ search_query.tsquery
          AND (
              d.owner_id = %s
              OR d.access_level = 'public'
          )
    """

    params = [config, config, query, user_id]

    if document_id is not None:
        sql += " AND c.document_id = %s"
        params.append(document_id)

    sql += """
        ORDER BY rank DESC
        LIMIT %s
    """

    params.append(k)

    with psycopg.connect(DATABASE_URL) as conn, conn.cursor() as cursor:
        cursor.execute(sql, tuple(params))
        results = cursor.fetchall()

    return results


def reciprocal_rank_fusion(
    vector_results: list,
    keyword_results: list,
    k: int = 60,
):
    scores = {}
    documents = {}

    for results in (vector_results, keyword_results):
        for rank, result in enumerate(results, start=1):
            content, source, page, _score = result
            document_key = (content, source, page)

            scores[document_key] = scores.get(document_key, 0.0) + 1.0 / (k + rank)

            documents[document_key] = (content, source, page)

    ranked_documents = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        (*documents[document_key], score) for document_key, score in ranked_documents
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

    vector_results = search(
        query,
        limit=candidate_limit,
        document_id=document_id,
        user_id=user_id,
    )

    keyword_results = keyword_search(
        query,
        k=candidate_limit,
        document_id=document_id,
        config="english",
        user_id=user_id,
    )

    fused_results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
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
        content, source, page, score = result

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"RRF score: {score:.6f}")
        print(f"Content: {content[:300]}")
