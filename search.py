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


def keyword_search(
    query: str,
    k: int = 5,
    document_id: int | None = None,
    config: str = "simple",
):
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
            chunks.content,
            chunks.source,
            chunks.page,
            ts_rank(chunks.{tsv_column}, search_query.tsquery) AS rank
        FROM chunks, search_query
        WHERE chunks.{tsv_column} @@ search_query.tsquery
    """

    params = [config, config, query]

    if document_id is not None:
        sql += " AND chunks.document_id = %s"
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

            documents[document_key] = (
                content,
                source,
                page,
            )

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
):
    vector_results = search(
        query,
        limit=candidate_limit,
        document_id=document_id,
    )

    keyword_results = keyword_search(
        query,
        k=candidate_limit,
        document_id=document_id,
        config="english",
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
    )

    for index, result in enumerate(results, start=1):
        content, source, page, score = result

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"RRF score: {score:.6f}")
        print(f"Content: {content[:300]}")
