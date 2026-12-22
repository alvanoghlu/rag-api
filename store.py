import json
import os

import psycopg
from pgvector.psycopg import register_vector

from embed import embed

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/ragdb",
)


def load_chunks():
    with open("data/chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks found.")
        return

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed(texts)

    records = [
        (
            chunk["text"],
            chunk.get("source"),
            chunk.get("page"),
            embedding,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        with conn.cursor() as cursor:
            # Replace existing records to prevent duplicates.
            cursor.execute("TRUNCATE TABLE chunks RESTART IDENTITY")

            cursor.executemany(
                """
                INSERT INTO chunks (content, source, page, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                records,
            )

    print(f"Successfully stored {len(records)} chunks.")


if __name__ == "__main__":
    load_chunks()
