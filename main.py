import logging
from io import BytesIO
from typing import Literal

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pgvector.psycopg import register_vector
from pypdf import PdfReader

from chunking import chunk_text
from database import DATABASE_URL
from schemas import AskRequest, AskResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG API",
    description="Document ingestion and retrieval-augmented generation API.",
    version="1.0.0",
)

MAX_FILE_SIZE = 10 * 1024 * 1024


def run_rag_answer(
    question: str,
    document_id: int | None = None,
    *,
    user_id: int,
) -> dict:
    from rag import answer

    return answer(
        question,
        document_id=document_id,
        user_id=user_id,
    )


@app.get("/")
def health_check():
    return {"status": "ok", "message": "RAG API is running."}


@app.post("/ingest", status_code=201)
def ingest(
    file: UploadFile = File(...),  # noqa: B008
    user_id: int = Form(..., gt=0),
    access_level: Literal["private", "public"] = Form("private"),
):
    filename = file.filename or ""

    if file.content_type != "application/pdf" or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail="Only PDF files are supported.",
        )

    file_content = file.file.read(MAX_FILE_SIZE + 1)

    if not file_content:
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is empty.",
        )

    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit.",
        )

    if not file_content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=415,
            detail="The uploaded file is not a valid PDF.",
        )

    try:
        reader = PdfReader(BytesIO(file_content))

        if reader.is_encrypted:
            raise HTTPException(
                status_code=422,
                detail="Encrypted PDF files are not supported.",
            )

        chunks_data = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            page_chunks = chunk_text(text)

            for chunk in page_chunks:
                chunks_data.append(
                    {
                        "text": chunk,
                        "source": filename,
                        "page": page_number,
                    }
                )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("PDF text extraction failed.")

        raise HTTPException(
            status_code=422,
            detail="Unable to read or extract text from the PDF.",
        ) from exc

    if not chunks_data:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in the PDF.",
        )

    try:
        from embed import embed

        texts = [item["text"] for item in chunks_data]
        embeddings = embed(texts)

        records = [
            (
                item["text"],
                item["source"],
                item["page"],
                embedding,
            )
            for item, embedding in zip(
                chunks_data,
                embeddings,
                strict=True,
            )
        ]

        with psycopg.connect(DATABASE_URL) as conn:
            register_vector(conn)

            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO documents (
                        filename,
                        owner_id,
                        access_level
                    )
                    VALUES (%s, %s, %s)
                    ON CONFLICT (owner_id, filename)
                    DO UPDATE SET
                        access_level = EXCLUDED.access_level,
                        created_at = NOW()
                    RETURNING id
                    """,
                    (filename, user_id, access_level),
                )

                document_id = cursor.fetchone()[0]

                cursor.execute(
                    """
                    DELETE FROM chunks
                    WHERE document_id = %s
                    """,
                    (document_id,),
                )

                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        document_id,
                        content,
                        source,
                        page,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            document_id,
                            record[0],
                            record[1],
                            record[2],
                            record[3],
                        )
                        for record in records
                    ],
                )

    except Exception as exc:
        logger.exception("Document ingestion failed.")

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed.",
        ) from exc

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks_created": len(chunks_data),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        result = run_rag_answer(
            request.question,
            document_id=request.document_id,
            user_id=request.user_id,
        )
        return result

    except Exception as exc:
        logger.exception("RAG answer generation failed.")

        raise HTTPException(
            status_code=502,
            detail="The RAG answer generation service failed.",
        ) from exc
