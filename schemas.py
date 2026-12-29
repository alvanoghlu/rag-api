from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        description="The question to ask the RAG system.",
    )
    user_id: int = Field(
        gt=0,
        description="The ID of the requesting user.",
    )
    document_id: int | None = Field(
        default=None,
        gt=0,
        description="Optional document ID to restrict retrieval.",
    )


class Source(BaseModel):
    source: str
    page: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class GeneratedSource(BaseModel):
    source: str = Field(min_length=1)
    page: int = Field(ge=1)


class GeneratedRAGAnswer(BaseModel):
    answer: str = Field(min_length=1)
    sources: list[GeneratedSource]
