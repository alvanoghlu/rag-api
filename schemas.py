from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        description="The question to ask the RAG system.",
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
