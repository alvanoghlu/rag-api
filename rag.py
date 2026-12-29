from html import escape
from pathlib import Path

from language import (
    detect_language,
    get_abstention_answer,
    get_language_name,
)
from llm import ask_gemini
from schemas import GeneratedRAGAnswer
from search import hybrid_search as search

PROMPT_PATH = Path(__file__).parent / "prompts" / "rag_v3.txt"

MAX_DISTANCE = 0.48
ABSTENTION_ANSWER = "I don't know."


def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def get_result_distance(result: tuple) -> float | None:
    return result[3]


def filter_by_distance(results: list[tuple]) -> list[tuple]:
    return [
        result
        for result in results
        if get_result_distance(result) is not None
        and get_result_distance(result) <= MAX_DISTANCE
    ]


def build_context(results: list[tuple]) -> str:
    chunks = []

    for result in results:
        content, source, page = result[:3]

        safe_source = escape(str(source or "unknown"), quote=True)
        safe_page = escape(str(page or "unknown"), quote=True)
        safe_content = escape(str(content))

        chunk = (
            f'<chunk source="{safe_source}" page="{safe_page}">\n'
            f"{safe_content}\n"
            "</chunk>"
        )

        chunks.append(chunk)

    return "<context>\n" + "\n".join(chunks) + "\n</context>"


def validate_sources(
    generated_sources: list,
    results: list[tuple],
) -> list[dict]:
    allowed_sources = {
        (result[1], result[2])
        for result in results
        if result[1] is not None and result[2] is not None
    }

    validated_sources = []
    seen_sources = set()

    for item in generated_sources:
        source_key = (item.source, item.page)

        if source_key not in allowed_sources:
            continue

        if source_key in seen_sources:
            continue

        validated_sources.append(
            {
                "source": item.source,
                "page": item.page,
            }
        )

        seen_sources.add(source_key)

    return validated_sources


def build_user_prompt(
    question: str,
    context: str,
    question_language: str,
) -> str:
    language_name = get_language_name(question_language)

    return (
        f"Question language: {language_name} ({question_language}).\n\n"
        f"Question:\n{question}\n\n"
        "Use the following context to answer:\n"
        f"{context}"
    )


def answer(
    question: str,
    k: int = 10,
    document_id: int | None = None,
    *,
    user_id: int,
) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
        raise ValueError("user_id must be a positive integer.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    if document_id is not None and document_id < 1:
        raise ValueError("document_id must be a positive integer.")

    question = question.strip()
    question_language = detect_language(question)

    retrieved_results = search(
        question,
        limit=k,
        document_id=document_id,
        user_id=user_id,
    )

    if not retrieved_results:
        return {
            "answer": get_abstention_answer(question_language),
            "sources": [],
        }

    results = filter_by_distance(retrieved_results)

    if not results:
        return {
            "answer": get_abstention_answer(question_language),
            "sources": [],
        }

    system_prompt = load_system_prompt()
    context = build_context(results)

    user_prompt = build_user_prompt(
        question=question,
        context=context,
        question_language=question_language,
    )

    generated_response = ask_gemini(system_prompt, user_prompt)

    parsed_response = GeneratedRAGAnswer.model_validate_json(generated_response)

    sources = validate_sources(
        parsed_response.sources,
        results,
    )

    return {
        "answer": parsed_response.answer,
        "sources": sources,
    }


if __name__ == "__main__":
    question = "What are the rules for remote work?"

    result = answer(question, user_id=1)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(f"- {source['source']}, page {source['page']}")
