from html import escape
from pathlib import Path

from search import search

PROMPT_PATH = Path(__file__).parent / "prompts" / "rag_v1.txt"


def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_context(results: list[tuple]) -> str:
    chunks = []

    for content, source, page, distance in results:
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


def fake_ask(system_prompt: str, user_prompt: str) -> str:
    """
    Offline placeholder for a real LLM call.
    It verifies pipeline integration, not answer quality.
    """
    return (
        "OFFLINE MOCK: LLM generation was skipped. "
        "The retrieved context was prepared successfully."
    )


def answer(question: str, k: int = 5) -> dict:
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    results = search(question, limit=k)

    system_prompt = load_system_prompt()
    context = build_context(results)

    user_prompt = (
        f"Question:\n{question}\n\nUse the following context to answer:\n{context}"
    )

    generated_answer = fake_ask(system_prompt, user_prompt)

    sources = []
    seen_sources = set()

    for content, source, page, distance in results:
        source_key = (source, page)

        if source is not None and source_key not in seen_sources:
            sources.append(
                {
                    "source": source,
                    "page": page,
                }
            )
            seen_sources.add(source_key)

    return {
        "answer": generated_answer,
        "sources": sources,
    }


if __name__ == "__main__":
    question = "What are the rules for remote work?"

    result = answer(question)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(f"- {source['source']}, page {source['page']}")
