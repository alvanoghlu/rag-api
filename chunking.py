import re

SECTION_PATTERN = re.compile(r"(?m)(?=^\s*\d+\.\s+\S)")
QUESTION_PATTERN = re.compile(r"^\s*.+\?\s*$")


def _split_long_text(
    text: str,
    size: int,
    overlap: int,
) -> list[str]:
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap)

        while next_start < len(text) and not text[next_start].isspace():
            next_start += 1

        while next_start < len(text) and text[next_start].isspace():
            next_start += 1

        start = next_start

    if len(chunks) > 1 and len(chunks[-1]) < size * 0.25:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
        chunks.pop()

    return chunks


def _split_faq(
    text: str,
    size: int,
    overlap: int,
) -> list[str] | None:
    lines = text.splitlines()

    question_indices = [
        index
        for index, line in enumerate(lines)
        if QUESTION_PATTERN.match(line.strip())
    ]

    if len(question_indices) < 2:
        return None

    chunks = []

    for position, start in enumerate(question_indices):
        if position + 1 < len(question_indices):
            end = question_indices[position + 1]
        else:
            end = len(lines)

        question_answer = "\n".join(
            line.strip() for line in lines[start:end] if line.strip()
        ).strip()

        if question_answer:
            chunks.extend(_split_long_text(question_answer, size, overlap))

    return chunks


def chunk_text(
    text: str,
    size: int = 500,
    overlap: int = 50,
) -> list[str]:
    if size <= 0 or overlap < 0:
        raise ValueError("Size must be positive and overlap cannot be negative.")

    if overlap >= size:
        raise ValueError("Overlap must be smaller than size.")

    text = text.strip()

    if not text:
        return []

    faq_chunks = _split_faq(text, size, overlap)

    if faq_chunks is not None:
        return faq_chunks

    sections = SECTION_PATTERN.split(text)

    if len(sections) == 1:
        return _split_long_text(text, size, overlap)

    chunks = []

    for section in sections:
        section = section.strip()

        if section:
            chunks.extend(_split_long_text(section, size, overlap))

    return chunks
