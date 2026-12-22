def chunk_text(
    text: str,
    size: int = 500,
    overlap: int = 50,
) -> list[str]:

    if overlap >= size:
        raise ValueError("Overlap must be smaller than size.")

    if size <= 0 or overlap < 0:
        raise ValueError("Size must be positive and overlap cannot be negative.")

    chunks = []

    start = 0

    while start < len(text):
        end = start + size

        chunk = text[start:end]

        chunks.append(chunk)

        start += size - overlap

    return chunks
