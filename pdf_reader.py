import json
import logging
from pathlib import Path

from pypdf import PdfReader

from chunking import chunk_text

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)

PDF_DIR = Path("data/pdfs")
OUTPUT_FILE = Path("data/chunks.json")


def process_pdfs():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found.")
        return

    all_chunks = []

    for pdf_file in pdf_files:
        logger.info("Processing: %s", pdf_file.name)

        reader = PdfReader(pdf_file)

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()

            if not text or not text.strip():
                logger.warning(
                    "Empty page: %s, page %s",
                    pdf_file.name,
                    page_number,
                )
                continue

            chunks = chunk_text(text)

            for chunk in chunks:
                all_chunks.append(
                    {
                        "text": chunk,
                        "source": pdf_file.name,
                        "page": page_number,
                    }
                )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info("Total chunks created: %s", len(all_chunks))
    logger.info("Saved to: %s", OUTPUT_FILE)


if __name__ == "__main__":
    process_pdfs()
