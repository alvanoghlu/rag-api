from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "multilingual"
API_URL = "http://localhost:8000/ingest"


def main() -> None:
    pdf_files = sorted(PDF_DIR.glob("multilingual_*.pdf"))

    if len(pdf_files) != 6:
        raise RuntimeError(
            f"Expected 6 multilingual PDF files, found {len(pdf_files)}. "
            "Run scripts/create_multilingual_dataset.py first."
        )

    with httpx.Client(timeout=120.0) as client:
        for pdf_path in pdf_files:
            with pdf_path.open("rb") as pdf_file:
                response = client.post(
                    API_URL,
                    data={"user_id": "1", "access_level": "private"},
                    files={
                        "file": (
                            pdf_path.name,
                            pdf_file,
                            "application/pdf",
                        )
                    },
                )

            response.raise_for_status()
            result = response.json()

            print(
                f"Uploaded: {result['filename']} | "
                f"document_id={result['document_id']} | "
                f"chunks={result['chunks_created']}"
            )

            if result["chunks_created"] < 2:
                raise RuntimeError(
                    f"{pdf_path.name} produced fewer than 2 chunks. "
                    "Check PDF extraction and chunking."
                )

    print("\nAll 6 multilingual documents were ingested successfully.")


if __name__ == "__main__":
    main()
