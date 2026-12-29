import json
import sys
import time
from collections import Counter
from pathlib import Path

from google.genai.errors import APIError

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from language import detect_language
from rag import answer

QUESTIONS_PATH = ROOT_DIR / "notes" / "multilingual_questions.json"
RESULTS_PATH = ROOT_DIR / "notes" / "multilingual_answer_language.json"

MAX_ATTEMPTS = 3
RETRY_BASE_DELAY = 2
REQUEST_DELAY = 3

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def answer_with_retry(question: str) -> dict:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return answer(question, user_id=1)

        except APIError as exc:
            status_code = getattr(exc, "code", None)

            if status_code not in RETRYABLE_STATUS_CODES or attempt == MAX_ATTEMPTS:
                raise

            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))

            print(
                f"Temporary API error ({status_code}). "
                f"Retrying in {delay} seconds "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS})..."
            )

            time.sleep(delay)

    raise RuntimeError("Maximum retry attempts exceeded.")


def evaluate_question(item: dict) -> dict:
    question = item["question"]
    expected_language = item["question_language"]

    try:
        result = answer_with_retry(question)

    except (APIError, RuntimeError, ValueError, OSError) as exc:
        return {
            "question": question,
            "expected_language": expected_language,
            "detected_language": None,
            "correct_language": False,
            "az_to_tr_error": False,
            "answer": None,
            "sources": [],
            "error": str(exc),
            "error_type": type(exc).__name__,
        }

    generated_answer = result["answer"]
    detected_language = detect_language(generated_answer)

    return {
        "question": question,
        "expected_language": expected_language,
        "detected_language": detected_language,
        "correct_language": detected_language == expected_language,
        "az_to_tr_error": (expected_language == "AZ" and detected_language == "TR"),
        "answer": generated_answer,
        "sources": result["sources"],
        "error": None,
        "error_type": None,
    }


def main() -> None:
    questions = load_questions()
    results = []

    print("=" * 80)
    print("MULTILINGUAL ANSWER LANGUAGE EVALUATION")
    print(f"Maximum attempts per question: {MAX_ATTEMPTS}")
    print(f"Delay between questions: {REQUEST_DELAY} seconds")
    print("=" * 80)

    for index, item in enumerate(questions, start=1):
        print(f"\n[{index}/{len(questions)}] {item['question']}")

        result = evaluate_question(item)
        results.append(result)

        if result["error"]:
            print(f"FAILED: {result['error_type']}")
            print(f"Details: {result['error']}")
        else:
            print(f"Expected language:  {result['expected_language']}")
            print(f"Detected language:  {result['detected_language']}")
            print(f"Correct language:   {result['correct_language']}")
            print(f"Answer: {result['answer']}")

        if index < len(questions):
            print(f"\nWaiting {REQUEST_DELAY} seconds before next question...")
            time.sleep(REQUEST_DELAY)

    successful_results = [item for item in results if item["error"] is None]

    wrong_language = [
        item for item in successful_results if not item["correct_language"]
    ]

    az_to_tr_errors = [item for item in successful_results if item["az_to_tr_error"]]

    failed_requests = [item for item in results if item["error"] is not None]

    language_counts = Counter(item["detected_language"] for item in successful_results)

    summary = {
        "total_questions": len(questions),
        "successful_requests": len(successful_results),
        "failed_requests": len(failed_requests),
        "wrong_language_count": len(wrong_language),
        "az_to_tr_error_count": len(az_to_tr_errors),
        "detected_language_counts": dict(language_counts),
        "results": results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total questions:        {len(questions)}")
    print(f"Successful requests:    {len(successful_results)}")
    print(f"Failed requests:        {len(failed_requests)}")
    print(f"Wrong-language answers: {len(wrong_language)}")
    print(f"AZ -> TR errors:        {len(az_to_tr_errors)}")
    print(f"Detected languages:     {dict(language_counts)}")
    print(f"\nDetailed results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
