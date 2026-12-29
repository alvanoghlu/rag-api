import json
import time
from pathlib import Path

from rag import answer

QUESTIONS = [
    {
        "question": "How many hours is the standard working day?",
        "answerable": True,
    },
    {
        "question": "How many paid annual leave days do full-time employees receive?",
        "answerable": True,
    },
    {
        "question": "How many days per week can employees work remotely?",
        "answerable": True,
    },
    {
        "question": "When are salaries normally paid?",
        "answerable": True,
    },
    {
        "question": "How can an employee reset their company password?",
        "answerable": True,
    },
    {
        "question": "How do employees submit a support request?",
        "answerable": True,
    },
    {
        "question": "Which profile fields can only be changed by People Operations?",
        "answerable": True,
    },
    {
        "question": "What is the company's annual revenue?",
        "answerable": False,
    },
    {
        "question": "Who is the company's CEO?",
        "answerable": False,
    },
    {
        "question": "How many employees work at Northstar Company?",
        "answerable": False,
    },
]

OUTPUT_PATH = Path(__file__).parent / "eval" / "results_generation.json"


def is_abstention(answer_text: str) -> bool:
    return answer_text.strip().casefold() == "i don't know."


def run_evaluation():
    results = []

    for index, item in enumerate(QUESTIONS, start=1):
        question = item["question"]
        expected_answerable = item["answerable"]

        print("\n" + "=" * 80)
        print(f"QUESTION {index}: {question}")
        print("=" * 80)

        start_time = time.perf_counter()

        try:
            rag_result = answer(question, k=5, user_id=1)
            latency = time.perf_counter() - start_time

            generated_answer = rag_result["answer"]
            sources = rag_result["sources"]
            abstained = is_abstention(generated_answer)

            evaluation_result = {
                "question": question,
                "expected_answerable": expected_answerable,
                "answer": generated_answer,
                "abstained": abstained,
                "abstention_correct": (abstained == (not expected_answerable)),
                "latency_seconds": round(latency, 2),
                "sources": sources,
                "error": None,
            }

            print(f"\nAnswer:\n{generated_answer}")

            print("\nSources:")
            if sources:
                for source in sources:
                    print(f"- {source['source']}, page {source['page']}")
            else:
                print("No sources.")

            print(f"\nExpected answerable: {expected_answerable}")
            print(f"Model abstained: {abstained}")
            print(f"Latency: {latency:.2f} seconds")

        except Exception as error:  # noqa: BLE001
            latency = time.perf_counter() - start_time

            evaluation_result = {
                "question": question,
                "expected_answerable": expected_answerable,
                "answer": None,
                "abstained": None,
                "abstention_correct": False,
                "latency_seconds": round(latency, 2),
                "sources": [],
                "error": str(error),
            }

            print(f"\nERROR: {error}")

        results.append(evaluation_result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    successful_results = [item for item in results if item["error"] is None]

    unanswerable_results = [
        item for item in successful_results if not item["expected_answerable"]
    ]

    correct_abstentions = sum(
        item["abstention_correct"] for item in unanswerable_results
    )

    average_latency = (
        sum(item["latency_seconds"] for item in successful_results)
        / len(successful_results)
        if successful_results
        else 0
    )

    print("\n" + "=" * 80)
    print("GENERATION EVALUATION SUMMARY")
    print("=" * 80)

    print(f"Total questions: {len(QUESTIONS)}")
    print(f"Successful evaluations: {len(successful_results)}")
    print(f"Failed evaluations: {len(QUESTIONS) - len(successful_results)}")
    print(f"Unanswerable questions: {len(unanswerable_results)}")
    print(f"Correct abstentions: {correct_abstentions}/{len(unanswerable_results)}")
    print(f"Average latency: {average_latency:.2f} seconds")
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_evaluation()
