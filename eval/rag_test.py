import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

API_URL = "http://localhost:8000/ask"
OUTPUT_FILE = Path("eval/rag_test.json")

TEST_CASES = [
    {
        "id": 1,
        "question": "What are the standard working hours according to the Northstar Company Policy?",
        "expected_source": "company_policy.pdf",
    },
    {
        "id": 2,
        "question": "How many paid annual leave days do full-time employees receive under the Northstar Company Policy?",
        "expected_source": "company_policy.pdf",
    },
    {
        "id": 3,
        "question": "What should employees do if a company device is lost?",
        "expected_source": "company_policy.pdf",
    },
    {
        "id": 4,
        "question": "How can an employee find a document in the Northstar internal portal?",
        "expected_source": "user_guide.pdf",
    },
    {
        "id": 5,
        "question": "How does an employee submit a support request through the portal?",
        "expected_source": "user_guide.pdf",
    },
    {
        "id": 6,
        "question": "Which profile fields can only be changed by People Operations?",
        "expected_source": "user_guide.pdf",
    },
    {
        "id": 7,
        "question": "What steps should an employee follow to reset a company password?",
        "expected_source": "faq.pdf",
    },
    {
        "id": 8,
        "question": "Who should employees contact about payroll errors?",
        "expected_source": "faq.pdf",
    },
    {
        "id": 9,
        "question": "When is salary normally paid if the scheduled payday falls on a public holiday?",
        "expected_source": "faq.pdf",
    },
    {
        "id": 10,
        "question": "How often must system owners review privileged access?",
        "expected_source": "security_policy.pdf",
    },
    {
        "id": 11,
        "question": "What should an employee do after receiving an unexpected multi-factor authentication prompt?",
        "expected_source": "security_policy.pdf",
    },
    {
        "id": 12,
        "question": "How should employees report suspicious phishing messages?",
        "expected_source": "security_policy.pdf",
    },
    {
        "id": 13,
        "question": "What should an employee do when they cannot work because of illness?",
        "expected_source": "employee_handbook.pdf",
    },
    {
        "id": 14,
        "question": "How many business days does an employee have to report a suspected payslip error?",
        "expected_source": "employee_handbook.pdf",
    },
    {
        "id": 15,
        "question": "What approval is required before an employee works remotely from another country?",
        "expected_source": "employee_handbook.pdf",
    },
]


def ask_question(question: str) -> dict:
    payload = json.dumps({"question": question, "user_id": 1}).encode("utf-8")

    request = Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    results = []

    print(f"Running {len(TEST_CASES)} RAG evaluation questions...")
    print("=" * 80)

    for test_case in TEST_CASES:
        question_id = test_case["id"]
        question = test_case["question"]

        print(f"\n[{question_id}/{len(TEST_CASES)}] {question}")

        result = {
            **test_case,
            "answer": None,
            "sources": [],
            "status": "pending",
            "error": None,
        }

        try:
            response = ask_question(question)

            result["answer"] = response.get("answer")
            result["sources"] = response.get("sources", [])
            result["status"] = "success"

            source_names = [source.get("source") for source in result["sources"]]

            print(f"Answer: {result['answer']}")
            print(f"Sources: {source_names}")

        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            result["status"] = "error"
            result["error"] = str(exc)
            print(f"ERROR: {exc}")

        results.append(result)

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        time.sleep(1)

    successful = sum(result["status"] == "success" for result in results)

    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print(f"Total questions: {len(results)}")
    print(f"Successful API calls: {successful}")
    print(f"Failed API calls: {len(results) - successful}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
