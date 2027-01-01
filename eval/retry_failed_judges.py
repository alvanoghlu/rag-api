import json

from eval.generation_evaluation import (
    MANUAL_FILE,
    REPORT_FILE,
    RESULTS_FILE,
    write_json,
    write_report,
)
from eval.judge import judge


def load_json_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required evaluation file not found: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def retry_failed_judges() -> None:
    results = load_json_file(RESULTS_FILE)
    manual_cases = load_json_file(MANUAL_FILE)

    if not isinstance(results, list) or not isinstance(manual_cases, list):
        raise TypeError("Evaluation JSON files must contain lists.")

    failed_cases = [
        case for case in manual_cases if case.get("judge_status") == "error"
    ]

    if not failed_cases:
        print("No failed Judge evaluations found.")
        return

    print(f"Found {len(failed_cases)} failed Judge evaluations.")

    updated_count = 0

    for index, case in enumerate(failed_cases, start=1):
        case_id = case.get("id", "unknown")

        print(f"[{index}/{len(failed_cases)}] Retrying Judge {case_id}...")

        context = case.get("context") or ""
        answer = case.get("answer") or ""

        if not context.strip() or not answer.strip():
            case["judge_status"] = "empty_input"
            case["judge_faithful"] = None
            case["judge_reason"] = (
                "Judge retry skipped because context or answer is empty."
            )
            print(f"  SKIPPED: {case_id}")
            continue

        try:
            judgement = judge(
                context=context,
                answer=answer,
            )

            case["judge_status"] = "success"
            case["judge_faithful"] = judgement.faithful
            case["judge_reason"] = judgement.reason

            updated_count += 1

            print(f"  SUCCESS: {case_id} (faithful={judgement.faithful})")

        except Exception as error:  # noqa: BLE001
            case["judge_status"] = "error"
            case["judge_faithful"] = None
            case["judge_reason"] = f"{type(error).__name__}: {error}"

            print(f"  ERROR: {case_id}: {case['judge_reason']}")

    write_json(MANUAL_FILE, manual_cases)
    write_report(results, manual_cases)

    remaining = sum(case.get("judge_status") == "error" for case in manual_cases)

    successful = sum(case.get("judge_status") == "success" for case in manual_cases)

    print("\nJudge retry completed.")
    print(f"Successful Judge evaluations: {successful}")
    print(f"Successful retries in this run: {updated_count}")
    print(f"Remaining failed Judge evaluations: {remaining}")
    print(f"Manual review: {MANUAL_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    retry_failed_judges()
