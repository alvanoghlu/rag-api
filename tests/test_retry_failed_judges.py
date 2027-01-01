import json
from types import SimpleNamespace
from unittest.mock import patch

import eval.retry_failed_judges as retry_module


def test_retry_only_processes_failed_judges(tmp_path, monkeypatch):
    results_file = tmp_path / "generation_results.json"
    manual_file = tmp_path / "manual_faithfulness.json"
    report_file = tmp_path / "generation.md"

    results = [
        {
            "id": "AZ01",
            "status": "success",
        }
    ]

    manual_cases = [
        {
            "id": "AZ01",
            "context": "Remote work is allowed three days per week.",
            "answer": "Remote work is allowed three days per week.",
            "judge_status": "error",
            "judge_faithful": None,
            "judge_reason": "Previous API error",
            "manual_faithful": True,
            "manual_reason": "Verified manually.",
        },
        {
            "id": "AZ02",
            "context": "Internet compensation is 75 AZN.",
            "answer": "Internet compensation is 75 AZN.",
            "judge_status": "success",
            "judge_faithful": True,
            "judge_reason": "Supported.",
            "manual_faithful": False,
            "manual_reason": "Independent manual review.",
        },
    ]

    results_file.write_text(
        json.dumps(results),
        encoding="utf-8",
    )

    manual_file.write_text(
        json.dumps(manual_cases),
        encoding="utf-8",
    )

    monkeypatch.setattr(retry_module, "RESULTS_FILE", results_file)
    monkeypatch.setattr(retry_module, "MANUAL_FILE", manual_file)
    monkeypatch.setattr(retry_module, "REPORT_FILE", report_file)

    fake_judgement = SimpleNamespace(
        faithful=True,
        reason="The answer is supported by the context.",
    )

    with (
        patch(
            "eval.retry_failed_judges.judge",
            return_value=fake_judgement,
        ) as judge_mock,
        patch("eval.retry_failed_judges.write_report") as report_mock,
    ):
        retry_module.retry_failed_judges()

    judge_mock.assert_called_once_with(
        context="Remote work is allowed three days per week.",
        answer="Remote work is allowed three days per week.",
    )

    report_mock.assert_called_once()

    updated_cases = json.loads(manual_file.read_text(encoding="utf-8"))

    assert updated_cases[0]["judge_status"] == "success"
    assert updated_cases[0]["judge_faithful"] is True
    assert updated_cases[0]["manual_faithful"] is True
    assert updated_cases[0]["manual_reason"] == "Verified manually."

    assert updated_cases[1]["judge_status"] == "success"
    assert updated_cases[1]["judge_faithful"] is True
    assert updated_cases[1]["manual_faithful"] is False
    assert updated_cases[1]["manual_reason"] == "Independent manual review."


def test_retry_does_not_call_judge_when_no_failures(tmp_path, monkeypatch):
    results_file = tmp_path / "generation_results.json"
    manual_file = tmp_path / "manual_faithfulness.json"
    report_file = tmp_path / "generation.md"

    results_file.write_text("[]", encoding="utf-8")

    manual_file.write_text(
        json.dumps(
            [
                {
                    "id": "AZ01",
                    "judge_status": "success",
                    "judge_faithful": True,
                    "manual_faithful": None,
                    "manual_reason": "",
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(retry_module, "RESULTS_FILE", results_file)
    monkeypatch.setattr(retry_module, "MANUAL_FILE", manual_file)
    monkeypatch.setattr(retry_module, "REPORT_FILE", report_file)

    with (
        patch("eval.retry_failed_judges.judge") as judge_mock,
        patch("eval.retry_failed_judges.write_report") as report_mock,
    ):
        retry_module.retry_failed_judges()

    judge_mock.assert_not_called()
    report_mock.assert_not_called()


def test_retry_preserves_failed_status_when_judge_fails(
    tmp_path,
    monkeypatch,
):
    results_file = tmp_path / "generation_results.json"
    manual_file = tmp_path / "manual_faithfulness.json"
    report_file = tmp_path / "generation.md"

    results_file.write_text("[]", encoding="utf-8")

    manual_file.write_text(
        json.dumps(
            [
                {
                    "id": "AZ01",
                    "context": "Relevant context.",
                    "answer": "An answer.",
                    "judge_status": "error",
                    "judge_faithful": None,
                    "judge_reason": "Old error",
                    "manual_faithful": True,
                    "manual_reason": "Manual verification.",
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(retry_module, "RESULTS_FILE", results_file)
    monkeypatch.setattr(retry_module, "MANUAL_FILE", manual_file)
    monkeypatch.setattr(retry_module, "REPORT_FILE", report_file)

    with (
        patch(
            "eval.retry_failed_judges.judge",
            side_effect=RuntimeError("Still rate limited"),
        ),
        patch("eval.retry_failed_judges.write_report"),
    ):
        retry_module.retry_failed_judges()

    updated_cases = json.loads(manual_file.read_text(encoding="utf-8"))

    assert updated_cases[0]["judge_status"] == "error"
    assert updated_cases[0]["judge_faithful"] is None
    assert "Still rate limited" in updated_cases[0]["judge_reason"]
    assert updated_cases[0]["manual_faithful"] is True
    assert updated_cases[0]["manual_reason"] == "Manual verification."


def test_retry_rejects_missing_evaluation_file(tmp_path, monkeypatch):
    results_file = tmp_path / "generation_results.json"
    manual_file = tmp_path / "manual_faithfulness.json"

    monkeypatch.setattr(retry_module, "RESULTS_FILE", results_file)
    monkeypatch.setattr(retry_module, "MANUAL_FILE", manual_file)

    try:
        retry_module.retry_failed_judges()
    except FileNotFoundError as error:
        assert "generation_results.json" in str(error)
    else:
        raise AssertionError("Expected FileNotFoundError.")
