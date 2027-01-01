import json

import pytest

from eval.judge import (
    Judgement,
    build_judge_prompt,
    judge,
)


def test_judgement_validates_correct_response():
    result = Judgement(
        faithful=True,
        reason="Every claim is supported by the context.",
    )

    assert result.faithful is True
    assert result.reason


def test_build_judge_prompt_contains_context_and_answer():
    prompt = build_judge_prompt(
        context="Employees receive 20 days of annual leave.",
        answer="Employees receive 20 days of annual leave.",
    )

    assert "<context>" in prompt
    assert "<answer>" in prompt
    assert "20 days of annual leave" in prompt


def test_build_judge_prompt_escapes_xml_characters():
    prompt = build_judge_prompt(
        context="A < B & C",
        answer="A < B & C",
    )

    assert "A &lt; B &amp; C" in prompt


def test_judge_accepts_valid_response():
    def fake_judge(system_prompt, user_prompt):
        assert "every factual claim" in system_prompt
        assert "<context>" in user_prompt

        return json.dumps(
            {
                "faithful": True,
                "reason": "The answer is supported by the context.",
            }
        )

    result = judge(
        context="Annual leave is 20 days.",
        answer="Annual leave is 20 days.",
        llm_call=fake_judge,
    )

    assert result.faithful is True


def test_judge_detects_unsupported_claim():
    def fake_judge(system_prompt, user_prompt):
        return json.dumps(
            {
                "faithful": False,
                "reason": "The manager notification requirement is unsupported.",
            }
        )

    result = judge(
        context="Employees must update emergency contacts within 48 hours.",
        answer=(
            "Employees must update emergency contacts within 48 hours "
            "and notify their manager."
        ),
        llm_call=fake_judge,
    )

    assert result.faithful is False


def test_judge_retries_invalid_response():
    calls = {"count": 0}

    def fake_judge(system_prompt, user_prompt):
        calls["count"] += 1

        if calls["count"] == 1:
            return "This is not valid JSON."

        return json.dumps(
            {
                "faithful": True,
                "reason": "All claims are supported.",
            }
        )

    result = judge(
        context="Employees receive 20 days of annual leave.",
        answer="Employees receive 20 days of annual leave.",
        llm_call=fake_judge,
    )

    assert calls["count"] == 2
    assert result.faithful is True


def test_judge_raises_error_after_retry_limit():
    calls = {"count": 0}

    def fake_judge(system_prompt, user_prompt):
        calls["count"] += 1
        return "Invalid JSON"

    with pytest.raises(ValueError, match="after 2 attempts"):
        judge(
            context="Annual leave is 20 days.",
            answer="Annual leave is 20 days.",
            llm_call=fake_judge,
        )

    assert calls["count"] == 2


def test_judge_rejects_empty_context():
    with pytest.raises(ValueError, match="Context cannot be empty"):
        judge(
            context=" ",
            answer="Annual leave is 20 days.",
            llm_call=lambda *args: "{}",
        )


def test_judge_rejects_empty_answer():
    with pytest.raises(ValueError, match="Answer cannot be empty"):
        judge(
            context="Annual leave is 20 days.",
            answer=" ",
            llm_call=lambda *args: "{}",
        )


def test_judge_rejects_invalid_max_attempts():
    with pytest.raises(ValueError, match="max_attempts must be at least 1"):
        judge(
            context="Annual leave is 20 days.",
            answer="Annual leave is 20 days.",
            llm_call=lambda *args: "{}",
            max_attempts=0,
        )
