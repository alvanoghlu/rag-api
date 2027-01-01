from unittest.mock import MagicMock, call, patch

import pytest

import llm


def test_gemini_client_uses_timeout_and_single_sdk_attempt(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '{"answer": "Test"}'
    mock_client.models.generate_content.return_value = mock_response

    with patch("llm.genai.Client", return_value=mock_client) as client_factory:
        result = llm.ask_gemini("System prompt", "User prompt")

    assert result == '{"answer": "Test"}'

    options = client_factory.call_args.kwargs["http_options"]
    assert options.timeout == 10_000
    assert options.retry_options.attempts == 1


def test_gemini_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with (
        patch("llm.genai.Client") as client_factory,
        pytest.raises(RuntimeError, match="GEMINI_API_KEY is missing"),
    ):
        llm.ask_gemini("System prompt", "User prompt")

    client_factory.assert_not_called()


def test_gemini_rejects_empty_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = " "
    mock_client.models.generate_content.return_value = mock_response

    with (
        patch("llm.genai.Client", return_value=mock_client),
        pytest.raises(RuntimeError, match="empty response"),
    ):
        llm.ask_gemini("System prompt", "User prompt")


def test_gemini_retries_rate_limit_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '{"answer": "Recovered"}'

    rate_limit_error = Exception("429 RESOURCE_EXHAUSTED retryDelay: '21s'")
    rate_limit_error.code = 429

    mock_client.models.generate_content.side_effect = [
        rate_limit_error,
        mock_response,
    ]

    with (
        patch("llm.genai.Client", return_value=mock_client),
        patch("llm.time.sleep") as sleep_mock,
    ):
        result = llm.ask_gemini("System prompt", "User prompt")

    assert result == '{"answer": "Recovered"}'
    assert mock_client.models.generate_content.call_count == 2
    sleep_mock.assert_called_once_with(21.0)


def test_gemini_uses_exponential_backoff_without_retry_delay(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '{"answer": "Recovered"}'

    first_error = Exception("Temporary server error")
    first_error.code = 503

    mock_client.models.generate_content.side_effect = [
        first_error,
        mock_response,
    ]

    with (
        patch("llm.genai.Client", return_value=mock_client),
        patch("llm.time.sleep") as sleep_mock,
    ):
        result = llm.ask_gemini("System prompt", "User prompt")

    assert result == '{"answer": "Recovered"}'
    sleep_mock.assert_called_once_with(2.0)


def test_gemini_does_not_retry_non_retryable_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    mock_client = MagicMock()
    invalid_request_error = Exception("Invalid request")
    invalid_request_error.code = 400
    mock_client.models.generate_content.side_effect = invalid_request_error

    with (
        patch("llm.genai.Client", return_value=mock_client),
        patch("llm.time.sleep") as sleep_mock,
        pytest.raises(Exception, match="Invalid request"),
    ):
        llm.ask_gemini("System prompt", "User prompt")

    assert mock_client.models.generate_content.call_count == 1
    sleep_mock.assert_not_called()


def test_gemini_stops_after_max_attempts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    mock_client = MagicMock()
    rate_limit_error = Exception("Rate limited")
    rate_limit_error.code = 429
    mock_client.models.generate_content.side_effect = rate_limit_error

    with (
        patch("llm.genai.Client", return_value=mock_client),
        patch("llm.time.sleep") as sleep_mock,
        pytest.raises(Exception, match="Rate limited"),
    ):
        llm.ask_gemini("System prompt", "User prompt")

    assert mock_client.models.generate_content.call_count == llm.MAX_ATTEMPTS
    assert sleep_mock.call_args_list == [call(2.0), call(4.0)]


def test_retry_delay_is_capped():
    error = Exception("retryDelay: '60s'")
    delay = llm._get_retry_delay(error, attempt=1)

    assert delay == llm.MAX_RETRY_DELAY_SECONDS
