import os
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

REQUEST_TIMEOUT_MS = 10_000
MAX_ATTEMPTS = 3
INITIAL_RETRY_DELAY_SECONDS = 2.0
MAX_RETRY_DELAY_SECONDS = 30.0

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _get_status_code(error: Exception) -> int | None:
    """Extract an HTTP status code from a Gemini API exception."""
    code = getattr(error, "code", None)

    if code is None:
        code = getattr(error, "status_code", None)

    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _get_retry_delay(
    error: Exception,
    attempt: int,
) -> float:
    """Use the server-provided retry delay when available."""
    error_text = str(error)

    match = re.search(
        r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s",
        error_text,
        flags=re.IGNORECASE,
    )

    if match:
        delay = float(match.group(1))
    else:
        delay = INITIAL_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))

    return min(delay, MAX_RETRY_DELAY_SECONDS)


def ask_gemini(system_prompt: str, user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=1,
                http_status_codes=list(RETRYABLE_STATUS_CODES),
            ),
        ),
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=1024,
                    response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                ),
            )

            if not response.text or not response.text.strip():
                raise RuntimeError("Gemini returned an empty response.")

            return response.text.strip()

        except Exception as error:
            status_code = _get_status_code(error)

            is_retryable = status_code in RETRYABLE_STATUS_CODES

            if not is_retryable or attempt == MAX_ATTEMPTS:
                raise

            delay = _get_retry_delay(error, attempt)

            print(
                f"Gemini request failed with HTTP {status_code}. "
                f"Retrying in {delay:.1f}s "
                f"({attempt}/{MAX_ATTEMPTS - 1})..."
            )

            time.sleep(delay)

    raise RuntimeError("Gemini request failed after all retry attempts.")
