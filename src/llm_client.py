import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm

MOCK_URL = mock_llm.URL
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

# Number of 429 responses successfully recovered from in this process.
RATE_LIMIT_RECOVERIES = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to the configured endpoint and return generated text.

    The default mode uses the supplied offline mock. Set LLM_MODE=live and
    OPENROUTER_API_KEY in the environment to use the live OpenRouter endpoint.
    Only HTTP 429 responses are retried, with exponential backoff.
    """
    global RATE_LIMIT_RECOVERIES

    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_MODE=live requires OPENROUTER_API_KEY in the environment."
            )
        url = LIVE_URL
    elif mode == "mock":
        # The mock accepts any non-empty bearer token; this is not a real key.
        api_key = "offline-mock-token"
        url = MOCK_URL
    else:
        raise ValueError("LLM_MODE must be either 'mock' or 'live'.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if mode == "live":
        import requests

        post = requests.post
    else:
        post = mock_llm.post

    for retry_number in range(MAX_RETRIES + 1):
        response = post(url, headers=headers, json=payload)

        if response.status_code == 200:
            body = response.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                warnings.warn(
                    "The model response was truncated because max_tokens "
                    "was reached (finish_reason='length').",
                    RuntimeWarning,
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number == MAX_RETRIES:
                raise RuntimeError(
                    "Chat API remained rate-limited after "
                    f"{MAX_RETRIES} retries."
                )

            RATE_LIMIT_RECOVERIES += 1
            delay = BASE_DELAY * (2 ** retry_number)
            time.sleep(delay)
            continue

        # Other HTTP errors are not retried.
        response_text = getattr(response, "text", "")
        raise RuntimeError(
            f"Chat API request failed with HTTP {response.status_code}: "
            f"{response_text}"
        )

    raise RuntimeError("Chat API request failed unexpectedly.")
