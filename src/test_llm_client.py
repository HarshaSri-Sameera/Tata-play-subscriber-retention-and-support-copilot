import sys
from pathlib import Path

# Add project root to Python's module search path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm
import llm_client
from llm_client import call_llm


def make_payload(messages, max_tokens=300):
    """Build a minimal payload for direct mock API demonstrations."""
    return {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }


def demonstrate_http_errors():
    """Show that missing authorization returns 401 and a wrong URL returns 404."""
    messages = [{"role": "user", "content": "Hello"}]
    payload = make_payload(messages)

    mock_llm.reset()
    response_401 = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json=payload,
    )
    print(f"Missing Authorization status: {response_401.status_code}")

    mock_llm.reset()
    response_404 = mock_llm.post(
        "https://openrouter.ai/wrong-endpoint",
        headers={
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json",
        },
        json=payload,
    )
    print(f"Wrong URL status: {response_404.status_code}")


def demonstrate_length_finish_reason():
    """Show that a three-token response is marked as length-truncated."""
    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json",
        },
        json=make_payload(
            [{"role": "user", "content": "Explain the Tata Play service in detail."}],
            max_tokens=3,
        ),
    )

    body = response.json()
    print(f"HTTP status: {response.status_code}")
    print(f"finish_reason: {body['choices'][0]['finish_reason']}")
    print(f"Returned text: {body['choices'][0]['message']['content']}")


def demonstrate_no_memory():
    """Show that context is available only when earlier turns are sent again."""
    mock_llm.reset()

    alone = call_llm([
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"Without earlier context: {alone}")

    mock_llm.reset()

    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"With earlier context: {with_history}")


def demonstrate_rate_limit_recovery():
    """Make 30 logical calls and count 429 responses and total mock post calls."""
    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    original_post = mock_llm.post
    counters = {"post_calls": 0, "rate_limited": 0}

    def counted_post(url, headers=None, json=None):
        """Count each actual mock post call and each HTTP 429 response."""
        response = original_post(url, headers=headers, json=json)
        counters["post_calls"] += 1

        if response.status_code == 429:
            counters["rate_limited"] += 1

        return response

    mock_llm.post = counted_post

    try:
        for number in range(30):
            call_llm([
                {"role": "user", "content": f"Simple test request {number + 1}"},
            ])
    finally:
        mock_llm.post = original_post

    print(f"Logical requests completed: 30")
    print(f"Rate-limited responses recovered: {counters['rate_limited']}")
    print(f"Client recovery counter: {llm_client.RATE_LIMIT_RECOVERIES}")
    print(f"Total calls to mock_llm.post: {counters['post_calls']}")


if __name__ == "__main__":
    print("=" * 70)
    print("LLM CLIENT BEHAVIOUR DEMONSTRATIONS")
    print("=" * 70)

    print("\nA. HTTP ERROR HANDLING")
    demonstrate_http_errors()

    print("\nB. MAX TOKEN FINISH REASON")
    demonstrate_length_finish_reason()

    print("\nC. MODEL MEMORY")
    demonstrate_no_memory()

    print("\nD. RATE LIMIT RECOVERY")
    demonstrate_rate_limit_recovery()
