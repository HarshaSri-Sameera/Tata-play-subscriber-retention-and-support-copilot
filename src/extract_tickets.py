
"""Extract structured records from support tickets with validation retries."""

import json
import sys
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from typing import Literal, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_client import call_llm
from src.test_ticket_schema import TicketRecord


INPUT_FILE = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_FILE = ROOT / "outputs" / "ticket_extractions.jsonl"

MAX_ATTEMPTS = 3  # Initial attempt + 2 retries


def build_parser():
    """Create the Pydantic output parser and extraction prompt."""

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract structured information from the support ticket.\n"
            "Return a JSON object containing the required fields.\n"
            "Use null when subscriber_id is unavailable.\n"
            "The category must be one of: billing, signal, plan_change, "
            "cancellation, other.\n"
            "Urgency must be an integer from 1 to 5.\n"
            "wants_refund must be a boolean.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket_text}"),
    ])

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    return parser, prompt


def extract_one_ticket(ticket_text, parser, prompt):
    """Extract one ticket, retrying parsing or validation failures."""

    langchain_messages = prompt.format_messages(ticket_text=ticket_text)

    # Convert LangChain messages into the dictionaries expected by call_llm.
    messages = [
        {
            "role": (
                "system" if message.type == "system"
                else "assistant" if message.type == "ai"
                else "user"
            ),
            "content": message.content,
        }
        for message in langchain_messages
    ]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = call_llm(messages)

        try:
            record = parser.parse(response)
            return {
                "status": "success",
                "attempts": attempt,
                "record": record.model_dump(),
            }

        except Exception as error:
            if attempt == MAX_ATTEMPTS:
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None,
                }

            # Preserve the original ticket and append retry feedback.
            messages.append({
                "role": "assistant",
                "content": response,
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: " + str(error)
                    + "\nPlease correct the JSON and return only a valid "
                    "JSON object."
                ),
            })

    return {
        "status": "manual_review",
        "attempts": MAX_ATTEMPTS,
        "record": None,
    }

def main():
    """Process all tickets and write one JSON object per line."""

    df = pd.read_csv(INPUT_FILE)
    parser, prompt = build_parser()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = []

    # Reset the mock before the complete extraction run.
    import mock_llm
    mock_llm.reset()

    for _, row in df.iterrows():
        ticket_id = row["ticket_id"]
        ticket_text = str(row["text"])

        result = extract_one_ticket(ticket_text, parser, prompt)

        output_record = {
            "ticket_id": ticket_id,
            **result,
        }

        results.append(output_record)

        print(
            f"{ticket_id}: {result['status']} "
            f"(attempts={result['attempts']})"
        )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    first_attempt = sum(
        result["status"] == "success" and result["attempts"] == 1
        for result in results
    )

    retry_success = sum(
        result["status"] == "success" and result["attempts"] > 1
        for result in results
    )

    manual_review = sum(
        result["status"] == "manual_review"
        for result in results
    )

    print("\n" + "=" * 60)
    print("TICKET EXTRACTION SUMMARY")
    print("=" * 60)
    print("Total tickets:", len(results))
    print("Successful on first attempt:", first_attempt)
    print("Successful after retry:", retry_success)
    print("Manual review:", manual_review)
    print("Total output records:", len(results))
    print("Output saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
