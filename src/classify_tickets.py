
"""Compare weak, zero-shot, and few-shot prompts for ticket classification."""

import sys
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm
import llm_client
from llm_client import call_llm


DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"

TICKET_FILE = DATA_DIR / "tickets.csv"
EXAMPLE_FILE = DATA_DIR / "few_shot_examples.csv"
OUTPUT_FILE = OUTPUT_DIR / "ticket_classification.csv"

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
}


def load_data():
    """Load tickets and examples, excluding unreadable ticket rows."""
    tickets = pd.read_csv(TICKET_FILE)
    examples = pd.read_csv(EXAMPLE_FILE)

    tickets = tickets[
        tickets["text"].notna()
        & tickets["text"].astype(str).str.strip().ne("...")
    ].copy()

    tickets["text"] = tickets["text"].astype(str).str.strip()
    examples["text"] = examples["text"].astype(str).str.strip()

    return tickets, examples


def call_prompt(prompt_value):
    """Convert LangChain messages into API messages and call the LLM."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append(
            {
                "role": role_mapping[message.type],
                "content": message.content,
            }
        )

    return call_llm(messages, temperature=0.0, max_tokens=100)


def build_prompts(examples):
    """Build weak, strong zero-shot, and few-shot classification prompts."""

    weak_system = (
        "TICKET CLASSIFIER. "
        "Classify the ticket."
    )

    strong_system = """
TICKET CLASSIFIER

You are a Tata Play customer support ticket classification assistant.

Your task is to classify the customer's ticket into exactly one of
the following four categories:

- billing
- signal
- plan_change
- cancellation

Choose the single category that best represents the customer's
main reason for contacting support.

Do not create new categories.
Respond with only the label, with no explanation or additional text.
""".strip()

    example_lines = []

    for _, row in examples.iterrows():
        example_lines.append(
            f"Ticket: {row['text']}\nLabel: {row['label']}"
        )

    few_shot_system = (
        strong_system
        + "\n\nHere are 13 labelled examples:\n\n"
        + "\n\n".join(example_lines)
    )

    weak_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", weak_system),
            ("human", "{ticket}"),
        ]
    )

    zero_shot_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", strong_system),
            ("human", "{ticket}"),
        ]
    )

    few_shot_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", few_shot_system),
            ("human", "{ticket}"),
        ]
    )

    return {
        "weak": weak_prompt,
        "zero_shot": zero_shot_prompt,
        "few_shot": few_shot_prompt,
    }


def classify_tickets(tickets, prompt):
    """Classify every ticket using one prompt and report recovered rate limits."""
    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    chain = prompt | call_prompt | StrOutputParser()

    predictions = []

    for _, row in tickets.iterrows():
        prediction = chain.invoke({"ticket": row["text"]})
        predictions.append(prediction.strip().lower())

    recovered = llm_client.RATE_LIMIT_RECOVERIES

    return predictions, recovered


def evaluate_predictions(true_labels, predictions):
    """Calculate valid-label count, correct predictions, and accuracy."""
    valid_count = sum(
        prediction in VALID_LABELS
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual and prediction in VALID_LABELS
        for actual, prediction in zip(true_labels, predictions)
    )

    accuracy = correct_count / len(true_labels) * 100

    return valid_count, correct_count, accuracy


def main():
    """Run all three prompt experiments and save classification results."""
    tickets, examples = load_data()

    print("=" * 65)
    print("TATA PLAY TICKET CLASSIFICATION")
    print("=" * 65)

    print(f"Total tickets: {len(tickets) + 4}")
    print(f"Readable tickets: {len(tickets)}")
    print(f"Few-shot examples: {len(examples)}")

    prompts = build_prompts(examples)

    results = tickets[
        ["ticket_id", "true_category"]
    ].copy()

    true_labels = tickets["true_category"].tolist()

    summary = {}

    for strategy, prompt in prompts.items():
        print(f"\nRunning {strategy.upper()} classification...")

        predictions, recovered = classify_tickets(
            tickets,
            prompt,
        )

        results[strategy] = predictions

        valid, correct, accuracy = evaluate_predictions(
            true_labels,
            predictions,
        )

        summary[strategy] = {
            "valid": valid,
            "correct": correct,
            "accuracy": accuracy,
            "rate_limits_recovered": recovered,
        }

        print(f"Valid labels: {valid}/{len(tickets)}")
        print(f"Correct predictions: {correct}/{len(tickets)}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Rate limits recovered: {recovered}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("PROMPT COMPARISON")
    print("=" * 65)

    for strategy, metrics in summary.items():
        print(
            f"{strategy:12s} | "
            f"Valid: {metrics['valid']:3d}/146 | "
            f"Correct: {metrics['correct']:3d}/146 | "
            f"Accuracy: {metrics['accuracy']:6.2f}% | "
            f"429 recovered: {metrics['rate_limits_recovered']}"
        )

    print(f"\nSaved results to: {OUTPUT_FILE}")

    few_shot_wrong = results[
        results["few_shot"] != results["true_category"]
    ]

    print("\n" + "=" * 65)
    print("FEW-SHOT CLASSIFICATION ERRORS")
    print("=" * 65)

    if few_shot_wrong.empty:
        print("No few-shot classification errors.")
    else:
        error_details = few_shot_wrong.merge(
            tickets[["ticket_id", "text"]],
            on="ticket_id",
            how="left",
        )

        for _, row in error_details.iterrows():
            print(f"\nTicket ID: {row['ticket_id']}")
            print(f"Ticket: {row['text']}")
            print(f"True category: {row['true_category']}")
            print(f"Predicted category: {row['few_shot']}")


if __name__ == "__main__":
    main()
