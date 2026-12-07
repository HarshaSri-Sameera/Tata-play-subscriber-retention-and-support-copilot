
"""Evaluate grounded and ungrounded policy answers using ChromaDB."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm

from src.build_policy_index import build_collection, retrieve
from src.llm_client import call_llm


EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = ROOT / "outputs" / "rag_eval.csv"

SIMILARITY_THRESHOLD = 0.31885

FALLBACK = "I don't have enough information to answer that."


def answer_grounded(question, collection):
    """Answer only when retrieval similarity passes the threshold."""

    results = retrieve(collection, question, k=3)

    top1_similarity = results[0]["similarity"]
    sources = [item["source"] for item in results]

    if top1_similarity < SIMILARITY_THRESHOLD:
        return FALLBACK, results, sources

    context_parts = []

    for item in results:
        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    system_message = (
        "POLICY ASSISTANT. Answer subscriber questions using only "
        "the supplied policy context. Do not use outside knowledge. "
        "If the answer is not supported by the context, say exactly: "
        + FALLBACK
    )

    user_message = (
        "CONTEXT:\n"
        + context
        + "\nQUESTION:\n"
        + question
    )

    response = call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ])

    return response.strip(), results, sources


def answer_ungrounded(question):
    """Test the policy prompt without retrieval context or threshold."""

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question.",
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    return call_llm(messages).strip()


def main():
    _, collection = build_collection()

    with EVAL_FILE.open("r", encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file))

    output_rows = []

    grounded_correct = 0
    grounded_fallback_correct = 0
    ungrounded_fallback_count = 0

    print("=" * 65)
    print("TATA PLAY POLICY RAG EVALUATION")
    print("=" * 65)

    print("Similarity threshold:", SIMILARITY_THRESHOLD)
    print("Total questions:", len(questions))

    for item in questions:
        question = item["question"]
        expected_file = item["expected_file"].strip()
        expected_fact = item["expected_fact"].strip()

        grounded_answer, results, sources = answer_grounded(
            question, collection
        )

        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]

        ungrounded_answer = answer_ungrounded(question)

        hit_at_3 = (
            expected_file in sources if expected_file else ""
        )

        if expected_file:
            # Check whether the expected policy fact appears in the
            # grounded answer. The mock may paraphrase the wording.
            fact_found = (
                expected_fact.lower() in grounded_answer.lower()
            )

            grounded_correct += fact_found
        else:
            fallback_correct = grounded_answer == FALLBACK
            grounded_fallback_correct += fallback_correct

        if ungrounded_answer == FALLBACK:
            ungrounded_fallback_count += 1

        output_rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 6),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
        })

        print("\nQuestion:", question)
        print("Top-1 source:", top1_source)
        print("Top-1 similarity:", round(top1_similarity, 4))
        print("Grounded answer:", grounded_answer)
        print("Ungrounded answer:", ungrounded_answer)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=output_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n" + "=" * 65)
    print("RAG EVALUATION SUMMARY")
    print("=" * 65)

    print("Total evaluated:", len(output_rows))
    print("Answerable questions:", sum(
        bool(row["expected_file"]) for row in output_rows
    ))
    print("Grounded expected facts found:", grounded_correct, "/ 12")
    print(
        "Correct unanswerable fallbacks:",
        grounded_fallback_correct,
        "/ 4",
    )
    print(
        "Ungrounded responses that returned fallback:",
        ungrounded_fallback_count,
        "/ 16",
    )

    print("\nOutput saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
