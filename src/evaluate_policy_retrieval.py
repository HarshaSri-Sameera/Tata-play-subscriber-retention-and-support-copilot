
"""Evaluate semantic retrieval against a keyword baseline."""

import csv
import re
import sys
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm
from src.build_policy_index import build_collection, retrieve

POLICY_DIR = ROOT / "data" / "policies"
EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = ROOT / "outputs" / "policy_retrieval_eval.csv"


def keyword_baseline(question):
    """Find the policy with the most shared non-stop words."""

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    ) - set(mock_llm.STOP)

    scores = {}

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):
        text = policy_file.read_text(encoding="utf-8").lower()

        policy_words = set(
            re.findall(r"[a-z]+", text)
        ) - set(mock_llm.STOP)

        scores[policy_file.name] = len(
            question_words.intersection(policy_words)
        )

    # Alphabetical ordering resolves ties consistently.
    best_source = sorted(
        scores,
        key=lambda source: (-scores[source], source),
    )[0]

    return best_source, scores[best_source]


def main():
    _, collection = build_collection()

    with EVAL_FILE.open("r", encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file))

    semantic_hits_at_3 = 0
    semantic_hits_at_1 = 0
    keyword_hits_at_1 = 0

    answerable_top1_similarities = []
    unanswerable_top1_similarities = []

    output_rows = []

    for item in questions:
        question = item["question"]
        expected_file = item["expected_file"].strip()

        results = retrieve(collection, question, k=3)

        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]

        retrieved_sources = [
            result["source"] for result in results
        ]

        keyword_source, keyword_score = keyword_baseline(question)

        if expected_file:
            semantic_hits_at_1 += top1_source == expected_file
            semantic_hits_at_3 += expected_file in retrieved_sources
            keyword_hits_at_1 += keyword_source == expected_file

            answerable_top1_similarities.append(top1_similarity)
        else:
            unanswerable_top1_similarities.append(top1_similarity)

        output_rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 6),
            "top3_sources": " | ".join(retrieved_sources),
            "semantic_hit_at_1": (
                top1_source == expected_file if expected_file else ""
            ),
            "semantic_hit_at_3": (
                expected_file in retrieved_sources if expected_file else ""
            ),
            "keyword_top1_source": keyword_source,
            "keyword_score": keyword_score,
            "keyword_hit_at_1": (
                keyword_source == expected_file if expected_file else ""
            ),
        })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=output_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("=" * 65)
    print("POLICY RETRIEVAL EVALUATION")
    print("=" * 65)

    print("Total questions:", len(questions))
    print("Answerable questions:", len(answerable_top1_similarities))
    print("Unanswerable questions:", len(unanswerable_top1_similarities))

    print("\nSemantic retrieval:")
    print("Top-1 hits:", semantic_hits_at_1, "/ 12")
    print("Top-3 hits:", semantic_hits_at_3, "/ 12")

    print("\nKeyword baseline:")
    print("Top-1 hits:", keyword_hits_at_1, "/ 12")

    print("\nAnswerable top-1 similarity:")
    print("Minimum:", round(min(answerable_top1_similarities), 4))
    print("Maximum:", round(max(answerable_top1_similarities), 4))
    print(
        "Mean:",
        round(
            sum(answerable_top1_similarities)
            / len(answerable_top1_similarities),
            4,
        ),
    )

    print("\nUnanswerable top-1 similarity:")
    for value in unanswerable_top1_similarities:
        print(round(value, 4))

    print("\nEvaluation saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
