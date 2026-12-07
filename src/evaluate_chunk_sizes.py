
"""Compare policy retrieval using 400/60 and 200/30 chunks."""

import csv
import sys
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunk_policies import chunk_text

POLICY_DIR = ROOT / "data" / "policies"
EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"


def load_chunks(size, overlap):
    """Chunk all policy files using the supplied configuration."""

    chunks = []

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):
        text = policy_file.read_text(encoding="utf-8")

        for index, chunk in enumerate(
            chunk_text(text, size=size, overlap=overlap)
        ):
            chunks.append({
                "id": f"{policy_file.stem}_{index}",
                "source": policy_file.name,
                "text": chunk,
            })

    return chunks


def evaluate_configuration(size, overlap, questions):
    """Build a temporary Chroma collection and evaluate retrieval."""

    chunks = load_chunks(size, overlap)

    client = chromadb.Client()
    collection_name = f"policy_chunks_{size}_{overlap}"

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[item["id"] for item in chunks],
        documents=[item["text"] for item in chunks],
        metadatas=[
            {"source": item["source"]}
            for item in chunks
        ],
    )

    hits = 0
    missing = []

    for item in questions:
        expected_file = item["expected_file"].strip()
        expected_fact = item["expected_fact"].strip()

        if not expected_file:
            continue

        result = collection.query(
            query_texts=[item["question"]],
            n_results=3,
        )

        retrieved_texts = result["documents"][0]
        retrieved_sources = result["metadatas"][0]

        # Check whether the expected fact appears in any of
        # the three retrieved chunks from the expected policy.
        fact_found = any(
            expected_file == metadata["source"]
            and expected_fact.lower() in text.lower()
            for text, metadata in zip(
                retrieved_texts, retrieved_sources
            )
        )

        if fact_found:
            hits += 1
        else:
            missing.append(item["question"])

    return {
        "size": size,
        "overlap": overlap,
        "chunk_count": len(chunks),
        "hits": hits,
        "missing": missing,
    }


def main():
    with EVAL_FILE.open("r", encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file))

    answerable = [
        item for item in questions
        if item["expected_file"].strip()
    ]

    baseline = evaluate_configuration(400, 60, questions)
    smaller = evaluate_configuration(200, 30, questions)

    print("=" * 65)
    print("CHUNK SIZE COMPARISON")
    print("=" * 65)

    for result in [baseline, smaller]:
        print(
            f"\nChunk size: {result['size']}, "
            f"overlap: {result['overlap']}"
        )
        print("Total chunks:", result["chunk_count"])
        print(
            "Expected facts found in top 3:",
            result["hits"],
            "/",
            len(answerable),
        )

        if result["missing"]:
            print("Questions with missing facts:")
            for question in result["missing"]:
                print("-", question)

    print("\nComparison complete.")


if __name__ == "__main__":
    main()
