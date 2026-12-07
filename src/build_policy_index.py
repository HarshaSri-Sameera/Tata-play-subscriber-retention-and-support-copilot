
"""Build an in-memory ChromaDB index from Tata Play policy chunks."""

import json
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_FILE = ROOT / "outputs" / "policy_chunks.json"

COLLECTION_NAME = "tataplay_policies"


def build_collection():
    """Create a cosine-distance collection and embed policy chunks."""

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    client = chromadb.Client()

    # Remove an existing collection so every run starts cleanly.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
            }
            for chunk in chunks
        ],
    )

    return client, collection


def retrieve(collection, query, k=3):
    """Retrieve the most similar policy chunks."""

    results = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
    )

    retrieved = []

    for index in range(len(results["ids"][0])):
        distance = results["distances"][0][index]

        retrieved.append({
            "id": results["ids"][0][index],
            "source": results["metadatas"][0][index]["source"],
            "chunk_index": results["metadatas"][0][index]["chunk_index"],
            "text": results["documents"][0][index],
            "distance": distance,
            "similarity": 1 - distance,
        })

    return retrieved


def main():
    client, collection = build_collection()

    print("=" * 65)
    print("TATA PLAY POLICY VECTOR DATABASE")
    print("=" * 65)

    print("Collection:", collection.name)
    print("Document count:", collection.count())
    print("Embedding function:", collection.configuration["embedding_function"])
    print("Distance metric:", collection.metadata["hnsw:space"])

    test_query = (
        "My top-up money was deducted but the recharge did not go through. "
        "When will I get it back?"
    )

    print("\nTest query:", test_query)

    results = retrieve(collection, test_query, k=3)

    print("\nTop 3 retrieved policy chunks:")

    for rank, item in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Source:", item["source"])
        print("Chunk index:", item["chunk_index"])
        print("Cosine distance:", round(item["distance"], 4))
        print("Similarity:", round(item["similarity"], 4))
        print("Text preview:", item["text"][:180])

    print("\nPolicy index built successfully.")


if __name__ == "__main__":
    main()
