
"""Split Tata Play policy documents into overlapping text chunks."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_FILE = ROOT / "outputs" / "policy_chunks.json"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks with a fixed overlap."""

    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be non-negative and smaller than size.")

    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        if start + size >= len(text):
            break

        start += size - overlap

    return chunks


def load_policy_chunks():
    """Load all policy files and attach source metadata."""

    all_chunks = []

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):
        text = policy_file.read_text(encoding="utf-8")
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{policy_file.stem}_{index}",
                "source": policy_file.name,
                "chunk_index": index,
                "text": chunk,
            })

    return all_chunks


def main():
    chunks = load_policy_chunks()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 60)
    print("POLICY DOCUMENT CHUNKING")
    print("=" * 60)

    print("Policy files:", len(list(POLICY_DIR.glob("*.txt"))))
    print("Chunk size:", CHUNK_SIZE)
    print("Chunk overlap:", CHUNK_OVERLAP)
    print("Total chunks:", len(chunks))

    print("\nChunks by policy:")
    for source in sorted({item["source"] for item in chunks}):
        count = sum(item["source"] == source for item in chunks)
        print(f"{source}: {count}")

    print("\nOutput saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
