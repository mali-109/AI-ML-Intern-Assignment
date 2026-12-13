
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import load_documents, create_chunks


# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Create vector_db folder if it does not exist
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# Load the embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def generate_embeddings():
    print("Loading documents...")

    documents = load_documents()
    chunks = create_chunks(documents)

    if not chunks:
        print("No text chunks found.")
        return

    print("Total chunks:", len(chunks))

    print("\nLoading embedding model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    # Extract text from every chunk
    texts = [chunk["text"] for chunk in chunks]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Save chunk information
    metadata = [
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"]
        }
        for chunk in chunks
    ]

    # Save vectors
    np.save(
        VECTOR_DB_DIR / "embeddings.npy",
        embeddings
    )

    # Save corresponding metadata
    with open(VECTOR_DB_DIR / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\nEmbedding generation completed!")
    print("Embedding shape:", embeddings.shape)
    print("Saved embeddings:", VECTOR_DB_DIR / "embeddings.npy")
    print("Saved metadata:", VECTOR_DB_DIR / "metadata.json")


if __name__ == "__main__":
    generate_embeddings()
