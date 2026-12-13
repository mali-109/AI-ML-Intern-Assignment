
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[1]
VECTOR_DB_DIR = BASE_DIR / "vector_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class DocumentRetriever:

    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)

        print("Loading stored embeddings...")
        self.embeddings = np.load(
            VECTOR_DB_DIR / "embeddings.npy"
        )

        with open(
            VECTOR_DB_DIR / "metadata.json",
            "r",
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

    def search(self, question, top_k=3):

        # Convert the question into an embedding
        question_embedding = self.model.encode(
            question,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Calculate cosine similarity
        similarities = np.dot(
            self.embeddings,
            question_embedding
        )

        # Get indexes of highest similarity scores
        ranked_indices = np.argsort(similarities)[::-1]

        results = []

        for index in ranked_indices[:top_k]:
            results.append({
                "source": self.metadata[index]["source"],
                "chunk_id": self.metadata[index]["chunk_id"],
                "text": self.metadata[index]["text"],
                "score": float(similarities[index])
            })

        return results


if __name__ == "__main__":

    retriever = DocumentRetriever()

    question = "How many casual leaves can employees take?"

    results = retriever.search(question)

    print("\nQuestion:", question)
    print("\nRetrieved documents:")

    for result in results:
        print("\nSource:", result["source"])
        print("Similarity:", round(result["score"], 4))
        print("Text:", result["text"])
