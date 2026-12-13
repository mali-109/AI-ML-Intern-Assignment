
from pathlib import Path
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chunking import load_documents, create_chunks


class KeywordRetriever:

    def __init__(self):

        documents = load_documents()
        self.chunks = create_chunks(documents)

        self.texts = [
            chunk["text"] for chunk in self.chunks
        ]

        # Convert document text into TF-IDF vectors
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.document_vectors = self.vectorizer.fit_transform(
            self.texts
        )

    def search(self, question, top_k=3):

        # Convert question into a TF-IDF vector
        question_vector = self.vectorizer.transform([question])

        # Calculate similarity between question and documents
        scores = cosine_similarity(
            question_vector,
            self.document_vectors
        ).flatten()

        # Sort results from highest to lowest score
        ranked_indices = np.argsort(scores)[::-1]

        results = []

        for index in ranked_indices[:top_k]:

            results.append({
                "source": self.chunks[index]["source"],
                "chunk_id": self.chunks[index]["chunk_id"],
                "text": self.chunks[index]["text"],
                "score": float(scores[index])
            })

        return results
