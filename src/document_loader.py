
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Company documents directory
DOCUMENTS_DIR = BASE_DIR / "documents"


def load_documents():
    documents = []

    # Find all Markdown files
    for file_path in DOCUMENTS_DIR.glob("*.md"):

        # Read document content
        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            print(f"Skipping empty file: {file_path.name}")
            continue

        documents.append({
            "source": file_path.name,
            "text": content
        })

    return documents


if __name__ == "__main__":

    docs = load_documents()

    print("Total documents loaded:", len(docs))

    for doc in docs:
        print("\nSource:", doc["source"])
        print("Characters:", len(doc["text"]))
        print("Preview:", doc["text"][:200])
