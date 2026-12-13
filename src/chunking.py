
from document_loader import load_documents


def split_into_chunks(text, chunk_size=200, overlap=40):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunks.append(chunk_text)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def create_chunks(documents):

    all_chunks = []

    for document in documents:

        text = document["text"]

        source = document["source"]

        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "source": source,
                "chunk_id": index,
                "text": chunk
            })

    return all_chunks


if __name__ == "__main__":

    documents = load_documents()

    chunks = create_chunks(documents)

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))

    for chunk in chunks[:5]:

        print("\nSource:", chunk["source"])
        print("Chunk ID:", chunk["chunk_id"])
        print("Text:", chunk["text"][:250])
