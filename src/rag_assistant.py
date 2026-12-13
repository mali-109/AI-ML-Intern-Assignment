
import requests

from retriever import DocumentRetriever


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b"


class RAGAssistant:

    def __init__(self):
        print("Initializing RAG Assistant...")
        self.retriever = DocumentRetriever()
        print("RAG Assistant is ready!")

    def ask(self, question):

        # Step 1: Retrieve relevant documents
        print("\nSearching company documents...")

        results = self.retriever.search(
            question,
            top_k=3
        )

        # Step 2: Build context from retrieved documents
        context = ""

        for result in results:
            context += (
                f"\nSource: {result['source']}\n"
                f"Content: {result['text']}\n"
            )

        # Step 3: Create the prompt
        prompt = f"""
You are a company knowledge assistant.

Answer the user's question using ONLY the company
document context provided below.

Rules:
1. Do not invent company policies or facts.
2. If the context does not contain the answer,
   clearly say that the information is not available.
3. If multiple policy versions are provided, prefer
   the policy that explicitly states it is currently
   effective for the relevant date.
4. Mention the source filename in your answer.
5. Give a clear and concise answer.

COMPANY DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

        # Step 4: Send prompt to Ollama
        print("Generating answer using Qwen 2.5 7B...")

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )

            response.raise_for_status()

            answer = response.json()["response"]

            return answer, results

        except requests.exceptions.ConnectionError:
            return (
                "Could not connect to Ollama. "
                "Please make sure Ollama is running.",
                results
            )

        except requests.exceptions.Timeout:
            return (
                "The model took too long to respond. "
                "Please try again.",
                results
            )

        except requests.exceptions.RequestException as error:
            return f"Ollama API error: {error}", results


if __name__ == "__main__":

    assistant = RAGAssistant()

    print("\n===================================")
    print("       COMPANY RAG ASSISTANT")
    print("===================================")

    while True:

        question = input("\nAsk your question (type exit to stop): ")

        if question.strip().lower() in ["exit", "quit"]:
            print("Thank you for using the assistant!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        answer, sources = assistant.ask(question)

        print("\n========== ANSWER ==========")
        print(answer)

        print("\n========== SOURCES ==========")

        for source in sources:
            print(
                f"- {source['source']} "
                f"(similarity: {source['score']:.4f})"
            )
