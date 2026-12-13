
import time

from retriever import DocumentRetriever
from keyword_retriever import KeywordRetriever


# Test questions and their expected relevant documents
TEST_QUESTIONS = [
    {
        "question": "How can I reset my password?",
        "expected_source": "it_helpdesk_guide.md"
    },
    {
        "question": "How many casual leave days are available under the policy effective from January 2026?",
        "expected_source": "leave_policy_2026.md"
    },
    {
        "question": "What is the hotel reimbursement limit in metro cities?",
        "expected_source": "travel_expense_policy.md"
    },
    {
        "question": "What is DeskTrack?",
        "expected_source": "product_faq.md"
    },
    {
        "question": "Which supplier should we use for stationery orders?",
        "expected_source": "vendor_notice.md"
    }
]


def evaluate_method(name, search_function):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    hits = 0
    total_time = 0

    for test in TEST_QUESTIONS:

        question = test["question"]
        expected = test["expected_source"]

        start_time = time.perf_counter()

        results = search_function(question, top_k=3)

        elapsed = time.perf_counter() - start_time
        total_time += elapsed

        retrieved_sources = [
            result["source"] for result in results
        ]

        # Check whether the expected source appears in top 3
        hit = expected in retrieved_sources

        if hit:
            hits += 1

        print("\nQuestion:", question)
        print("Expected source:", expected)
        print("Retrieved sources:", retrieved_sources)
        print("Correct source in top 3:", hit)
        print("Search time:", round(elapsed, 4), "seconds")

    hit_rate = (hits / len(TEST_QUESTIONS)) * 100
    average_time = total_time / len(TEST_QUESTIONS)

    print("\nResults for", name)
    print("Top-3 hit rate:", round(hit_rate, 2), "%")
    print("Average search time:", round(average_time, 4), "seconds")

    return {
        "method": name,
        "hits": hits,
        "hit_rate": hit_rate,
        "average_time": average_time
    }


if __name__ == "__main__":

    print("Initializing retrieval systems...")

    embedding_retriever = DocumentRetriever()
    keyword_retriever = KeywordRetriever()

    # Run keyword retrieval evaluation
    keyword_results = evaluate_method(
        "KEYWORD SEARCH (TF-IDF)",
        keyword_retriever.search
    )

    # Run embedding retrieval evaluation
    embedding_results = evaluate_method(
        "EMBEDDING SEARCH",
        embedding_retriever.search
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print("\nMethod                 Hit Rate       Average Time")

    for result in [keyword_results, embedding_results]:

        print(
            f"{result['method']:<23}"
            f"{result['hit_rate']:<15.2f}"
            f"{result['average_time']:.4f} seconds"
        )