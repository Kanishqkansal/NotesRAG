import requests
import redis

from storage import load_or_create_index, get_document_id
from retriever import HybridRetriever
from generator import generate_answer
from memory import save_message, get_history
from query_rewriter import rewrite_query
from relevance import retrieve_with_relevance_check


def main():

    pdf_path = input("Enter PDF filename: ").strip()
    session_name = input("Enter session name: ").strip()

    if not pdf_path or not session_name:
        print("PDF filename and session name are required.")
        return

    document_id = get_document_id(pdf_path)
    session_id = f"{document_id}:{session_name}"

    # Load or create FAISS index
    index, chunks = load_or_create_index(pdf_path)

    # Initialize hybrid retriever
    retriever = HybridRetriever(index, chunks)

    print("\nConversational RAG ready!")
    print("Type 'exit' to close the application.")

    while True:

        question = input("\nAsk a question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Conversation saved. Goodbye!")
            break

        if not question:
            continue

        try:

            # Retrieve conversation history from Redis
            history = get_history(session_id, limit=3)

            # Rewrite follow-up questions
            search_query = rewrite_query(
                question,
                history
            )

            print(f"\nSearch query: {search_query}")

            # Relevance filtering + hybrid retrieval
            results, similarity = retrieve_with_relevance_check(
                index,
                retriever,
                search_query,
                k=4,
                mode="hybrid"
            )

            print(f"Similarity score: {similarity:.4f}")

            if not results:

                print("Question rejected by relevance filter.")

            else:

                print("\nRetrieved chunks:")

                for rank, result in enumerate(results, start=1):

                    section = result.get("section", "General")
                    page = result.get("page", "Unknown")

                    print(
                        f"{rank}. Page {page} - {section}"
                    )

                print("\nGenerating answer...")

            # Generate answer or return fallback
            answer = generate_answer(
            question,
            results,
            history,
            search_query=search_query
        
            )

            print(f"\nAnswer:\n{answer}")

            # Save conversation in Redis
            if answer:

                save_message(
                    session_id,
                    question,
                    answer
                )

            # Display unique retrieved sources
            if results:

                print("\nRetrieved sources:")

                seen_sources = set()

                for result in results:

                    source = result.get("source", pdf_path)
                    page = result.get("page", "Unknown")
                    section = result.get("section", "General")

                    source_key = (source, page, section)

                    if source_key not in seen_sources:

                        print(
                            f"{source} - Page {page} - {section}"
                        )

                        seen_sources.add(source_key)

        except requests.exceptions.RequestException as e:

            print(f"\nOllama request failed: {e}")

        except redis.exceptions.RedisError as e:

            print(f"\nRedis error: {e}")


if __name__ == "__main__":
    main()