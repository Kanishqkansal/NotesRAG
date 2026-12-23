import json
import time
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage import load_or_create_index
from retriever import HybridRetriever
from generator import generate_answer
from relevance import retrieve_with_relevance_check


DATASET_PATH = Path(__file__).parent / "validation_dataset.json"

RESULTS_PATH = Path(__file__).parent / "validation_results.json"


def get_score(metric):

    while True:

        score = input(f"{metric} (0, 0.5, 1): ").strip()

        if score in ["0", "0.5", "1"]:
            return float(score)

        print("Enter a valid score.")


def main():

    pdf_path = input("Enter PDF filename: ").strip()

    index, chunks = load_or_create_index(pdf_path)

    retriever = HybridRetriever(index, chunks)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:

        dataset = json.load(f)

    evaluation_results = []

    for i, item in enumerate(dataset, start=1):

        question = item["question"]
        expected = item["expected"]

        print("\n" + "=" * 60)
        print(f"Question {i}/{len(dataset)}")
        print("=" * 60)

        print(f"\nQuestion: {question}")

        start = time.perf_counter()

        results, similarity = retrieve_with_relevance_check(
            index,
            retriever,
            question,
            k=4,
            mode="hybrid"
        )

        print(f"\nSimilarity score: {similarity:.4f}")

        if not results:
            print("Question rejected by relevance filter.")

        answer = generate_answer(
            question,
            results,
            []
        )

        latency = time.perf_counter() - start

        print("\nExpected answer:")
        print(expected)

        print("\nGenerated answer:")
        print(answer)

        print("\nRetrieved context:")

        for result in results:

            print(
                f"\nPage {result['page']} - "
                f"{result.get('section', 'General')}"
            )

            print(result["text"])

        print(f"\nLatency: {latency:.2f} seconds")

        correctness = get_score("Correctness")
        faithfulness = get_score("Faithfulness")

        evaluation_results.append({
            "question": question,
            "expected": expected,
            "generated": answer,
            "answerable": item["answerable"],
            "correctness": correctness,
            "faithfulness": faithfulness,
            "latency": latency
        })

        # Save progress after every question
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:

            json.dump(
                evaluation_results,
                f,
                indent=4,
                ensure_ascii=False
            )

    n = len(evaluation_results)

    correctness = sum(
        r["correctness"] for r in evaluation_results
    ) / n

    faithfulness = sum(
        r["faithfulness"] for r in evaluation_results
    ) / n

    avg_latency = sum(
        r["latency"] for r in evaluation_results
    ) / n

    unanswerable = [
        r for r in evaluation_results
        if not r["answerable"]
    ]

    refusal_accuracy = (
        sum(
            r["correctness"] == 1
            for r in unanswerable
        ) / len(unanswerable)
        if unanswerable else 0
    )

    print("\n" + "=" * 50)
    print("FINAL GENERATION EVALUATION")
    print("=" * 50)

    print(f"Total questions: {n}")
    print(f"Correctness: {correctness:.2%}")
    print(f"Faithfulness: {faithfulness:.2%}")
    print(f"Refusal accuracy: {refusal_accuracy:.2%}")
    print(f"Average latency: {avg_latency:.2f}s")

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()