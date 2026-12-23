import json
import time
import sys
from pathlib import Path

# Allow imports from the main NotesRAG directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage import load_or_create_index
from retriever import HybridRetriever


DATASET_PATH = Path(__file__).parent / "dataset.json"

K = 4


def normalize(text):
    return " ".join(text.lower().split())


def evaluate(retriever, dataset, mode):

    total_hits = 0
    total_precision = 0
    total_rr = 0
    total_latency = 0

    print(f"\nEvaluating {mode.upper()}...")
    print("-" * 50)

    for item in dataset:

        question = item["question"]
        expected = normalize(item["section"])

        start = time.perf_counter()

        results = retriever.retrieve(
            question,
            k=K,
            mode=mode
        )

        latency = time.perf_counter() - start

        relevance = []

        for result in results:

            section = normalize(
                result.get("section", "")
            )

            relevance.append(
                1 if section == expected else 0
            )

        # Hit Rate
        hit = 1 if any(relevance) else 0

        # Precision@K
        precision = sum(relevance) / K

        # Reciprocal Rank
        rr = 0

        for rank, relevant in enumerate(relevance, start=1):

            if relevant:

                rr = 1 / rank
                break

        total_hits += hit
        total_precision += precision
        total_rr += rr
        total_latency += latency

        print(f"\nQuestion: {question}")
        print(f"Expected: {item['section']}")
        print(f"Retrieved: {[r.get('section') for r in results]}")
        print(f"Hit: {hit}")
        print(f"Precision: {precision:.2f}")
        print(f"Reciprocal Rank: {rr:.2f}")

    n = len(dataset)

    return {
        "mode": mode,
        "hit_rate": total_hits / n,
        "precision": total_precision / n,
        "mrr": total_rr / n,
        "latency": total_latency / n
    }


def main():

    pdf_path = input("Enter PDF filename: ").strip()

    index, chunks = load_or_create_index(pdf_path)

    retriever = HybridRetriever(index, chunks)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:

        dataset = json.load(f)

    # Check whether dataset labels exist in the document
    available_sections = {
        normalize(chunk.get("section", ""))
        for chunk in chunks
    }

    for item in dataset:

        if normalize(item["section"]) not in available_sections:

            raise ValueError(
                f"Section not found: {item['section']}. "
                "Check your dataset labels."
            )

    modes = ["dense", "bm25", "hybrid"]

    final_results = []

    for mode in modes:

        # Warm up retrieval before measuring latency
        retriever.retrieve(
            dataset[0]["question"],
            k=K,
            mode=mode
        )

        metrics = evaluate(
            retriever,
            dataset,
            mode
        )

        final_results.append(metrics)

    print("\n" + "=" * 65)
    print("FINAL EVALUATION RESULTS")
    print("=" * 65)

    print(
        f"{'Mode':<10}"
        f"{'Hit Rate':<14}"
        f"{'Precision':<14}"
        f"{'MRR':<12}"
        f"{'Latency':<12}"
    )

    for result in final_results:

        print(
            f"{result['mode']:<10}"
            f"{result['hit_rate']:<14.2%}"
            f"{result['precision']:<14.2%}"
            f"{result['mrr']:<12.4f}"
            f"{result['latency']:.4f}s"
        )


if __name__ == "__main__":
    main()