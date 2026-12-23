import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage import load_or_create_index
from embedder import generate_embeddings


DATASET_PATH = (
    Path(__file__).parent / "generation_dataset.json"
)


def main():

    pdf_path = input("Enter PDF filename: ").strip()

    index, chunks = load_or_create_index(pdf_path)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:

        dataset = json.load(f)

    answerable_scores = []
    unanswerable_scores = []

    print("\nSIMILARITY SCORE ANALYSIS")
    print("=" * 60)

    for item in dataset:

        question = item["question"]

        embedding = generate_embeddings([question])

        scores, indices = index.search(embedding, 1)

        score = float(scores[0][0])
        chunk_id = int(indices[0][0])

        print(f"\nQuestion: {question}")
        print(f"Answerable: {item['answerable']}")
        print(f"Top similarity: {score:.4f}")

        if chunk_id >= 0:

            print(
                f"Top section: "
                f"{chunks[chunk_id].get('section')}"
            )

        if item["answerable"]:

            answerable_scores.append(score)

        else:

            unanswerable_scores.append(score)

    min_valid = min(answerable_scores)
    max_invalid = max(unanswerable_scores)

    print("\n" + "=" * 60)
    print("THRESHOLD ANALYSIS")
    print("=" * 60)

    print(f"Lowest answerable score: {min_valid:.4f}")
    print(f"Highest unanswerable score: {max_invalid:.4f}")

    if min_valid > max_invalid:

        threshold = (min_valid + max_invalid) / 2

        print(f"Candidate threshold: {threshold:.4f}")

    else:

        print("Answerable and unanswerable scores overlap.")
        print("A single threshold cannot separate all cases.")


if __name__ == "__main__":
    main()