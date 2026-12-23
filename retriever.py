from embedder import generate_embeddings
from bm25_store import BM25Store


def reciprocal_rank_fusion(dense_results,
                           sparse_results,
                           rank_constant=60):

    fused_scores = {}

    for results in [dense_results, sparse_results]:

        for rank, (idx, score) in enumerate(results, start=1):

            fused_scores[idx] = (
                fused_scores.get(idx, 0)
                + 1 / (rank_constant + rank)
            )

    return sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )


class HybridRetriever:

    def __init__(self, index, chunks):

        self.index = index
        self.chunks = chunks

        if index.ntotal != len(chunks):
            raise ValueError("Index and chunk count mismatch")

        self.bm25 = BM25Store(chunks)

    def dense_search(self, question, k=10):

        query_vector = generate_embeddings([question])

        scores, indices = self.index.search(
            query_vector,
            min(k, len(self.chunks))
        )

        return [
            (int(idx), float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        ]

    def retrieve(self, question, k=4, mode="hybrid"):

        dense_results = self.dense_search(question, k=10)

        sparse_results = self.bm25.search(question, k=10)

        if mode == "dense":
            ranked = dense_results

        elif mode == "bm25":
            ranked = sparse_results

        elif mode == "hybrid":
            ranked = reciprocal_rank_fusion(
                dense_results,
                sparse_results
            )

        else:
            raise ValueError("Invalid retrieval mode")

        dense_scores = dict(dense_results)
        sparse_scores = dict(sparse_results)

        results = []

        for idx, score in ranked[:k]:

            result = self.chunks[idx].copy()

            result["score"] = float(score)
            result["dense_score"] = dense_scores.get(idx)
            result["bm25_score"] = sparse_scores.get(idx)
            result["chunk_id"] = idx

            results.append(result)

        return results