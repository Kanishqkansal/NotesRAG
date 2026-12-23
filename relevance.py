from embedder import generate_embeddings


RELEVANCE_THRESHOLD = 0.2555


def check_relevance(index, question, threshold=RELEVANCE_THRESHOLD):

    if index.ntotal == 0:
        return False, 0.0

    embedding = generate_embeddings([question])

    scores, indices = index.search(embedding, 1)

    similarity = float(scores[0][0])

    is_relevant = similarity >= threshold

    return is_relevant, similarity


def retrieve_with_relevance_check(
    index,
    retriever,
    question,
    k=4,
    mode="hybrid"
):

    is_relevant, similarity = check_relevance(
        index,
        question
    )

    if not is_relevant:
        return [], similarity

    results = retriever.retrieve(
        question,
        k=k,
        mode=mode
    )

    return results, similarity