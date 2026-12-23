import re
from rank_bm25 import BM25Okapi


STOP_WORDS = {
    "a", "an", "the", "is", "are", "me",
    "give", "one", "of", "to", "in",
    "some", "and", "or", "for", "please"
}


def tokenize(text):

    tokens = re.findall(r"\b\w+\b", text.lower())

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


class BM25Store:

    def __init__(self, chunks):

        self.chunks = chunks

        self.corpus = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.token_sets = [
            set(tokens) for tokens in self.corpus
        ]

        self.bm25 = (
            BM25Okapi(self.corpus)
            if any(self.corpus)
            else None
        )

        print("BM25 index created!")

    def search(self, question, k=10):

        query_tokens = tokenize(question)

        if not query_tokens or self.bm25 is None:
            return []

        scores = self.bm25.get_scores(query_tokens)

        query_terms = set(query_tokens)

        candidates = [
            i for i, terms in enumerate(self.token_sets)
            if query_terms.intersection(terms)
        ]

        ranked_indices = sorted(
            candidates,
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        return [
            (i, float(scores[i]))
            for i in ranked_indices
        ]