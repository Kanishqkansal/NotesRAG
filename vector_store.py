import faiss
from embedder import generate_embeddings

def create_index(chunks):
    texts = [chunk["text"] for chunk in chunks]

    vectors = generate_embeddings(texts)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index