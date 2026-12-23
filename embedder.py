from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

def generate_embeddings(texts):
    return model.encode(
        texts,
        normalize_embeddings=True
    ).astype("float32")