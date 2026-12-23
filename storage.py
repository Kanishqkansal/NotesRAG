import hashlib
import json
import faiss
from pathlib import Path

from loader import load_pdf
from chunker import create_chunks
from vector_store import create_index

STORAGE_DIR = Path("storage")
STORAGE_DIR.mkdir(exist_ok=True)


def get_document_id(pdf_path):

    path = Path(pdf_path)

    file_data = path.read_bytes()

    config = (
    "all-MiniLM-L6-v2"
    "|chunk_size=100"
    "|overlap=20"
    "|version=2-structure-aware"
    )

    return hashlib.sha256(
        file_data + config.encode()
    ).hexdigest()


def load_or_create_index(pdf_path):

    document_id = get_document_id(pdf_path)

    index_path = STORAGE_DIR / f"{document_id}.index"
    chunks_path = STORAGE_DIR / f"{document_id}.json"

    if index_path.exists() and chunks_path.exists():

        print("Existing index found!")
        print("Loading saved FAISS index...")

        index = faiss.read_index(str(index_path))

        with open(chunks_path, "r", encoding="utf-8") as file:
            chunks = json.load(file)

        if index.ntotal == len(chunks):

            for chunk in chunks:
                chunk["source"] = str(pdf_path)

            print("Index loaded successfully!")

            return index, chunks

        print("Cache mismatch. Rebuilding index...")

    print("New or modified document detected.")
    print("Extracting PDF text...")

    pages = load_pdf(str(pdf_path))

    print("Creating chunks...")

    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No readable text found in PDF")

    print("Generating embeddings...")

    index = create_index(chunks)

    print("Saving index and metadata...")

    faiss.write_index(index, str(index_path))

    with open(chunks_path, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("Index saved successfully!")

    return index, chunks