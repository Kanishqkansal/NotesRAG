# NotesRAG

A local conversational Retrieval-Augmented Generation (RAG)
system that allows users to interact with PDF documents using
natural language.

NotesRAG combines semantic search, keyword retrieval,
persistent conversational memory and relevance filtering
to generate document-grounded answers using a locally hosted LLM.

## Features

- PDF text extraction using PyMuPDF
- Structure-aware document chunking
- Semantic search using FAISS
- Keyword retrieval using BM25
- Hybrid retrieval using Reciprocal Rank Fusion
- Persistent vector index storage
- Redis-backed conversational memory
- Context-aware query rewriting
- Semantic relevance filtering
- Duplicate answer detection and retry
- Retrieved source references
- Interactive Streamlit interface
- Custom retrieval and generation evaluation pipeline
- Local LLM inference using Ollama

## Architecture

```mermaid
flowchart TD
    A[PDF Upload] --> B[Text Extraction]
    B --> C[Structure-Aware Chunking]
    C --> D[MiniLM Embeddings]
    D --> E[FAISS Index]
    C --> F[BM25 Index]

    G[User Question] --> H[Query Rewriting]
    I[Redis Memory] --> H
    H --> J[Relevance Filter]

    J -->|Accepted| K[Hybrid Retrieval]
    J -->|Rejected| L[Fallback Response]

    E --> K
    F --> K
    K --> M[Qwen 2.5 1.5B]
    M --> N[Duplicate Detection and Retry]
    N --> O[Generated Answer]
    O --> I
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| PyMuPDF | PDF extraction |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Semantic vector search |
| BM25 | Keyword retrieval |
| Redis | Persistent conversation memory |
| Ollama | Local LLM inference |
| Qwen 2.5 1.5B | Answer generation |
| Streamlit | User interface |
| Docker | Redis container management |

## Project Structure

```text
NotesRAG/
├── evaluation/
│   ├── dataset.json
│   ├── evaluate.py
│   ├── generation_dataset.json
│   ├── evaluate_generation.py
│   ├── validation_dataset.json
│   └── check_similarity.py
├── app.py
├── main.py
├── loader.py
├── chunker.py
├── embedder.py
├── vector_store.py
├── bm25_store.py
├── storage.py
├── retriever.py
├── relevance.py
├── query_rewriter.py
├── generator.py
├── memory.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python
- Ollama
- Redis Server or Docker Desktop

### 1. Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Download the LLM

```powershell
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running.

### 4. Start Redis

If the Redis container has not been created:

```powershell
docker run -d --name notes-redis -p 127.0.0.1:6379:6379 -v notes-redis-data:/data redis:7 redis-server --appendonly yes
```

For an existing container:

```powershell
docker start notes-redis
```

### 5. Run NotesRAG

```powershell
python -m streamlit run app.py
```

Alternatively, use the command-line interface:

```powershell
python main.py
```

## Retrieval Evaluation

Retrieval methods were evaluated using an initial dataset
of 10 questions from a resume action verbs document.

| Method | Hit Rate@4 | Precision@4 | MRR@4 |
|---|---:|---:|---:|
| FAISS | 100% | 25% | 0.9333 |
| BM25 | 60% | 15% | 0.5500 |
| Hybrid | 100% | 25% | 0.9250 |

Relevance was measured at the document-section level.

## Generation Evaluation

| Version | Correctness | Faithfulness | Refusal Accuracy |
|---|---:|---:|---:|
| Baseline | 75% | 68.75% | 0% |
| Strict prompting | 37.5% | 37.5% | 50% |
| Optimized pipeline | 100% | 100% | 100% |
| Unseen-question validation | 93.75% | 100% | 100% |

The generation benchmark used eight manually evaluated
questions. The optimized pipeline combines simplified
prompting and semantic relevance filtering.

Additional testing on a 30-page Compiler Design document
achieved 83.33% correctness across 12 questions.

These results represent small experimental benchmarks,
not universal model accuracy.

## Relevance Filtering

NotesRAG uses cosine similarity to reject low-relevance
questions before invoking the LLM.

The initial experimental threshold of 0.2555 was selected
using observed similarity scores on a calibration dataset.

This reduces unnecessary generation but does not guarantee
that an accepted question is answerable.

## Known Limitations

- Scanned and handwritten PDFs may produce unreliable text
  extraction.
- Spelling mistakes can affect retrieval performance.
- Small language models may produce unsupported answers.
- Conversational memory has a limited context window.
- Duplicate detection primarily catches exact repetitions.
- The similarity threshold requires broader validation.
- Historical source references are not persisted in Redis.

## Future Improvements

- OCR support
- Spell correction
- Multiple-document retrieval
- Cross-encoder reranking
- Automated answer verification
- Larger evaluation datasets
- FastAPI integration
- Cloud deployment

## Author

Kanishq Kansal

Built as a practical AI engineering project to explore
retrieval-augmented generation, conversational memory,
hybrid search and evaluation-driven optimization.