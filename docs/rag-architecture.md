# Local File RAG Architecture & Design Decisions

This document summarizes the architecture, key design decisions, and planned improvements for local document Retrieval-Augmented Generation (RAG) in the Personal Research Agent.

## Pipeline Overview

### Ingestion (`tools/files.py`, `app.py`)
1. **Upload & Validation (`app.py`)**: Accepts `.txt`, `.md`, `.pdf`, and `.docx` files (up to 20 files per batch, 50 MB each) and validates that extractable text exists before indexing.
2. **Parsing & Chunking (`tools/files.py`)**: Extracts text using `pypdf` (PDF), `python-docx` (DOCX), and UTF-8 reading (TXT/MD), then chunks content via `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`), tagging each chunk with `metadata={"source": file_path.name}`.
3. **Incremental Vector Sync (`get_vector_store`)**: Compares files on disk (`data/documents/`) against `source` metadata stored in the persistent ChromaDB collection (`data/chroma/`). Removed files are selectively deleted and only newly added files are embedded.
4. **Atomic Rate-Limited Embedding (`RateLimitedEmbeddings`)**: Wraps `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")` with per-minute batch pacing (`EMBED_BATCH_SIZE = 90`, `62s` window) and `429` retry handling. All batches for a document finish embedding in memory before ChromaDB writes, preventing partial document writes on failure.

### Retrieval & Grounding (`tools/files.py`, `agents/main_agent.py`, `graphs/main_graph.py`)
1. **Prompt Guardrails (`agents/main_agent.py`)**: Prohibits casual chit-chat and ungrounded answers from pre-trained memory; directs arithmetic to `calculator` and all factual/conceptual queries to `research()`.
2. **Semantic Retrieval (`search_files`)**: Queries ChromaDB with `similarity_search_with_score(topic, k=3)` and filters out chunks with cosine distance `> 0.85`. Returns formatted `SOURCE` + `CONTENT` blocks or `NO_RESULTS:` when no relevant evidence exists.
3. **Graph Short-Circuit (`graphs/main_graph.py`)**: When retrieval returns `RESEARCH_FAILED:`, `should_continue_after_tools` terminates directly at `END` so the main agent cannot fabricate a fallback answer.

## Key Engineering Decisions

- **ChromaDB + Gemini Embeddings**: Uses `models/gemini-embedding-001` (3072 dimensions) for high semantic accuracy on technical and mathematical material while keeping local container memory lightweight, backed by ChromaDB persistent local storage (`chroma.sqlite3` + HNSW segments).
- **Asymmetric Retrieval Defaults**: Leaves `task_type` unset on `GoogleGenerativeAIEmbeddings` so `langchain-google-genai` automatically applies `RETRIEVAL_DOCUMENT` during ingestion and `RETRIEVAL_QUERY` during search.
- **Incremental Sync over Full Rebuilds**: Avoids wiping existing embeddings on upload/delete, preserving API quota and eliminating index loss when a single upload hits a rate limit.
- **Atomic In-Memory Batching**: Eliminates half-indexed documents if an embedding batch fails mid-file, removing fragile post-write cleanup logic.

## Current Trade-Offs & Planned Enhancements

The current implementation is a clean **Baseline (Level 1) RAG** focused on targeted factual queries:
- Retrieval fetches `k=3` chunks globally across local files without chapter/page metadata or hybrid keyword search (BM25), so broad whole-chapter summary queries only see top matching snippets.
- Future milestones (Roadmap Steps 3–4) will introduce **query planning/decomposition**, **structural metadata filtering**, **hybrid search with cross-encoder re-ranking**, and **evidence/citation verification**.
