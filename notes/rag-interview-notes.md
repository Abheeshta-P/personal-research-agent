# Local File RAG Deep Dive & Interview Notes

This document complements [docs/rag-architecture.md](../docs/rag-architecture.md) with detailed implementation internals, real debugging walkthroughs, trade-offs, limitations, and interview Q&A for the Personal Research Agent (`tools/files.py`, `app.py`, `agents/main_agent.py`, and `graphs/main_graph.py`).

## 1. End-to-End RAG Flow

### Ingestion Pipeline (Upload / Startup / Auto-Sync)
1. **File Validation (`app.py`)**:
   - Streamlit accepts `.txt`, `.md`, `.pdf`, and `.docx` uploads (up to 20 files per batch, 50 MB max per file).
   - After saving to `data/documents/`, `read_file()` checks that extractable text is non-empty (`read_file(destination).strip()`). Empty or image-only files are unlinked immediately so unindexable files do not trigger repeated re-syncs.
2. **Parsing & Chunking (`tools/files.py`)**:
   - `read_pdf()` uses `pypdf.PdfReader`; `read_docx()` uses `python-docx`; `.txt` and `.md` are read as UTF-8.
   - `chunk_file()` splits text with `RecursiveCharacterTextSplitter`:
     - `chunk_size=1000`
     - `chunk_overlap=150`
     - `separators=["\n\n", "\n", ". ", " ", ""]`
   - Each chunk becomes a LangChain `Document` tagged with `metadata={"source": file_path.name}`.
3. **Incremental Vector Store Sync (`get_vector_store()`)**:
   - Connects to persistent Chroma collection `"research_documents"` in `data/chroma/`.
   - Compares supported files on disk (`current_files`) against unique `source` values in `vector_store.get()["metadatas"]` (`indexed_files`).
   - Removed files (`indexed_files - current_files`) are deleted selectively via `vector_store.delete(where={"source": filename})`.
   - New files (`current_files - indexed_files`) are chunked and embedded incrementally without calling `reset_collection()`.
4. **Atomic Rate-Limited Embedding (`RateLimitedEmbeddings`)**:
   - Wraps `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")`.
   - Batches texts at `EMBED_BATCH_SIZE = 90` within a `RATE_LIMIT_WINDOW_SECONDS = 62.0` window to stay under Gemini Free Tier's 100 requests/minute quota.
   - Automatically retries `429` / `RESOURCE_EXHAUSTED` errors up to 4 times, parsing Google's `retry in <X>s` delay when present.
   - Computes embeddings for all batches of a file in memory inside `embed_documents()` before `Chroma.add_texts()` executes a single upsert. If any batch fails, zero partial chunks are written to ChromaDB.
   - In `app.py`, if indexing throws an exception, newly saved files are unlinked so `data/documents/` stays consistent with `data/chroma/`.

### Retrieval & Grounding Pipeline (Query Time)
1. **Prompt Guardrails (`agents/main_agent.py`)**:
   - Disallows casual chit-chat and prohibits answering factual, conceptual, technical, or formula questions from pre-trained memory.
   - Routes arithmetic to `calculator` and all knowledge queries to `research()`.
2. **Semantic Search & Distance Filtering (`search_files()`)**:
   - Calls `store.similarity_search_with_score(topic, k=3)` using ChromaDB's cosine distance metric (lower distance = higher similarity).
   - Filters out any chunk with `score > 0.85` to reject unrelated matches.
   - Formats passing chunks with `SOURCE:\nTitle: ...\nURL: local://...\n\nCONTENT:\n...`, or returns `NO_RESULTS:` if nothing passes.
3. **Architectural Guardrail (`graphs/main_graph.py`)**:
   - If `research()` fails to retrieve grounded evidence (`RESEARCH_FAILED:...`), `should_continue_after_tools()` routes directly to `END` so the main agent LLM never gets a turn to hallucinate an answer from memory.

## 2. Key Design Decisions (Interview Q&A)

### Why Gemini Embeddings (`models/gemini-embedding-001`) instead of ChromaDB's default?
- ChromaDB's default local ONNX model (`all-MiniLM-L6-v2`) produces 384-dimensional vectors from a small 22M-parameter model and requires loading model weights and running inference on local CPU/RAM.
- `models/gemini-embedding-001` produces 3072-dimensional embeddings with stronger semantic understanding of technical concepts and mathematical notation (e.g., matching natural-language questions to formulas in Markdown/PDFs), while keeping the Codespace container lightweight and using the existing `GEMINI_API_KEY`.
- Trade-off: Requires network access and API quota (Free Tier limits `embed_content_free_tier_requests` to 100 chunks/minute).

### Why is `task_type` NOT hardcoded in `GoogleGenerativeAIEmbeddings(...)`?
- `langchain_google_genai.GoogleGenerativeAIEmbeddings` leaves `self.task_type = None` by default.
- Internally, `embed_documents()` defaults to `"RETRIEVAL_DOCUMENT"` and `embed_query()` defaults to `"RETRIEVAL_QUERY"`.
- Hardcoding `task_type="RETRIEVAL_DOCUMENT"` on the constructor would override `embed_query()` and embed search queries as documents, degrading asymmetric retrieval quality.

### Why did ChromaDB create `chroma.sqlite3`?
- In persistent local mode (`persist_directory="data/chroma"`), ChromaDB uses SQLite (`chroma.sqlite3`) for collection state, document text, IDs, and metadata filtering (`vector_store.get()`, `where={"source": ...}`) with ACID transactions, paired with UUID segment folders storing the binary HNSW vector index.

### Why use metadata (`{"source": file.name}`) if queries don't filter by metadata?
1. **Citation & Grounding**: Every retrieved chunk carries its filename (`doc.metadata["source"]`) so the researcher cites the actual source file.
2. **Incremental Sync State**: Comparing `vector_store.get()["metadatas"]` against files in `data/documents/` lets the system detect additions and deletions automatically without maintaining a separate index manifest.

### Why increase `chunk_size` from `600` to `1000`?
- At `chunk_size=600` (overlap `100`), a 4.6 MB PDF (`Abheeshta_P_Report.pdf`, ~138.8k chars) generated ~279 chunks (284 total across 3 files), requiring 3+ Free Tier rate-limit windows.
- Raising to `chunk_size=1000` (overlap `150`) cut the PDF to 164 chunks (167 total), nearly halving embedding API consumption while preserving fuller paragraph context.

### Why replace `delete(where={"source": ...})` cleanup with `RateLimitedEmbeddings`?
- Inserting chunks batch-by-batch into ChromaDB and deleting on failure had two flaws:
  1. If `delete()` itself failed, partial chunks remained and the cleanup exception masked the original API error.
  2. Deleting by `source_name` could erase previously valid chunks if the helper were ever reused for updates/appends.
- Moving batching and retries inside `RateLimitedEmbeddings.embed_documents()` guarantees all batches finish in memory before `Chroma.add_texts()` writes to SQLite atomically.

## 3. Current Limitations & How Industry Solves Them

What is implemented today is a solid **Baseline / Naive RAG (Level 1)** pipeline. Each limitation below maps directly to standard production industry practices:

1. **Fixed `top_k=3` Retrieval Misses Broad / Whole-Document Queries**:
   - *Our Gap*: Asking *"What is in Chapter 2 Literature Survey?"* on a 38-page chapter returns only the 3 closest chunks (~3,000 chars), often biased toward the Table of Contents, chapter intro, or pages with running headers (`Chapter 2`).
   - *Industry Practice*: **Parent-Child / Hierarchical Indexing** (index small ~200–300 token child chunks for precision, retrieve the full parent section or pre-computed chapter summary) and **Map-Reduce / Summary Routing** (route broad summarization queries to stored document/section summaries instead of top-K similarity search).
2. **No Structural / Hierarchical Metadata**:
   - *Our Gap*: Chunks only store `{"source": filename}`—no page numbers, chapter titles, or section headers. Middle pages without running headers may fail to match positional queries like *"Chapter 2"*.
   - *Industry Practice*: **Structure-Aware Chunking & Contextual Retrieval**—parse heading hierarchy (`h1`/`h2`/chapter), attach `{"source", "chapter", "section", "page"}` to every chunk's metadata, and prepend a short document/section context header to each chunk before embedding (Anthropic's Contextual Retrieval pattern).
3. **No Multi-Document Disambiguation Filter**:
   - *Our Gap*: `search_files()` searches across all indexed files globally. If multiple PDFs contain a `"Chapter 2"`, top-3 chunks can mix snippets from both documents unless disambiguated from `Title:` headers.
   - *Industry Practice*: **Self-Querying / Metadata Pre-Filtering**—extract explicit document or section constraints from the user query (e.g. `where={"source": "Abheeshta_P_Report.pdf"}`) or expose document scope selection in the UI before vector search.
4. **Dense-Only Vector Search (No Hybrid / Keyword Search)**:
   - *Our Gap*: Pure cosine similarity can underperform on exact identifiers, error codes, acronyms, model names, or part numbers compared to lexical matching.
   - *Industry Practice*: **Hybrid Search with Reciprocal Rank Fusion (RRF)**—run **Dense Vector Search** (semantic) + **Sparse Lexical Search** (BM25 / SPLADE) in parallel and merge rankings via RRF.
5. **No Cross-Encoder Re-Ranking or Query Rewriting**:
   - *Our Gap*: Returned chunks rely solely on first-stage bi-encoder similarity (`score <= 0.85`). Ambiguous follow-ups (e.g., *"Compare it with the previous model"*) are not rewritten before retrieval, risking the "Lost in the Middle" / noisy top-K problem.
   - *Industry Practice*: **Two-Stage Retrieval + Query Transformation**—use an LLM to rewrite/decompose queries (or **HyDE** hypothetical document embeddings), recall top 20–50 candidates fast, then score query-document pairs jointly with a **Cross-Encoder Re-Ranker** (e.g. Cohere Rerank, BGE-Reranker) to keep only the top 3–5 genuinely relevant chunks.
6. **Basic PDF Text Extraction (`pypdf`)**:
   - *Our Gap*: Complex multi-column layouts, tables, charts, and scanned/image-only PDFs (without OCR) lose structure or extract empty text.
   - *Industry Practice*: **Layout-Aware & Vision-Based Document Parsing**—use parsers such as Unstructured, Docling, LlamaParse, or MinerU (plus OCR / VLM table extraction) to convert PDFs into structured Markdown preserving tables and reading order.
7. **Synchronous Free-Tier Ingestion & Filename-Only Sync**:
   - *Our Gap*: Uploading large PDFs blocks the Streamlit request thread across ~62s rate-limit windows, pacing state lives in-memory per process, and incremental sync compares filenames only (editing a file without renaming it won't trigger re-indexing).
   - *Industry Practice*: **Asynchronous Ingestion Queues + Content-Hash Deduplication**—offload parsing/embedding to background workers (Celery/Temporal/queue) with progress tracking, track SHA-256 content hashes in metadata so modified files re-index automatically while duplicates skip re-embedding, and use distributed rate limiters (Redis token bucket) when scaling across workers.

## 4. Planned Future Work & Production Roadmap (Level 2 -> Level 3 RAG)

### RAG Evolution Maturity Model (Industry Framing)
- **Level 1 — Naive / Baseline RAG (Current Implementation)**: Ingest -> Fixed Chunking -> Embed -> Chroma Cosine Top-K (`score <= 0.85`) -> Synthesize. Strengthened with incremental sync and atomic rate-limited embedding.
- **Level 2 — Advanced RAG (Immediate Next Upgrades)**: Pre-retrieval Query Transformation (rewriting, expansion, **HyDE** hypothetical document embeddings), Hybrid Retrieval (Dense + BM25 via RRF), Metadata Filtering, and Post-retrieval **Cross-Encoder Re-Ranking** + Context Compression / Small-to-Big Parent Retrieval.
- **Level 3 — Agentic / Self-Reflective RAG (Roadmap Steps 3–4)**: **Query Planning / Decomposition**, **Self-RAG**, and **Corrective RAG (CRAG)** where the agent grades retrieved chunks for relevance, resolves conflicting evidence across sources, reformulates queries or falls back to Web/arXiv if insufficient, and verifies claim-level faithfulness before returning an answer.

### Immediate RAG Upgrade Plan (`feat/hybrid-rag`)
1. **Page + Source Metadata Filtering (`tools/files.py`)**:
   - Store `page` numbers in PDF chunk metadata (`{"source": filename, "page": page_num}`) so citations point to exact pages.
   - Add an optional `source` filter parameter to `search_files(topic, source=None)` (`where={"source": source}` in ChromaDB) to eliminate multi-PDF mixing.
2. **Hybrid Search (Chroma Dense + BM25 via RRF)**:
   - Pair dense semantic search with sparse BM25 lexical matching so exact terms (`"Chapter 2"`, `"Article 20"`, `"ViBe"`, `"HSV+GLCM"`, formulas, error codes) rank accurately alongside conceptual queries.
3. **Agentic Document Outline & Page-Range Lookup**:
   - Add an `inspect_document(filename, start_page, end_page)` tool alongside `search_files` so whole-chapter/broad summary queries can locate page ranges via TOC and read pages directly instead of relying on `top_k=3` vector snippets.

### Longer-Term Production & Guardrail Upgrades
1. **Context Fragmentation & Two-Stage Retrieval (Level 2)**:
   - **Parent-Child ("Small-to-Big") & Sentence-Window Retrieval**: Embed granular 200–300 token child chunks (or individual sentences) for high-precision vector matching, then retrieve the surrounding 1,500-token parent section or 3–5 sentence window for LLM synthesis.
   - **Two-Stage Cross-Encoder Re-Ranking**: Retrieve top 20 candidates fast and re-rank down to top 3–5 using Cohere Rerank or BGE-Reranker to avoid the "Lost in the Middle" effect.
2. **4-Layer Defense-in-Depth Guardrails**:
   - *Already Implemented*: Layer 2 (Prompt Guardrails in `agents/main_agent.py`) and Layer 3 (Architectural LangGraph short-circuit in `graphs/main_graph.py`).
   - *Future Additions*: Layer 1 (**Pre-LLM Input Guardrails** — lightweight intent classifier / moderation gate before paying for agent LLM calls) and Layer 4 (**Post-LLM Output Guardrails** — automated faithfulness, hallucination, and citation verification using frameworks like Ragas, Guardrails AI, or NeMo Guardrails).
3. **Production Ops, Evaluation & Ingestion Upgrades**:
   - **Automated RAG Evaluation (RAG Triad)**: Measure Context Precision, Context Recall, Faithfulness, and Answer Relevance on a curated golden Q&A dataset before tuning chunk sizes or distance thresholds.
   - **Layout-Aware Parsing & Configurable Embeddings**: Integrate Markdown-preserving PDF table/OCR extraction (Unstructured, Docling, LlamaParse, or MinerU) and support optional local embeddings (`sentence-transformers` / ONNX) alongside `models/gemini-embedding-001`.
   - **Background Ingestion Pipeline**: Move multi-page embedding off the synchronous Streamlit UI thread into a non-blocking worker queue with SHA-256 content-hash deduplication and real-time progress.

## 5. Real Debugging Walkthrough (Great Interview Story)

**The Problem:** Uploading a 4.6 MB PDF (`Abheeshta_P_Report.pdf`) in Streamlit crashed with `429 RESOURCE_EXHAUSTED` and wiped all previously indexed documents (`agentic_ai.txt`, `transformer.md`) down to `0` chunks.

**Root Causes Found:**
1. At `chunk_size=600`, all 3 files produced **284 chunks**. LangChain's `GoogleGenerativeAIEmbeddings` sends batches of `_DEFAULT_BATCH_SIZE = 100`, and Gemini Free Tier counts **each chunk** toward the `100 requests/minute` quota (`embed_content_free_tier_requests`), causing Batch 2 to fail immediately after Batch 1.
2. `get_vector_store()` called `vector_store.reset_collection()` *before* `add_documents()`, wiping existing embeddings when Batch 2 failed.
3. `app.py` had no error handling around `get_vector_store()`, leaving the unindexed PDF on disk with an empty vector store.

**Fixes Engineered:**
1. Replaced `reset_collection()` on normal sync with **incremental sync** (`files_to_remove` / `files_to_add`).
2. Increased chunk size (`600 -> 1000`, overlap `150`), cutting `Abheeshta_P_Report.pdf` from ~279 chunks down to **164 chunks** (`167` total across 3 files).
3. Built `RateLimitedEmbeddings` (`EMBED_BATCH_SIZE = 90`, `62s` window pacing + `429` retry parsing `retry in Xs`) so all batches complete in memory before ChromaDB executes a single atomic upsert—eliminating partial writes and rollback edge cases.
4. Added extractable-text checks and `try/except` rollback in `app.py` so failed uploads unlink cleanly and surface user-friendly quota messages.
