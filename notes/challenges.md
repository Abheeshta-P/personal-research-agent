# Engineering Challenges & Solutions Log (Personal Research Agent)

This is a living engineering log of real problems encountered while building the Personal Research Agent, their root causes, how they were resolved, and key takeaways for interviews.

## 1. Gemini Free-Tier Embedding Rate Limit (`429 RESOURCE_EXHAUSTED`) & Collection Wipe on Large PDFs
- **Area:** `tools/files.py`, `app.py`
- **Problem:** Uploading a 4.6 MB PDF (`Abheeshta_P_Report.pdf`) split into ~279 chunks (284 total across 3 files at `chunk_size=600`). LangChain's `GoogleGenerativeAIEmbeddings` sends batches of `_DEFAULT_BATCH_SIZE = 100`, hitting Gemini Free Tier's `100 requests/minute` quota (`embed_content_free_tier_requests`) on Batch 2. Worse, `get_vector_store()` called `vector_store.reset_collection()` *before* `add_documents()`, wiping already-indexed documents (`agentic_ai.txt`, `transformer.md`) down to `0` chunks and leaving the failed PDF unindexed on disk.
- **Root Causes:**
  1. Full collection reset ran before embedding succeeded.
  2. Small chunk size (`600`) generated nearly 2x the chunks/API calls needed.
  3. No rate-limit pacing, retry parsing, or atomic ingestion boundary.
  4. `app.py` had no upload error handling or rollback.
- **Solution:**
  1. Switched `get_vector_store()` to **incremental sync** (`files_to_remove` / `files_to_add` using `source` metadata) so adding/removing a document never wipes existing embeddings.
  2. Increased `chunk_size` to `1000` (`chunk_overlap=150`), cutting `Abheeshta_P_Report.pdf` to 164 chunks (167 total across 3 files).
  3. Built `RateLimitedEmbeddings` (`EMBED_BATCH_SIZE = 90`, `62.0s` window pacing, and `429` retry up to 4 attempts parsing `retry in <X>s`) so all batches finish embedding in memory before ChromaDB executes a single atomic upsert (eliminating partial-chunk writes and fragile `delete()` rollback).
  4. Added extractable-text validation (`read_file(destination).strip()`) and `try/except` rollback in `app.py` to unlink failed uploads cleanly and display quota guidance.
- **Verification:** Mocked failure tests verified `0` partial chunks written when Batch 2 fails after 4 retries; live sync cleanly indexed all 3 files (`167` chunks).

## 2. LLM Bypassing Tools & Hallucinating from Pre-Trained Memory
- **Area:** `agents/main_agent.py`, `graphs/main_graph.py`
- **Problem:** Even with `Files` selected in Streamlit, asking conceptual questions like *"what is the formula of softmax"* caused `main_agent` to answer directly from pre-trained weights without invoking `research()`. Additionally, as a dedicated research agent, casual chit-chat and greetings needed to be blocked cleanly.
- **Root Cause:** `main_agent.py` included `"If the question can be answered reliably without a tool, answer directly."`, giving Gemini permission to skip retrieval for common ML/technical topics.
- **Solution (Defense-in-Depth):**
  1. **Prompt Guardrails (`agents/main_agent.py`):** Removed the direct-answer bypass, restricted greetings/small talk to a fixed role-clarification reply, mandated `research()` for all factual/conceptual/formula queries, and scoped `calculator` strictly to numeric arithmetic.
  2. **Architectural Guardrail (`graphs/main_graph.py`):** `should_continue_after_tools` terminates directly at `END` on `RESEARCH_FAILED:` so the main LLM never receives a generation turn when evidence is missing.
- **Verification:** With `Files` selected, *"what is the formula of softmax"* returned `RESEARCH_FAILED:` instead of hallucinating from memory (since `transformer.md` only defines self-attention), while *"what is the formula of self attention"* succeeded and cited `local://transformer.md`.

## 3. Irrelevant RAG Chunks Passing Through Top-K Similarity Search
- **Area:** `tools/files.py`
- **Problem:** Standard `similarity_search(..., k=3)` always returns the top `k` nearest chunks even when a query is completely unrelated to local files (e.g., *"how to bake a chocolate cake"*).
- **Root Cause:** Vector search ranks relative distances without rejecting poor absolute matches.
- **Solution:** Switched to `similarity_search_with_score(topic, k=3)` and filtered out chunks with Chroma cosine distance `score > 0.85`, returning `NO_RESULTS:` when nothing passes.
- **Verification:** Off-topic queries cleanly trigger `NO_RESULTS:` -> `RESEARCH_FAILED:` while relevant technical matches (`~0.50–0.76`) pass.

## 4. Multi-Agent Token Waste (Duplicate Evidence, Unbounded Wikipedia, Double Synthesis)
- **Area:** `agents/researcher.py`, `tools/wikipedia.py`, `graphs/main_graph.py`, `states/state.py`, `tools/research.py`
- **Problem:** Three hidden token leaks inflated input/output token usage and hurt prefix caching:
  1. `update_searches()` stored full raw `ToolMessage` bodies inside `state["sources_used"]`, and `researcher()` injected `{sources_used}` inside `SystemMessage` *while also* passing `*state["messages"]`—sending retrieved evidence twice (`2x` input tokens) and changing the system prompt prefix on every loop.
  2. `get_wikipedia_article` requested `"explaintext": True` with no length cap, allowing massive 50k–100k+ char Wikipedia pages into context.
  3. `main_graph.py` routed successful `research()` outputs back through `main_agent` for a second redundant synthesis LLM call.
- **Solution:**
  1. Removed `{sources_used}` from `researcher()`'s prompt, placed static instructions first for provider prefix caching (with dynamic `searches` appended at the end only when non-empty), and removed the unused `sources_used` field from `ResearchState` (keeping a compact `Title (URL)` variant preserved separately on branch `feat/lightweight-sources-tracking` for future Step 4 citation verification).
  2. Added `MAX_ARTICLE_CHARS = 8000` clean newline truncation in `tools/wikipedia.py`.
  3. Updated `should_continue_after_tools` in `graphs/main_graph.py` to return directly to `END` when `research` is the sole tool call in the turn, skipping the redundant `main_agent` pass-through while still routing `calculator` back to `agent`.
- **Verification:** Confirmed `Greeting` (`2` msgs), `Math` (`4` msgs -> `350`), grounded `Files` query (`3` msgs citing `local://transformer.md`), irrelevant query (`RESEARCH_FAILED:`), and Wikipedia `"Artificial intelligence"` truncation (`8097` chars).

## 5. Whole-Chapter / Broad Summary Queries & Multi-PDF Disambiguation (`Chapter 2` Case)
- **Area:** `tools/files.py` (Known Baseline RAG Limitation)
- **Problem:** Querying *"what is there in chapter 2 literature survey"* on a 38-page chapter inside `Abheeshta_P_Report.pdf` matched running headers and Table of Contents snippets (`score ~0.55–0.57`), but `top_k=3` dense retrieval cannot summarize 38 pages (~20 articles). Additionally, without `source` filtering or structural metadata, multiple PDFs having a "Chapter 2" can mix results.
- **Planned Solution:** Upgrade from Level 1 Naive RAG to **Page + Source metadata filtering** (`where={"source": ...}`), **Hybrid Search (Dense + BM25 via RRF)**, **Cross-Encoder Re-Ranking**, and an **agentic page-range / outline inspection tool** for broad summarization.

## 6. External Source Reliability & SDK Integration Gotchas
- **Area:** `tools/arxiv.py`, `tools/wikipedia.py`, `tools/web.py`, `tools/research.py`, `tools/files.py`
- **Problems Encountered:**
  1. `models/text-embedding-004` failed with `404 NOT_FOUND` on Gemini's v1beta API; `from docx import Document` shadowed `langchain_core.documents.Document`; modern LangChain moved splitters to `langchain-text-splitters`.
  2. `arXiv` queries with stop words and unquoted terms returned poor matches and occasional slow/timed-out XML responses; Wikimedia throttled requests without a descriptive `User-Agent`; infrastructure errors (timeouts, `429` rate limits, missing `TAVILY_API_KEY`) looked identical to "no results found."
- **Solution:**
  1. Switched to `models/gemini-embedding-001`, aliased `DocxDocument`, and added `langchain-text-splitters`.
  2. Added `User-Agent: PersonalResearchAgent/1.0`, retry loops, improved arXiv phrase + Boolean querying, and typed infrastructure error detection in `tools/research.py` (`RESEARCH_FAILED:` messages distinguish timeouts, rate limits, and API key errors from missing evidence).
