# Personal Research Agent

A research agent built with Python, Gemini, LangChain, and LangGraph.

The goal of this project is to understand how AI agents work by building one step by step — starting with tool calling and gradually adding multiple research sources, state management, source tracking, citations, and research workflows.

## Architecture

```mermaid
flowchart TD

    U[USER] --> A[GEMINI AGENT]

    A -->|Greeting / Small talk| GC[Role Clarification]
    GC --> U

    A -->|Calculation| C[Calculator]
    C --> A

    A -->|Research Question| R[Researcher]

    R -->|Wikipedia| W[Wikipedia]
    R -->|Web| WEB[Tavily Web Search]
    R -->|Research Papers| P[arXiv]
    R -->|Files| F[Files - ChromaDB RAG]

    W --> E[Evidence]
    WEB --> E
    P --> E
    F --> E

    E --> R
    R -->|Synthesized answer + Sources| A

    A --> ANS[Answer]
    ANS --> U

    ANS --> SAVE[Save / Export Research]
    SAVE --> MD[Markdown .md]
    SAVE --> TXT[Plain Text .txt]
```

## What It Can Do

The system consists of two agents:

- **Main Agent** — handles user requests, enforces strict research grounding (refusing casual chit-chat and preventing ungrounded answers from memory), performs calculations, and delegates research tasks
- **Research Agent** — investigates topics using the selected research sources and produces a synthesized answer with citations

The system supports:

- Strict research delegation and anti-hallucination guardrails
- Mathematical calculations
- Wikipedia research
- Tavily web research
- arXiv research papers
- Local file research with semantic RAG (ChromaDB vector store, Gemini embeddings, chunking, and cosine distance thresholding)
- Incremental disk-to-vector-store synchronization with rate-limited batching and atomic embedding writes
- User-controlled source selection
- Streamlit web interface with interactive research workflow
- Document upload (with empty-text validation and failure rollback), preview modal, and library management
- Markdown and plain-text research export and download

## Tech Stack

* Python
* Gemini
* LangChain
* LangGraph
* ChromaDB
* Streamlit
* Tavily
* Wikipedia
* arXiv
* uv

## Project Structure

```text
personal-research-agent/
│
├── agents/
│   ├── main_agent.py
│   ├── model.py
│   └── researcher.py
│
├── docs/
│   └── rag-architecture.md
│
├── graphs/
│   ├── main_graph.py
│   └── research_graph.py
│
├── states/
│   └── state.py
│
├── tools/
│   ├── arxiv.py
│   ├── calculator.py
│   ├── files.py
│   ├── research.py
│   ├── web.py
│   └── wikipedia.py
│
├── output/
│   ├── display.py
│   └── save_research.py
│
├── data/
│   ├── chroma/
│   └── documents/
│
├── research-output/
│
├── screenshot/
│   ├── PRA_CLI.webp
│   └── PRA_Streamlit.png
│
├── app.py
├── main.py
├── config.py
├── .env
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Environment Variables

Create a `.env` file:

```text
GEMINI_API_KEY=YOUR_KEY
TAVILY_API_KEY=YOUR_KEY
```

Never commit `.env` or expose API keys.

## Run

### CLI Interface

```bash
uv run main.py
```

### Streamlit Web Interface

```bash
uv run streamlit run app.py
```

## Screenshot

![Screenshot PRA CLI](screenshot/PRA_CLI.webp)

![Screenshot PRA Streamlit](screenshot/PRA_Streamlit.png)

## Roadmap

The next stages are ordered based on what will be built next, with each stage building on the previous one.

1. **File-based RAG (Completed)**
   - Added semantic retrieval for local documents using `RecursiveCharacterTextSplitter` (1,000-character chunks, 150-character overlap), Gemini embeddings (`models/gemini-embedding-001`), and a ChromaDB persistent vector store.
   - Incremental document synchronization between disk documents and the Chroma collection (adding/deleting only changed files).
   - Rate-limited batch embedding (`RateLimitedEmbeddings` with 429 retry handling) and atomic in-memory batching so partial chunks are never written to ChromaDB on failure.
   - Cosine distance thresholding (`<= 0.85`) to cleanly reject irrelevant queries without hallucinating.
   - See [RAG Architecture & Design Decisions](docs/rag-architecture.md) for pipeline and design details.

2. **File Upload (Completed)**
   - Integrated Streamlit document uploader with automatic incremental vector indexing on file upload and deletion.
   - Extractable-text validation on upload with graceful rate-limit error reporting and file cleanup if indexing fails.
   - Clean document library management with preview and deletion modals.

3. **Advanced Research Planning**
   - Allow the researcher to break complex questions into multiple research steps.
   - Plan what information needs to be gathered before starting the investigation.

4. **Advanced Evidence & Citations**
   - Ground claims in retrieved evidence.
   - Evaluate source reliability and evidence quality.
   - Detect conflicting information between sources.
   - Improve citation accuracy and make it clear which sources support each claim.

5. **Parallel Research**
   - Research multiple independent sub-questions or sources concurrently.
   - Combine the retrieved evidence before synthesis.

6. **Conversation-Aware Research**
   - Use previous conversation and research context for follow-up questions.
   - Avoid repeating research when existing evidence is still relevant.

7. **Structured Research Reports**
   - Generate structured reports containing summaries, findings, evidence, and sources.

8. **Research History**
   - Store previous research sessions and allow them to be retrieved later.


> Under development. All rights reserved to [Abheeshta-P](https://github.com/Abheeshta-P).
