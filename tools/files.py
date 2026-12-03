import re
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.tools import tool

# Load environment variables
load_dotenv()

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from pypdf import PdfReader
from docx import Document as DocxDocument

# Directory containing local research documents
DOCUMENTS_DIR = Path("data/documents")
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}
EMBED_BATCH_SIZE = 90
RATE_LIMIT_WINDOW_SECONDS = 62.0

_window_start_time: float = 0.0
_chunks_in_window: int = 0

# Extract text content from PDF files using pypdf
def read_pdf(file_path: Path) -> str:
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)

# Extract text paragraphs from DOCX files
def read_docx(file_path: Path) -> str:
    document = DocxDocument(file_path)
    paragraphs = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            paragraphs.append(paragraph.text)
    return "\n".join(paragraphs)

# Read file based on its extension (.txt, .md, .pdf, .docx)
def read_file(file_path: Path) -> str:
    ext = file_path.suffix.lower()

    if ext in [".txt", ".md"]:
        return file_path.read_text(encoding="utf-8")

    if ext == ".pdf":
        return read_pdf(file_path)

    if ext == ".docx":
        return read_docx(file_path)

    return ""


@tool
def search_files(topic: str) -> str:
    """Search local documents for information related to a topic."""
    print(f"Searching local documents with RAG for: '{topic}'...")

    store = get_vector_store()

    # Retrieve top 3 most relevant chunks with distance scores
    results = store.similarity_search_with_score(topic,k=3)

    if not results:
        return f"NO_RESULTS: No relevant files found for: {topic}"

    formatted_results = []
    for doc, score in results:
        # lower dist means (closer)
        if score > 0.85:
            continue
        
        formatted_results.append(
            f"SOURCE:\n"
            f"Title: {doc.metadata['source']}\n"
            f"URL: local://{doc.metadata['source']}\n\n"
            f"CONTENT:\n{doc.page_content}"
        )
    
    if not formatted_results:
        return f"NO_RESULTS: No relevant files found for: {topic}"

    return "\n\n".join(formatted_results)

def _get_splitter() -> RecursiveCharacterTextSplitter:
    """Create the text splitter used for chunking local documents."""
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_file(file_path: Path, splitter: RecursiveCharacterTextSplitter | None = None) -> list[Document]:
    """Read and split a single supported document into chunked Documents."""
    if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return []

    text = read_file(file_path)
    if not text.strip():
        return []

    active_splitter = splitter or _get_splitter()
    return [
        Document(page_content=chunk, metadata={"source": file_path.name})
        for chunk in active_splitter.split_text(text)
    ]


def load_and_chunk_documents() -> list[Document]:
    if not DOCUMENTS_DIR.exists():
        return []

    splitter = _get_splitter()
    all_docs = []

    for file in sorted(DOCUMENTS_DIR.iterdir()):
        all_docs.extend(chunk_file(file, splitter=splitter))

    return all_docs


def _extract_retry_delay(error_msg: str, default: float = RATE_LIMIT_WINDOW_SECONDS) -> float:
    """Parse retry delay seconds from a Gemini 429 error message if present."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_msg, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return default


class RateLimitedEmbeddings(Embeddings):
    """Wraps an Embeddings client so all batches embed in memory before Chroma writes."""

    def __init__(self, base_embeddings: Embeddings) -> None:
        self._base = base_embeddings

    def _wait_for_quota(self, item_count: int) -> None:
        global _window_start_time, _chunks_in_window
        now = time.monotonic()
        if _window_start_time == 0.0 or (now - _window_start_time) >= RATE_LIMIT_WINDOW_SECONDS:
            _window_start_time = now
            _chunks_in_window = 0
        elif _chunks_in_window > 0 and (_chunks_in_window + item_count) > EMBED_BATCH_SIZE:
            wait_seconds = RATE_LIMIT_WINDOW_SECONDS - (now - _window_start_time)
            if wait_seconds > 0:
                print(f"Waiting {wait_seconds:.1f}s to stay within embedding rate limits...")
                time.sleep(wait_seconds)
            _window_start_time = time.monotonic()
            _chunks_in_window = 0

    def _call_with_retry(self, fn, item_count: int):
        global _window_start_time, _chunks_in_window
        self._wait_for_quota(item_count)
        for attempt in range(4):
            try:
                result = fn()
                _chunks_in_window += item_count
                return result
            except Exception as exc:
                err_str = str(exc)
                is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                if not is_rate_limit or attempt == 3:
                    raise
                delay = _extract_retry_delay(err_str)
                print(f"Embedding rate limit hit. Retrying in {delay:.1f}s...")
                time.sleep(delay)
                _window_start_time = time.monotonic()
                _chunks_in_window = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            vectors = self._call_with_retry(
                lambda b=batch: self._base.embed_documents(b),
                len(batch),
            )
            all_vectors.extend(vectors)
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        return self._call_with_retry(lambda: self._base.embed_query(text), 1)


def get_vector_store(force_sync: bool = False):
    CHROMA_DIR = Path("data/chroma")
    embeddings = RateLimitedEmbeddings(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    )

    vector_store = Chroma(
        collection_name="research_documents",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    current_files = (
        {
            f.name
            for f in DOCUMENTS_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        }
        if DOCUMENTS_DIR.exists()
        else set()
    )

    if force_sync:
        print("Full vector store re-sync requested...")
        vector_store.reset_collection()
        indexed_files: set[str] = set()
    else:
        data = vector_store.get()
        indexed_files = set(m["source"] for m in data["metadatas"]) if data["metadatas"] else set()

    files_to_remove = indexed_files - current_files
    files_to_add = sorted(current_files - indexed_files)

    if files_to_remove or files_to_add:
        print("Document changes detected. Incrementally syncing vector store...")

    for filename in files_to_remove:
        vector_store.delete(where={"source": filename})

    splitter = _get_splitter()
    for filename in files_to_add:
        file_docs = chunk_file(DOCUMENTS_DIR / filename, splitter=splitter)
        if file_docs:
            # All embedding batches complete in memory before Chroma writes atomically
            vector_store.add_documents(file_docs)

    return vector_store

def get_vector_store_stats(force_sync: bool = False) -> dict:
    """Return vector store statistics and ensure index synchronization."""
    store = get_vector_store(force_sync=force_sync)
    data = store.get()
    indexed_files = set(m["source"] for m in data["metadatas"]) if data["metadatas"] else set()
    return {
        "total_files": len(indexed_files),
        "total_chunks": len(data["ids"]) if data["ids"] else 0,
        "indexed_files": sorted(list(indexed_files)),
    }
