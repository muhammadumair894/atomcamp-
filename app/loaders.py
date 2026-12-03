"""Turn files on disk into chunked LangChain Documents."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config

log = logging.getLogger(__name__)


def _read_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [
        Document(page_content=text, metadata={"source": path.name, "page": i + 1})
        for i, page in enumerate(reader.pages)
        if (text := (page.extract_text() or "").strip())
    ]


def _read_docx(path: Path) -> list[Document]:
    import docx

    doc = docx.Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [Document(page_content=text, metadata={"source": path.name})] if text else []


def _read_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Document(page_content=text, metadata={"source": path.name})] if text else []


def load_file(path: str | Path, display_name: str | None = None) -> list[Document]:
    """Load one file into page-level Documents (not yet chunked)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext == ".pdf":
        docs = _read_pdf(path)
    elif ext == ".docx":
        docs = _read_docx(path)
    else:
        docs = _read_text(path)
    if display_name:
        for d in docs:
            d.metadata["source"] = display_name
    return docs


def split(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def load_directory(directory: Path) -> list[Document]:
    """Load and chunk every supported file under `directory`."""
    if not directory.exists():
        log.warning("Data directory %s does not exist", directory)
        return []
    docs: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            try:
                docs.extend(load_file(path))
            except Exception as exc:  # one bad file shouldn't break startup
                log.warning("Skipping %s: %s", path, exc)
    return split(docs)
