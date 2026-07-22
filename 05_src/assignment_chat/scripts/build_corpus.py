"""Build the local Chroma corpus from PDF pages.

Run from ``05_src/assignment_chat`` with the `deploying-ai-env` as follows:

    ../../deploying-ai-env/bin/python scripts/build_corpus.py

The script rebuilds the named collection from transparent character chunks.
Rerunning it therefore does not accumulate duplicate records.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from pypdf import PdfReader

PROJECT_DIR = Path(__file__).resolve().parents[1]
# 1.1 – Add the assignment folder to Python's import path when this script is
# executed directly. This keeps imports consistent with ``app.py``.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import chromadb

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_DISPLAY_NAME,
    COLLECTION_NAME,
    MANIFEST_PATH,
    PROCESSED_DIR,
    SOURCE_PDF_DIR,
)
from services.semantic_service import embed_texts


DOI_PATTERN = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)


@dataclass
class PaperRecord:
    """Store the summary information written for one paper in the manifest."""

    paper_id: str
    source_filename: str
    relative_path: str
    title: str | None
    doi: str | None
    pages_extracted: int
    chunk_count: int


def normalize_doi(value: str | None) -> str | None:
    """Remove DOI URL prefixes and return one normalized lower-case DOI."""

    if not value:
        return None
    candidate = str(value).strip()
    candidate = re.sub(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "", candidate, flags=re.I)
    match = DOI_PATTERN.search(candidate)
    return match.group(0).rstrip(".,;)]}").lower() if match else None


def stable_paper_id(relative_path: str, doi: str | None) -> str:
    """Create a repeatable paper ID from its DOI or relative file path."""

    # Note: hashing produces a short database-safe ID without exposing a long DOI
    # or local directory structure in every Chroma record.
    if doi:
        return "doi-" + hashlib.sha256(doi.encode("utf-8")).hexdigest()[:20]
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]
    return f"file-{digest}"


def clean_title(pdf_path: Path, metadata: Any) -> str | None:
    """Use a PDF title when available, otherwise clean the source filename."""

    title = getattr(metadata, "title", None) if metadata else None
    if isinstance(title, str) and title.strip() and title.strip().lower() != "untitled":
        return " ".join(title.split())
    stem = re.sub(r"^.+?\s-\s\d{4}\s-\s", "", pdf_path.stem)
    stem = " ".join(stem.split()).strip(" -")
    return stem or None


def split_page_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split one PDF page into readable overlapping text chunks.

    Parameters
    ----------
    text : str
        Text extracted from one PDF page.
    chunk_size : int
        Maximum number of characters per chunk.
    overlap : int
        Characters repeated between neighbouring chunks.

    Returns
    -------
    list[str]
        Nonempty chunks that never cross a PDF page boundary.
    """

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap smaller than chunk_size.")
    normalized = " ".join(text.split())
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        # 2.1 – End on a word boundary in the latter half of the chunk when
        # possible. This avoids creating an uninformative short first fragment.
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        # Note: ``start + 1`` ensures progress even when whitespace is unusual.
        start = max(end - overlap, start + 1)
    return chunks


def make_chunk(
    paper_id: str,
    source_filename: str,
    title: str | None,
    doi: str | None,
    page: int,
    chunk_number: int,
    text: str,
) -> dict[str, Any]:
    """Create one Chroma record containing text and its citation metadata."""

    # 2.2 – Include the page, chunk number, and text in the hash so every stored
    # passage receives a repeatable ID.
    identity = f"{paper_id}|{page}|{chunk_number}|{text}"
    chunk_id = "chunk-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "source_filename": source_filename,
        "title": title,
        "doi": doi,
        "page": page,
        "text": text,
    }


def extract_pdf(pdf_path: Path, source_root: Path = SOURCE_PDF_DIR) -> tuple[PaperRecord, list[dict[str, Any]]]:
    """Extract one PDF and preserve one-based PDF page numbers for citations.

    Parameters
    ----------
    pdf_path : Path
        Source PDF to process.
    source_root : Path
        Root used to store a reproducible relative path.

    Returns
    -------
    tuple
        Paper summary plus Chroma-ready passage records.
    """

    reader = PdfReader(str(pdf_path))
    relative_path = pdf_path.relative_to(source_root).as_posix()
    page_texts: list[tuple[int, str]] = []
    # 3.1 – Preserve one-based PDF page numbers because these become user citations.
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            page_texts.append((page_number, text))
    # 3.2 – Look for a DOI in PDF metadata first, then within the opening pages.
    sample = "\n".join(text for _, text in page_texts[:3])
    metadata_doi = None
    if reader.metadata:
        metadata_doi = normalize_doi(reader.metadata.get("/doi") or reader.metadata.get("/DOI"))
    doi = metadata_doi or normalize_doi(sample)
    title = clean_title(pdf_path, reader.metadata)
    paper_id = stable_paper_id(relative_path, doi)
    # 3.3 – Chunk each page separately so a citation never spans two PDF pages.
    chunks: list[dict[str, Any]] = []
    for page_number, text in page_texts:
        for chunk_number, chunk_text in enumerate(
            split_page_text(text, CHUNK_SIZE, CHUNK_OVERLAP), start=1
        ):
            chunks.append(
                make_chunk(
                    paper_id,
                    pdf_path.name,
                    title,
                    doi,
                    page_number,
                    chunk_number,
                    chunk_text,
                )
            )
    paper = PaperRecord(
        paper_id=paper_id,
        source_filename=pdf_path.name,
        relative_path=relative_path,
        title=title,
        doi=doi,
        pages_extracted=len(page_texts),
        chunk_count=len(chunks),
    )
    return paper, chunks


def batches(items: list[dict[str, Any]], size: int = 64) -> Iterable[list[dict[str, Any]]]:
    """Divide passage records into manageable embedding and insertion groups."""

    for start in range(0, len(items), size):
        yield items[start : start + size]


def write_manifest(papers: list[PaperRecord], failures: list[dict[str, str]]) -> None:
    """Write a local JSON summary of indexed papers and extraction failures."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "collection_id": COLLECTION_NAME,
        "collection_name": COLLECTION_DISPLAY_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "papers": [asdict(paper) for paper in papers],
        "extraction_failures": failures,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def persist_chunks(chunks: list[dict[str, Any]]) -> None:
    """Recreate the Chroma collection and insert every extracted passage."""

    if not chunks:
        raise RuntimeError("No text chunks were extracted; the index was not changed.")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # 4.1 – Delete the old named collection before rebuilding it. This prevents
    # duplicate chunks when the script is run more than once.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"description": f"Axon local library: {COLLECTION_DISPLAY_NAME}"},
    )
    # 4.2 – Embedding and insertion use the same batch so each vector remains aligned
    # with its document, stable ID, and metadata dictionary.
    for batch in batches(chunks):
        embeddings = embed_texts([item["text"] for item in batch])
        collection.add(
            ids=[item["chunk_id"] for item in batch],
            documents=[item["text"] for item in batch],
            embeddings=embeddings,
            metadatas=[
                {
                    "paper_id": item["paper_id"],
                    "source_filename": item["source_filename"],
                    "title": item["title"] or "",
                    "doi": item["doi"] or "",
                    "page": item["page"],
                }
                for item in batch
            ],
        )


def build_corpus() -> dict[str, Any]:
    """Extract every local PDF, persist its chunks, and return the build counts."""

    # 5.1 – Process each PDF independently so one extraction failure does not hide
    # successfully processed papers from the final report.
    pdf_paths = sorted(SOURCE_PDF_DIR.rglob("*.pdf"))
    papers: list[PaperRecord] = []
    chunks: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for pdf_path in pdf_paths:
        try:
            paper, paper_chunks = extract_pdf(pdf_path)
            papers.append(paper)
            chunks.extend(paper_chunks)
        except Exception as exc:
            failures.append({"file": pdf_path.name, "error": str(exc)})
    # Checkpoint: write the extraction summary, persist all successful chunks, and
    # return counts that can be compared with the expected corpus totals.
    write_manifest(papers, failures)
    persist_chunks(chunks)
    report = {
        "pdfs_found": len(pdf_paths),
        "papers_indexed": len(papers),
        "chunks_created": len(chunks),
        "extraction_failures": len(failures),
        "missing_identifiers": sum(paper.doi is None for paper in papers),
        "database_path": str(CHROMA_DIR),
    }
    return report


def main() -> None:
    """Run the corpus build and print its completion counts."""

    report = build_corpus()
    print("Axon corpus indexing report")
    for label, value in report.items():
        print(f"- {label.replace('_', ' ').title()}: {value}")


if __name__ == "__main__":
    main()
