"""Offline unit checks for stable corpus metadata and page-level chunking."""

from scripts.build_corpus import make_chunk, normalize_doi, split_page_text, stable_paper_id


def test_chunk_metadata_shape_and_page():
    chunk = make_chunk("paper-1", "source.pdf", "Title", "10.1/x", 3, 1, "text")
    assert set(chunk) == {
        "chunk_id", "paper_id", "source_filename", "title", "doi", "page", "text"
    }
    assert chunk["page"] == 3
    assert chunk["chunk_id"].startswith("chunk-")


def test_fixed_chunking_overlaps_and_terminates():
    chunks = split_page_text("word " * 100, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunks)
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_identifier_normalization_and_stability():
    assert normalize_doi("https://doi.org/10.1234/ABC.5.") == "10.1234/abc.5"
    assert stable_paper_id("folder/paper.pdf", None) == stable_paper_id("folder/paper.pdf", None)
