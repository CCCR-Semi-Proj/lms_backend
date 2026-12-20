import pytest

from app.ai.rag.chunking import (
    ChunkingConfig, DocMeta, chunk_document, chunk_markdown, chunk_pdf, chunk_plain, format_of,
)

META = DocMeta(doc_id="doc-a", doc_version=1, unit_id="u1", course_id="saa", title="문서")
MD = "# 제목 A\n\n" + "가나다 " * 60 + "\n\n# 제목 B\n\n" + "라마바 " * 60


@pytest.mark.parametrize("name, expected", [
    ("a.md", "markdown"), ("A.MARKDOWN", "markdown"), ("b.PDF", "pdf"), ("c.txt", "text"), ("noext", "text"),
])
def test_format_comes_from_the_extension(name, expected):
    assert format_of(name) == expected


def test_markdown_keeps_the_previous_behaviour():
    assert chunk_document(MD, META, doc_format="markdown") == chunk_markdown(MD, META)
    assert chunk_markdown(MD, META)[0].source["strategy"] == "heading"


def test_text_and_pageless_pdf_are_split_by_length():
    for doc_format in ("text", "pdf"):
        chunks = chunk_document(MD, META, doc_format=doc_format)
        assert chunks == chunk_plain(MD, META)
        assert {c.source["strategy"] for c in chunks} == {"fixed"}


def test_pdf_pages_lose_page_furniture_and_keep_page_numbers():
    pages = [f"교재 1장\n{word * 30}\nPage {n} of 4" for n, word in enumerate(["가가 ", "나나 ", "다다 ", "라라 "], 1)]
    chunks = chunk_document(pages, META, doc_format="pdf", config=ChunkingConfig(strategy="fixed", max_chars=100))
    assert not any("교재 1장" in c.text or "Page" in c.text for c in chunks)
    assert [c.chunk_no for c in chunks] == list(range(1, len(chunks) + 1))
    for c in chunks:
        first, last = c.text.split()[0], c.text.split()[-1]
        order = ["가가", "나나", "다다", "라라"]
        assert (c.source["page_start"], c.source["page_end"]) == (order.index(first) + 1, order.index(last) + 1)
    assert any(c.source["page_start"] < c.source["page_end"] for c in chunks)


def test_pdf_page_numbers_survive_an_empty_page():
    chunks = chunk_pdf(["", "본문"], META)
    assert [(c.text, c.source["page_start"]) for c in chunks] == [("본문", 2)]
    assert chunk_pdf(["", "  "], META) == []


@pytest.mark.parametrize("content, doc_format", [(["x"], "pdf"), ("x", "text")])
def test_heading_is_rejected_without_structure(content, doc_format):
    with pytest.raises(ValueError):
        chunk_document(content, META, doc_format=doc_format, config=ChunkingConfig(strategy="heading"))


def test_unknown_format_and_page_list_for_text_are_rejected():
    with pytest.raises(ValueError):
        chunk_document("x", META, doc_format="docx")
    with pytest.raises(ValueError):
        chunk_document(["x"], META, doc_format="text")
