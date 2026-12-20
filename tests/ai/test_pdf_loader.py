import unicodedata
from pathlib import Path

import pytest

from app.ai.eval.cases import CaseFileError
from app.ai.eval.pdf_loader import parse_name, strip_page_furniture


def test_parse_name_maps_chapter_to_ids_and_title():
    assert parse_name(Path("SAA-C03 교재 3장 · 보안 IAM.pdf")) == ("ch03", "u3", "보안 IAM")
    assert parse_name(Path("교재 10장 · 비용.pdf"))[:2] == ("ch10", "u10")


def test_parse_name_handles_decomposed_unicode_filenames():
    name = unicodedata.normalize("NFD", "교재 2장 · 네트워크.pdf")
    assert parse_name(Path(name)) == ("ch02", "u2", "네트워크")


def test_parse_name_requires_chapter_number():
    with pytest.raises(CaseFileError):
        parse_name(Path("notes.pdf"))


def test_strip_removes_page_marks_and_repeated_lines():
    pages = [
        ["문서 제목", "본문 A", "문서 제목", "Page 1 of 3"],
        ["본문 B", "문서 제목", "Page 2 of 3"],
        ["본문 C", "문서 제목", "Page 3 of 3"],
    ]
    assert strip_page_furniture(pages) == [["본문 A"], ["본문 B"], ["본문 C"]]


def test_strip_keeps_lines_in_short_documents():
    # 쪽이 3 미만이면 "반복"을 판단할 근거가 없으니 쪽 번호만 지운다
    pages = [["제목", "본문", "Page 1 of 2"], ["제목", "Page 2 of 2"]]
    assert strip_page_furniture(pages) == [["제목", "본문"], ["제목"]]
