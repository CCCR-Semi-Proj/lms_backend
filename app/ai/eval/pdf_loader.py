"""PDF에서 평가용 문서를 읽는다. 텍스트만 뽑고 구조(제목)는 추정하지 않는다.

파일명에서 단원을 정한다: `... 3장 · 보안.pdf` → doc_id `ch03`, unit_id `u3`, title `보안`.
`pypdf`가 필요하다(uv 그룹 `eval`). 서비스 의존성이 아니다.

쪽마다 반복되는 머리말·꼬리말("Page 1 of 10", 문서 제목)은 지운다. 그대로 두면 모든 청크에 같은 문구가
섞여 검색 점수를 흐린다(chunking.strip_page_furniture). 제목 구조가 없으므로 PDF는 `fixed` 전략만 된다.
"""

import re
import unicodedata
from pathlib import Path

from app.ai.eval.cases import CaseFileError, EvalDocument
from app.ai.rag.chunking import strip_page_furniture

_CHAPTER = re.compile(r"(\d+)\s*장")


def _page_lines(path: Path) -> list[list[str]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 설치 안내
        raise CaseFileError("PDF를 읽으려면 `uv sync --group eval`로 pypdf를 설치하세요") from exc
    reader = PdfReader(str(path))
    return [[ln.rstrip() for ln in (page.extract_text() or "").splitlines()] for page in reader.pages]


def parse_name(path: Path) -> tuple[str, str, str]:
    """파일명 → (doc_id, unit_id, title)."""
    stem = unicodedata.normalize("NFC", path.stem)  # macOS 파일명은 자모가 분리돼 있다
    match = _CHAPTER.search(stem)
    if not match:
        raise CaseFileError(f"{path.name}: 파일명에서 'N장'을 찾지 못했습니다(단원 번호로 씁니다)")
    number = int(match.group(1))
    title = stem.split("·", 1)[1].strip() if "·" in stem else stem
    return f"ch{number:02d}", f"u{number}", title


def load_pdf(path: Path) -> EvalDocument:
    doc_id, unit_id, title = parse_name(path)
    pages = _page_lines(path)
    text = "\n".join(ln for page in strip_page_furniture(pages) for ln in page).strip()
    if not text:
        raise CaseFileError(f"{path.name}: 추출된 텍스트가 없습니다(스캔 이미지일 수 있습니다)")
    return EvalDocument(doc_id, unit_id, title, text, format="pdf", pages=tuple("\n".join(p) for p in pages))
