"""문서를 검색용 청크로 나눈다. 어떻게 나눌지는 문서 형식이 정한다.

진입점은 chunk_document다. 형식은 파일 확장자로 정한다(format_of).
- markdown(.md, .markdown): chunk_markdown. 아래 전략 중 설정한 것을 쓴다(기본 heading).
- pdf(쪽 목록): chunk_pdf. 머리말·꼬리말을 지우고 길이로 나누며 쪽 번호를 기록한다.
- text(그 밖, 그리고 쪽 정보 없이 문자열로 온 pdf): chunk_plain. 길이로만 나눈다.
PDF 파일에서 쪽별 텍스트를 뽑는 일은 이 모듈이 하지 않는다. 앞 단계가 한다.

순수 함수다. 같은 입력과 같은 설정이면 항상 같은 결과를 돌려준다. 그래서 같은 문서 버전을 다시 처리해도
`(doc_id, doc_version, chunk_no)`가 같은 청크를 가리키고 중복이 생기지 않는다.

청킹 방식은 ChunkingConfig로 바꾼다. 평가에서 설정만 바꿔 전체를 다시 나누고 점수를 비교할 수 있다.
설정의 지문(fingerprint)은 청크의 source에 남아 어느 설정으로 만든 청크인지 알 수 있다.

전략
- heading: `#` 소제목 단위로 나누고 긴 구간은 문단·목록·표·코드 블록 단위로 더 나눈다.
- fixed: 소제목과 무관하게 max_chars 길이로 자른다. 공백·줄바꿈에서 끊고 overlap_chars만큼 겹친다.
"""

import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import PurePath

# DB는 chunk_no >= 0을 허용한다. 명세와 프론트 예시가 1부터 쓰므로 1에서 시작한다(확정 전).
FIRST_CHUNK_NO = 1
STRATEGIES = ("heading", "fixed")
FORMATS = ("markdown", "pdf", "text")
_PAGE_MARK = re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE)

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class DocMeta:
    """청크가 속한 문서 정보. DOCUMENTS, DOCUMENT_VERSIONS의 값이다."""

    doc_id: str
    doc_version: int
    unit_id: str
    course_id: str
    title: str


@dataclass(frozen=True)
class ChunkingConfig:
    """청킹 설정. 값은 시작값이며 평가로 조정한다."""

    strategy: str = "heading"
    max_chars: int = 600  # 조각 하나의 최대 글자 수(소제목 줄 포함)
    min_chars: int | None = None  # heading 전략에서 이보다 짧은 조각은 다음 조각과 합친다. 생략하면 max_chars의 4분의 1
    overlap_chars: int = 0  # fixed 전략에서 앞 조각과 겹치는 글자 수
    include_heading: bool = True  # heading 전략에서 본문 앞에 "상위 소제목 > 소제목"을 붙일지

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {self.strategy!r}")
        for name in ("max_chars", "overlap_chars"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.max_chars < 20:
            raise ValueError("max_chars must be at least 20")
        if self.min_chars is None:
            object.__setattr__(self, "min_chars", self.max_chars // 4)  # 지문과 비교가 값으로 되도록 확정해 둔다
        if type(self.min_chars) is not int:
            raise ValueError("min_chars must be an integer")
        if not 0 <= self.min_chars <= self.max_chars:
            raise ValueError("min_chars must be between 0 and max_chars")
        if not 0 <= self.overlap_chars <= self.max_chars // 2:
            raise ValueError("overlap_chars must be between 0 and max_chars // 2")

    @property
    def fingerprint(self) -> str:
        """설정이 같으면 같은 값. 청크의 source에 기록한다."""
        raw = json.dumps(asdict(self), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class ChunkDraft:
    """저장 전 청크 한 개(DOCUMENT_CHUNKS 한 행에서 embedding을 뺀 것)."""

    doc_id: str
    doc_version: int
    unit_id: str
    course_id: str
    chunk_no: int
    text: str
    source: dict  # jsonb 객체: title, heading_path, strategy, chunking 등


def format_of(file_name: str) -> str:
    """파일 확장자로 문서 형식을 정한다. 모르는 확장자는 text다. 내용은 보지 않는다."""
    suffix = PurePath(file_name).suffix.lower()
    if suffix in {".md", ".markdown"}:
        return "markdown"
    return "pdf" if suffix == ".pdf" else "text"


def chunk_document(
    content: str | Sequence[str], meta: DocMeta, *, doc_format: str, config: ChunkingConfig | None = None,
) -> list[ChunkDraft]:
    """형식에 맞는 함수로 나눈다. content는 본문 문자열이고, pdf는 쪽별 텍스트 목록도 받는다.

    config를 생략하면 형식별 기본 설정을 쓴다. 평가에서는 config를 넘겨 비교한다.
    """
    if doc_format not in FORMATS:
        raise ValueError(f"doc_format must be one of {FORMATS}, got {doc_format!r}")
    if not isinstance(content, str):
        if doc_format != "pdf":
            raise ValueError("page lists are only supported for pdf")
        return chunk_pdf(content, meta, config)
    if doc_format == "markdown":
        return chunk_markdown(content, meta, config)
    return chunk_plain(content, meta, config)  # 쪽 정보가 없는 pdf도 평문으로 다룬다


def chunk_plain(text: str, meta: DocMeta, config: ChunkingConfig | None = None) -> list[ChunkDraft]:
    """구조를 가정하지 않고 길이로만 나눈다."""
    config = _fixed_only(config, "text")
    return chunk_markdown(text, meta, config)  # fixed 전략은 마크다운 문법을 해석하지 않는다


def chunk_pdf(pages: Sequence[str], meta: DocMeta, config: ChunkingConfig | None = None) -> list[ChunkDraft]:
    """쪽별 텍스트를 받아 머리말·꼬리말을 지우고 길이로 나눈다. source에 page_start, page_end를 남긴다(1부터)."""
    config = _fixed_only(config, "pdf")
    cleaned = strip_page_furniture([page.replace("\r\n", "\n").replace("\r", "\n").split("\n") for page in pages])
    parts: list[str] = []
    starts: list[int] = []  # parts[i]가 body에서 시작하는 위치
    numbers: list[int] = []  # parts[i]의 원래 쪽 번호. 빈 쪽이 있어도 번호는 유지한다
    offset = 0
    for number, lines in enumerate(cleaned, start=1):
        part = "\n".join(line.rstrip() for line in lines).strip()
        if part:
            parts.append(part)
            starts.append(offset)
            numbers.append(number)
            offset += len(part) + 1
    body = "\n".join(parts)
    base = {"title": meta.title, "strategy": config.strategy, "chunking": config.fingerprint, "heading_path": []}
    drafts = []
    for i, (text, start, end) in enumerate(_fixed_chunks(body, config)):
        first = start + len(body[start:end]) - len(body[start:end].lstrip())
        last = first + len(text) - 1
        source = {
            **base, "start": start, "end": end,
            "page_start": numbers[bisect_right(starts, first) - 1],
            "page_end": numbers[bisect_right(starts, last) - 1],
        }
        drafts.append(ChunkDraft(
            meta.doc_id, meta.doc_version, meta.unit_id, meta.course_id, FIRST_CHUNK_NO + i, text, source,
        ))
    return drafts


def strip_page_furniture(pages: list[list[str]]) -> list[list[str]]:
    """쪽 번호 표시와, 절반 이상의 쪽에 똑같이 나오는 줄(머리말·꼬리말)을 지운다. 3쪽 미만이면 번호만 지운다."""
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({ln.strip() for ln in lines if ln.strip()})
    repeated = {line for line, n in counts.items() if len(pages) >= 3 and n * 2 >= len(pages)}
    return [[ln for ln in lines if not _PAGE_MARK.match(ln) and ln.strip() not in repeated] for lines in pages]


def _fixed_only(config: ChunkingConfig | None, doc_format: str) -> ChunkingConfig:
    if config is None:
        return ChunkingConfig(strategy="fixed")
    if config.strategy != "fixed":
        raise ValueError(f"{doc_format} 문서는 fixed 전략만 지원합니다(제목 구조가 없습니다)")
    return config


def chunk_markdown(text: str, meta: DocMeta, config: ChunkingConfig | None = None) -> list[ChunkDraft]:
    """문서를 청크로 나눈다. 청크 번호는 FIRST_CHUNK_NO부터 문서 순서대로 붙는다."""
    config = config or ChunkingConfig()
    body = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not body:
        return []
    base = {"title": meta.title, "strategy": config.strategy, "chunking": config.fingerprint}
    pieces: list[tuple[str, dict]] = []
    if config.strategy == "heading":
        for path, section in _sections(body):
            for chunk_text in _heading_chunks(path, section, config):
                pieces.append((chunk_text, {**base, "heading_path": list(path)}))
        pieces = _merge_small(pieces, config)
    else:
        for chunk_text, start, end in _fixed_chunks(body, config):
            pieces.append((chunk_text, {**base, "heading_path": [], "start": start, "end": end}))
    return [
        ChunkDraft(meta.doc_id, meta.doc_version, meta.unit_id, meta.course_id, FIRST_CHUNK_NO + i, chunk_text, source)
        for i, (chunk_text, source) in enumerate(pieces)
    ]


# ---------- heading 전략 ----------


def _sections(body: str) -> list[tuple[tuple[str, ...], str]]:
    """소제목 구조로 (소제목 경로, 본문) 목록을 만든다. 코드 블록 안의 `#`은 소제목이 아니다."""
    sections: list[tuple[tuple[str, ...], str]] = []
    stack: list[tuple[int, str]] = []
    lines: list[str] = []
    path: tuple[str, ...] = ()
    in_fence = False

    def flush() -> None:
        content = "\n".join(lines).strip("\n")
        if content.strip():
            sections.append((path, content))

    for line in body.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
            lines.append(line)
            continue
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = tuple(t for _, t in stack)
            lines = []
        else:
            lines.append(line)
    flush()
    return sections


def _blocks(section: str) -> list[str]:
    """빈 줄로 나뉜 덩어리. 코드 블록은 안에 빈 줄이 있어도 한 덩어리로 둔다. 표와 목록은 이어진 줄이 한 덩어리다."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in section.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
            current.append(line)
        elif in_fence or line.strip():
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_long(block: str, limit: int) -> list[str]:
    """limit보다 긴 덩어리를 줄 단위로, 그래도 긴 줄은 글자 수로 나눈다."""
    if len(block) <= limit:
        return [block]
    parts: list[str] = []
    current = ""
    for line in block.split("\n"):
        while len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            cut = _cut_point(line, 0, limit)
            parts.append(line[:cut].rstrip())
            line = line[cut:].lstrip()
        if not current:
            current = line
        elif len(current) + 1 + len(line) <= limit:
            current += "\n" + line
        else:
            parts.append(current)
            current = line
    if current:
        parts.append(current)
    return parts


def _heading_chunks(path: tuple[str, ...], section: str, config: ChunkingConfig) -> list[str]:
    prefix = ""
    if config.include_heading and path:
        prefix = " > ".join(path)
        keep = config.max_chars // 3  # 소제목이 너무 길면 본문 자리를 빼앗지 않도록 앞을 줄인다
        if len(prefix) > keep:
            prefix = "…" + prefix[-(keep - 1):]
    limit = config.max_chars - (len(prefix) + 1 if prefix else 0)

    packed: list[str] = []
    current = ""
    for block in _blocks(section):
        for piece in _split_long(block, limit):
            if not current:
                current = piece
            elif len(current) + 2 + len(piece) <= limit:
                current += "\n\n" + piece
            else:
                packed.append(current)
                current = piece
    if current:
        packed.append(current)

    return [f"{prefix}\n{chunk}" if prefix else chunk for chunk in packed]


def _merge_small(pieces: list[tuple[str, dict]], config: ChunkingConfig) -> list[tuple[str, dict]]:
    """짧은 조각(한두 줄짜리 구간 등)을 다음 조각과 합친다. 합쳐도 max_chars 이내일 때만 합친다.

    합친 조각의 heading_path는 첫 조각의 경로이고, 포함한 모든 경로는 heading_paths에 남는다.
    """
    merged: list[tuple[str, dict]] = []
    for text, source in pieces:
        if merged and len(merged[-1][0]) < config.min_chars and len(merged[-1][0]) + 2 + len(text) <= config.max_chars:
            prev_text, prev_source = merged[-1]
            paths = prev_source.get("heading_paths") or [prev_source["heading_path"]]
            merged[-1] = (prev_text + "\n\n" + text, {**prev_source, "heading_paths": paths + [source["heading_path"]]})
        else:
            merged.append((text, source))
    return merged


# ---------- fixed 전략 ----------


def _cut_point(text: str, start: int, max_chars: int) -> int:
    """text[start:]를 max_chars 이내로 자를 위치. 끝쪽 20% 안에 줄바꿈이나 공백이 있으면 거기서 끊는다."""
    end = min(start + max_chars, len(text))
    if end >= len(text):
        return end
    window = start + int(max_chars * 0.8)
    cut = max(text.rfind("\n", window, end), text.rfind(" ", window, end))
    return cut if cut > start else end


def _fixed_chunks(body: str, config: ChunkingConfig) -> list[tuple[str, int, int]]:
    chunks: list[tuple[str, int, int]] = []
    start = 0
    while start < len(body):
        end = _cut_point(body, start, config.max_chars)
        piece = body[start:end].strip()
        if piece:
            chunks.append((piece, start, end))
        if end >= len(body):
            break
        start = max(end - config.overlap_chars, start + 1)
    return chunks
