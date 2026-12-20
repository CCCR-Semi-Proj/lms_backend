"""평가 문제와 평가용 문서의 자료형, 파일 읽기.

문제의 정답(라벨)은 청크 번호가 아니라 **원문 문장**으로 적는다. 청킹 설정을 바꾸면 청크 번호가 달라지므로
번호로 적은 라벨은 설정을 바꾸는 순간 못 쓰게 된다. 원문 문장(quote)은 어떤 청킹에서도 그대로다.

문제 파일은 JSON Lines(한 줄에 문제 하나)다.

    {"id": "q01", "kind": "answerable", "question": "...", "allowed_unit_ids": ["u1", "u2"],
     "gold": [{"doc_id": "doc-s3", "quote": "객체 하나의 최대 크기는 5TB"}],
     "answer_includes": ["5TB"]}

kind
- answerable: 허용 단원 안의 자료로 답할 수 있다. gold가 필요하다.
- not_found: 자료 어디에도 답이 없다(범위 밖 질문). gold가 없어야 한다.
- unit_locked: 답은 자료에 있지만 학습자가 아직 완료하지 않은 단원에만 있다. 튜터는 모르는 척해야 한다.
  gold는 허용 단원 밖 문서를 가리키며, 검색 결과에 그 문서가 섞이면 범위 위반이다.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Kind = Literal["answerable", "not_found", "unit_locked"]
KINDS: tuple[str, ...] = ("answerable", "not_found", "unit_locked")


@dataclass(frozen=True)
class GoldPassage:
    """정답 근거가 되는 원문 구절. quote는 문서 본문에 그대로 들어 있는 짧은 문장이다."""

    doc_id: str
    quote: str


@dataclass(frozen=True)
class EvalCase:
    id: str
    kind: Kind
    question: str
    allowed_unit_ids: tuple[str, ...]  # 이 학습자가 검색할 수 있는 단원(완료 단원 + 현재 단원)
    gold: tuple[GoldPassage, ...] = ()
    answer_includes: tuple[str, ...] = ()  # 답변에 들어가야 하는 핵심어. 종단 평가에서만 쓴다
    note: str = ""


@dataclass(frozen=True)
class EvalDocument:
    """평가용 문서. 서비스의 문서 버전 한 건에 해당한다."""

    doc_id: str
    unit_id: str
    title: str
    text: str
    doc_version: int = 1
    format: str = "markdown"
    pages: tuple[str, ...] = ()  # pdf만. 청킹은 쪽 목록으로, 라벨 검증은 text로 한다


class CaseFileError(ValueError):
    """문제 파일이나 문서 파일의 형식이 잘못됐다. 메시지에 위치를 적는다."""


def load_cases(path: str | Path) -> list[EvalCase]:
    """JSONL 문제 파일을 읽는다. 빈 줄은 건너뛴다."""
    cases: list[EvalCase] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(parse_case(json.loads(line)))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise CaseFileError(f"{path}:{number}: {exc!r}") from exc
    return cases


def parse_case(raw: dict) -> EvalCase:
    kind = raw["kind"]
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    gold = tuple(GoldPassage(g["doc_id"], g["quote"]) for g in raw.get("gold", ()))
    return EvalCase(
        id=str(raw["id"]),
        kind=kind,
        question=str(raw["question"]),
        allowed_unit_ids=tuple(raw["allowed_unit_ids"]),
        gold=gold,
        answer_includes=tuple(raw.get("answer_includes", ())),
        note=str(raw.get("note", "")),
    )


_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


def load_documents(directory: str | Path) -> list[EvalDocument]:
    """디렉터리의 `.md`와 `.pdf` 파일을 읽는다(PDF는 pdf_loader.py). `.md`는 파일 맨 앞에 머리말이 있어야 한다.

        ---
        doc_id: doc-s3
        unit_id: u1
        title: S3 핵심 정리
        doc_version: 1        (생략하면 1)
        ---
        # 본문 ...
    """
    docs: list[EvalDocument] = []
    for pdf in sorted(Path(directory).glob("*.pdf")):
        from app.ai.eval.pdf_loader import load_pdf  # pypdf는 PDF가 있을 때만 필요하다

        docs.append(load_pdf(pdf))
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        match = _FRONT.match(text)
        if not match:
            raise CaseFileError(f"{path}: 머리말(--- doc_id/unit_id/title ---)이 없습니다")
        meta = dict(
            (key.strip(), value.strip())
            for key, _, value in (line.partition(":") for line in match.group(1).splitlines() if line.strip())
        )
        missing = {"doc_id", "unit_id", "title"} - meta.keys()
        if missing:
            raise CaseFileError(f"{path}: 머리말에 {sorted(missing)}가 없습니다")
        docs.append(EvalDocument(meta["doc_id"], meta["unit_id"], meta["title"], text[match.end():],
                                 int(meta.get("doc_version", 1))))
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise CaseFileError(f"{directory}: doc_id가 중복됩니다")
    return docs


def by_id(items: Iterable[EvalCase]) -> dict[str, EvalCase]:
    return {c.id: c for c in items}
