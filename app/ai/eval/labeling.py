"""라벨(정답 구절)과 청크를 맞춰 보고, 문제 파일의 잘못을 미리 찾는다."""

import re
from collections.abc import Iterable, Sequence

from app.ai.eval.cases import EvalCase, EvalDocument, GoldPassage
from app.ai.tutor.ports import Chunk

_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """공백 차이(줄바꿈, 연속 공백)를 무시하려고 공백을 한 칸으로 줄인다."""
    return _SPACE.sub(" ", text).strip()


def chunk_matches(chunk: Chunk, gold: GoldPassage) -> bool:
    """청크가 정답 구절을 담고 있는가. 구절이 두 청크에 걸쳐 잘리면 어느 쪽도 맞지 않는다(청킹 문제로 본다)."""
    return chunk["doc_id"] == gold.doc_id and normalize(gold.quote) in normalize(chunk["text"])


def matched_gold(chunk: Chunk, case: EvalCase) -> list[GoldPassage]:
    return [g for g in case.gold if chunk_matches(chunk, g)]


def validate_cases(cases: Sequence[EvalCase], documents: Iterable[EvalDocument]) -> list[str]:
    """문제 파일의 오류 목록. 비어 있어야 평가를 돌릴 수 있다.

    라벨이 틀리면 지표가 조용히 나빠지므로 평가 전에 반드시 먼저 확인한다.
    """
    docs = {d.doc_id: d for d in documents}
    problems: list[str] = []
    seen: set[str] = set()
    for case in cases:
        where = f"[{case.id}]"
        if case.id in seen:
            problems.append(f"{where} id가 중복됩니다")
        seen.add(case.id)
        if not case.question.strip():
            problems.append(f"{where} 질문이 비어 있습니다")
        if not case.allowed_unit_ids:
            problems.append(f"{where} allowed_unit_ids가 비어 있습니다")
        if case.kind == "not_found" and case.gold:
            problems.append(f"{where} not_found 문제에는 gold가 없어야 합니다")
        if case.kind in ("answerable", "unit_locked") and not case.gold:
            problems.append(f"{where} {case.kind} 문제에는 gold가 필요합니다")
        for gold in case.gold:
            doc = docs.get(gold.doc_id)
            if doc is None:
                problems.append(f"{where} gold 문서 {gold.doc_id!r}가 평가용 문서에 없습니다")
                continue
            if not gold.quote.strip():
                problems.append(f"{where} gold quote가 비어 있습니다")
            elif normalize(gold.quote) not in normalize(doc.text):
                problems.append(f"{where} quote가 {gold.doc_id} 본문에 그대로 없습니다: {gold.quote[:30]!r}")
            inside = doc.unit_id in case.allowed_unit_ids
            if case.kind == "answerable" and not inside:
                problems.append(f"{where} answerable인데 gold 문서 단원 {doc.unit_id!r}가 허용 단원 밖입니다")
            if case.kind == "unit_locked" and inside:
                problems.append(f"{where} unit_locked인데 gold 문서 단원 {doc.unit_id!r}가 허용 단원 안입니다")
    return problems
