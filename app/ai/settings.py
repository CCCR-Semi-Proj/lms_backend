"""검색 설정을 환경 변수에서 읽는다. 기본값은 평가(#72)로 정한 값이다.

| 변수 | 기본값 | 바꾸면 |
|---|---|---|
| LMS_CHUNK_MAX_CHARS | 300 | 문서를 다시 처리해야 적용 |
| LMS_CHUNK_OVERLAP_CHARS | 60 (크기가 작으면 크기의 1/5) | 문서를 다시 처리해야 적용 |
| LMS_RETRIEVAL_TOP_K | 6 | 다음 요청부터 |
| LMS_CONTEXT_TOKEN_BUDGET | 1000 | 다음 요청부터 |
| LMS_RETRIEVAL_MIN_SCORE | 임베딩 모델에 따라 | 다음 요청부터 |
| LMS_RETRIEVAL_KEYWORD | true | 다음 요청부터. false면 벡터 검색만 쓴다(키워드 검색을 끄는 되돌리기용) |

청크 설정은 마크다운이 아닌 문서(PDF, 평문)에만 쓴다. 마크다운의 제목 단위 분할은 평가하지 않아 그대로 둔다.
"""

import math
import os

from app.ai.rag.chunking import ChunkingConfig
from app.ai.tutor.models import TutorConfig

# 점수 분포는 모델마다 달라서 min_score는 모델과 묶인다. 평가하지 않은 모델은 거르지 않는다
MIN_SCORE_BY_MODEL = {"text-embedding-3-large": 0.30}


class SettingsError(RuntimeError):
    """환경 변수 값이 잘못됐다."""


def _number(name: str, default, cast, *, minimum):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a number") from None
    if not math.isfinite(value) or value < minimum:
        raise SettingsError(f"{name} must be at least {minimum}")
    return value


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise SettingsError(f"{name} must be true or false")


def load_tutor_config() -> TutorConfig:
    model = os.environ.get("LMS_EMBEDDING_MODEL", "").strip()
    defaults = TutorConfig()
    return TutorConfig(
        top_k=_number("LMS_RETRIEVAL_TOP_K", defaults.top_k, int, minimum=1),
        context_token_budget=_number("LMS_CONTEXT_TOKEN_BUDGET", defaults.context_token_budget, int, minimum=1),
        min_score=_number("LMS_RETRIEVAL_MIN_SCORE", MIN_SCORE_BY_MODEL.get(model, 0.0), float, minimum=-1.0),
        keyword_search=_flag("LMS_RETRIEVAL_KEYWORD", True),
    )


def load_chunking() -> ChunkingConfig:
    """마크다운이 아닌 문서의 청킹 설정."""
    max_chars = _number("LMS_CHUNK_MAX_CHARS", 300, int, minimum=20)
    overlap = _number("LMS_CHUNK_OVERLAP_CHARS", max_chars // 5, int, minimum=0)
    try:
        return ChunkingConfig(strategy="fixed", max_chars=max_chars, overlap_chars=overlap)
    except ValueError as exc:
        raise SettingsError(f"LMS_CHUNK_*: {exc}") from None
