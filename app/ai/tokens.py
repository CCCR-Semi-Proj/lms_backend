"""토큰 수 세기. 모델을 부르기 전의 판단(예약, 예산)은 모두 이 함수를 쓴다.

호출한 뒤의 정산과 기록은 여기서 세지 않고 모델 API가 알려 준 값을 쓴다.
OpenAI가 아닌 모델에서는 근사치다.

tiktoken은 인코딩 파일을 처음 한 번 내려받는다. 외부로 나갈 수 없는 환경에서는 이미지를 빌드할 때 받아 두고
TIKTOKEN_CACHE_DIR로 위치를 지정한다. 받지 못하면 글자 수를 토큰 수로 보고 경고를 남긴다.
"""

import logging
from functools import lru_cache

import tiktoken

DEFAULT_ENCODING = "o200k_base"
_log = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _encoding(model: str | None) -> tiktoken.Encoding:
    if model:
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:  # tiktoken이 모르는 모델 이름
            pass
    return tiktoken.get_encoding(DEFAULT_ENCODING)


def count_tokens(text: str, model: str | None = None) -> int:
    """text의 토큰 수. model을 생략하면 DEFAULT_ENCODING으로 센다."""
    try:
        encoding = _encoding(model)
    except Exception:  # 인코딩 파일을 받지 못했다. 실패는 캐시되지 않아 다음 호출에서 다시 시도한다
        _log.warning("tiktoken encoding unavailable; counting characters instead")
        return len(text)
    # 사용자 글에 <|endoftext|> 같은 문자열이 있어도 일반 글자로 센다
    return len(encoding.encode(text, disallowed_special=()))


def truncate_tokens(text: str, max_tokens: int, model: str | None = None) -> str:
    """text의 앞부분을 max_tokens 이하로 자른다. 인코딩을 받지 못하면 글자 수로 자른다."""
    try:
        encoding = _encoding(model)
    except Exception:
        _log.warning("tiktoken encoding unavailable; truncating by characters")
        return text[:max_tokens]
    ids = encoding.encode(text, disallowed_special=())
    if len(ids) <= max_tokens:
        return text
    # 한글 한 글자가 여러 토큰일 수 있어 경계에서 글자가 깨진다. 깨진 끝은 버린다
    return encoding.decode(ids[:max_tokens]).rstrip("\ufffd")
