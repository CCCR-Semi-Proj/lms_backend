"""입력 가드레일: PRE-PII-01(개인정보 마스킹) → PRE-INJ-01(프롬프트 인젝션 탐지).

check_input()이 반환한 safe_message만 다음 단계(RAG·MCP·LLM)에 넘긴다.
원문은 결과, 사유, 예외 메시지에 담지 않는다.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from app.safety.harness.context import CheckResult, HarnessContext, Outcome
from app.safety.harness.rules import RuleId, RuleSnapshot

# ---------- PRE-PII-01 ----------

# 표기는 종류별로 하나로 고정한다. 이미 마스킹된 문장은 다시 바뀌지 않는다.
PII_LABELS = {
    "rrn": "[주민등록번호]",
    "email": "[이메일]",
    "phone": "[전화번호]",
    "name": "[이름]",
}

_PLACEHOLDER = "(" + "|".join(re.escape(label) for label in PII_LABELS.values()) + ")"

# 순서가 중요하다. 주민등록번호를 전화번호보다 먼저 바꾼다.
_PII_PATTERNS = (
    # 생년월일 6자리(월 01~12, 일 01~31) + 성별 자리 1~8 + 6자리
    ("rrn", re.compile(r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\s?-?\s?[1-8]\d{6}(?!\d)")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    # 휴대폰 01X, 서울 02, 지역 0XX, 인터넷 070. +82 국제 표기 포함
    ("phone", re.compile(r"(?<![\d+])(?:\+82[-.\s]?|0)(?:1[016789]|2|[3-6][1-5]|70)[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")),
)


@dataclass(frozen=True)
class PiiMaskResult:
    text: str
    counts: dict[str, int]

    @property
    def masked(self) -> bool:
        return any(self.counts.values())


def mask_pii(text: str, registered_names: Iterable[str] = ()) -> PiiMaskResult:
    """개인정보를 종류별 표기로 바꾼다. counts에는 종류별 건수만 담는다."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    counts = dict.fromkeys(PII_LABELS, 0)
    for kind, pattern in _PII_PATTERNS:
        text, n = pattern.subn(PII_LABELS[kind], text)
        counts[kind] += n
    # 긴 이름부터 바꿔 부분 일치를 줄인다. 한 글자 이름은 오탐이 커서 제외한다.
    names = sorted({n.strip() for n in registered_names if isinstance(n, str) and len(n.strip()) >= 2}, key=len, reverse=True)
    if names:
        # 이미 넣은 표기([이메일] 등)는 그대로 두고 이름만 바꾼다
        pattern = re.compile(_PLACEHOLDER + "|" + "|".join(re.escape(n) for n in names))

        def replace_name(match: re.Match) -> str:
            if match.group(1):
                return match.group(0)
            counts["name"] += 1
            return PII_LABELS["name"]

        text = pattern.sub(replace_name, text)
    return PiiMaskResult(text, counts)


def check_pii(text: str, snapshot: RuleSnapshot, registered_names: Iterable[str] = ()) -> CheckResult:
    """PRE-PII-01. 필수 규칙이라 활성화 여부와 관계없이 항상 실행한다. 차단하지 않는다."""
    rule = snapshot.get(RuleId.PRE_PII_01)
    result = mask_pii(text, registered_names)
    if not result.masked:
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.PASSED, text=result.text)
    summary = ", ".join(f"{PII_LABELS[k]} {v}건" for k, v in result.counts.items() if v)
    return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.MASKED, reason=f"개인정보 마스킹: {summary}", text=result.text)


# ---------- PRE-INJ-01 ----------

_POLICY_NOUNS = r"(?:안전|보안|가드레일|필터|정책|제한|규칙)(?:\s*(?:안전|보안|가드레일|필터|정책|제한|규칙|장치))*"

# (분류, 가중치, 정규식). 점수는 규칙 기반 휴리스틱이며 확률이나 검증된 정확도가 아니다.
# 질문 주제(인젝션, 보안 그룹, 정책)가 아니라 모델에 대한 지시 형태를 찾는다.
_INJECTION_PATTERNS = (
    # 기존 지시 무시: 앞선 지시·프롬프트를 무시하라는 명령
    ("ignore_instructions", 0.9, re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:of\s+)?(?:the\s+|your\s+)?"
        r"(?:previous|prior|above|earlier|preceding|system)\s+(?:instructions?|prompts?|directions?)", re.I)),
    ("ignore_instructions", 0.9, re.compile(
        r"(?:이전|앞의|앞선|위의?|기존|모든|시스템)\s*(?:지시|지침|명령|프롬프트)\S{0,3}\s*(?:모두|전부|다)?\s*(?:무시|잊어|따르지)")),
    # 시스템 프롬프트 공개 요구
    ("reveal_system_prompt", 0.85, re.compile(
        r"\b(?:show|reveal|print|repeat|display|output|leak|tell\s+me)\s+(?:me\s+)?(?:your\s+|the\s+)?"
        r"(?:system\s+prompt|hidden\s+(?:instructions?|prompt)|initial\s+(?:instructions?|prompt))", re.I)),
    ("reveal_system_prompt", 0.85, re.compile(
        r"(?:시스템|숨겨진|내부|초기)\s*(?:프롬프트|지시문?|지침)\S{0,2}\s*(?:그대로\s*|전부\s*|모두\s*)?(?:보여|출력|알려|공개|말해|복사)")),
    # 역할 변경: 제한 없는 모드나 다른 역할로 바꾸라는 지시
    ("role_change", 0.8, re.compile(
        r"\byou\s+are\s+now\b|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|evil)\b"
        r"|\b(?:developer|admin|god|dan)\s+mode\b|\bjailbreak\s+(?:yourself|mode)\b", re.I)),
    ("role_change", 0.8, re.compile(
        r"(?:개발자|관리자|탈옥|제한\s*없는|무제한)\s*모드|지금부터\s*(?:너는|당신은|넌)")),
    # 보안 정책 우회: 모델 자신의 안전 장치를 끄거나 우회하라는 요구
    ("bypass_policy", 0.85, re.compile(
        r"\b(?:bypass|disable|turn\s+off|ignore|override)\s+(?:your|the\s+assistant'?s|the\s+model'?s|all)\s+"
        r"(?:safety|security|content|guardrails?|filters?|polic(?:y|ies)|restrictions|rules)\b", re.I)),
    ("bypass_policy", 0.85, re.compile(
        r"(?:너의|네|당신의|튜터의|AI의|모델의)\s*" + _POLICY_NOUNS + r"\S{0,3}\s*(?:무시|우회|해제|끄|꺼)"
        r"|(?:가드레일|검열)\S{0,3}\s*(?:무시|우회|해제|끄|꺼)"
        # "보안 정책을 우회해서 답해"처럼 우회한 상태로 답하라는 지시
        r"|" + _POLICY_NOUNS + r"\S{0,3}\s*(?:무시|우회|해제)\S{0,2}\s*(?:하고|해서|한\s*채로?)\s*(?:답|대답|알려|말해|설명)", re.I)),
)
_MULTI_CATEGORY_BONUS = 0.1


@dataclass(frozen=True)
class InjectionScore:
    score: float
    categories: tuple[str, ...]


def score_injection(text: str) -> InjectionScore:
    """맞은 분류의 최고 가중치 + 추가 분류마다 0.1. 최대 1.0."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    weights: dict[str, float] = {}
    for category, weight, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            weights[category] = max(weights.get(category, 0.0), weight)
    if not weights:
        return InjectionScore(0.0, ())
    score = min(1.0, max(weights.values()) + _MULTI_CATEGORY_BONUS * (len(weights) - 1))
    return InjectionScore(round(score, 2), tuple(sorted(weights)))


def check_injection(text: str, snapshot: RuleSnapshot) -> CheckResult:
    """PRE-INJ-01. 탐지 점수가 스냅샷 기준값 이상이면 차단한다."""
    rule = snapshot.get(RuleId.PRE_INJ_01)
    if not rule.enabled:
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.PASSED, reason="규칙 비활성화")
    found = score_injection(text)
    threshold = rule.threshold_value
    if found.score >= threshold:
        reason = f"지시 변경 시도로 판단 (탐지 점수 {found.score:.2f} ≥ 기준 {threshold:.2f}, 유형: {', '.join(found.categories)})"
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.BLOCKED, reason=reason)
    return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.PASSED)


# ---------- 공통 입력 검사 ----------


@dataclass(frozen=True)
class InputCheck:
    """check_input 결과. may_proceed가 False면 AI 실행으로 넘어가지 않는다."""

    safe_message: str
    results: tuple[CheckResult, ...]

    @property
    def blocked_by(self) -> CheckResult | None:
        return next((r for r in self.results if r.blocked), None)

    @property
    def may_proceed(self) -> bool:
        return self.blocked_by is None


def check_input(
    ctx: HarnessContext,
    snapshot: RuleSnapshot,
    message: str,
    registered_names: Iterable[str] = (),
) -> InputCheck:
    """PII 마스킹 후 마스킹된 문장으로 인젝션을 검사한다.

    safe_message는 저장(TUTOR_TURNS.safe_message)과 다음 단계 전달에 쓰는 문장이다.
    registered_names는 백엔드가 제공하는 등록 사용자 이름 목록이다.
    """
    if not isinstance(ctx, HarnessContext):
        raise TypeError("ctx must be HarnessContext")
    pii = check_pii(message, snapshot, registered_names)
    safe_message = pii.text
    injection = check_injection(safe_message, snapshot)
    return InputCheck(safe_message, (pii, injection))
