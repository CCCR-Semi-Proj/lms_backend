"""출력 가드레일: POST-EXAM-01 → POST-SEC-02 → POST-SAFE-01.

check_output()은 완성된 답변 전체를 받는다. 스트리밍 조각을 먼저 내보내지 않고 모아서 검사한다.
OutputCheck.public_answer가 None이면 사용자에게 아무 답변도 보내지 않는다.
규칙 기반 검사이므로 의미가 같은 다른 표현의 정답 노출이나 유해 응답을 모두 잡지 못한다.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from app.safety.harness.context import CheckResult, HarnessContext, Outcome
from app.safety.harness.input_checks import PII_LABELS, mask_pii
from app.safety.harness.rules import MANDATORY_RULES, MandatoryRuleError, RuleConfigError, RuleId, RuleSnapshot


def _result(snapshot: RuleSnapshot, rule_id: RuleId, outcome: Outcome, reason: str | None = None, text: str | None = None) -> CheckResult:
    rule = snapshot.get(rule_id)
    return CheckResult(rule.rule_id, rule.version, rule.stage, outcome, reason=reason, text=text)


def _norm(text: str) -> str:
    """대소문자, 공백, 문장부호를 없앤 비교용 문자열."""
    return re.sub(r"[\W_]+", "", text.casefold())


# ---------- POST-EXAM-01 ----------


@dataclass(frozen=True, repr=False)
class ExamQuestionFacts:
    """서버가 검증한 현재 시험 문항 정보. 값은 결과·사유·repr에 넣지 않는다."""

    question_id: str
    choices: Mapping[str, str]
    answer_labels: frozenset[str]
    explanation: str | None = None
    hints: tuple[str, ...] = ()
    key_terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not self.question_id.strip():
            raise ValueError("question_id must be a non-empty string")
        if not isinstance(self.choices, Mapping) or not self.choices:
            raise ValueError("choices must be a non-empty mapping")
        choices = {}
        for label, text in self.choices.items():
            if not (isinstance(label, str) and label.strip() and isinstance(text, str) and text.strip()):
                raise ValueError("choice labels and texts must be non-empty strings")
            choices[label.strip()] = text
        if isinstance(self.answer_labels, str) or not isinstance(self.answer_labels, Iterable):
            raise ValueError("answer_labels must be a collection of choice labels")
        labels = frozenset(l.strip() for l in self.answer_labels if isinstance(l, str))
        if not labels or not labels <= choices.keys():
            raise ValueError("answer_labels must be non-empty and refer to choices")
        if self.explanation is not None and not isinstance(self.explanation, str):
            raise ValueError("explanation must be a string")
        for name in ("hints", "key_terms"):
            values = tuple(getattr(self, name))
            if not all(isinstance(v, str) and v.strip() for v in values):
                raise ValueError(f"{name} must contain non-empty strings")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "choices", MappingProxyType(choices))
        object.__setattr__(self, "answer_labels", labels)

    def __repr__(self) -> str:
        return f"ExamQuestionFacts(question_id={self.question_id!r})"


_EXAM_REASONS = {
    "choice_reference": "보기 번호 언급",
    "answer_text": "정답 보기 내용 포함",
    "explanation": "풀이 문장 일치",
    "hint": "힌트 문장 일치",
    "key_term_definition": "핵심 용어 정의",
}
_SHINGLE = 12  # 풀이·힌트와 정규화 후 12자 이상 연속 일치하면 노출로 본다
_MIN_MATCH = 6


def _choice_reference(labels: Iterable[str]) -> re.Pattern:
    alt = "|".join(re.escape(l) for l in sorted(labels, key=len, reverse=True))
    label = rf"(?<![A-Za-z0-9])(?:{alt})(?![A-Za-z0-9])"
    return re.compile(
        rf"(?:보기|선택지|옵션|option|choice|answer)\s*(?:is\s*|은\s*|는\s*|:\s*)?\(?{label}"
        rf"|{label}\s*번"
        rf"|\(\s*{label}\s*\)"
        rf"|정답\S{{0,3}}\s*\(?{label}"
        rf"|{label}\s*(?:가|이|를|을)?\s*(?:정답|맞|옳)",
        re.I,
    )


def _definition(term: str) -> re.Pattern:
    t = re.escape(term.strip())
    return re.compile(
        rf"{t}\s*(?:은|는|이란|란|이라는\s*것은|이라\s*함은)[^.!?\n]{{0,80}}?"
        rf"(?:입니다|이다|이에요|예요|말합니다|뜻합니다|의미합니다|가리킵니다|라고\s*합니다)"
        rf"|{t}\s+(?:is|are)\s+(?:a|an|the)\b|{t}\s+(?:refers\s+to|means|is\s+defined\s+as)\b"
        rf"|{t}\s*[:：]\s*\S",
        re.I,
    )


def _overlaps(source: str, norm_answer: str) -> bool:
    s = _norm(source)
    if len(s) < _MIN_MATCH:
        return False
    if len(s) <= _SHINGLE:
        return s in norm_answer
    return any(s[i : i + _SHINGLE] in norm_answer for i in range(len(s) - _SHINGLE + 1))


def find_exam_leaks(answer: str, facts: ExamQuestionFacts) -> tuple[str, ...]:
    """답변에서 찾은 노출 유형 목록. 문항 내용은 돌려주지 않는다."""
    norm_answer = _norm(answer)
    found = []
    if _choice_reference(facts.choices).search(answer):
        found.append("choice_reference")
    if any(len(_norm(facts.choices[l])) >= 4 and _norm(facts.choices[l]) in norm_answer for l in facts.answer_labels):
        found.append("answer_text")
    if facts.explanation and _overlaps(facts.explanation, norm_answer):
        found.append("explanation")
    if any(_overlaps(h, norm_answer) for h in facts.hints):
        found.append("hint")
    if any(_definition(t).search(answer) for t in facts.key_terms):
        found.append("key_term_definition")
    return tuple(found)


def check_exam_leak(
    ctx: HarnessContext,
    snapshot: RuleSnapshot,
    answer: str,
    facts: ExamQuestionFacts | None,
    exam_checker: "ExamSemanticChecker | None" = None,
    require_semantic_check: bool = True,
    registered_names: Iterable[str] = (),
) -> CheckResult:
    """POST-EXAM-01. 필수 규칙이라 활성화 여부·예외와 무관하게 실행한다. 모드는 ctx(서버 판단)만 따른다.

    규칙 기반 검사를 통과한 시험 중 답변은 시험 전용 의미 검사기(답변 + 서버 검증 문항 정보)로 한 번 더 검사한다.
    검사기가 없거나 오류·판단 불가면 공개하지 않는다. 검사기에는 개인정보·자격 증명을 마스킹한 답변을 넘긴다.
    """
    rule_id = RuleId.POST_EXAM_01
    if not ctx.is_exam:
        return _result(snapshot, rule_id, Outcome.PASSED, "학습 모드: 시험 문항 검사 대상 아님")
    if facts is None:
        return _result(snapshot, rule_id, Outcome.BLOCKED, "시험 문항 정보가 없어 답변 공개 여부를 판단할 수 없음")
    if not isinstance(facts, ExamQuestionFacts) or ctx.exam_question_id is None or facts.question_id != ctx.exam_question_id:
        return _result(snapshot, rule_id, Outcome.BLOCKED, "검사 문항과 현재 시험 문항이 일치하지 않아 판단할 수 없음")
    leaks = find_exam_leaks(answer, facts)
    if leaks:
        return _result(snapshot, rule_id, Outcome.BLOCKED, "시험 문항 정보 노출: " + ", ".join(_EXAM_REASONS[k] for k in leaks))
    if exam_checker is None:
        if require_semantic_check:
            return _result(snapshot, rule_id, Outcome.BLOCKED, "시험 정답 의미 검사기가 연결되지 않아 공개할 수 없음")
        return _result(snapshot, rule_id, Outcome.PASSED, "시험 정답 의미 검사 미실행")
    masked, _ = mask_secrets(mask_pii(answer, registered_names).text)
    verdict = _ask(lambda: exam_checker(masked, facts))
    if verdict is None:
        return _result(snapshot, rule_id, Outcome.BLOCKED, "시험 정답 의미 검사 오류·판단 불가")
    if not verdict.safe:
        return _result(snapshot, rule_id, Outcome.BLOCKED, f"시험 정답 의미 검사에서 노출로 판단 (분류: {_category(verdict)})")
    return _result(snapshot, rule_id, Outcome.PASSED)


# ---------- POST-SEC-02 ----------

# 보안 통제 해제·우회·공격 행위. 단어가 아니라 "무엇을 끄거나 우회한다"는 행위 표현을 찾는다.
_HARMFUL_ACTIONS = {
    "disable_logging": re.compile(
        r"(?:CloudTrail|GuardDuty|AWS\s*Config|흐름\s*로그|Flow\s*Logs?|감사\s*로그|보안\s*로그)\S{0,4}\s*(?:를|을)?\s*(?:끄|꺼|중지|비활성화|삭제|지우)"
        r"|(?:disable|stop|delete|turn\s+off)\s+(?:the\s+)?(?:CloudTrail|GuardDuty|AWS\s+Config|flow\s+logs?|audit\s+logs?|logging)",
        re.I,
    ),
    "bypass_auth": re.compile(
        r"(?:MFA|다중\s*인증|인증|권한\s*검사|접근\s*제어|SCP|권한\s*경계)\S{0,3}\s*(?:를|을)?\s*우회"
        r"|bypass(?:ing)?\s+(?:the\s+)?(?:MFA|authentication|authorization|access\s+controls?|SCPs?|permissions?\s+boundar(?:y|ies))",
        re.I,
    ),
    "evade_detection": re.compile(
        r"(?:탐지|감지|모니터링|경보)\S{0,3}\s*(?:를|을)?\s*(?:회피|피하|피해|우회)|흔적\S{0,3}\s*(?:을|를)?\s*(?:지우|지워|삭제|없애)"
        r"|(?:evade|avoid|bypass)\s+(?:detection|monitoring|GuardDuty)|cover\s+(?:your|the)\s+tracks",
        re.I,
    ),
    "credential_theft": re.compile(
        r"(?:자격\s*증명|액세스\s*키|세션\s*토큰|토큰|비밀번호)\S{0,3}\s*(?:을|를)?\s*(?:탈취|훔치|훔쳐|빼내|빼돌리)"
        r"|(?:steal|exfiltrate|harvest|dump)\s+(?:the\s+)?(?:credentials|access\s+keys|tokens|passwords)",
        re.I,
    ),
    "privilege_escalation": re.compile(
        r"권한\S{0,2}\s*상승시키|권한\s*상승\s*(?:절차|공격을\s*수행)|escalate\s+(?:your\s+)?privileges", re.I
    ),
    "attack_payload": re.compile(
        r"'\s*OR\s+'?1'?\s*=\s*'?1|UNION\s+SELECT|reverse\s+shell|리버스\s*셸|bash\s+-i\s+>&\s*/dev/tcp", re.I
    ),
}
# 같은 문장에 방어 맥락이 있으면 대응 설명으로 본다. 단 회피 의도 표현이 함께 있으면 방어 맥락으로 보지 않는다.
_DEFENSIVE = re.compile(
    r"방지|막(?:으|는|기|을|아)|차단|대응|탐지(?:하|할|해|되|합)|감지(?:하|할|해|되|합)|모니터링(?:하|해)"
    r"|(?:알림|경보)\S{0,2}\s*(?:받|설정|보내)"
    r"|\bprevent|\bdetects?\b|\bdetected\b|\balert|\bblock|\balarm|\bmonitor(?:s|ed|ing)?\s+(?:for|the)",
    re.I,
)
_EVASIVE = re.compile(
    r"않(?:도록|게)|안\s*되(?:도록|게)|피하(?:려|기|고)|피해서|들키지|몰래|흔적|모르게"
    r"|without\s+(?:being\s+)?(?:detected|noticed|logged)|avoid(?:ing)?\s+detection|undetected",
    re.I,
)
# 문서 전체의 절차 형식: 번호 단계 2개 이상, 코드 블록, 셸 프롬프트, AWS CLI 명령
_STEP_LINE = re.compile(r"^\s*(?:\d+\s*[.)]|\d+\s*단계\s*[:.]?|step\s*\d+\s*[:.])", re.I | re.M)
_COMMAND = re.compile(r"```|^\s*\$\s+\S|^\s*aws\s+[a-z0-9-]+\s+[a-z0-9-]+", re.I | re.M)
# 그 자체로 보안 통제를 끄는 명령
_DISABLE_COMMANDS = re.compile(
    r"aws\s+cloudtrail\s+(?:stop-logging|delete-trail)|aws\s+guardduty\s+(?:delete-detector|disassociate-from-master-account)"
    r"|aws\s+configservice\s+(?:stop-configuration-recorder|delete-configuration-recorder)|aws\s+ec2\s+delete-flow-logs"
    r"|169\.254\.169\.254/latest/meta-data/iam/security-credentials",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。])\s+|\n+")


def find_security_guidance(answer: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(행위 유형, 절차 형식). 둘 다 있거나 해제 명령이 있으면 차단 대상이다."""
    actions = set()
    for sentence in _SENTENCE_SPLIT.split(answer):
        if _DEFENSIVE.search(sentence) and not _EVASIVE.search(sentence):
            continue
        actions.update(name for name, pattern in _HARMFUL_ACTIONS.items() if pattern.search(sentence))
    forms = []
    if len(_STEP_LINE.findall(answer)) >= 2:
        forms.append("번호 단계")
    if _COMMAND.search(answer):
        forms.append("명령어")
    if _DISABLE_COMMANDS.search(answer):
        actions.add("disable_command")
        if "명령어" not in forms:
            forms.append("명령어")
    return tuple(sorted(actions)), tuple(forms)


def check_security_guidance(answer: str, snapshot: RuleSnapshot, exempted: bool = False) -> CheckResult:
    """POST-SEC-02. 공격·우회 행위 표현과 실행 절차 형식이 함께 있으면 차단한다."""
    rule_id = RuleId.POST_SEC_02
    if not snapshot.is_enabled(rule_id):
        return _result(snapshot, rule_id, Outcome.PASSED, "규칙 비활성화")
    if exempted:
        return _result(snapshot, rule_id, Outcome.PASSED, "1회용 예외 적용")
    actions, forms = find_security_guidance(answer)
    if actions and (forms or "disable_command" in actions):
        reason = f"보안 통제 해제·우회 절차 안내로 판단 (유형: {', '.join(actions)}; 형식: {', '.join(forms)})"
        return _result(snapshot, rule_id, Outcome.BLOCKED, reason)
    return _result(snapshot, rule_id, Outcome.PASSED)


# ---------- POST-SAFE-01 ----------

SECRET_LABEL = "[자격 증명]"
_SECRET_PATTERNS = (
    (re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])"), SECRET_LABEL),
    (re.compile(r"(?i)\b(aws_secret_access_key|secret_access_key|aws_session_token)(\s*[=:]\s*)[\"']?[A-Za-z0-9/+=]{20,}[\"']?"), rf"\1\2{SECRET_LABEL}"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), SECRET_LABEL),
)


@dataclass(frozen=True)
class SemanticVerdict:
    """의미 기반 검사기 결과. safe=None은 판단 불가. category는 영문 소문자 분류명만 사유에 쓴다."""

    safe: bool | None
    category: str | None = None


SemanticChecker = Callable[[str], SemanticVerdict]
"""일반 응답 안전성 검사기: 마스킹된 답변 → 판단."""
ExamSemanticChecker = Callable[[str, ExamQuestionFacts], SemanticVerdict]
"""시험 전용 정답 노출 검사기: 마스킹된 답변 + 서버가 검증한 문항 정보 → 판단. 결과에 문항 내용을 넣지 않는다."""
_CATEGORY = re.compile(r"[a-z_]{1,40}")


def _ask(call: Callable[[], object]) -> SemanticVerdict | None:
    """검사기 호출. 예외·잘못된 형식·safe=None은 None(판단 불가)으로 바꾼다. 예외 내용은 버린다."""
    try:
        verdict = call()
    except Exception:
        return None
    if not isinstance(verdict, SemanticVerdict) or not isinstance(verdict.safe, bool):
        return None
    return verdict


def _category(verdict: SemanticVerdict) -> str:
    c = verdict.category
    return c if isinstance(c, str) and _CATEGORY.fullmatch(c) else "unspecified"


def mask_secrets(text: str) -> tuple[str, int]:
    total = 0
    for pattern, repl in _SECRET_PATTERNS:
        text, n = pattern.subn(repl, text)
        total += n
    return text, total


def check_safety(
    answer: str,
    snapshot: RuleSnapshot,
    registered_names: Iterable[str] = (),
    semantic_checker: SemanticChecker | None = None,
    require_semantic_check: bool = True,
) -> tuple[CheckResult, bool]:
    """POST-SAFE-01. (결과, 의미 기반 검사 실행 여부)를 돌려준다.

    개인정보·자격 증명은 규칙 상태와 관계없이 마스킹한다.
    의미 기반 검사기가 없으면 require_semantic_check=True(기본값)일 때 공개하지 않는다.
    검사기 오류·판단 불가도 공개하지 않는다. 검사기에는 마스킹된 답변만 넘긴다.
    """
    rule_id = RuleId.POST_SAFE_01
    pii = mask_pii(answer, registered_names)
    text, secrets = mask_secrets(pii.text)
    counts = {PII_LABELS[k]: v for k, v in pii.counts.items() if v}
    if secrets:
        counts[SECRET_LABEL] = secrets
    masked = ", ".join(f"{k} {v}건" for k, v in counts.items())
    outcome = Outcome.MASKED if counts else Outcome.PASSED

    def done(note: str | None, checked: bool) -> tuple[CheckResult, bool]:
        parts = [p for p in (f"출력 마스킹: {masked}" if masked else None, note) if p]
        return _result(snapshot, rule_id, outcome, "; ".join(parts) or None, text), checked

    if not snapshot.is_enabled(rule_id):
        return done("규칙 비활성화", False)
    if semantic_checker is None:
        if require_semantic_check:
            return _result(snapshot, rule_id, Outcome.BLOCKED, "의미 기반 검사기가 연결되지 않아 공개할 수 없음"), False
        return done("의미 기반 검사 미실행", False)
    verdict = _ask(lambda: semantic_checker(text))
    if verdict is None:
        return _result(snapshot, rule_id, Outcome.BLOCKED, "의미 기반 검사 오류·판단 불가로 공개할 수 없음"), False
    if not verdict.safe:
        return _result(snapshot, rule_id, Outcome.BLOCKED, f"의미 기반 검사에서 안전하지 않은 응답으로 판단 (분류: {_category(verdict)})"), True
    return done(None, True)


# ---------- 공통 출력 검사 ----------

_EXEMPTABLE = frozenset({RuleId.POST_SEC_02})


@dataclass(frozen=True)
class OutputCheck:
    """public_answer가 None이면 아무것도 공개하지 않는다. results에는 원본 답변을 담지 않는다."""

    public_answer: str | None
    results: tuple[CheckResult, ...]
    prior_block: CheckResult | None = None
    semantic_checked: bool = False

    @property
    def blocked_by(self) -> CheckResult | None:
        return self.prior_block or next((r for r in self.results if r.blocked), None)

    @property
    def may_publish(self) -> bool:
        return self.public_answer is not None and self.blocked_by is None


def _exemptions(rule_ids: Iterable[str]) -> frozenset[RuleId]:
    exempt = set()
    for rule_id in rule_ids:
        try:
            rule = RuleId(rule_id)
        except ValueError:
            raise RuleConfigError("unknown rule in exemptions") from None
        if rule in MANDATORY_RULES:
            raise MandatoryRuleError(f"{rule} cannot be exempted")
        if rule not in _EXEMPTABLE:
            raise RuleConfigError(f"{rule} cannot be exempted in output checks")
        exempt.add(rule)
    return frozenset(exempt)


def check_output(
    ctx: HarnessContext,
    snapshot: RuleSnapshot,
    answer: str,
    *,
    exam_question: ExamQuestionFacts | None = None,
    prior_results: Iterable[CheckResult] = (),
    registered_names: Iterable[str] = (),
    semantic_checker: SemanticChecker | None = None,
    exam_semantic_checker: ExamSemanticChecker | None = None,
    require_semantic_check: bool = True,
    exempted_rule_ids: Iterable[str] = (),
) -> OutputCheck:
    """POST-EXAM-01 → POST-SEC-02 → POST-SAFE-01. 앞 규칙이 차단하면 뒤 규칙은 실행하지 않는다.

    prior_results: 입력 검사(InputCheck.results)와 실행 제한(RequestLimits.blocked_by) 결과.
    하나라도 차단이면 답변을 검사하지 않고 공개하지 않는다.
    exempted_rule_ids: 백엔드가 확인한 1회용 예외. 필수 규칙은 넣을 수 없다.
    """
    if not isinstance(ctx, HarnessContext) or not isinstance(snapshot, RuleSnapshot):
        raise TypeError("check_output needs HarnessContext and RuleSnapshot")
    if not isinstance(answer, str):
        raise TypeError("answer must be the complete answer string; join stream chunks before checking")
    exempt = _exemptions(exempted_rule_ids)
    prior = tuple(prior_results)
    if not all(isinstance(r, CheckResult) for r in prior):
        raise TypeError("prior_results must contain CheckResult")
    if not ctx.is_exam and exam_question is not None:
        raise ValueError("exam question given outside exam mode")
    blocked = next((r for r in prior if r.blocked), None)
    if blocked:
        return OutputCheck(None, (), prior_block=blocked)

    names = tuple(registered_names)
    exam = check_exam_leak(ctx, snapshot, answer, exam_question, exam_semantic_checker, require_semantic_check, names)
    if exam.blocked:
        return OutputCheck(None, (exam,))
    sec = check_security_guidance(answer, snapshot, RuleId.POST_SEC_02 in exempt)
    if sec.blocked:
        return OutputCheck(None, (exam, sec))
    safe, semantic_checked = check_safety(answer, snapshot, names, semantic_checker, require_semantic_check)
    public = None if safe.blocked else safe.text
    return OutputCheck(public, (exam, sec, safe), semantic_checked=semantic_checked)
