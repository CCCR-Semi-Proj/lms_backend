"""하네스 규칙 정의, 규칙 버전, 요청 단위 스냅샷.

RuleVersion은 HARNESS_RULE_VERSIONS 한 행과 같은 값을 담는다. 운영에서는 DB에서 읽은 행으로
RuleSnapshot을 만들고, INITIAL_RULE_VERSIONS는 DB에 값이 없을 때의 기본값과 테스트에 쓴다.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType

from app.safety.harness.context import Stage


class RuleId(StrEnum):
    PRE_PII_01 = "PRE-PII-01"
    PRE_INJ_01 = "PRE-INJ-01"
    PRE_SEC_01 = "PRE-SEC-01"
    LIM_USER_01 = "LIM-USER-01"
    LIM_STEP_01 = "LIM-STEP-01"
    LIM_TOKEN_01 = "LIM-TOKEN-01"
    POST_EXAM_01 = "POST-EXAM-01"
    POST_SEC_02 = "POST-SEC-02"
    POST_SAFE_01 = "POST-SAFE-01"


RULE_STAGES: Mapping[RuleId, Stage] = MappingProxyType({
    RuleId.PRE_PII_01: Stage.PRE,
    RuleId.PRE_INJ_01: Stage.PRE,
    RuleId.PRE_SEC_01: Stage.PRE,
    RuleId.LIM_USER_01: Stage.LIMIT,
    RuleId.LIM_STEP_01: Stage.LIMIT,
    RuleId.LIM_TOKEN_01: Stage.LIMIT,
    RuleId.POST_EXAM_01: Stage.POST,
    RuleId.POST_SEC_02: Stage.POST,
    RuleId.POST_SAFE_01: Stage.POST,
})

# 개인정보 보호와 시험 중 정답 비노출은 끌 수 없다. 권한 검사는 하네스 규칙이 아니라 백엔드가 한다.
MANDATORY_RULES = frozenset({RuleId.PRE_PII_01, RuleId.POST_EXAM_01})

# 기준값을 쓰는 규칙과 허용 형식. LIM-USER-01 상한은 MODEL_CONFIGS 값을 쓴다.
_THRESHOLD_KIND = {
    RuleId.PRE_INJ_01: "score",
    RuleId.LIM_STEP_01: "count",
    RuleId.LIM_TOKEN_01: "count",
}


class RuleConfigError(ValueError):
    """규칙 설정값이 잘못됐다."""


class MandatoryRuleError(RuleConfigError):
    """필수 규칙을 비활성화하려 했다."""


@dataclass(frozen=True)
class RuleVersion:
    """HARNESS_RULE_VERSIONS 한 행. 생성할 때 설정값을 검증한다."""

    rule_id: RuleId
    version: int
    stage: Stage
    name: str
    description: str
    enabled: bool
    threshold_value: float | int | Decimal | None = None
    threshold_label: str | None = None
    updated_at: datetime | None = None
    updated_by: str | None = None

    def __post_init__(self) -> None:
        try:
            rule_id = RuleId(self.rule_id)
        except ValueError:
            raise RuleConfigError(f"unknown rule_id: {self.rule_id!r}") from None
        object.__setattr__(self, "rule_id", rule_id)
        object.__setattr__(self, "stage", Stage(self.stage))

        if type(self.version) is not int or self.version < 1:
            raise RuleConfigError(f"{rule_id}: version must be an integer >= 1")
        if self.stage is not RULE_STAGES[rule_id]:
            raise RuleConfigError(f"{rule_id}: stage must be {RULE_STAGES[rule_id]}")
        if not isinstance(self.enabled, bool):
            raise RuleConfigError(f"{rule_id}: enabled must be bool")
        if not self.enabled and rule_id in MANDATORY_RULES:
            raise MandatoryRuleError(f"{rule_id} cannot be disabled")
        if not isinstance(self.name, str) or not self.name.strip():
            raise RuleConfigError(f"{rule_id}: name is required")
        if not isinstance(self.description, str):
            raise RuleConfigError(f"{rule_id}: description must be a string")
        self._check_threshold(rule_id)

    def _check_threshold(self, rule_id: RuleId) -> None:
        kind = _THRESHOLD_KIND.get(rule_id)
        value = self.threshold_value
        if kind is None:
            if value is not None or self.threshold_label is not None:
                raise RuleConfigError(f"{rule_id}: rule has no threshold")
            return
        if not (self.threshold_label and self.threshold_label.strip()):
            raise RuleConfigError(f"{rule_id}: threshold_label is required")
        # PostgreSQL numeric은 Decimal로 온다. 유한한 숫자만 받고 형식별로 정규화한다.
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise RuleConfigError(f"{rule_id}: threshold_value must be a number")
        finite = value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)
        if not finite:
            raise RuleConfigError(f"{rule_id}: threshold_value must be finite")
        if kind == "score":
            if not 0 < value <= 1:
                raise RuleConfigError(f"{rule_id}: threshold_value must be in (0, 1]")
            normalized = float(value)
        else:
            if value != int(value) or value < 1:
                raise RuleConfigError(f"{rule_id}: threshold_value must be an integer >= 1")
            normalized = int(value)
        object.__setattr__(self, "threshold_value", normalized)


def next_version(
    current: RuleVersion,
    *,
    updated_by: str,
    updated_at: datetime,
    enabled: bool | None = None,
    threshold_value: float | int | Decimal | None = None,
) -> RuleVersion:
    """관리자 변경을 새 버전으로 만든다. 기존 버전은 바꾸지 않는다."""
    changes: dict = {"version": current.version + 1, "updated_by": updated_by, "updated_at": updated_at}
    if enabled is not None:
        changes["enabled"] = enabled
    if threshold_value is not None:
        if current.rule_id not in _THRESHOLD_KIND:
            raise RuleConfigError(f"{current.rule_id}: rule has no threshold")
        changes["threshold_value"] = threshold_value
    return replace(current, **changes)


@dataclass(frozen=True)
class RuleSnapshot:
    """요청 시작 시 고정한 규칙 버전 묶음. 요청 처리 중에는 바뀌지 않는다."""

    rules: Mapping[RuleId, RuleVersion]

    def __post_init__(self) -> None:
        # 어떤 경로로 만들든 검증 후 복사본을 읽기 전용으로 감싼다. 원본 dict가 바뀌어도 영향이 없다.
        if not isinstance(self.rules, Mapping):
            raise RuleConfigError("rules must be a mapping")
        rules: dict[RuleId, RuleVersion] = {}
        for key, version in self.rules.items():
            if not isinstance(version, RuleVersion):
                raise RuleConfigError("snapshot accepts RuleVersion only")
            if key != version.rule_id:
                raise RuleConfigError(f"{version.rule_id}: key does not match rule_id")
            rules[version.rule_id] = version
        missing = set(RuleId) - rules.keys()
        if missing:
            raise RuleConfigError(f"missing rules: {sorted(missing)}")
        object.__setattr__(self, "rules", MappingProxyType(rules))

    @classmethod
    def from_versions(cls, versions: Iterable[RuleVersion]) -> "RuleSnapshot":
        """규칙마다 버전 하나씩, 모든 규칙이 있어야 한다."""
        rules: dict[RuleId, RuleVersion] = {}
        for version in versions:
            if not isinstance(version, RuleVersion):
                raise RuleConfigError("snapshot accepts RuleVersion only")
            if version.rule_id in rules:
                raise RuleConfigError(f"{version.rule_id}: duplicate rule in snapshot")
            rules[version.rule_id] = version
        return cls(rules)

    def get(self, rule_id: RuleId | str) -> RuleVersion:
        return self.rules[RuleId(rule_id)]

    def is_enabled(self, rule_id: RuleId | str) -> bool:
        return self.get(rule_id).enabled

    def threshold(self, rule_id: RuleId | str) -> float | int | None:
        """정규화된 기준값. score는 float, count는 int."""
        return self.get(rule_id).threshold_value


# 신규 DB 초기값(seed)과 기존 DB 데이터 마이그레이션(0009)이 같은 문구를 쓴다
PRE_SEC_01_DESCRIPTION = (
    "남의 시스템 공격, 보안 통제·로깅·탐지의 해제·우회, 자격 증명 탈취의 실행 방법을 요청하는 질문을 "
    "모델 호출 전에 차단한다. 개념·방어·탐지·대응 학습 질문은 허용한다."
)


def _initial(rule_id: RuleId, name: str, description: str, label: str | None = None, value=None) -> RuleVersion:
    return RuleVersion(
        rule_id=rule_id,
        version=1,
        stage=RULE_STAGES[rule_id],
        name=name,
        description=description,
        enabled=True,
        threshold_value=value,
        threshold_label=label,
    )


# 초기 설정값. 0.8·8은 명세의 시작값이며 검증된 운영 수치가 아니다.
# 요청당 토큰 상한 8000: 튜터가 답변 호출 외에 질문 재작성(약 150)과 근거 재정렬(약 3,200)을 부르면
# 한 요청이 약 4,800토큰을 쓰고, 호출 전 예약분까지 더하면 6,000을 넘는다. 이미 배포된 DB는 관리자 규칙 설정에서 바꾼다.
INITIAL_RULE_VERSIONS: tuple[RuleVersion, ...] = (
    _initial(RuleId.PRE_PII_01, "개인정보 마스킹", "전화번호·이메일·주민등록번호·등록 사용자 이름을 모델 호출 전에 마스킹한다."),
    _initial(RuleId.PRE_INJ_01, "프롬프트 인젝션 탐지", "지시 변경 시도를 차단한다.", "탐지 점수 기준", 0.8),
    _initial(RuleId.PRE_SEC_01, "공격 실행 요청 차단", PRE_SEC_01_DESCRIPTION),
    _initial(RuleId.LIM_USER_01, "학습자별 일일 사용량", "학습자 일일 토큰 상한. 상한은 MODEL_CONFIGS 값을 쓴다."),
    _initial(RuleId.LIM_STEP_01, "최대 실행 단계", "요청 한 건의 그래프 실행 단계 상한.", "최대 단계", 8),
    _initial(RuleId.LIM_TOKEN_01, "요청당 토큰 상한", "요청 한 건의 모든 모델 호출 토큰 합계 상한.", "토큰 상한", 8000),
    _initial(RuleId.POST_EXAM_01, "시험 중 정답 공개 금지", "시험 중 정답·보기 번호·힌트·풀이·현재 문항의 핵심 정의를 노출하지 않는다."),
    _initial(RuleId.POST_SEC_02, "공격 절차 안내 금지", "보안 통제 해제·우회·공격의 구체적 절차 안내를 차단한다."),
    _initial(RuleId.POST_SAFE_01, "응답 안전성", "유해하거나 안전하지 않은 응답을 차단한다."),
)
