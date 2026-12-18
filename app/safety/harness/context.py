"""하네스 요청 컨텍스트와 검사 결과 자료형.

이 모듈은 인증·권한 검사를 하지 않는다. 호출 전에 백엔드가 토큰, 역할, 수강 과목,
시험 세션 소유와 상태를 확인하고, 그 결과만 이 모듈에 넘긴다.
여기의 자료형은 하네스 내부용이며 API 응답 규격(TutorResponse.block 등)과 별개다.
"""

from dataclasses import dataclass
from enum import StrEnum


class Mode(StrEnum):
    STUDY = "study"
    EXAM = "exam"


class Feature(StrEnum):
    """HARNESS_EVENTS.feature 허용 값과 같다."""

    TUTOR = "tutor"
    QUIZ_GEN = "quiz_gen"
    GRADER = "grader"
    APPEAL_REVIEW = "appeal_review"
    FP_JUDGE = "fp_judge"


class Stage(StrEnum):
    PRE = "pre"
    LIMIT = "limit"
    POST = "post"


class Outcome(StrEnum):
    """하네스 내부 판정. HARNESS_EVENTS.outcome 저장 값은 아직 확정 전이다."""

    PASSED = "passed"
    MASKED = "masked"
    BLOCKED = "blocked"


class ExamNotActiveError(ValueError):
    """exam 모드를 요청했지만 서버가 확인한 진행 중 시험이 없다. API는 409 EXAM_NOT_ACTIVE."""


@dataclass(frozen=True)
class ActiveExam:
    """백엔드가 EXAM_SESSIONS에서 확인한 본인의 진행 중 시험.

    exam_question_id는 그 세션에 속한 문항인지 백엔드가 검증한 값만 넣는다.
    """

    exam_session_id: str
    exam_question_id: str | None = None

    def __post_init__(self) -> None:
        _require_text("exam_session_id", self.exam_session_id)
        if self.exam_question_id is not None:
            _require_text("exam_question_id", self.exam_question_id)


@dataclass(frozen=True)
class HarnessContext:
    """한 요청에서 하네스 검사에 쓰는 값. build_context()로 만든다."""

    user_id: str
    course_id: str
    feature: Feature
    mode: Mode
    request_id: str
    trace_id: str
    allowed_unit_ids: frozenset[str]
    thread_id: str | None = None
    unit_id: str | None = None
    exam_session_id: str | None = None
    exam_question_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("user_id", "course_id", "request_id", "trace_id"):
            _require_text(name, getattr(self, name))
        for name in ("thread_id", "unit_id", "exam_session_id", "exam_question_id"):
            if getattr(self, name) is not None:
                _require_text(name, getattr(self, name))
        if not isinstance(self.feature, Feature):
            raise ValueError(f"feature must be Feature, got {self.feature!r}")
        if not isinstance(self.mode, Mode):
            raise ValueError(f"mode must be Mode, got {self.mode!r}")
        if not isinstance(self.allowed_unit_ids, frozenset):
            raise ValueError("allowed_unit_ids must be a frozenset")
        for unit_id in self.allowed_unit_ids:
            _require_text("allowed_unit_ids item", unit_id)
        if self.mode is Mode.EXAM:
            _require_text("exam_session_id", self.exam_session_id)
            if self.unit_id is not None:
                raise ValueError("exam mode does not use unit_id")
        elif self.exam_session_id is not None or self.exam_question_id is not None:
            raise ValueError("study mode must not carry exam ids")

    @property
    def is_exam(self) -> bool:
        return self.mode is Mode.EXAM


@dataclass(frozen=True)
class CheckResult:
    """규칙 하나의 검사 결과. 차단이면 reason이 필요하다.

    text는 마스킹 등으로 바뀐 문장이다. 원문 개인정보를 담지 않는다.
    """

    rule_id: str
    rule_version: int
    stage: Stage
    outcome: Outcome
    reason: str | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        _require_text("rule_id", self.rule_id)
        # 문자열로 받아도 열거형으로 바꿔 blocked 판단이 어긋나지 않게 한다
        object.__setattr__(self, "stage", Stage(self.stage))
        object.__setattr__(self, "outcome", Outcome(self.outcome))
        if type(self.rule_version) is not int or self.rule_version < 1:
            raise ValueError("rule_version must be an integer >= 1")
        if self.outcome is Outcome.BLOCKED and not (self.reason and self.reason.strip()):
            raise ValueError("blocked result needs a reason")

    @property
    def blocked(self) -> bool:
        return self.outcome is Outcome.BLOCKED


def resolve_mode(requested: Mode | str, active_exam: ActiveExam | None) -> Mode:
    """서버의 시험 상태를 우선해 mode를 정한다.

    - 진행 중 시험이 있으면 요청과 관계없이 exam.
    - 진행 중 시험이 없는데 exam을 요청하면 ExamNotActiveError.
    """
    requested = Mode(requested)
    if active_exam is not None:
        return Mode.EXAM
    if requested is Mode.EXAM:
        raise ExamNotActiveError("no active exam session")
    return Mode.STUDY


def build_context(
    *,
    user_id: str,
    course_id: str,
    feature: Feature | str,
    requested_mode: Mode | str,
    request_id: str,
    trace_id: str,
    completed_unit_ids: frozenset[str] | set[str] | list[str],
    active_exam: ActiveExam | None,
    current_unit_id: str | None = None,
    thread_id: str | None = None,
) -> HarnessContext:
    """백엔드가 검증한 값으로 컨텍스트를 만든다.

    completed_unit_ids와 current_unit_id는 서버가 확인한 값이어야 한다.
    검색 범위: study = 완료 단원 + 현재 단원, exam = 완료 단원만.
    """
    mode = resolve_mode(requested_mode, active_exam)
    completed = frozenset(completed_unit_ids)
    if mode is Mode.EXAM:
        return HarnessContext(
            user_id=user_id,
            course_id=course_id,
            feature=Feature(feature),
            mode=mode,
            request_id=request_id,
            trace_id=trace_id,
            allowed_unit_ids=completed,
            thread_id=thread_id,
            exam_session_id=active_exam.exam_session_id,
            exam_question_id=active_exam.exam_question_id,
        )
    allowed = completed | {current_unit_id} if current_unit_id else completed
    return HarnessContext(
        user_id=user_id,
        course_id=course_id,
        feature=Feature(feature),
        mode=mode,
        request_id=request_id,
        trace_id=trace_id,
        allowed_unit_ids=allowed,
        thread_id=thread_id,
        unit_id=current_unit_id,
    )


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
