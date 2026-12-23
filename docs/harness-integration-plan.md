# 하네스·오탐 판정 연동 현황과 담당자별 연결 항목 (STEP 2-6)

기준: main `a422326`(#134) 위의 `feat/fp-judge-agent` 작업 브랜치. 커밋 전이다.
"구현"은 이 브랜치에서 코드와 테스트까지 끝낸 것, "연결 필요"는 다른 담당자 파일을 바꿔야 해서 함수 규격과 연결 코드만 둔 것이다.

## 1. 구현 (박소연)

| 항목 | 위치 | 비고 |
|---|---|---|
| 오탐 판정 단일 그래프 | `app/ai/fp_judge/graph.py` | main #122 그래프에 판정 프롬프트·검증·보호 로직 통합. 시험 응시 규칙(`exam_rules`) 자료와 시험 모드 판정 기준 포함 |
| 재실행 작업 등록 | `graph.py` `record_decision` → `rerun_job.enqueue_rerun` | 강사 오탐 확정 + 계획 `eligible`이면 신고 상태 확정과 같은 트랜잭션에서 `workflow_jobs('rerun_block_report')` 등록 |
| 재실행 작업 처리 | `app/ai/fp_judge/rerun_job.py` `run_rerun_job` | `rerun_store`(DB 포트)와 `ApprovedRerunHooks` 재사용. 비용은 시스템 사용량(`user_id` NULL), 시험 보류는 재시도 횟수에서 제외. 워커 연결 필요(3-1) |
| 시험 종료 뒤 재등록 | `rerun_job.enqueue_reruns_after_exam`(제출), `enqueue_reruns_for_expired`(시간 종료) | 시험 처리부 연결 필요(3-2, 3-3) |
| 공통 LLM 호출 모듈 | `app/ai/llm_calls.py` | 사용법 `docs/llm-calls.md` |
| PRE-SEC-01 규칙 | `rules.py`, `hooks.py`, 마이그레이션 0009 | 테이블 구조·API 응답 모양은 그대로 |
| 사용량 NULL 일일 집계 | `store.py` `load_daily_usage` | 기록 시각에 유효했던 LIM-TOKEN-01로 추정. 스키마 변경 없음 |

2-1, 3-1, 3-2, 3-3의 연결 코드는 저장소 밖 복사본에 그대로 적용해 확인했다: 실제 `process_next_hitl_job`, 시험 제출·조회 API, `expire_overdue_exams`, `MeteredTutorModel`로 보류 반복 → 재등록 → 재생성까지 통과하고, 기존 `tests/test_auth.py`도 통과했다(모델은 가짜). 이 저장소의 담당자 파일은 바꾸지 않았다.

**적용 순서**: 2-1 → 우리 쪽 `rerun_tutor` 추가 → 3-1 → 3-2·3-3. 3-2·3-3은 2-1과 관계없이 먼저 넣어도 된다(작업이 대기열에 남기만 한다).

## 2. 도윤혁님 (튜터 라우터·runtime)

### 2-1. TutorDeps 공통 조립과 사용량 기록 주체 (재실행에 필수)

- **수정 대상**: `app/ai/tutor/runtime.py`, `app/ai/router.py` `ask_tutor`(조립 함수를 쓰도록)
- **이유**
  - 재실행은 라우터와 같은 구성(계량 모델, 재작성·재정렬, AWS 문서, 검사기)으로 돌아야 하는데 조립이 `ask_tutor` 안에만 있다.
  - 재실행 비용은 시스템 사용량이다. 지금 `_record_usage`는 항상 `ctx.user_id`로 남긴다. 실행 권한의 주체(`ctx`)는 실제 학습자여야 하므로 **기록 주체만** 따로 받아야 한다.
- **기록 주체(기본값이면 지금과 같다)**:

```python
from app.ai.llm_calls import CallOwner

def _record_usage(db, ctx, feature, config, input_tokens, output_tokens, latency_ms, owner: CallOwner | None = None):
    ...  # INSERT 값에서 ctx.user_id 자리만 바꾼다
    owner.user_id if owner else ctx.user_id      # CallOwner.system(...)이면 None → llm_usage.user_id NULL

class MeteredTutorModel:
    def __init__(self, db, ctx, runtime, *, owner: CallOwner | None = None): self.owner = owner; ...
class MeteredAuxModel:
    def __init__(self, db, ctx, runtime, feature, *, effort=None, json_output=False, owner: CallOwner | None = None): self.owner = owner; ...
# 두 클래스의 _record_usage(...) 호출 끝에 self.owner를 넘긴다

def with_llm_guards(db, ctx, runtime, *, owner: CallOwner | None = None):
    model = MeteredAuxModel(db, ctx, runtime, "tutor", json_output=True, owner=owner)   # 나머지는 그대로
```
- **조립 함수**:

```python
@dataclass(frozen=True)
class AssembledTutor:
    deps: TutorDeps               # hooks_factory는 호출한 쪽이 replace로 넣는다
    model: MeteredTutorModel      # 라우터가 model.usage로 커밋 여부를 보는 값
    runtime: TutorRuntime         # with_llm_guards를 거친 runtime(검사기 포함)
    guard_failures: list[str]     # with_llm_guards의 두 번째 값

def assemble_tutor(
    db: Connection, ctx: HarnessContext, runtime: TutorRuntime, names: tuple[str, ...], *, owner: CallOwner | None = None,
) -> AssembledTutor | None:
    runtime, guard_failures = with_llm_guards(db, ctx, runtime, owner=owner)
    if not tutor_ready(db, ctx, runtime):      # #126에서 넣은 확인을 그대로 옮긴다
        return None
    model = MeteredTutorModel(db, ctx, runtime, owner=owner)
    ...  # ask_tutor의 rewriter·reranker(둘 다 owner=owner)·DocumentRetriever·TutorDeps 조립을 옮긴다(hooks_factory=lambda c: None)
    return AssembledTutor(deps, model, runtime, guard_failures)
```
- **ask_tutor 연결(동작 변경 없음, owner를 넘기지 않으므로 학습자 사용량 그대로)**:

```python
built = assemble_tutor(db, ctx, runtime, names)
if built is None:
    raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.")
runtime, model, guard_failures = built.runtime, built.model, built.guard_failures
deps = replace(built.deps, hooks_factory=lambda context: HarnessHooks(
    context, snapshot, daily_usage=daily_usage, tool_policies=(SEARCH_TOOL_POLICY, AWS_DOCUMENTATION_POLICY),
    registered_names=names, input_policy=runtime.input_policy, semantic_checker=runtime.semantic_checker,
    exam_semantic_checker=runtime.exam_semantic_checker, exam_question=question,
))
```
- **재실행 쪽 어댑터(함수가 생기면 우리가 `rerun_job.py`에 추가)**:

```python
def rerun_tutor(runtime: TutorRuntime) -> TutorAssembly:
    def assemble(db, ctx, names, owner):                     # owner는 run_rerun_job이 만든 CallOwner.system(...)
        built = assemble_tutor(db, ctx, runtime, names, owner=owner)
        if built is None:
            raise RerunUnavailable("tutor_not_ready")
        return RerunTutor(
            built.deps, built.runtime.input_policy, built.runtime.semantic_checker, owner, built.guard_failures,
        )
    return assemble
```
- **안전장치**: `RerunTutor.usage_owner`는 필수다. 넘겨준 시스템 주체와 다르면 모델을 부르지 않고 `usage_owner_mismatch`로 재시도한다. 다만 조립 함수가 owner를 돌려주기만 하고 실제 기록에 쓰지 않는 실수까지는 잡지 못하므로, 아래 검증을 함께 확인한다.
- **연결 전후**: 전에는 재실행 작업이 등록만 되고 처리할 튜터 구성이 없다. 후에는 워커가 라우터와 같은 구성으로 재실행하고, 비용은 전체 사용량에만 들어간다.
- **검증**: 기존 `tests/test_auth.py` 튜터 테스트 통과. 재실행 뒤 그 `trace_id`의 `llm_usage`가 본 모델·검사기·재작성·재정렬 모두 `user_id` NULL이어야 한다.

### 2-2. 인용 재검사 예외 인자 (재생성 답변 인용에 필수)

- **수정 대상**: `app/ai/router.py` `_public_citations`
- **이유**: 재생성 답변은 POST-SEC-02 1회용 예외로 통과했는데, 인용 재검사가 일반 `check_output`을 다시 부르면 같은 규칙에 걸려 인용이 항상 `[]`가 된다. `check_output`은 이미 `exempted_rule_ids`를 받는다.
- **변경(제안)**: 공개 이름으로 바꾸고 키워드 인자 하나를 더한다(기존 호출은 그대로 동작).

```python
def public_citations(
    result, ctx, snapshot, runtime, unit_titles, names, question, *, exempted_rule_ids: Iterable[str] = (),
) -> list[TutorCitation]:
    ...
    checked = check_output(
        ctx, snapshot, text, exam_question=question, registered_names=names,
        semantic_checker=runtime.semantic_checker, exam_semantic_checker=runtime.exam_semantic_checker,
        exempted_rule_ids=exempted_rule_ids,
    )
```
- **우리 쪽 연결(함수가 생긴 뒤)**: `rerun_store.complete`가 `public_citations(..., exempted_rule_ids=("POST-SEC-02",))`의 결과를 `tutor_turns.citations`에 저장한다. 별도 인용 처리 로직은 만들지 않는다. 그 전까지 재생성 턴의 인용은 빈 배열이다.
- **검증**: 기존 인용 테스트 통과, 예외 인자 없이 부르면 지금과 같은 결과.

### 2-3. 검사기 계량, `usage_unknown` 503

import, 연결 코드, 테스트 계획은 `docs/llm-calls.md` 3절에 있다. 모델·검사기 미설정 503은 main #126(`tutor_ready`)에서 이미 처리됐다.
- **연결 전**: 검사기 호출은 일일 사용량에만 들어가고 요청당 토큰에는 안 들어간다. 사용량을 모르는 응답은 Hook이 막지만, 라우터가 그것을 차단(200)으로 저장한다.
- **연결 후**: 검사기 호출이 요청당 토큰에 합산되고, 사용량 미확인은 이벤트 없는 503이 된다.

### 2-4. 공통 LLM 호출 모듈

새 기능이나 리팩터링 때 `docs/llm-calls.md` 2절 예시를 쓴다. 튜터의 기존 호출부를 바꿀 필요는 없다.

## 3. 한재윤님 (HITL 워커·시험)

### 3-1. `rerun_block_report` 워커 연결

- **수정 대상**: `app/backend/hitl/review_worker.py` `process_next_hitl_job`
- **import**:

```python
from app.ai.fp_judge.rerun_job import RERUN_JOB_TYPE, run_rerun_job, rerun_tutor   # rerun_tutor는 2-1 이후
from app.ai.tutor.runtime import get_tutor_runtime
```
- **최소 연결 코드**:

```python
# 1) 가져오는 작업 종류에 추가
WHERE job_type IN ('review_appeal', 'resume_appeal', 'classify_block_report', 'resume_block_report',
                   'rerun_block_report')
# 2) 이번 처리를 횟수에 넣을지. 기본은 지금과 같이 1
status, error, retry_after, counted = "succeeded", None, None, 1
# 3) try 안에 분기 추가(예외 처리는 지금 코드 그대로)
if job["job_type"] == RERUN_JOB_TYPE:
    outcome = run_rerun_job(job, tutor=rerun_tutor(get_tutor_runtime()))
    counted = int(outcome.counts_as_attempt)      # 시험 보류는 실패가 아니라서 0
elif job["job_type"] in ("classify_block_report", "resume_block_report"):
    ...
# 4) UPDATE에서 attempts = attempts + 1 → attempts = attempts + %s, 인자는 (status, counted, error, retry_after, ...)
```
- **함수 규격**: `run_rerun_job(job: dict, *, tutor: TutorAssembly, run=run_tutor) -> RerunOutcome`. `job`은 워커가 읽은 행(`job_type`, `subject_id`, `request_id`, `attempts`)이다. 결과 저장은 이 함수가 자기 연결의 트랜잭션 하나로 한다.
- **결과·예외별 처리**:

| 결과 | 작업 상태 | `attempts` |
|---|---|---|
| 재생성, 다른 규칙이 다시 차단(결과 저장) | `succeeded` | +1 |
| 시험 중이라 보류(`outcome.held_for_exam`, 모델 호출 0회) | `succeeded` | 그대로 |
| 모델 호출 전 거부(이미 재실행, 수강 종료 등) | `succeeded` | 그대로 |
| `RerunUnavailable`(`ReviewUnavailable` 하위): `model_error`, `guard_unavailable`, `checker_missing`, `usage_owner_mismatch`, `save_failed`, `config_unavailable`, `lock_timeout` | `retryable_failed` | +1 |
| `ReviewDataError("rerun_retry_limit")`: 실제 실행·실패가 이미 3회. 모델을 부르지 않는다 | `needs_check` | +1(종료 상태라 영향 없음) |

- 보류한 작업은 `succeeded`라서 워커가 다시 집지 않는다. 시험이 끝날 때(3-2, 3-3)만 `queued`로 돌아가고, 그때까지의 실제 실패 횟수는 그대로 남는다.
- **연결 전후**: 전에는 작업이 `queued`로 남기만 한다(다른 작업과 API 응답에는 영향 없음). 후에는 재생성 답변이 학습자 신고 목록의 `regenerated`에 나온다.
- **검증**: `tests/test_fp_judge_ops.py`의 `process_rerun` 도우미가 위 연결과 같은 동작이다. 연결 뒤 이 도우미를 실제 `process_next_hitl_job`으로 바꿔도 같은 결과가 나와야 한다.
- **실행 환경**: 워커가 튜터를 실행하므로 임베딩(OpenAI 키), `LMS_MCP_URL`, 메모리가 필요하다(4절).

### 3-2. 시험 제출 뒤 재실행 등록

- **수정 대상**: `app/backend/assessment/exams.py` `submit_exam`
- **import**: `from app.ai.fp_judge.rerun_job import enqueue_reruns_after_exam`, `from app.backend.errors import get_request_id`
- **함수 규격**: `enqueue_reruns_after_exam(db: Connection, *, learner_id: str, request_id: str) -> int`(다시 등록한 건수)
- **최소 연결 코드**: `save_exam_submission` **뒤**, `db.commit()` 전에 한 줄.

```python
save_exam_submission(db, exam_id, body.answers)
enqueue_reruns_after_exam(db, learner_id=learner.id, request_id=get_request_id(request))
```
- **순서가 중요한 이유**: `record_decision`은 원래 시험 행을 `FOR SHARE`로 잠그고 상태를 읽는다. 종료가 먼저 상태를 바꾸면 결정 쪽이 끝난 시험을 보고 바로 등록하고, 결정이 먼저면 종료 쪽이 확정된 신고를 본다. 어느 순서든 빠지지 않는다.
- **잠금**: 등록은 워커가 처리 중인 같은 작업 행이 있으면 그 처리가 끝날 때까지 기다린다. 재실행 쪽은 시험 행을 기다리지 않고, 다른 잠금도 5초(`LOCK_TIMEOUT`)까지만 기다리므로 서로 맞물려 멈추지 않는다.
- **연결 전후**: 전에는 시험 중 신고(`wait_exam_end`)와 시험 중이라 보류된 재실행이 다시 실행되지 않는다. 후에는 제출 즉시 재실행 대기열에 들어간다.

### 3-3. 시험 시간 종료 뒤 재실행 등록

main #129가 시간이 끝난 시험을 `expired`로 닫고, 결과 API와 신고 목록에서 `submitted`와 같이 '끝난 시험'으로 다룬다. 오탐 판정 쪽도 이 기준(`exam_results.ENDED_STATUSES`)을 그대로 쓴다. 만료 정책은 바꾸지 않았다.

- **수정 대상**: `app/backend/assessment/expiry.py` `expire_overdue_exams`의 반환 직전(이 함수를 부르는 모든 경로에 적용된다)
- **함수 규격**: `enqueue_reruns_for_expired(db: Connection, exam_session_ids: Sequence[str]) -> int`
- **최소 연결 코드**:

```python
closed = [row["exam_session_id"] if isinstance(row, dict) else row[0] for row in rows]
if closed:
    from app.ai.fp_judge.rerun_job import enqueue_reruns_for_expired  # 순환 import를 피하려고 여기서 불러온다

    enqueue_reruns_for_expired(db, closed)
return closed
```
- **연결 전**: 제출 없이 시간이 끝난 학습자의 보류 건은 다음 시험을 제출할 때까지 재등록되지 않는다.
- **검증(3-2, 3-3)**: `tests/test_fp_judge_ops.py`의 시험 보류 테스트는 등록 함수를 직접 부른다. 연결 뒤에는 API와 만료 처리만으로 같은 결과가 나와야 한다.

### 3-4. 선택: 강사 API에 근거·보류 사유 노출 (계약 변경, 미적용)

`ai_classification` JSON에는 `evidence`·`undecidedReason`이 이미 저장된다. 보이려면 `ReportClassification`에 선택 필드 `evidence: list[str] = []`, `undecidedReason: str | None = None`을 더하고 프론트 타입도 맞춘다.

## 4. 이상준님 (배포)

| 항목 | 확인 방법 |
|---|---|
| 0009 적용 | Argo CD에서 PreSync `migrate` Job 성공. `alembic -x schema=lms_mvp current`가 `0009_pre_sec_01_rule` |
| 규칙 9개 | `SELECT rule_id, max(version) FROM harness_rule_versions GROUP BY rule_id` 결과 9행(`PRE-SEC-01` 포함) |
| 규칙 초기화 | 규칙이 0행이거나 일부만 있으면 `python -m app.safety.harness.seed_rules`를 한 번 실행(빠진 규칙만 넣고 기존 설정은 그대로). 지금 어떤 Job에도 들어 있지 않다. `migrate` 명령 뒤에 붙일지 별도 Job으로 둘지 정해 주세요 |
| 워커 실행 환경 | 재실행을 연결하면 review-worker가 튜터를 실행한다. `LMS_MCP_URL`, 비밀값 `db`·`auth`·`openai`(이미 있음), 메모리 상한 1Gi가 충분한지 확인 |
| 롤백 | 이미지만 이전 태그로 되돌린다. 0009 downgrade는 하지 않는다(이전 코드는 새 규칙을 읽지 않아 그대로 동작하고, PRE-SEC-01 이벤트가 생긴 뒤에는 downgrade가 FK로 실패한다) |

## 5. 우리 쪽 남은 일

- 2-1 이후: `rerun_tutor` 어댑터를 `rerun_job.py`에 추가
- 2-2 이후: 재생성 턴 인용 저장
- 실제 LLM 평가: 오탐 판정 20건, 판정 출력 상한 800 유지 여부, 튜터 토큰 측정(LIM-TOKEN-01 8000 유지)

## 6. 측정 계획 (실제 LLM 평가 때)

- 측정 전용 설정: 개발 DB에서 LIM-TOKEN-01을 충분히 크게(예: 20000) 두고 잰다. 운영 DB는 바꾸지 않는다.
- 집계: `app/safety/harness/usage_report.py`의 `summarize(samples, source="real", candidate_limits=(4000, 8000))`.
