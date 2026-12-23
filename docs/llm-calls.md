# 공통 LLM 호출 모듈 사용 안내 (`app/ai/llm_calls.py`)

AI 기능마다 따로 있던 "기능별 모델 조회 → 호출 → 사용량 기록"을 한 곳에 모았다.
오탐 판정(`app/ai/fp_judge/graph.py`)은 이 모듈을 쓴다. 이의신청 그래프는 기존 `app.ai.hitl.feature_model`·`record_usage`를 그대로 부르고, 그 두 함수가 이 모듈을 쓴다(호출부와 동작은 바꾸지 않았다).
튜터(`app/ai/tutor/runtime.py`의 `MeteredTutorModel`, `MeteredAuxModel`)도 이 모듈을 쓰며, 아래 3절의 검사기 계량과 `docs/harness-integration-plan.md` 2-1·2-2를 연결했다. 채점·출제 호출부는 **바꾸지 않았다.**
튜터 의존성 공통 조립, 인용 재검사 예외 인자, 워커·시험 제출 연결은 `docs/harness-integration-plan.md` 2~3절에 있다.

## 1. 구성

| 이름 | 하는 일 |
|---|---|
| `load_feature_model(db, feature)` / `require_feature_model` | 최신 설정 버전에서 기능에 고른 모델과 단가. 없으면 `None` / `ModelNotConfigured` |
| `CallOwner.learner(user_id, request_id, trace_id)` | 학습자 호출. `llm_usage.user_id`에 남아 일일 사용량(LIM-USER-01)에 들어간다 |
| `CallOwner.system(request_id, trace_id=None)` | 시스템 호출(오탐 판정, 이의신청 재평가, 오탐 승인 후 튜터 재실행). `user_id` NULL. 학습자 할당량에서 빠지고 전체 사용량·비용에는 들어간다 |
| `call_model(model, owner, prompt, max_out, *, client / model_for, budget, purpose)` | 모델 한 번 호출. DB를 쓰지 않는다 |
| `CallResult.record(db)` | `llm_usage` 기록. 같은 결과를 두 번 불러도 한 행만 남는다(`usage_id` 고정 + `ON CONFLICT DO NOTHING`) |
| `estimate_input_tokens(prompt)` | 예약용 추정치(tiktoken × 1.2). 실제 사용량 칸에는 쓰지 않는다 |

오류 구분(모두 정책 차단이 아니다. 차단 이벤트를 만들지 않는다):

| 예외·상태 | 뜻 | 권장 처리 |
|---|---|---|
| `ModelNotConfigured` | 관리자가 모델을 고르지 않음 | 튜터: 503 / 오탐 판정: 판정 보류 |
| `ProviderError` | 공급자 실패, 잘못된 사용량 값. 원문은 담지 않는다 | 503 또는 작업 재시도 |
| `BudgetRefused(cause)` | 호출 전 예산 거절. 모델 호출 0회 | `cause == "limit_exceeded"`면 실제 한도 초과, `"usage_unknown"`이면 앞선 사용량을 몰라 멈춤 |
| `CallResult.usable == False` | 응답은 왔지만 쓰면 안 됨 | `usage_known == False`면 사용량 미확인(위반 아님), `budget_cause == "limit_exceeded"`면 실제 초과 |

## 2. 예약·정산·기록을 한 번씩만

- **예약·정산**: `budget`(예: `RequestLimits`)을 넘기면 `call_model`이 `before_model → after_model | fail_model`을 한 번씩 한다.
  튜터 검사기처럼 `HarnessHooks`가 예산을 쥐는 호출은 `budget`을 넘기지 말고 `GuardMeter`로 감싼다(3절). 둘을 같이 쓰면 두 번 예약된다.
- **기록**: `CallResult.record(db)`만 쓴다. 기존 `MeteredAuxModel`처럼 기록하는 래퍼를 다시 감싸지 않는다.
- 사용량을 모르는 응답은 토큰·비용을 NULL로 남긴다. 실패한 호출(응답 없음)은 기록하지 않는다.

```python
from app.ai import llm_calls

with database() as db:
    model = llm_calls.load_feature_model(db, "grader")
if model is None:
    ...  # 설정 오류(정책 차단 아님)
owner = llm_calls.CallOwner.system(job["request_id"])
try:
    result = llm_calls.call_model(model, owner, prompt, 800, model_for=runtime.model_for, budget=limits, purpose="grader")
except llm_calls.BudgetRefused as refused:
    ...  # refused.cause
except llm_calls.LLMCallError:
    ...  # 공급자 오류: 재시도
with database() as db:
    result.record(db)          # 결과를 쓰지 않더라도 실제로 쓴 토큰은 남긴다
if not result.usable:
    ...  # 사용량 미확인 또는 요청 한도 초과
```

## 3. 튜터 검사기 계량 연결 (도윤혁님, 최소 변경안)

튜터 라우터와 runtime은 바꾸지 않았다. 아래는 제안 코드다.

### 3-1. `app/ai/tutor/runtime.py` `with_llm_guards`

```python
from app.safety.harness.metering import GuardMeter

# owner는 재실행용 기록 주체(docs/harness-integration-plan.md 2-1)
def with_llm_guards(db, ctx, runtime, *, owner: CallOwner | None = None, meter: GuardMeter | None = None):
    ...
    model = MeteredAuxModel(db, ctx, runtime, "tutor", json_output=True, owner=owner)   # 기록은 그대로 MeteredAuxModel이 한다
    wrap = (lambda m, purpose: meter.wrap(m, purpose)) if meter else (lambda m, purpose: m)
    guarded = replace(
        runtime,
        input_policy=runtime.input_policy or llm_input_policy(wrap(model, "input_policy"), lambda: failures.append("input_policy")),
        semantic_checker=runtime.semantic_checker or llm_semantic_checker(wrap(model, "safety"), lambda: failures.append("safety")),
        exam_semantic_checker=runtime.exam_semantic_checker or llm_exam_checker(wrap(model, "exam"), lambda: failures.append("exam")),
    )
```

### 3-2. `app/ai/router.py` `ask_tutor`

```python
from app.ai.llm_calls import estimate_input_tokens
from app.safety.harness.hooks import USAGE_UNKNOWN
from app.safety.harness.metering import GuardMeter

meter = GuardMeter(estimate_input_tokens)
runtime, guard_failures = with_llm_guards(db, ctx, runtime, meter=meter)
# 모델·검사기 미설정 503은 main #126의 tutor_ready 확인을 그대로 쓴다
deps = TutorDeps(..., hooks_factory=lambda context: meter.bind(HarnessHooks(context, snapshot, ...)))
...
result = run_tutor(TutorRequest(body.message, ctx), deps)
# 1) 실제 정책 위반(이벤트 있음)은 검사기 실패보다 먼저 저장한다(검사기 호출이 예산 초과로 막힌 경우 포함)
# 2) 사용량 미확인·검사기 판단 불가는 차단이 아니라 장애로 알린다
if result.event is None and (guard_failures or (result.block and result.block.source == USAGE_UNKNOWN)):
    db.commit()  # 이미 쓴 토큰 기록은 남긴다
    raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.")
```

### 3-3. 인용 재검사(`_public_citations`)

재생성 답변용 예외 인자(`exempted_rule_ids`)는 `docs/harness-integration-plan.md` 2-2에 있다. 토큰 계량은 다음과 같다.
Hook이 끝난 뒤 검사기를 다시 불러 요청 예산에 넣을 수 없다. 권장안은 튜터 노드의 출력 검사에서 답변과 인용 발췌를 한 번에 `hooks.check_output`에 넘기는 것이다(검사기 호출 1회 감소). 이 경우 Hook에 인용 본문 인자를 더해야 하므로 하네스 쪽 변경(박소연)과 같이 진행한다. 그 전까지 `_public_citations`의 재검사는 요청 토큰에 들어가지 않고 일일 사용량에만 들어간다.

### 3-4. 테스트 계획

| 모드 | 상황 | 기대 |
|---|---|---|
| 학습 | 입력 정책이 공격 실행 요청으로 판단 | 200 차단, PRE-SEC-01 이벤트, 신고 가능 |
| 학습 | PRE-SEC-01 끔 | 입력 정책 호출 0회, 공격 절차 답변은 POST-SEC-02로 차단 |
| 학습 | 답변 응답에 usage 없음 | 503, 이벤트 없음, `llm_usage` 1행(NULL) |
| 학습 | 검사기 호출이 요청 토큰 상한을 넘김 | 200 차단, LIM-TOKEN-01 이벤트 |
