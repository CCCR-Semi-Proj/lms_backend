# LMS API 명세 초안 V2

> 기준: ERD 초안(PostgreSQL 업무 테이블 33개)과 `feat/erd-align` 브랜치의 프로토타입 코드.
> 원본: 타입 `src/api/types`, 호출 함수 `src/api/endpoints/index.ts`, 목 동작 `src/mocks/handlers`.
> 기능 설명은 「LMS 기능 명세」 페이지를 본다. 이 문서·타입·ERD 중 하나를 바꾸면 **같은 PR에서 나머지도** 고친다.


---

## 1. 공통 규격

### 1.1 ERD와 API 필드의 대응

| 규칙 | 예 |
| --- | --- |
| 필드 이름은 ERD 컬럼을 camelCase로 옮긴다 | `round_no` → `roundNo`, `chosen_choice` → `chosenChoice` |
| 각 객체의 기본 키는 `id`로 내려준다 | `Appeal.id` = `appeal_id`, `UnitQuizSession.id` = `session_id` |
| 추적 식별자만 ERD·로그와 같은 snake_case | `request_id`, `trace_id`, `thread_id`, `approval_id`, `exam_session_id` |
| 조인으로 채우는 표시용 필드는 타입 주석에 "(조인)"으로 표시 | `unitTitle`, `userName`, `decidedByName` |
| 저장하지 않고 계산하는 필드는 "계산"으로 표시 | 진도율, 정답률, 규칙별 차단 건수, 회차 결과 |
| 서버 전용 컬럼은 응답에 넣지 않는다 | `password_hash`, `private_grading_material`, 루브릭 `acceptedAnswer`, 제출 전 `correct_choice` |
| 시각은 ISO-8601 문자열(UTC), 금액은 USD 숫자 | `"2026-12-18T01:00:00.000Z"`, `0.00609` |

### 1.2 요청 헤더

| 헤더 | 필수 | 설명 |
| --- | --- | --- |
| `Authorization: Bearer <token>` | 공개 API 외 전부 | 백엔드 토큰은 서명된 JWT이며 목 서버는 `mock.<userId>`를 사용한다 |
| `X-Request-Id` | 전부 | 프론트가 요청마다 만든다(`req_` + 16자리). 서버는 이 값을 `request_id`로 하네스 이벤트·LLM 사용량·감사 로그·오류 응답에 남긴다 |
| `Idempotency-Key` | 🔑 표시 API | 상태를 바꾸는 HITL 요청의 중복 실행 방지 |

### 1.3 중복 실행 방지 (ERD: IDEMPOTENCY_RECORDS)

- 키 범위 = **요청자(`actor_user_id`) + 작업(`operation`, 메서드·경로) + `Idempotency-Key`**. 다른 사람·다른 작업의 같은 키는 서로 영향이 없다.
- 같은 범위·같은 키로 다시 오면:
    - 본문 해시(`request_hash`)가 같으면 처리하지 않고 저장된 응답(`response_status`, `response_body`)을 그대로 돌려준다. 응답 헤더 `Idempotent-Replayed: true`.
    - 본문이 다르면 `422 IDEMPOTENCY_KEY_REUSED`.
- 실패한 응답은 저장하지 않는다(같은 키로 다시 시도 가능).
- 처리 중(`status` = 처리 중)인 키로 또 오면 `409 IDEMPOTENCY_IN_PROGRESS`를 권장한다(목은 동기 처리라 해당 없음).
- 키가 달라도 업무 규칙으로 한 번 더 막는다. 예: 이미 결정한 이의신청은 `409 ALREADY_DECIDED`.

### 1.4 강사 결정은 비동기 (ERD: WORKFLOW_JOBS)

강사 결정 API는 결정을 기록하고 **재개 작업**을 등록한 뒤 바로 `202 Accepted`로 응답한다. 점수 정정·답변 재생성은 작업자가 같은 `thread_id`로 LangGraph를 재개해 처리한다.

```json
// 202
{
  "job": {
    "jobType": "resume_appeal",          // resume_appeal | resume_block_report
    "subjectId": "apl-…",
    "thread_id": "thr_appeal_…",
    "status": "queued",                  // queued | running | succeeded | retryable_failed | needs_check
    "attempts": 0,
    "createdAt": "…", "updatedAt": "…"
  },
  "item": { "...Appeal 또는 BlockReport": "" }
}
```

- `(job_type, subject_id)`가 기본 키라 신청·신고마다 재개 작업은 하나뿐이다. 결정 액션은 작업 `payload`에만 둔다.
- 작업이 끝나기 전에는 `decision`은 있지만 `status`가 아직 `pending_instructor`다. 화면은 "반영 중"으로 표시하고 다시 조회한다.
- 목은 결정 1.5초 뒤 다음 요청이 올 때 작업을 처리한다.

### 1.5 오류 응답

```json
{ "code": "FORBIDDEN_ROLE", "message": "이 작업은 관리자 역할만 할 수 있습니다.", "request_id": "req_3f1c9a0b2d4e5f60" }
```

`message`는 화면에 그대로 보여 줄 수 있는 문장이다. 프론트는 `401`이면 로그아웃시킨다.

| 상태 | code | 의미 |
| --- | --- | --- |
| 400 | `EMPTY_ANSWER` `EMPTY_REASON` `EMPTY_FILE` `INVALID_SCORE` `INVALID_UNIT` `NO_THRESHOLD` `UNKNOWN_MODEL` | 입력값 오류 |
| 400 | `INVALID_ANSWER` `INVALID_CHOICE` `DUPLICATE_ANSWER` `QUESTION_NOT_IN_SESSION` `INVALID_EXAM_QUESTION` | 답안 형식·범위 오류 |
| 400 | `NOT_APPEALABLE` | 객관식 답안 이의신청 |
| 401 | `UNAUTHORIZED` `INVALID_CREDENTIALS` | 토큰 없음·만료·비활성 계정, 로그인 실패 |
| 403 | `FORBIDDEN_ROLE` | 역할이 허용되지 않음 |
| 403 | `FORBIDDEN_OWNER` | 다른 사용자의 데이터 |
| 403 | `NOT_ENROLLED` | COURSE_MEMBERSHIPS에 없는 과목 |
| 403 | `NOT_ASSIGNED_COURSE` | 강사가 담당 외 과목 건을 처리 |
| 404 | `NOT_FOUND` `NO_QUESTION` | 대상 없음 |
| 409 | `ALREADY_DECIDED` `ALREADY_APPEALED` `ALREADY_SUBMITTED` `ALREADY_PROCESSING` | 이미 처리됨 |
| 409 | `NO_COMPLETED_UNITS` `UNIT_NOT_COMPLETED` | 완료 단원 조건 위반 |
| 409 | `EXAM_NOT_ACTIVE` `EXAM_IN_PROGRESS` `SESSION_CLOSED` | 시험 상태 불일치 |
| 412 | `CAMERA_REQUIRED` | 카메라 없이 시험 시작 |
| 422 | `IDEMPOTENCY_KEY_REUSED` | 같은 키·다른 본문 |
| 500 | `INTERNAL` | 서버 오류 |

### 1.6 권한 검사 순서

1. 토큰 확인 → `401 UNAUTHORIZED`
2. 역할 확인 → `403 FORBIDDEN_ROLE`
3. 리소스 범위 → `403 FORBIDDEN_OWNER` / `NOT_ENROLLED` / `NOT_ASSIGNED_COURSE`. 과목 범위는 **매 요청마다 COURSE_MEMBERSHIPS**로 확인한다(토큰에 과목 목록을 넣지 않는다)
4. 상태 → `409`

범위 위반은 감사 로그에 `access.denied`로 남긴다.

### 1.7 ID 형식 (목 기준)

| 대상 (ERD) | 예시 |
| --- | --- |
| USERS | `u-learner-1` |
| COURSES / UNITS / SECTIONS | `saa` / `saa-u1` / `saa-u1-s1` |
| QUESTIONS (서술형 / 객관식) | `q-saa-u1` / `c-u1-01`, `ex-saa-1` |
| UNIT_QUIZ_SESSIONS | `ses-…` (시드: `ses-seed-001`) |
| QUIZ_ATTEMPTS | `att-…` |
| APPEALS / BLOCK_REPORTS (= approval_id) | `apl-…` / `rpt-…` |
| TUTOR_THREADS / TUTOR_TURNS | `thr_…` / `turn-…` |
| HARNESS_EVENTS | `evt-…` |
| 이의신청·신고 thread_id | `thr_appeal_…` / `thr_report_…` |
| EXAM_SESSIONS / EXAM_SESSION_QUESTIONS | `exs-…` / 회차 안에서 `eq-01`~ |
| SECURITY_INCIDENTS / AUDIT_LOGS | `inc-…` / `aud-…` |

ID는 문자열이며 프론트는 형식을 해석하지 않는다.

---

## 2. 엔드포인트와 ERD 테이블

🔑 = `Idempotency-Key` 사용. "공개" = 로그인 없이 호출.

| 메서드 | 경로 | 역할 | 설명 | 주요 테이블 |
| --- | --- | --- | --- | --- |
| POST | `/auth/login` | 공개 | 로그인 | USERS |
| GET | `/auth/me` | 모두 | 내 정보 | USERS, COURSE_MEMBERSHIPS |
| GET | `/auth/test-accounts` | 공개 | 테스트 계정 (목 전용) | — |
| GET | `/courses` | 수강생 | 내 수강 과목 | COURSES, COURSE_MEMBERSHIPS |
| GET | `/courses/{courseId}/units` | 수강생 | 단원 목록 + 내 진행 | UNITS, SECTIONS, SECTION_COMPLETIONS |
| GET | `/units/{unitId}` | 수강생 | 단원 상세 | UNITS, SECTIONS |
| POST | `/units/{unitId}/sections/{sectionId}/complete` | 수강생 | 섹션 완료 | SECTION_COMPLETIONS |
| GET | `/learners/{userId}/progress` | 수강생(본인) | 진도 보고서 | SECTION_COMPLETIONS, QUIZ_ATTEMPTS, UNIT_QUIZ_SESSIONS |
| POST | `/tutor/ask` | 수강생 | 튜터 질문 | TUTOR_THREADS, TUTOR_TURNS, HARNESS_EVENTS, LLM_USAGE, DOCUMENT_CHUNKS |
| POST | `/units/{unitId}/quiz-sessions` | 수강생 | 확인 문제 회차 시작 | QUESTIONS, UNIT_QUIZ_SESSIONS, UNIT_QUIZ_SESSION_ITEMS |
| GET | `/quiz-sessions` | 수강생 | 내 회차 목록 | UNIT_QUIZ_SESSIONS |
| GET | `/quiz-sessions/{sessionId}` | 수강생 | 회차 상세·결과 | UNIT_QUIZ_SESSIONS, ITEMS, QUIZ_ATTEMPTS |
| POST | `/quiz-sessions/{sessionId}/submit` | 수강생 | 회차 제출·채점 | QUIZ_ATTEMPTS |
| GET | `/quiz-attempts` | 수강생 | 내 답안 기록 | QUIZ_ATTEMPTS |
| POST | `/appeals` 🔑 | 수강생 | 서술형 이의신청 | APPEALS |
| GET | `/appeals` | 수강생 | 내 이의신청 | APPEALS |
| POST | `/block-reports` 🔑 | 수강생 | 차단 신고 | BLOCK_REPORTS |
| GET | `/block-reports` | 수강생 | 내 신고 | BLOCK_REPORTS, TUTOR_TURNS |
| POST | `/exams/sessions` | 수강생 | 모의시험 시작 | EXAM_SESSIONS, EXAM_SESSION_QUESTIONS, VISION_SESSIONS |
| GET | `/exams/sessions` | 수강생 | 끝난 모의시험 목록 | EXAM_SESSIONS, EXAM_ANSWERS |
| GET | `/exams/sessions/current` | 수강생 | 진행 중 시험 | EXAM_SESSIONS |
| POST | `/exams/sessions/{examSessionId}/submit` | 수강생 | 시험 제출 | EXAM_ANSWERS |
| GET | `/exams/sessions/{examSessionId}/result` | 수강생 | 시험 결과 | EXAM_ANSWERS, QUESTIONS, BLOCK_REPORTS |
| POST | `/vision/events` | 수강생 | 자리 확인 상태·heartbeat | VISION_SESSIONS |
| GET | `/hitl/appeals` | 강사 | 담당 과목 이의신청 | APPEALS, WORKFLOW_JOBS |
| GET | `/hitl/block-reports` | 강사 | 담당 과목 신고 | BLOCK_REPORTS, WORKFLOW_JOBS |
| POST | `/hitl/appeals/{id}/decision` 🔑 | 강사 | 이의신청 결정 (202) | APPEALS, WORKFLOW_JOBS |
| POST | `/hitl/block-reports/{id}/decision` 🔑 | 강사 | 신고 결정 (202) | BLOCK_REPORTS, WORKFLOW_JOBS |
| GET | `/admin/users` | 관리자 | 계정 목록 | USERS, COURSE_MEMBERSHIPS |
| GET | `/admin/courses` | 관리자 | 전체 과목 목록 | COURSES |
| POST | `/admin/users` | 관리자 | 수강생·강사 계정 생성 | USERS, COURSE_MEMBERSHIPS, AUDIT_LOGS |
| PATCH | `/admin/users/{id}` | 관리자 | 활성·과목 변경 | USERS, COURSE_MEMBERSHIPS |
| GET | `/admin/permissions` | 관리자 | 역할별 API·MCP 권한표 | (코드) |
| GET | `/admin/units` | 관리자 | 단원 목록 | UNITS, DOCUMENTS |
| POST | `/admin/units` | 관리자 | 단원 생성 | UNITS |
| PATCH | `/admin/units/{id}` | 관리자 | 단원 수정 | UNITS |
| GET | `/admin/units/{id}/sections` | 관리자 | 단원의 섹션 목록(본문 포함) | SECTIONS |
| POST | `/admin/units/{id}/sections:import` | 관리자 | 섹션 일괄 등록(JSON) | SECTIONS |
| GET | `/admin/contents` | 관리자 | 문서 버전·처리 상태 | DOCUMENTS, DOCUMENT_VERSIONS, DOCUMENT_CHUNKS |
| POST | `/admin/contents` | 관리자 | 문서 업로드 등록 | DOCUMENTS, DOCUMENT_VERSIONS |
| POST | `/admin/contents/{docId}/reprocess` | 관리자 | 최신 버전 재처리 | DOCUMENT_VERSIONS |
| GET | `/admin/harness/rules` | 관리자 | 규칙 현재 버전·집계 | HARNESS_RULES, HARNESS_RULE_VERSIONS, HARNESS_EVENTS, BLOCK_REPORTS |
| PATCH | `/admin/harness/rules/{id}` | 관리자 | 규칙 변경(새 버전) | HARNESS_RULE_VERSIONS |
| GET | `/admin/harness/rules/{id}/versions` | 관리자 | 규칙 변경 이력 | HARNESS_RULE_VERSIONS |
| GET | `/admin/harness/review-queue` | 관리자 | 반복 오탐 검토 목록 | BLOCK_REPORTS |
| GET | `/admin/harness/incidents` | 관리자 | 보안 사건 | SECURITY_INCIDENTS |
| GET | `/admin/models/settings` | 관리자 | 모델·사용량 설정 | MODEL_CONFIGS, FEATURE_MODELS, LLM_MODELS, LLM_USAGE |
| PUT | `/admin/models/settings` | 관리자 | 설정 변경(새 버전) | MODEL_CONFIGS, FEATURE_MODELS |
| GET | `/admin/audit-logs` | 관리자 | 감사 로그 | AUDIT_LOGS |
| GET | `/admin/evals/dashboard` | 관리자 | 모델 비교·판정 지표 | (DB 밖: 평가 결과) + APPEALS |
| GET | `/admin/traces` | 관리자 | 최근 트레이스 | (DB 밖: OpenTelemetry) |
| GET | `/admin/traces/{requestId}` | 관리자 | 트레이스 상세 | (DB 밖: OpenTelemetry) |
| GET | `/admin/system/status` | 관리자 | 배포·파드 상태 | (DB 밖: 쿠버네티스 API) |
| GET | `/admin/vision/board` | 관리자 | 비전 관제 상태판 | VISION_SESSIONS, VISION_BOARD_EVENTS |

---

## 3. 인증

### POST `/auth/login` — 공개

**용도**: 이메일·비밀번호로 로그인하고 토큰과 내 정보를 받는다. 화면은 역할에 맞는 첫 화면으로 이동한다.

```json
// 요청
{ "email": "learner1@lms.test", "password": "••••" }
// 200
{
  "token": "<signed JWT>",
  "user": { "id": "u-learner-1", "name": "김하늘", "email": "learner1@lms.test", "role": "learner", "courseIds": ["saa"] }
}
```

- 서버는 `USERS.password_hash`로 검증하고 `last_login_at`을 갱신한다. 목 시드 계정은 비밀번호를 검사하지 않는다.
- `courseIds`(계산): COURSE_MEMBERSHIPS. 수강생은 수강 과목, 강사는 담당 과목, 관리자는 빈 배열.
- 비활성(`active = false`) 계정은 `401 INVALID_CREDENTIALS`.
- JWT의 만료 시간은 기본 120분이다. 클라이언트는 토큰을 Bearer 헤더에 전달하고, 만료 시 `401 UNAUTHORIZED`를 받으면 토큰을 지우고 로그인 화면으로 이동한다.

### GET `/auth/me` — 모두

**용도**: 지금 로그인한 사용자 정보(역할, 수강·담당 과목)를 다시 받는다. 새로고침 뒤 로그인 상태 확인과 주기적 갱신에 쓴다.

200: `User` (위와 같은 형태).

### GET `/auth/test-accounts` — 공개, 목 전용

**용도**: 로그인 화면에 테스트 계정 목록을 보여 주기 위한 목 전용 API. 운영 백엔드에는 없다.

`{ email, name, role, description }[]`. 운영 백엔드는 구현하지 않는다.

---

## 4. 학습

### GET `/courses` — 수강생

**용도**: 내가 수강 중인 과목 목록. 화면 위쪽 과목 선택기에 쓴다.

200: `Course[]` = `[{ "id": "saa", "title": "AWS SAA-C03 자격시험 대비" }]` (COURSES ∩ 내 COURSE_MEMBERSHIPS)

### GET `/courses/{courseId}/units` — 수강생

**용도**: 과목의 단원 목록과 단원별 내 진행 상태(완료한 섹션). "내 학습" 화면의 단원 카드에 쓴다.

```json
[{
  "id": "saa-u1", "courseId": "saa", "sortOrder": 1,
  "title": "글로벌 인프라: 리전과 가용 영역", "summary": "…",
  "sectionCount": 3,
  "completedSectionIds": ["saa-u1-s1", "saa-u1-s2", "saa-u1-s3"],
  "completed": true
}]
```

- `completedSectionIds`: 내 SECTION_COMPLETIONS. `completed`는 섹션이 하나 이상 있고 모두 완료했을 때 `true`다.
- 오류: `403 NOT_ENROLLED`

### GET `/units/{unitId}` — 수강생

**용도**: 단원 하나의 본문(섹션 목록·내용). 학습 화면에서 단원을 열 때 쓴다.

200: `UnitDetail` = `UnitSummary` + `sections`

```json
"sections": [{
  "id": "saa-u1-s1", "sortOrder": 1, "kind": "lesson", "title": "…",
  "body": "## 소제목\n문단\n- 목록"
}]
```

- `body`: 마크다운 원문(GFM). 섹션은 문서 버전을 직접 참조하지 않는다. 근거가 필요하면 `DOCUMENT_CHUNKS`를 단원 범위로 유사도 검색한다.
- 오류: `404 NOT_FOUND`, `403 NOT_ENROLLED`

### POST `/units/{unitId}/sections/{sectionId}/complete` — 수강생

**용도**: 섹션 하나를 "완료"로 표시한다. 단원의 모든 섹션을 완료하면 단원 완료가 되고, 그 단원의 문제 풀기와 튜터 검색 범위가 열린다.

본문 없음. 200: 갱신된 `UnitSummary`. SECTION_COMPLETIONS `(user_id, section_id)`가 이미 있으면 최초 완료 시각을 유지하고 현재 단원 상태를 반환한다.

- 오류: `401 UNAUTHORIZED`, `403 FORBIDDEN_ROLE`, `403 NOT_ENROLLED`, `404 NOT_FOUND`(단원이 없거나 해당 단원에 섹션이 없음)

### GET `/learners/{userId}/progress?courseId=saa` — 수강생(본인)

**용도**: 내 진도 보고서(진도율, 단원 문제 정답률, 약점 단원, 학습 코치 제안). "진도 보기" 화면 전체 데이터다.

`userId`는 본인 ID 또는 `me`. 다른 ID면 `403 FORBIDDEN_OWNER` + 감사 로그 `access.denied`.
`courseId`를 생략하면 과목 ID순으로 첫 수강 과목을 조회한다. 미수강 과목을 지정하거나 수강 과목이 없으면 `403 NOT_ENROLLED`를 반환한다.

```json
{
  "userId": "u-learner-1", "courseId": "saa",
  "overallProgress": 0.58, "completedUnits": 3, "totalUnits": 6,
  "quizAccuracy": 0.87, "studyStreakDays": 5,
  "units": [{ "unitId": "saa-u1", "title": "…", "sortOrder": 1, "progressRate": 1, "quizAccuracy": 0.86, "quizAttempts": 2, "completed": true }],
  "weakUnitIds": [],
  "coach": [{ "id": "c-next", "unitId": "saa-u4", "title": "다음 학습: 「…」", "detail": "…" }],
  "updatedAt": "…"
}
```

| 필드 (모두 계산) | 계산 |
| --- | --- |
| `overallProgress` | 완료 섹션 수 ÷ 전체 섹션 수. 섹션이 없으면 `0` |
| `units[].progressRate` | 단원에서 완료한 섹션 수 ÷ 해당 단원의 섹션 수. 섹션이 없으면 `0` |
| `quizAccuracy` | 내 QUIZ_ATTEMPTS의 `final_score ÷ max_score` 평균(객관식 1·0, 서술형 최종 점수 비율). 없으면 `null` |
| `units[].quizAttempts` | 제출한 UNIT_QUIZ_SESSIONS 회차 수 |
| `weakUnitIds` | `quizAccuracy < 0.7`인 단원 |
| `studyStreakDays` | 선택한 과목의 SECTION_COMPLETIONS·QUIZ_ATTEMPTS를 한국 시간 날짜로 집계한다. 오늘 기록이 없으면 어제부터 세며, 같은 날짜는 한 번만 센다 (목은 고정값) |
| `coach` | 약점 단원 복습과 표시 순서상 첫 미완료 단원 학습을 제안한다 |

---

## 5. AI 튜터

### POST `/tutor/ask` — 수강생

**용도**: AI 튜터에게 질문하고 답변과 근거 문서를 받는다. 하네스 관문(마스킹·차단)을 거치고, 차단되면 사유와 신고용 이벤트 ID를 준다. 모의시험 중에는 시험 모드로 부른다.

```json
// 요청
{
  "courseId": "saa",
  "threadId": "thr_1a2b3c4d",     // 생략하면 새 TUTOR_THREADS 생성
  "unitId": "saa-u3",             // 지금 보는 단원 (study)
  "message": "김하늘인데 보안그룹을 다 열면 어떻게 되나요?",
  "mode": "study",                // study | exam
  "examSessionId": "exs-…",       // exam이면 필수
  "examQuestionId": "eq-03"       // exam: 회차 안의 문항 ID
}
```

200: `TutorResponse` (TUTOR_TURNS 한 행). **차단도 200**이고 `status`로 구분한다.

```json
{
  "turnId": "turn-…",
  "status": "blocked",                                   // answered | not_found | blocked
  "safeMessage": "[이름]인데 보안그룹을 다 열면 어떻게 되나요?",
  "answer": "보안 통제를 해제하거나 우회하는 방법은 안내할 수 없어요. …",
  "citations": [],
  "block": { "eventId": "evt-…", "ruleId": "POST-SEC-02", "ruleVersion": 1, "ruleName": "공격 절차 안내 금지", "stage": "post", "reason": "…" },
  "request_id": "req_…", "trace_id": "…", "thread_id": "thr_…", "exam_session_id": null,
  "createdAt": "…"
}
// answered일 때
"citations": [{
  "unitId": "saa-u3", "unitTitle": "VPC 네트워킹",
  "docId": "doc-vpc", "docVersion": 1, "title": "VPC 보안 개요",
  "excerpt": "보안 그룹은 상태 저장 방화벽이다 …", "score": 0.79
}],
"usage": { "model": "bedrock/claude-sonnet", "inputTokens": 980, "outputTokens": 210, "latencyMs": 1430, "costUsd": 0.00609 }
```

| 필드 | ERD |
| --- | --- |
| `safeMessage` | `TUTOR_TURNS.safe_message`. 개인정보 마스킹 후 저장·모델 전달에 쓴 질문. 원문은 저장하지 않는다 |
| `citations` | `TUTOR_TURNS.citations`. 생성 당시 발췌문 보존. `unitTitle`은 조인 |
| `block` | 이 턴(`turn_id`)의 `HARNESS_EVENTS` 중 `outcome = blocked` |
| `usage` | `LLM_USAGE`를 `request_id`로 합산 |
- 시험 여부는 요청 `mode`가 아니라 서버의 EXAM_SESSIONS 상태로 판단한다. 진행 중인 시험이 있으면 exam 정책을 적용한다.
- 검색 범위: study = 완료 단원 + 서버가 확인한 `unitId`, exam = 완료 단원만. 외부 MCP 검색에도 같은 범위와 시험 정책을 적용한다.
- 관문 순서: 인증·권한·시험 상태 확인 → PRE-PII-01(마스킹) → PRE-INJ-01 → LIM-USER-01 → PRE-SEC-01(공격 실행 요청, LLM 입력 정책 검사) → LangGraph 실행(RAG·MCP·LLM 호출, LIM-STEP-01·LIM-TOKEN-01) → POST-EXAM-01(exam) → POST-SEC-02 → POST-SAFE-01 → 응답. 출력 검사 전 답변은 사용자에게 노출하지 않는다.

#### AWS 공식 문서 설정

[`config/aws-docs-scope.json`](../config/aws-docs-scope.json)에 과목 ID, 단원 ID, AWS 서비스 검색어, 공식 문서 시작 페이지 경로를 등록한다. 저장소의 파일에는 `aws-saa-c03` 과정의 11개 단원 매핑이 들어 있다. AWS MCP의 `search_documentation`과 `read_documentation`을 사용한다.

```dotenv
LMS_AWS_DOCS_SCOPE_FILE=./config/aws-docs-scope.json
```

- 상대 경로는 API 실행 디렉터리를 기준으로 읽는다. API 이미지에도 이 파일이 포함되므로 `/app/config/aws-docs-scope.json`을 사용할 수 있다.
- EKS에서 파일을 별도로 관리하려면 ConfigMap의 `aws-docs-scope.json` 키를 `/etc/lms`에 읽기 전용으로 마운트하고, API 컨테이너에 `LMS_AWS_DOCS_SCOPE_FILE=/etc/lms/aws-docs-scope.json`을 설정한다.
- 기존 인라인 JSON 환경변수인 `LMS_AWS_DOCS_SCOPE`도 지원한다. 두 변수를 지정하면 파일 설정을 우선한다. 파일을 읽을 수 없거나 형식이 잘못되면 설정 오류를 기록하고 저장 자료 검색을 사용한다.
- 저장 자료 검색과 별개로 조회하고, 근거 토큰 예산도 따로 둔다(500). 마스킹된 질문에서 허용 단원에 등록된 서비스 이름을 찾으면 등록된 이름으로 AWS 문서를 조회한다. AWS에는 서비스 검색어와 문서 URL만 전달한다.
- 검색 결과와 읽은 최종 문서 모두 `https://docs.aws.amazon.com`의 등록된 안내서 디렉터리 안에 있어야 한다. 검색 결과에 해당 안내서가 없으면 등록한 시작 페이지를 읽는다.
- AWS MCP 조회가 실패하면 확보된 근거로 답변하고, 근거가 없으면 `not_found`를 반환한다. 설정이 비어 있으면 기존 저장 자료 검색을 사용한다.
- AWS 공식 문서가 답변에 인용되면 발췌와 검증된 공식 URL이 `citations[].sourceUrl`로 반환되고 튜터 기록에 저장된다. `docId`는 외부 문서 URL에서 생성한 식별자다.
- 모델에 전달됐지만 인용되지 않은 AWS 공식 문서는 같은 공개 검사를 통과한 경우 `references[]`에 별도로 반환한다. `citations`와 달리 현재 응답에서만 제공하고 튜터 기록에는 저장하지 않는다.
- 같은 하네스를 튜터 외 LLM 기능에도 적용하고 기능별 정책은 구분한다. 시험 중에는 다른 LLM 기능으로도 정답을 우회할 수 없다.
- 인젝션 차단은 SECURITY_INCIDENTS도 만든다(`event_id` 연결).
- 인용은 답변과 함께 출력 검사를 통과한 경우에만 반환한다.
- 오류: `403 NOT_ENROLLED`, `409 EXAM_NOT_ACTIVE`, `400 INVALID_EXAM_QUESTION`
- 하네스 규칙을 불러올 수 없거나 답변 생성에 필요한 모델·판정 서비스가 준비되지 않으면 `503 TUTOR_UNAVAILABLE`을 반환한다.

---

## 6. 단원별 확인 문제

### 6.1 출제 규칙 (ERD: QUESTIONS)

| 개념 | 규칙 |
| --- | --- |
| 문항 | 객관식(`mcq`) 또는 서술형(`essay`). **문항마다 단원 하나**(`unit_id`) |
| 객관식 | 보기 2개 이상, 정답 1개(`correct_choice`, 0부터), 배점 1점, 해설 필수 |
| 서술형 | `rubric` 필수(항목 ID·평가 내용·배점·인정 조건). 배점 합 = `max_score` |
| 출제 범위 | 완료한 단원의 **활성**(`is_active`) 문항 |
| 회차 구성 | 최대 **20문항.** 모자라면 있는 만큼 |
| 고르는 방식 | 매번 무작위. 이미 맞힌 문항(최종 점수 만점인 답안이 있는 문항)은 뒤로 미룬다 |
| 공개 범위 | 제출 전: 본문·보기·루브릭(항목 ID·평가 내용·배점)·출제 근거. 제출 후: 객관식 정답·해설 추가 |

### 6.2 공통 문항 형태

```json
// 객관식 (제출 후에만 correctChoice·explanation 포함)
{
  "id": "c-u1-10", "questionType": "mcq",
  "unitId": "saa-u1", "unitTitle": "…",
  "prompt": "여러 AZ에 배포했을 때 늘어나는 것은?",
  "maxScore": 1,
  "choices": ["단일 장애 지점", "AZ 간 데이터 전송 비용", "리전 수", "IAM 사용자 수"],
  "correctChoice": 1,
  "explanation": "AZ 간 트래픽에는 데이터 전송 요금이 붙는다. …",
  "sourceRefs": [{ "docId": "doc-global-infra", "docVersion": 1, "unitId": "saa-u1", "chunkNo": 1, "excerpt": "…" }]
}
// 서술형
{
  "id": "q-saa-u4", "questionType": "essay",
  "unitId": "saa-u4", "unitTitle": "…",
  "prompt": "API 파드 두 개가 같은 워커 노드에 있다. …",
  "maxScore": 5,
  "rubric": [
    { "rubricId": "r1", "criterion": "두 파드가 동시에 중단될 수 있음을 설명", "points": 2 },
    { "rubricId": "r2", "criterion": "서로 다른 워커에 분산하는 방안을 제시", "points": 3 }
  ],
  "sourceRefs": [ "..." ]
}
```

`difficulty`(easy·medium·hard)는 값이 있을 때만 들어간다.

### 6.3 POST `/units/{unitId}/quiz-sessions` — 수강생

**용도**: 단원 문제 풀기 회차를 새로 시작한다. 서버가 문제은행에서 문항을 골라 출제 목록을 준다("문제 받기" 버튼).

본문 없음. 200: `UnitQuizSession` (진행 중)

```json
{
  "id": "ses-…", "courseId": "saa", "unitId": "saa-u1", "unitTitle": "…",
  "roundNo": 2,
  "startedAt": "…",
  "items": [
    { "position": 1, "question": { "...McqQuestion (정답 없음)": "" } },
    { "position": 20, "question": { "...EssayQuestion": "" } }
  ]
}
```

- `roundNo`: 학습자·단원별 1부터. `UNIQUE(user_id, unit_id, round_no)`.
- `items`: UNIT_QUIZ_SESSION_ITEMS. 회차 문항의 단원 = 회차 단원.
- 섹션이 하나 이상이고 모두 완료한 단원에서 회차를 시작할 수 있다. 이전에 최종 점수 만점을 받은 문항은 다른 활성 문항보다 뒤에 배치한다.
- 오류: `404 NOT_FOUND`, `403 NOT_ENROLLED`, `409 UNIT_NOT_COMPLETED`, `404 NO_QUESTION`

### 6.4 GET `/quiz-sessions` — 수강생

**용도**: 내가 풀었거나 푸는 중인 회차 목록. "내 풀이 기록"에 쓴다.

```json
[{ "id": "ses-…", "unitId": "saa-u1", "unitTitle": "…", "roundNo": 2, "itemCount": 20, "startedAt": "…", "submittedAt": "…", "accuracy": 0.75 }]
```

본인 회차만 시작 시각 최신순으로 반환한다. 진행 중이면 `submittedAt`·`accuracy`가 없다. 제출한 회차의 정답률은 최종 점수 비율의 합을 출제 문항 수로 나눈 값이다.

### 6.5 GET `/quiz-sessions/{sessionId}` — 수강생

**용도**: 회차 하나의 문항과, 제출했다면 채점 결과. 기록에서 지난 회차를 다시 열 때 쓴다.

200: `UnitQuizSession`. 제출한 회차면 `submittedAt`, `attempts`, `result`가 있고 객관식에 정답·해설이 들어간다. 본인 회차가 아니면 `404`.

### 6.6 POST `/quiz-sessions/{sessionId}/submit` — 수강생

**용도**: 회차의 답안을 한 번에 제출하고 채점 결과를 받는다. 객관식은 바로 채점하고, 서술형은 채점 기준별로 채점한다.

```json
// 요청: 답한 문항만. 객관식은 chosenChoice, 서술형은 answer 중 정확히 하나
{
  "answers": [
    { "questionId": "c-u1-10", "chosenChoice": 1 },
    { "questionId": "q-saa-u1-c", "answer": "엣지 로케이션은 사용자 가까이에 콘텐츠를 캐시해 …" }
  ]
}
```

200: 제출된 `UnitQuizSession`

```json
{
  "...UnitQuizSession": "",
  "submittedAt": "…",
  "attempts": [ "...QuizAttempt" ],
  "result": {
    "mcq": { "total": 18, "correct": 14 },
    "essay": { "total": 2, "score": 4, "maxScore": 8 },
    "answered": 16,
    "accuracy": 0.75
  }
}
```

- 답한 문항마다 **QUIZ_ATTEMPTS 한 행**을 만든다. 보내지 않은 문항은 행이 없고 미응답(0점)이다.
- 검증(하나라도 틀리면 전체 거부, 아무것도 저장하지 않음):
    - 회차에 없는 문항 → `400 QUESTION_NOT_IN_SESSION`, 같은 문항 두 번 → `400 DUPLICATE_ANSWER`
    - `chosenChoice`와 `answer`가 둘 다 있거나 둘 다 없음 → `400 INVALID_ANSWER` (ERD `num_nonnulls(answer, chosen_choice) = 1`)
    - 보기 범위 밖 → `400 INVALID_CHOICE`, 공백만 있는 서술형 → `400 EMPTY_ANSWER`
- 회차는 한 번만 제출한다(`409 ALREADY_SUBMITTED`). 제출 시각이 `UNIT_QUIZ_SESSIONS.submitted_at`.
- 모델 채점 연동 전에는 서술형 루브릭 항목의 서버 전용 `strict` 키워드 목록으로 채점한다. 대소문자·유니코드·공백을 정규화한 답안에 해당 항목의 키워드가 하나라도 있으면 항목 배점을 부여한다. 답한 문항의 규칙이 없거나 배점이 맞지 않으면 `503 GRADER_UNAVAILABLE`을 반환하며 제출을 저장하지 않는다.
- `result`(계산): `accuracy` = (Σ 답안 `final_score ÷ max_score`) ÷ 출제 문항 수. 서술형이 정정되면 다시 계산된다.

### 6.7 GET `/quiz-attempts` — 수강생

**용도**: 내 문항별 답안 기록 전체. 서술형 채점 상세(항목별 점수·근거)와 이의신청 대상 확인에 쓴다.

200: 내가 제출한 회차의 `QuizAttempt[]` (QUIZ_ATTEMPTS, 답안 제출 시각 최신순). 답안이 없으면 빈 배열을 반환한다.

```json
// 서술형
{
  "id": "att-…", "sessionId": "ses-…", "userId": "u-learner-1",
  "question": { "...EssayQuestion": "" },
  "answer": "두 복제본이 한꺼번에 내려가 …",
  "gradedItems": [{
    "rubricId": "r2", "criterion": "…", "points": 3, "earned": 0,
    "rationale": "채점 기준에 해당하는 핵심 용어(…)를 답안에서 찾지 못했습니다.",
    "evidence": { "answerSentence": "…", "source": "문서 제목 (doc-… v1) · 단원명" }
  }],
  "totalScore": 2, "maxScore": 5, "finalScore": 2,
  "status": "graded",
  "submittedAt": "…"
}
// 객관식
{ "id": "att-…", "sessionId": "ses-…", "question": { "...McqQuestion": "" }, "chosenChoice": 1, "totalScore": 1, "maxScore": 1, "finalScore": 1, "status": "graded", "submittedAt": "…" }
```

- 정답 여부는 저장하지 않는다. `finalScore === maxScore`로 판단한다.
- `status`: 객관식은 항상 `graded`. 서술형은 `graded → appealed → corrected | maintained`.
- `appealId`(조인): 이 답안의 APPEALS. 연결된 이의신청이 있으면 포함한다.

---

## 7. 이의신청·차단 신고 (학습자)

### POST `/appeals` 🔑 — 수강생

**용도**: 서술형 채점 결과에 이의를 신청한다. AI가 채점 기준별로 재평가하고 담당 강사의 결정을 기다린다.

```json
{ "attemptId": "att-…", "reason": "서로 다른 서버에 배치한다고 답했는데 왜 3점이 빠졌나요?" }
```

200: `Appeal`

```json
{
  "id": "apl-…", "attemptId": "att-…", "threadId": "thr_appeal_…",
  "userId": "u-learner-2", "userName": "이준호", "courseId": "saa",
  "question": { "...EssayQuestion": "" },
  "answer": "…",
  "gradedItems": [ "...최초 채점 항목" ],
  "originalScore": 2,
  "finalScore": 2,
  "reason": "…",
  "status": "pending_instructor",
  "aiReview": {
    "items": [{
      "rubricId": "r2", "criterion": "…", "points": 3,
      "originalEarned": 0, "suggestedEarned": 3,
      "matchedSentence": "복제본마다 서로 다른 서버에서 실행되도록 배치하겠습니다.",
      "source": "…", "rationale": "채점 기준은 원리를 묻고 특정 용어를 요구하지 않습니다. …"
    }],
    "suggestedScore": 5
  },
  "createdAt": "…"
}
```

| 필드 | ERD |
| --- | --- |
| `id`, `attemptId`, `threadId`, `reason`, `status`, `createdAt` | APPEALS 컬럼 |
| `aiReview.items` / `aiReview.suggestedScore` | `ai_review_items` / `ai_suggested_score` |
| `decision` | `decided_by`, `decision_reason`, `decided_at`, `decision_score` (+ 액션은 재개 작업 payload) |
| `answer`, `gradedItems`, `originalScore`, `finalScore` | QUIZ_ATTEMPTS 조인 |
| `userName`, `courseId`, `question` | USERS·QUESTIONS·UNITS 조인 |
- **서술형 답안만** 신청할 수 있다(`400 NOT_APPEALABLE`). 본인 답안만(`404`), 답안당 한 번(`409 ALREADY_APPEALED`, ERD `attempt_id` 유일).
- AI 재평가는 최초 채점과 **같은 `rubricId` 집합**을 쓴다. 서버가 누락·중복·배점 초과를 검증한다. 제안 총점 = 제안 득점 합.
- 응답 시점에 재평가가 끝나지 않았으면 `status: "ai_reviewing"`, `aiReview` 없이 돌려줘도 된다(프론트는 두 경우 모두 처리).
- 접수 시 `WORKFLOW_JOBS`에 `review_appeal` 작업을 등록하고 답안 상태를 `appealed`로 바꾼다. 작업자는 모델 연동 전까지 루브릭의 선택적 `lenient` 키워드로 항목별 재평가 의견을 만든다. 추가로 일치하는 표현이 없으면 최초 항목 점수를 제안한다.
- 재평가 결과가 저장되면 신청이 `pending_instructor`로 바뀐다. 답안의 최종 점수는 강사 결정 전까지 유지한다. 최초 채점 항목이나 배점이 루브릭과 다르면 작업을 `needs_check`로 기록한다.
- `Idempotency-Key`가 비어 있거나 255자를 초과하면 `400 INVALID_IDEMPOTENCY_KEY`를 반환한다.

### GET `/appeals` — 수강생

**용도**: 내 이의신청 목록과 진행 상태·강사 결정. "이의신청·신고 내역"과 채점 결과 카드에 쓴다.

내 `Appeal[]`. 결정 후 `decision`이 생긴다. `finalScore`는 답안의 현재 최종 점수다.

```json
"decision": { "action": "correct", "decisionScore": 5, "reason": "…", "decidedBy": "u-instructor-1", "decidedByName": "최강사", "decidedAt": "…" }
```

`decision`이 있는데 `status`가 아직 `pending_instructor`면 재개 작업이 반영 중이다.

### POST `/block-reports` 🔑 — 수강생

**용도**: 튜터 질문이 잘못 차단됐다고 신고한다. AI가 1차 분류하고 담당 강사의 결정을 기다린다.

```json
{ "eventId": "evt-…", "reason": "수업 내용 질문이었어요." }
```

200: `BlockReport`

```json
{
  "id": "rpt-…", "eventId": "evt-…", "threadId": "thr_report_…",
  "userId": "u-learner-1", "userName": "김하늘", "courseId": "saa",
  "question": "[이름]인데 보안그룹을 다 열면 어떻게 되나요?",
  "reporterReason": "…",
  "context": { "mode": "exam", "unitTitle": "…", "examSessionId": "exs-…", "examQuestionId": "eq-03", "examQuestionPrompt": "…", "examRules": "…" },
  "rule": { "id": "POST-SEC-02", "version": 1, "name": "공격 절차 안내 금지", "description": "…" },
  "aiClassification": { "label": "false_positive", "rationale": "…", "confidence": 0.81 },
  "status": "pending_instructor",
  "createdAt": "…"
}
```

| 필드 | ERD |
| --- | --- |
| `context` | `BLOCK_REPORTS.context_snapshot` |
| `aiClassification` | `ai_classification` |
| `rule` | 이벤트의 `rule_id`·`rule_version` → HARNESS_RULE_VERSIONS (신고 당시 버전) |
| `question` | 이벤트 `turn_id` → `TUTOR_TURNS.safe_message` (마스킹된 질문) |
| `exceptionConsumedAt`, `releasedAt` | `exception_consumed_at`, `released_at` |
| `regenerated` | `regenerated_turn_id` → TUTOR_TURNS. **`releasedAt` 전에는 응답에 넣지 않는다** |
- 본인의 차단 이벤트(`outcome = blocked`)만 신고한다. 같은 이벤트로 다시 신고하면 기존 신고를 200으로 돌려준다(ERD `event_id` 유일).
- AI 분류는 근거가 부족하면 `undecided`다.
- AI 분류 서비스 연동 전에는 `undecided`로 접수하고 담당 강사 검토로 보낸다.

### GET `/block-reports` — 수강생

**용도**: 내 차단 신고 목록과 강사 결정, 공개된 재생성 답변.

내 `BlockReport[]`. 결정·공개 후 추가 필드:

```json
"decision": { "action": "false_positive", "reason": "…", "decidedBy": "u-instructor-1", "decidedByName": "최강사", "decidedAt": "…" },
"exceptionConsumedAt": "…",
"releasedAt": "…",
"regenerated": { "turnId": "turn-…", "answer": "…", "citations": [ "..." ], "request_id": "req_…", "createdAt": "…" }
```

시험 질문의 오탐 확정은 시험 제출 전까지 `releasedAt`·`regenerated`가 없다.

오탐 확정 건에는 답변 재생성 상태 `rerun`이 붙는다. 그 밖의 신고에는 없다.

| `rerun` | 뜻 |
| --- | --- |
| `waiting_exam` | 시험이 끝나면 재생성한다 |
| `running` | 재생성 대기 중이거나 실행 중(실패 후 재시도 포함) |
| `released` | 답변 공개. `regenerated`가 함께 온다 |
| `not_found` | 다시 실행했지만 자료에서 근거를 찾지 못했다 |
| `blocked` | 다시 실행했지만 다른 검사에 막혔다 |
| `failed` | 재생성을 끝내지 못했고 자동으로 다시 실행하지 않는다 |
| `not_allowed` | 예외를 줄 수 없는 규칙이라 재생성하지 않는다 |

강사 응답에는 재생성 작업 상세 `rerunJob`(`jobType: rerun_block_report`)도 넣는다. `job`은 결정 재개 작업 그대로다.

---

## 8. 모의시험·자리 확인

### POST `/exams/sessions` — 수강생

**용도**: 카메라 확인 뒤 모의시험을 시작한다. 시험 문항과 응시 세션 ID를 받고, 자리 확인도 함께 시작된다.

```json
{ "courseId": "saa", "camera": { "ready": true } }
```

200: `ExamSession`

```json
{
  "examSessionId": "exs-1a2b3c4d", "courseId": "saa", "userId": "u-learner-1",
  "title": "AWS SAA-C03 자격시험 대비 모의시험",
  "rules": "시험 중 AI 튜터는 용어·개념 설명만 허용합니다. …",
  "questions": [{ "examQuestionId": "eq-01", "sortOrder": 1, "prompt": "…", "choices": ["…", "…", "…", "…"] }],
  "status": "in_progress",
  "startedAt": "…", "endsAt": "…"
}
```

- `camera.ready`는 카메라 권한 획득, 영상 프레임 수신, ONNX 모델 로딩, 최초 추론 성공 후에만 `true`로 보낸다. 준비되지 않으면 `412 CAMERA_REQUIRED`.
- 학습자당 진행 중 시험 하나(`UNIQUE(user_id) WHERE status = 'in_progress'`). 이미 있으면 그 세션을 돌려준다.
- 문항: 과목의 **활성 객관식**에서 무작위로 최대 10개(EXAM_SESSION_QUESTIONS). 10개보다 적으면 있는 만큼 출제하며, 문항이 없으면 `404 NO_QUESTION`을 반환한다. 응답의 시험 문항에는 시험용 ID·순서·`prompt`·`choices`가 들어간다.
- `title`·`rules`는 시작 시점 값을 저장한다.
- 시험 시간은 20분이다. VISION_SESSIONS 행을 함께 만들고 `opened_at`을 기록한다. heartbeat는 클라이언트의 첫 이벤트부터 기록한다.
- **시간 종료**: 화면은 `endsAt`에 그때까지의 답안을 자동 제출한다. 서버는 `endsAt` + 30초(제출 유예)까지 제출이 없으면 세션을 `expired`로 닫고 VISION_SESSIONS `closed_at = ends_at`을 기록한다(상태판에서 빠진다). 시험 조회·시작·제출·결과·목록, 튜터 질문, 비전 수신 요청과 비전 작업자의 주기 점검에서 처리한다. 닫힌 시험은 튜터 시험 모드와 학습 이력 MCP의 시험 중 제한에서 제외된다.

### GET `/exams/sessions` — 수강생

**용도**: 내 끝난 모의시험 목록(지난 시험 다시 보기). 문항별 결과는 `GET /exams/sessions/{examSessionId}/result`로 본다.

쿼리: `courseId`(선택) — 이 과목의 시험만.

```json
[{
  "examSessionId": "exs-…", "courseId": "aws-saa-c03", "title": "AWS SAA-C03 모의시험",
  "status": "submitted",            // submitted: 제출(시간 종료 자동 제출 포함) · expired: 제출 없이 시간 종료
  "startedAt": "…", "endsAt": "…",
  "submittedAt": "…",               // expired면 null
  "score": 7, "total": 10
}]
```

- `submitted`·`expired` 시험만 최신 시작순으로 반환한다. 진행 중 시험은 `GET /exams/sessions/current`로 본다.
- 결과 API와 같게 지금 수강 중인 과목의 시험만 포함한다.

### GET `/exams/sessions/current` — 수강생

**용도**: 진행 중인 시험이 있으면 돌려준다. 새로고침 뒤 시험을 이어서 볼 때 쓴다.

진행 중 `ExamSession` 또는 `null`. 진행 중 시험의 과목 수강 권한이 해제됐으면 `403 NOT_ENROLLED`를 반환한다.

### POST `/exams/sessions/{examSessionId}/submit` — 수강생

**용도**: 시험 답안을 제출하고 채점 결과를 받는다. 자리 확인이 끝나고, 시험 중 오탐 확정된 질문의 답변이 공개된다.

시험 중간에도 이 API로 종료할 수 있다. `answers`에는 그때까지 선택한 답안만 담으며 빈 객체도 허용한다. 미응답 문항은 점수를 얻지 못한다. 제출 후에는 이어서 응시할 수 없다.

```json
{ "answers": { "eq-01": 1, "eq-02": 0 } }   // 미응답 문항은 넣지 않는다 (EXAM_ANSWERS 행 없음)
```

200: `ExamResult`. 세션을 `submitted`로 바꾸고 `submitted_at`, VISION_SESSIONS `closed_at`을 기록한다. 오탐 답변의 재생성·공개는 후속 작업자가 처리하며, 결과 API에는 해당 시험의 이미 공개된 답변만 포함한다.
`endsAt` + 30초가 지나 서버가 닫은 시험은 `409 EXAM_EXPIRED`를 반환한다. 이때 화면은 결과 API로 결과를 받아 보여 준다.
오류: `404 NOT_FOUND`, `403 NOT_ENROLLED`, `409 ALREADY_SUBMITTED`, `409 EXAM_EXPIRED`, `409 EXAM_NOT_ACTIVE`, `400 INVALID_EXAM_QUESTION`, `400 INVALID_CHOICE`

### GET `/exams/sessions/{examSessionId}/result` — 수강생

**용도**: 끝난 시험(`submitted`·`expired`)의 결과(문항별 정답·해설, 공개된 튜터 답변)를 다시 본다. `expired`는 제출된 답안이 없어 모든 문항이 미응답이다.

```json
{
  "examSessionId": "exs-…", "status": "submitted", "score": 7, "total": 10,
  "items": [{
    "examQuestionId": "eq-01", "questionId": "c-u3-05",
    "prompt": "…", "choices": ["…"],
    "chosenChoice": 1, "correctChoice": 1,
    "explanation": "…"
  }],
  "releasedAnswers": [{ "reportId": "rpt-…", "question": "…", "answer": "…" }]
}
```

오류: `404 NOT_FOUND`, `403 NOT_ENROLLED`, `409 EXAM_IN_PROGRESS`, `409 EXAM_NOT_ACTIVE`

### POST `/vision/events` — 수강생

**용도**: 응시자 PC가 자리 확인 상태와 heartbeat를 보낸다(영상은 보내지 않음). 관제 화면의 상태 판정에 쓰인다.

```json
{
  "exam_session_id": "exs-1a2b3c4d",
  "source": "inference",          // inference | exam_ui
  "type": "heartbeat",            // state_change | heartbeat
  "state": "absent",              // present | absent | camera_error
  "stateSince": "…", "modelVersion": "yolo-nano-int8", "fps": 23.4,
  "lastInferenceAt": "…", "sentAt": "…", "confidence": 0.87
}
```

200: `{ "accepted": true }` (늦게 도착해 무시하면 `false`)

| 메시지 | VISION_SESSIONS 갱신 |
| --- | --- |
| `source: exam_ui` | `ui_heartbeat_at`만. 검출 상태는 바꾸지 않는다 |
| `source: inference` | `inference_heartbeat_at`을 갱신한다. `sentAt`이 `last_sent_at`보다 늦을 때만 검출 상태와 모델·FPS·신뢰도 등을 갱신한다. 같거나 이전이면 `accepted: false`를 반환한다. |

- 상태 판정은 서버 수신 시각을 기준으로 한다. `sentAt`은 순서 검사에만 쓰고, `stateSince`는 참고용으로 보관한다. `lastInferenceAt`이 이전보다 진행된 정상 추론 이벤트를 수신할 때 서버에서 마지막 정상 추론 수신 시각을 갱신한다.

오류: `403 NOT_ENROLLED`, `409 SESSION_CLOSED`(제출·종료했거나 접근 가능한 시험 세션이 없음)

---

## 9. HITL 승인함 (강사)

강사만, **담당 과목(COURSE_MEMBERSHIPS) 건만** 다룬다. 관리자 호출은 `403 FORBIDDEN_ROLE`.

### GET `/hitl/appeals?status=pending|done` — 강사

**용도**: 강사 승인함 "평가" 탭. 담당 과목의 이의신청 목록(대기·처리 완료)을 받는다.

`Appeal[]` + 재개 작업 `job`. `pending` = 결정 전(`decided_at` 없음), `done` = 결정 후.
`status`를 생략하면 `pending` 목록을 조회한다.

### GET `/hitl/block-reports?status=pending|done` — 강사

**용도**: 강사 승인함 "가드레일" 탭. 담당 과목의 차단 신고 목록을 받는다.

`BlockReport[]` + `job`. 기준은 위와 같다.

### POST `/hitl/appeals/{id}/decision` 🔑 — 강사

**용도**: 이의신청에 "정정 승인" 또는 "기존 점수 유지"를 결정한다. 결정은 접수만 되고, 점수 반영은 재개 작업이 한다.

```json
{ "action": "correct", "finalScore": 5, "reason": "배치 원리를 정확히 설명했으므로 3점 인정" }
{ "action": "maintain", "reason": "분산 배치 방안이 답안에 없음" }
```

202: `{ job, item: Appeal }` (1.4 참고)

| 단계 | 처리 |
| --- | --- |
| 결정 API | 담당 과목 확인(`403 NOT_ASSIGNED_COURSE` + `access.denied`) → 결정 전인지(`409 ALREADY_DECIDED`) → 사유(`400 EMPTY_REASON`) → 점수 0~배점(`400 INVALID_SCORE`) → `decided_by`·`decision_reason`·`decided_at`·`decision_score` 기록 → WORKFLOW_JOBS `resume_appeal` 등록 |
| 재개 작업 `correct` | 승인 점수를 한 번 반영하고 QUIZ_ATTEMPTS·APPEALS 상태를 `corrected`로 바꾼다. MCP 도구 연동 전에는 같은 DB 트랜잭션에서 반영하며 `grade.correct_score`, `hitl.appeal.correct`(`resume` 포함)를 기록한다. |
| 재개 작업 `maintain` | 점수를 유지하고 QUIZ_ATTEMPTS·APPEALS 상태를 `maintained`로 바꾼다. 감사 `hitl.appeal.maintain` |

AI가 유지를 제안해도 강사는 `correct`와 임의 점수를 보낼 수 있다.
재평가가 끝나기 전에 결정하면 `409 APPEAL_NOT_READY`를 반환한다. 결정 접수 시 최종 점수는 재개 작업이 처리할 때까지 유지된다.

### POST `/hitl/block-reports/{id}/decision` 🔑 — 강사

**용도**: 차단 신고에 "오탐 확정" 또는 "차단 유지"를 결정한다. 오탐 확정이면 재개 작업이 답변을 다시 만든다.

```json
{ "action": "false_positive", "reason": "개념 질문으로 공격 절차를 요구하지 않음" }
{ "action": "uphold", "reason": "문항이 바로 그 용어의 정의를 묻고 있음" }
```

202: `{ job, item: BlockReport }`

| 재개 작업 | 처리 |
| --- | --- |
| `false_positive` · 학습 | `status = false_positive`. 신고 ID에 묶인 **1회용 예외**로 승인된 차단 규칙 하나만 건너뛰고 나머지 하네스 검사를 거쳐 답변 재생성(새 TUTOR_TURNS) → `regenerated_turn_id`, `exception_consumed_at`, `released_at`. 감사 `harness.exception.applied`. 필수 권한 검사·개인정보 보호·시험 중 정답 비노출은 우회하지 않는다 |
| `false_positive` · 시험 진행 중 | `status = false_positive`. 시험 제출 때 재생성·공개 |
| `false_positive` · 시험 종료 후 | 바로 재생성·공개 |
| `uphold` | `status = upheld` |
| 공통 | 규칙 설정은 바꾸지 않는다. 감사 `hitl.block_report.<action>`(`resume` 포함) |

답변 재생성 서비스 연동 전에는 재개 작업이 강사 결정과 감사 기록만 확정한다.

---

## 10. 관리자

모든 `/admin/*`는 관리자만 호출한다. **변경 API는 AUDIT_LOGS에 작업자·대상·변경 전후 값·`request_id`를 남기고 비밀값은 남기지 않는다.** 관리자는 HITL 결정 API를 호출할 수 없다.

### 10.1 사용자·권한 (USERS, COURSE_MEMBERSHIPS)

| API | 용도 | 요청 | 응답 |
| --- | --- | --- | --- |
| GET `/admin/users` | 전체 계정 목록과 역할·수강·담당 과목·활성 상태. | — | `AdminUser[]` `{ id, name, email, role, courseIds, active, lastLoginAt? }` |
| POST `/admin/users` | 수강생·강사를 생성하고 과목을 배정한다. 비밀번호는 해시로 저장하고 응답·감사 로그에서 제외한다. | `{ name, email, password, role, courseIds? }`. 역할은 `learner` 또는 `instructor` | 201 `AdminUser`. 이메일 중복은 409 `EMAIL_ALREADY_EXISTS`, 없는 과목은 400 `INVALID_COURSE` |
| PATCH `/admin/users/{id}` | 계정의 활성 여부와 수강·담당 과목을 바꾼다. | `{ active?, courseIds? }` | `AdminUser`. `courseIds`를 주면 COURSE_MEMBERSHIPS를 그 목록으로 바꾼다. 감사 `user.update` |
| GET `/admin/permissions` | 역할별로 쓸 수 있는 API·MCP 도구 표(화면 표시용). | — | `{ role, apis[], mcpTools[] }[]` |

v1은 계정을 DB 초기화로 넣고, 계정 생성 API는 두지 않는다.

계정 수정에서 생략한 필드는 유지한다. `courseIds: []`는 과목 배정을 모두 해제한다. 존재하지 않는 과목이 포함되면 `400 INVALID_COURSE`를 반환하고 수정 내용을 저장하지 않는다.

계정 역할은 생성할 때 지정하며, 이후 변경 요청은 `400 INVALID_USER`로 거부한다. 관리자가 자신의 계정을 비활성화하려 하면 `403 SELF_ADMIN_LOCKOUT`을 반환한다.

권한표의 `apis`는 등록된 인증 API를 `메서드 /경로` 형식으로 보여 준다. `mcpTools`는 역할에 허용된 자체 MCP 도구 이름을 표시한다. 수강생은 `learning_history_get_completed_units`, `learning_history_get_recent_attempts`, `question_bank_get_questions`, `grade_get_appeal_attempt`를, 강사는 `grade_get_appeal_attempt`, `grade_apply_appeal_correction`을 사용할 수 있다. 관리자에게 허용된 자체 MCP 도구는 없다. 본인·수강·담당 과목·시험 상태와 승인 여부 등은 실제 API와 도구가 검사한다. AWS 공식 문서 검색은 튜터 API 내부에서 호출된다.

### 10.2 콘텐츠 (UNITS, DOCUMENTS, DOCUMENT_VERSIONS, DOCUMENT_CHUNKS)

| API | 용도 | 요청 | 응답 |
| --- | --- | --- | --- |
| GET `/admin/units` | 단원 목록(관리용, 연결된 문서 수 포함). | — | `{ id, courseId, sortOrder, title, summary, sectionCount, docCount }[]` |
| POST `/admin/units` | 단원을 만든다. | `{ courseId, title, summary?, sortOrder }` | 단원(`sectionCount: 0`). 감사 `unit.create` |
| PATCH `/admin/units/{id}` | 단원 제목·요약을 고친다. | `{ title?, summary? }` | 단원. 감사 `unit.update` |
| GET `/admin/units/{id}/sections` | 관리자 화면에서 한 단원의 섹션을 순서대로 확인한다(학습자용 `GET /units/{unitId}`는 수강생 전용이라 관리자가 쓰지 못한다). | — | `{ id, key, sortOrder, title, kind, body }[]`. 단원이 없으면 `404` |
| POST `/admin/units/{id}/sections:import` | 섹션을 JSON으로 한꺼번에 등록한다. 같은 `key`는 수정, 없는 `key`는 추가한다. 삭제는 하지 않는다. | `{ sections: { key, title, kind, body }[] }` | `{ created, updated }`. 감사 `section.import` |
| GET `/admin/contents` | 업로드한 학습 자료의 버전별 처리 상태(청크 수, 오류, 시도 횟수). | — | `ContentDocument[]` (문서 버전 단위) |
| POST `/admin/contents` | PDF 또는 Markdown을 S3에 저장하고 학습 자료의 새 버전을 대기열에 등록한다. | multipart `file`, `unitId`, `title?` 또는 기존 JSON `{ fileName, title?, unitId, body }` | `ContentDocument` (`pending`, 시도 0회). 감사 `content.upload` |
| POST `/admin/contents/{docId}/reprocess` | 처리에 실패한 자료를 다시 처리한다. | — | `ContentDocument` (`attempts + 1`). 감사 `content.reprocess` |

- 단원 생성의 `sortOrder`는 1 이상의 정수이며, 같은 과목에서 이미 사용 중이면 `409 DUPLICATE_ORDER`를 반환한다. 존재하지 않는 과목은 `400 INVALID_COURSE`, 잘못된 제목이나 순서는 `400 INVALID_UNIT`이다. 생성 응답의 `sectionCount`와 `docCount`는 0이다.
- 단원 수정에서는 생략한 필드를 유지하고 빈 문자열로 요약을 지울 수 있다. 공백만 있는 제목이나 수정할 수 없는 필드를 보내면 `400 INVALID_UNIT`, 단원이 없으면 `404 NOT_FOUND`를 반환한다. 실제 값이 바뀌면 `unit.update` 감사 로그를 남긴다.

```json
{
  "docId": "doc-vpc-endpoints", "fileName": "vpc-endpoints.md", "title": "…",
  "courseId": "saa", "unitId": "saa-u3", "unitTitle": "…",
  "version": 2, "s3Key": "raw/saa-u3/doc-vpc-endpoints.md",
  "status": "failed", "chunkCount": 0, "error": "전처리 실패: …", "attempts": 1, "updatedAt": "…"
}
```

- 섹션 일괄 등록(`sections:import`) 규칙
  - 요청 예: `{ "sections": [{ "key": "vpc-subnet", "title": "서브넷과 라우팅", "kind": "lesson", "body": "## 서브넷\n…" }] }`
  - 배열 순서대로 1부터 `sort_order`를 부여한다. 요청에서 빠진 기존 섹션은 기존 상대 순서를 유지하며 뒤에 배치한다. 앞뒤 공백을 제거한 1~255자의 `key`로 단원 내에서 upsert하므로 같은 파일을 다시 올려도 중복이 생기지 않는다(`SECTIONS.key`, `UNIQUE(unit_id, key)`).
  - 추가·수정만 한다. 요청에 없는 기존 섹션은 지우지 않아 `SECTION_COMPLETIONS`가 어긋나지 않는다.
  - `kind`는 `lesson`·`lab`·`reference`, `body`는 공백만으로 구성되지 않은 50,000자 이하의 마크다운이다. 감사 기록에는 본문 해시를 저장한다. 오류: `400 INVALID_SECTION`, `400 DUPLICATE_KEY`, `404`, `403`(강사·수강생 거부)
  - 섹션은 학습 화면용이며 문서·RAG와 무관하다. 섹션 본문은 청킹·임베딩하지 않고, 튜터·출제의 근거는 업로드한 문서(`DOCUMENT_CHUNKS`)에서만 찾는다.
- 문서의 단원은 `DOCUMENTS.unit_id`로 고정이다. 같은 단원에 같은 파일명을 등록하면 `version`이 오른다.
- 학습 자료 목록은 버전의 업데이트 시각 최신순으로 반환한다. 아직 버전이 없는 문서는 목록에 나타나지 않는다.
- `chunkCount`는 그 버전의 DOCUMENT_CHUNKS 수다. 전처리에 성공하면 해당 버전의 청크만 한 트랜잭션으로 교체한다.
- multipart는 `file`에 PDF(`.pdf`) 또는 UTF-8 Markdown(`.md`, `.markdown`)을 전송한다. 파일은 최대 10 MiB이며 Markdown은 최대 500,000자다. PDF는 텍스트를 추출해 처리하므로 이미지로만 된 PDF는 처리에 실패한다. 기존 JSON의 `body`도 최대 500,000자의 Markdown을 받는다. API는 `LMS_CONTENT_BUCKET` 버킷에 `raw/<unitId>/<docId>.pdf` 또는 `.md`로 저장하고 버전 ID를 DB에 기록한다. 작업자는 버전 ID로 각 업로드의 원본을 읽는다. 기존 `uploaded` 상태는 자료 목록에서 조회할 수 있다.
- 등록 오류: `400 INVALID_UNIT`, `400 EMPTY_FILE`, `400 INVALID_CONTENT`, `409 AMBIGUOUS_DOCUMENT`, `503 CONTENT_STORAGE_UNAVAILABLE`. 재처리 오류: `404 NOT_FOUND`, `409 ALREADY_PROCESSING`, `409 CONTENT_NOT_FAILED`, `409 CONTENT_SOURCE_UNAVAILABLE`.

### 10.3 하네스 (HARNESS_RULES, HARNESS_RULE_VERSIONS, HARNESS_EVENTS, SECURITY_INCIDENTS)

| API | 용도 | 요청 | 응답 |
| --- | --- | --- | --- |
| GET `/admin/harness/rules` | 하네스 규칙 목록(현재 설정)과 규칙별 차단·오탐 집계. | — | `HarnessRule[]` (현재 버전 + 집계) |
| PATCH `/admin/harness/rules/{id}` | 규칙을 켜고 끄거나 기준값을 바꾼다. 새 버전으로 저장된다. | `{ enabled?, thresholdValue? }` | `HarnessRule` (새 버전). 감사 `harness.rule.update` |
| GET `/admin/harness/rules/{id}/versions` | 규칙 하나의 변경 이력(버전별 설정, 변경자, 시각). | — | `HarnessRuleVersion[]` (최신순) |
| GET `/admin/harness/review-queue` | 오탐 확정이 반복된 규칙과 최근 신고. 규칙 개선 검토용. | — | 확정 오탐 2건 이상인 규칙과 최근 신고 |
| GET `/admin/harness/incidents` | 보안 위반·시스템 이상 사건 목록. | — | `SecurityIncident[]` |

```json
// HarnessRule
{
  "id": "PRE-INJ-01", "version": 2, "stage": "pre", "name": "프롬프트 인젝션 탐지", "description": "…",
  "enabled": true, "threshold": { "label": "탐지 점수 기준", "value": 0.85 },
  "updatedAt": "…", "updatedBy": "정관리",
  "blockCount": 3, "falsePositiveCount": 0, "confirmedFalsePositives": 0
}
// HarnessRuleVersion
{ "ruleId": "PRE-INJ-01", "version": 1, "stage": "pre", "name": "…", "description": "…", "enabled": true, "threshold": { "label": "…", "value": 0.8 }, "updatedAt": "…", "updatedBy": "system" }
// SecurityIncident
{ "id": "inc-…", "eventId": "evt-…", "type": "prompt_injection", "severity": "medium", "userId": "u-learner-3", "summary": "…", "request_id": "req_…", "status": "open", "createdAt": "…" }
```

- 수정은 기존 행을 바꾸지 않고 **새 버전 행을 추가**한다. 모든 API 파드는 다음 요청부터 새 버전을 쓴다(DB 운영값 우선).
- 필수 권한 검사, 개인정보 보호(PRE-PII-01), 시험 중 정답 비노출(POST-EXAM-01)은 비활성화할 수 없다.
- 관리자 API에서도 프롬프트 인젝션(PRE-INJ-01), 보안 안내(POST-SEC-02), 출력 안전(POST-SAFE-01) 검사를 유지한다. 인젝션 탐지 기준은 현재 값 이하로 변경할 수 있다.
- 공격 실행 요청 차단(PRE-SEC-01)은 관리자가 끌 수 있다. 끄면 입력 정책 검사기를 부르지 않고, 출력의 POST-SEC-02와 필수 규칙은 그대로 적용한다. 차단은 신고할 수 있지만 오탐으로 확정돼도 1회용 예외 재실행은 하지 않는다(POST-SEC-02만 가능). 검사기 판단 불가·모델 미설정·공급자 오류는 차단 이벤트가 아니다.
- 집계(계산, 버전 구분 없이 `rule_id` 기준): `blockCount` = HARNESS_EVENTS `outcome = blocked` 수, `falsePositiveCount` = AI가 오탐으로 분류한 신고 수, `confirmedFalsePositives` = `status = false_positive` 신고 수.
- 버전이 등록된 규칙만 현재 설정 목록에 나타난다. 규칙은 등록됐지만 버전이 없으면 이력은 빈 배열이고, 등록되지 않은 규칙의 이력 조회는 `404 NOT_FOUND`를 반환한다.
- 오탐 검토 목록은 확정 건수 내림차순이며, 규칙마다 결정 시각이 있는 최근 신고 최대 5건을 반환한다. 질문은 마스킹된 `TUTOR_TURNS.safe_message`를 사용하며 연결된 질문이 없으면 빈 문자열이다.
- 보안 사건 목록은 기록 시각 최신순으로 반환한다. 연결된 이벤트나 사용자 없이 기록된 시스템 사건도 포함한다.
- 오류: `404`, `400 NO_THRESHOLD`

### 10.4 모델·비용 (LLM_MODELS, MODEL_CONFIGS, FEATURE_MODELS, LLM_USAGE)

GET `/admin/models/settings`

**용도**: 기능별 사용 모델, 학습자별 사용량 상한, 일 예산과 오늘 사용액을 조회한다.

```json
{
  "configVersion": 3,
  "features": [
    { "feature": "tutor", "label": "AI 튜터", "model": "bedrock/claude-sonnet" },
    { "feature": "tutor_rewrite", "label": "튜터 질문 재작성", "model": null },
    { "feature": "tutor_rerank", "label": "튜터 근거 재정렬", "model": null },
    { "feature": "grader", "label": "서술형 채점·재평가", "model": "bedrock/claude-sonnet" },
    { "feature": "fp_judge", "label": "오탐 판정", "model": "bedrock/claude-haiku" },
    { "feature": "quiz_gen", "label": "문항 출제", "model": "bedrock/claude-haiku" }
  ],
  "availableModels": [{ "id": "bedrock/claude-sonnet", "provider": "bedrock", "inputPer1k": 0.003, "outputPer1k": 0.015 }],
  "perLearnerDailyTokenLimit": 50000,
  "dailyBudgetUsd": 15,
  "todaySpendUsd": 3.42
}
```

| 필드 | ERD |
| --- | --- |
| `configVersion`, `perLearnerDailyTokenLimit`, `dailyBudgetUsd` | 최신 MODEL_CONFIGS |
| `features` | 여섯 기능 전체와 해당 버전의 FEATURE_MODELS. 미설정 기능의 `model`은 `null` |
| `availableModels` | LLM_MODELS (`input_per_1k_usd`, `output_per_1k_usd`) |
| `todaySpendUsd` (계산) | 한국 시간 기준 오늘 기록된 LLM_USAGE `cost_usd` 합 |

PUT `/admin/models/settings` — `{ features?: [{ feature, model }], perLearnerDailyTokenLimit? }` → 새 `config_version`으로 MODEL_CONFIGS·FEATURE_MODELS를 추가한다. 오류: `400 UNKNOWN_MODEL`. 감사 `model.settings.update`.

**용도**: 기능별 모델과 학습자별 사용량 상한을 바꾼다. 새 설정 버전으로 저장된다.

저장된 설정이 없으면 조회 응답의 버전은 0이고 여섯 기능의 모델이 모두 `null`이다. PUT 응답도 같은 형식이다. 첫 저장에는 학습자별 토큰 상한이 필요하다. PUT의 `model`에는 등록된 모델 ID를 지정하고 `null`은 전달할 수 없다. 생략한 기능 배정과 기존 일 예산은 새 버전에 이어받는다.

### 10.5 감사 로그 (AUDIT_LOGS)

GET `/admin/audit-logs` (최근 200건, 최신순)

**용도**: 누가 언제 무엇을 했는지 보는 감사 로그.

```json
{
  "id": "aud-…",
  "actorUserId": "u-instructor-1", "actorName": "최강사", "actorRole": "instructor",
  "action": "hitl.appeal.correct",
  "targetType": "appeal", "targetId": "apl-…",
  "before": { "score": 2 }, "after": { "score": 5, "reason": "…" },
  "request_id": "req_…", "trace_id": "…", "thread_id": "thr_appeal_…", "exam_session_id": null,
  "approval_id": "apl-…", "approvalType": "appeal",
  "resume": { "action": "correct", "thread_id": "thr_appeal_…", "subjectId": "apl-…" },
  "createdAt": "…"
}
```

- `actorUserId`는 실제 사용자일 때만. 시스템·에이전트는 `actorName`(`system`, `appeal-graph`, `guardrail-graph`)과 `actorRole`로 구분한다.
- 같은 시각의 로그는 감사 ID 내림차순으로 정렬한다. 이전 기록에 비밀번호·토큰·비공개 채점 필드가 있으면 `before`·`after` 응답에서 해당 필드를 제외한다.
- 남는 `action`: `user.update`, `unit.create`, `unit.update`, `section.import`, `content.upload`, `content.reprocess`, `harness.rule.update`, `model.settings.update`, `hitl.interrupt`, `hitl.appeal.correct|maintain`, `hitl.block_report.false_positive|uphold`, `grade.correct_score`(MCP 연동 시 `mcp.grade.correct_score`), `harness.exception.applied`, `access.denied`, `config.seed`.

### 10.6 모델 비교·트레이스 (DB 밖)

| API | 용도 | 출처 |
| --- | --- | --- |
| GET `/admin/evals/dashboard` | 모델 비교, 오탐 판정 정확도, 이의신청 지표 대시보드 데이터. | 모델 비교 행·하네스 판정 지표는 **평가 결과 저장소**(ERD에 없음, 12장 참고). 이의신청 지표(처리 건수·정정률·AI·강사 일치율)는 APPEALS로 계산 |
| GET `/admin/traces`, `/admin/traces/{requestId}` | 최근 요청의 트레이스 목록과, 요청 하나의 실행 경로 | OpenTelemetry 백엔드(Tempo 등) 조회 결과를 변환. Grafana 링크로 대신해도 된다 |

응답 형태는 이전과 같다(`EvalDashboard`, `TraceSummary[]`, `TraceDetail`). 비율은 0~1, 분모가 0이면 `null`.

- 평가 결과는 `LMS_EVAL_RESULTS_FILE`이 가리키는 UTF-8 JSON 파일에서 읽는다. 파일의 `generatedAt`은 응답의 `runAt`에 대응한다. `rows`에는 `model`, `provider`, `promptVersion`, `questions`, `accuracy`, `citationMatch`, `avgLatencyMs`, `p95LatencyMs`, `avgInputTokens`, `avgOutputTokens`, `costPer100Usd`, `blockRate`가 들어간다. 기존 `modelComparisons` 행은 응답의 `evaluation`에서 계속 조회할 수 있다.
- 선택 필드 `harness`의 `sampleCount`는 응답의 `harness.totalEvents`에 대응한다. `accuracy`, `undecidedRate`, `falsePositiveRate`, `missRate`, `missedViolations`는 파일에 있을 때 반환한다. 평가 파일이 없으면 `runAt`은 `null`, `rows`는 빈 배열이다. `appeals.processed`와 `correctionRate`는 완료 건을 기준으로, `aiInstructorAgreement`는 양쪽 점수가 있는 완료 건을 기준으로 계산한다.
- 트레이스는 최근 7일의 DB 이벤트를 `request_id`와 `trace_id`로 묶는다. 상세 조회에 `?trace_id=…`를 주면 같은 요청 ID로 기록된 트레이스를 구별한다. Grafana 링크는 서버 설정 `LMS_GRAFANA_TRACE_URL_TEMPLATE`의 `{trace_id}`에 조회된 트레이스 ID를 넣어 반환한다.

### 10.7 시스템 상태 (DB 밖)

GET `/admin/system/status` — 배포 버전·이미지 태그(커밋 해시)·설정 버전, 서비스별 파드의 노드·AZ, 바로가기. 쿠버네티스 API와 배포 정보에서 읽는다.

**용도**: 배포 버전과 서비스별 파드 배치(노드·AZ), 모니터링 바로가기.

- `LMS_KUBERNETES_POD_SELECTOR`로 조회 대상을 지정한다. 서비스 계정에는 해당 네임스페이스의 파드 목록과 클러스터 노드 목록 조회 권한이 필요하다. Deployment 목록을 조회할 수 있으면 `replicas`에 준비된 수와 목표 수를 반환한다. Deployment 조회 권한이 없으면 준비된 파드를 세고 목표 수는 `null`로 반환한다. 파드의 가용 영역과 상태는 `az`, `status`에 표시한다. [파드의 Kubernetes API 접근](https://kubernetes.io/docs/tasks/run-application/access-api-from-pod/) [Deployment 필드](https://kubernetes.io/docs/reference/kubernetes-api/apps/deployment-v1/)
- `LMS_DEPLOYMENT_VERSION`, `LMS_IMAGE_TAG`, `LMS_GIT_COMMIT`, `LMS_DEPLOYED_AT`은 각각 `version`, `imageTag`, `gitCommit`, `deployedAt`에 쓰인다. 배포 시각은 시간대가 있는 ISO 8601 형식으로 지정한다. `links`는 `{label, url}` 배열이며 `LMS_GRAFANA_URL`에 값이 있으면 Grafana 항목을 담는다. 파드 선택자가 비어 있으면 `clusterStatus`는 `unconfigured`이고 `services`는 빈 배열이다.

### 10.8 비전 관제 (VISION_SESSIONS, VISION_BOARD_EVENTS)

GET `/admin/vision/board` — 프론트는 `refreshSec`(5초)마다 부른다.

**용도**: 모의시험 응시자의 자리 확인 상태판, 상태 변경 이벤트, 엣지 모델 현황.

```json
{
  "generatedAt": "…", "refreshSec": 5,
  "courses": [{
    "courseId": "saa", "courseTitle": "AWS SAA-C03 자격시험 대비",
    "candidates": [{
      "exam_session_id": "exs-…", "userId": "u-learner-1", "learnerName": "김하늘",
      "state": "away", "stateLabel": "자리 비움",
      "lastHeartbeatAt": "…", "lastInferenceAt": "…",
      "modelVersion": "yolo-nano-int8", "fps": 23.4, "confidence": 0.87
    }],
    "counts": { "active": 2, "away": 1, "camera_error": 0, "inference_error": 1, "disconnected": 0 },
    "alarm": { "threshold": 2, "triggered": false, "channel": "n8n → Slack #exam-proctor" }
  }],
  "events": [{ "id": "vev-…", "exam_session_id": "exs-…", "learnerName": "김하늘", "courseId": "saa", "from": "active", "to": "away", "createdAt": "…" }],
  "models": [{ "version": "yolo-nano-int8", "precision": "INT8", "fileSizeMb": 2.9, "latencyMs": 42.0, "fps": 23.8, "memoryMb": 121, "precisionMetric": 0.955, "recall": 0.932, "missedSeated": 7, "activeClients": 3 }]
}
```

- `state` = `VISION_SESSIONS.board_state`. 판정 순서: 연결 끊김(두 heartbeat 중 하나라도 서버 수신 후 30초 초과, 첫 수신 전은 `opened_at`부터) → 카메라 오류 → 추론 장애(마지막 정상 추론 결과가 15초 넘게 갱신되지 않음) → 자리 비움(서버가 기록한 `absent` 전이 후 7초 이상) → 응시 중.
- `lastHeartbeatAt` = 두 heartbeat 중 오래된 시각. 아직 수신하지 않은 heartbeat와 첫 추론 전의 `lastInferenceAt` 표시에는 `opened_at`을 사용한다. `events`는 최근 상태 전이 최대 30건이다.
- 상태 판정과 이벤트 기록은 서버의 5초 작업자가 수행한다. 연결 끊김은 마지막 수신 후 35초 이내 화면 표시를 목표로 한다. 관제는 과목별 자리 비움이 2명 이상인지 표시한다.
- n8n/Slack 알림 전달과 엣지 벤치마크 지표는 연동 전이다. 현재 `alarm.channel`은 외부 알림 미연동을 표시하고 `models`는 빈 배열이다.

---

## 11. 열거형

| 타입 | 값 | ERD |
| --- | --- | --- |
| `Role` | `learner` `instructor` `admin` | USERS.role |
| `SectionKind` | `lesson` `lab` `reference` | SECTIONS.kind |
| `ContentStatus` | `uploaded` `pending` `processing` `completed` `failed` | DOCUMENT_VERSIONS.status |
| `QuestionType` | `mcq` `essay` | QUESTIONS.question_type |
| `Difficulty` | `easy` `medium` `hard` | QUESTIONS.difficulty |
| `AttemptStatus` | `graded` `appealed` `corrected` `maintained` | QUIZ_ATTEMPTS.status |
| `AppealStatus` | `ai_reviewing` `pending_instructor` `corrected` `maintained` | APPEALS.status |
| `TutorMode` | `study` `exam` | TUTOR_TURNS.mode |
| `TutorResponse.status` | `answered` `not_found` `blocked` | TUTOR_TURNS.status |
| `HarnessStage` | `pre` `post` `limit` | HARNESS_RULE_VERSIONS.stage |
| 하네스 이벤트 `feature` | `tutor` `quiz_gen` `grader` `appeal_review` `fp_judge` | HARNESS_EVENTS.feature |
| 하네스 이벤트 `outcome` (목) | `blocked` `masked` `passed` | HARNESS_EVENTS.outcome (구현 시 확정) |
| `AiClassification` | `violation` `false_positive` `undecided` | BLOCK_REPORTS.ai_classification |
| `BlockReportStatus` | `ai_reviewing` `pending_instructor` `upheld` `false_positive` | BLOCK_REPORTS.status |
| `ExamSession.status` | `in_progress` `submitted` `expired` | EXAM_SESSIONS.status |
| `ClientSeatState` | `present` `absent` `camera_error` | VISION_SESSIONS.client_state |
| `BoardState` | `active` `away` `camera_error` `inference_error` `disconnected` | VISION_SESSIONS.board_state |
| `SecurityIncident.type` / `status` | `prompt_injection` `pii_leak` `system_anomaly` / `open` `investigating` `resolved` | SECURITY_INCIDENTS |
| `LlmFeature` | `tutor` `tutor_rewrite` `tutor_rerank` `grader` `fp_judge` `quiz_gen` | FEATURE_MODELS.feature |
| `WorkflowJobStatus` | `queued` `running` `succeeded` `retryable_failed` `needs_check` | WORKFLOW_JOBS.status |
| `AuditLog.actorRole` | `learner` `instructor` `admin` `system` `agent` | AUDIT_LOGS.actor_role |

---

## 12. ERD와 다르게 정한 점 · ERD에 제안할 점

| # | 내용 | 지금 처리 | 제안 |
| --- | --- | --- | --- |
| 1 | 과목 코드(SAA-C03) | COURSES에 없어 `Course.code`를 없애고 제목에 넣음 | 화면에 코드를 따로 쓰려면 `COURSES.code` 추가 |
| 2 | 시험 중 "용어 정의" 판단 (POST-EXAM-01) | 객관식 `private_grading_material.keyTerms`가 있으면 쓰고, 없으면 질문 단어가 문항 본문·정답 보기에 있는지로 판단(목) | ERD 주석에 `private_grading_material`을 객관식에도 쓸 수 있다고 적거나, 판단을 LLM 검사로 확정 |
| 3 | 평가 결과(L-1~L-3, H-8) | 테이블 없음. 목은 고정값 | `EVAL_RUNS`·`EVAL_RESULTS` 추가 또는 "평가 결과 파일/Grafana" 출처를 ERD 문서에 명시 |
| 4 | 비전 엣지 모델 측정값(V-4·V-5) | 테이블 없음. 목은 고정값 | 벤치마크 결과 파일로 둔다고 명시하거나 테이블 추가 |
| 5 | AI 재평가 요약 문장 | APPEALS에 없어 응답에서 뺐고, 화면이 제안 점수로 문장을 만든다 | 필요하면 `ai_review_summary` 추가 |
| 6 | 결정 액션 조회 | 액션은 WORKFLOW_JOBS `payload`에만 있으므로, 응답의 `decision.action`은 작업 payload(작업 완료 후에는 `status`)에서 얻는다 | 그대로 둬도 됨 |
| 7 | 하네스 통과 기록 | 목은 차단·마스킹만 이벤트로 남김 | `outcome = passed`까지 남길지(용량) 결정 |
| 8 | 목 데이터 구조 | 화면 개발용이라 일부는 API 응답 모양으로 저장 (예: 답안 행에 문항 사본) | 실제 DB는 ERD를 따른다 |
| 9 | 기존 시드 서술형 답안 | 답안은 회차에 속해야 하므로 답안마다 1문항짜리 회차(`ses-seed-…`)를 만들었다 | — |

---

## 13. 백엔드 구현 시 확인할 점

1. **권한은 서버에서.** 역할·본인·수강·담당 과목을 매 요청 검사한다. 과목 범위는 COURSE_MEMBERSHIPS를 직접 조회한다.
2. **HITL 재개는 한 번만.** 결정 API는 `decided_at`이 비어 있을 때만 받고, `(job_type, subject_id)` 유일 키로 재개 작업을 하나만 만든다. 작업자는 `lease_until`로 장애 시 인계하고, 그래프 재개는 같은 `thread_id`의 PostgreSQL 체크포인트에서 이어 간다.
3. **차단도 200.** 튜터 차단은 `status: blocked` 응답이다. `block.eventId`가 있어야 신고할 수 있다.
4. **추적 식별자.** 받은 `X-Request-Id`를 `request_id`로 TUTOR_TURNS·HARNESS_EVENTS·LLM_USAGE·AUDIT_LOGS·WORKFLOW_JOBS에 똑같이 남긴다.
5. **정답 비노출.** 객관식 `correct_choice`·`explanation`은 회차 제출 후 또는 시험 결과에서만, 서술형 `acceptedAnswer`·`private_grading_material`은 응답에 넣지 않는다.
6. **문항 개정.** 이미 출제한 문항은 바꾸지 않는다. 개정은 새 `question_id`로 등록하고 이전 문항은 `is_active = false`.
7. **아직 없는 것.** 목록 페이지네이션·필터, 실제 파일 업로드(presigned URL), 토큰 만료·갱신, 시험 시간 만료(`expired`) 처리 작업, 계정 생성·가입(v1 이후).


### 단원 문제 JSON 일괄 등록

`POST /api/v1/admin/units/{unit_id}/questions:import`는 관리자 전용 API이며 문제 객체의 JSON 배열을 받는다. `question_id`, `question_type` (`mcq` 또는 `essay`), `prompt`, `max_score`가 필요하다. `difficulty`는 `easy`, `medium`, `hard` 또는 null이며, `is_active` 기본값은 true, `source_refs` 기본값은 빈 배열이다. 출제 근거는 `docId`, `docVersion`, `unitId`, `chunkNo`, `excerpt`를 가진 객체 배열이다.

객관식은 2개 이상의 문자열 `choices`, 0부터 시작하는 `correct_choice`, `explanation`, `max_score: 1`, `rubric: null`이 필요하다. 서술형은 `choices`, `correct_choice`가 null이어야 하며, `rubric`에 `rubricId`, `criterion`, 양수 `points`, 비어 있지 않은 키워드 배열 `strict`가 필요하다. 채점 기준 ID는 고유해야 하고 배점의 합은 `max_score`와 같아야 한다. `private_grading_material`은 선택 항목이다.

문제 ID는 전체 문제은행에서 고유해야 한다. 배열 내 중복은 400, 이미 존재하는 ID는 409를 반환하며 어느 경우에도 일부만 저장하지 않는다. 성공 응답은 `{"created": 등록한 개수, "updated": 0}`이다. 기존 문항을 덮어쓰거나 삭제하지 않는다. 활성 객관식은 같은 과목의 모의시험에도 사용될 수 있다.

`GET /api/v1/admin/units/{unit_id}/questions`는 활성·비활성 문제의 ID, 유형, 문제, 난이도, 활성 상태, 배점을 반환한다. 단원 목록의 `questionCount`는 활성 문제 수다. `DELETE /api/v1/admin/units/{unit_id}/questions/{question_id}`는 문제를 비활성화하며 성공 시 204를 반환한다. 이미 비활성인 문제에도 204를 반환한다. 문제와 기존 풀이·시험 기록은 보존되며, 이후 생성되는 단원 문제와 모의시험의 출제 대상에서 제외된다. 이미 생성된 회차와 시험은 그대로 제출할 수 있다.

`GET /api/v1/admin/units/{unit_id}/questions/{question_id}`는 관리자에게만 문제 상세와 객관식 보기·정답 번호·해설 또는 서술형 채점 기준을 반환한다. 다른 단원의 문제는 조회할 수 없으며, 비공개 채점 자료는 반환하지 않는다.

`DELETE /api/v1/admin/units/{unit_id}`는 단원을 비활성화하고 성공 시 204를 반환한다. 단원 목록은 `isActive`로 상태를 표시하며, 비활성 단원은 학습 목록과 새 단원 문제·모의시험 출제에서 제외된다. 이미 생성된 회차와 시험, 학습 완료 기록, 문서, 섹션, 문제는 그대로 보존한다. 단원에 속한 문제의 활성 상태는 변경하지 않는다.
