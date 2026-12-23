# lms_backend

FastAPI + PostgreSQL 17 + pgvector 기반의 로컬 개발용 강의 API입니다.
Python 3.11 이상, uv, Docker Compose가 필요합니다.

## API 명세와 담당 패키지

### 학습 이력 MCP 서버 (BACK-02)

`python -m app.backend.learning_mcp.server`는 8080번 포트에서 Streamable HTTP MCP 서버를
실행한다. 엔드포인트는 `POST /mcp`이며 호출 주체는 모든 MCP 요청의
`Authorization: Bearer <수강생 액세스 토큰>` 헤더로 인증한다. 매 도구 호출마다 토큰
유효기간·활성 계정·수강생 역할·해당 과목 수강 여부를 다시 검사한다. 여러 수강생이 같은
서버를 사용하며 사용자 ID는 토큰에서 결정한다. 토큰은 도구 인자나 로그에 넣지 않는다.

| MCP 도구 | 입력 | 반환 |
| --- | --- | --- |
| `learning_history_get_completed_units` | `course_id` | `{courseId, units: [{unitId, title, sortOrder}]}` |
| `learning_history_get_recent_attempts` | `course_id`, `limit` (기본 10, 1~50) | `{courseId, attempts: [{attemptId, unitId, unitTitle, submittedAt, totalScore, maxScore, finalScore, gradedItems: [{rubricId, criterion, points, earned}]}]}` |
| `question_bank_get_questions` | `course_id`, `unit_id`, `limit` (기본 10, 1~20) | `{courseId, unitId, questions}`. 완료 단원의 활성 문항과 공개 루브릭만 반환 |
| `grade_get_appeal_attempt` | `appeal_id` | 이의신청의 답안·사유·문항·공개 루브릭·최초/최종 점수·채점 항목 |

완료 기준은 학습 API와 동일하다. 최근 기록은 요청자의 해당 과목에서 제출 완료된 서술형
답안만 최신순으로 반환한다. 답안 원문과 채점 근거·정답은 제외하고, 모의시험 진행 중에는
최근 답안 도구를 차단한다. `user_id`는 도구 인자가 아니며, 추가 인자는 MCP SDK가
무시해도 인증된 사용자 범위에 영향을 주지 않는다.

문제은행은 완료 단원에서만 조회하며, 정답·해설·비공개 채점 기준을 반환하지 않는다.
이의신청은 수강생 본인 또는 해당 과목 강사만 조회한다. 현재 배정 검사는 과목 소속
기준이다. 수강생의 시험 진행 중에는 문제은행과 이의신청 답안 조회를 차단한다.
이의신청 도구는 학습자의 답안과 신고 사유를 포함하므로 에이전트에서 모델에 전달하기 전
개인정보 마스킹과 입력 검사를 적용해야 한다.

누락·만료·잘못된 토큰은 HTTP 401을 반환한다. 도구 실행 중 인증·권한·시험 오류는
MCP의 `is_error`로 반환하며 메시지 앞에 `INVALID_TOKEN`, `FORBIDDEN_ROLE`,
`FORBIDDEN_COURSE`, `EXAM_IN_PROGRESS`, `DATA_UNAVAILABLE`을 붙인다.
잘못된 도구 인자는 MCP SDK의 입력 검증 오류로 반환한다.
도구 호출 결과는 사용자에게 직접 공개하지 말고 AI 그래프의 하네스 검사와 사용량 제한을 거쳐야 한다.
LangGraph에서의 도구 호출과 사용자 토큰 전달은 후속 작업이다.

MCP 전용 이미지는 `docker build -f Dockerfile.mcp -t lms-mcp:local .`로 빌드한다.
서버는 DB 접속 설정과 API의 `JWT_SECRET_KEY`를 같은 비밀값에서 주입받는다.
`/healthz`와 `/readyz`는 인증 없이 헬스체크에 사용한다. `LMS_MCP_ALLOWED_HOSTS`로
허용할 Host 목록을 쉼표로 지정하며 기본값은 localhost와 `mcp.lms` 서비스 DNS다.
Origin이 있는 브라우저 요청은 거부한다. EKS에서는 MCP를 내부 Service로 연결하고
토큰과 DB 자격증명은 Secrets Manager 등으로 관리한다. ECR push, Helm 이미지 태그 갱신,
클라이언트 연결과 AWS 환경 검증은 아직 진행하지 않았다.

[API 명세 초안 V2](docs/api-v2.md)는 목표 규격입니다. 현재 JWT 로그인, 내 계정 조회, 수강 과목·단원 목록과 상세 조회, 강의 예제와 상태 확인을 사용할 수 있습니다.
실제 경로와 응답은 실행 중인 서버의 [Swagger UI](http://127.0.0.1:8000/docs)에서 확인하세요.
강의 예제는 정수 강의 ID를 사용하며 인증 없이 실행합니다.

| 담당 | 경로 | 담당 범위와 명세 |
| --- | --- | --- |
| ① 도윤혁 | `app/ai/tutor/`, `app/ai/rag/` | 튜터 대화와 근거 검색(5장), 문서 청크·임베딩 처리(10.2) |
| ② 박소연 | `app/safety/harness/`, `app/safety/vision/` | 차단·오탐 판정(5·7·9장), 하네스 규칙과 비전 이벤트·관제(8장, 10.3, 10.8) |
| ② 박소연 | `edge/yolo/` | 응시자 PC의 추론과 모델 평가. 영상은 PC에 두고 상태와 측정값만 전송 |
| ④ 한재윤 | `app/backend/auth/`, `learning/`, `assessment/`, `hitl/`, `admin/` | 인증·학습·평가·시험, 신고 접수·승인, 사용자·콘텐츠 관리(3·4·6~10장) |

각 담당자는 자신의 `router.py`에서 기능별 라우터를 등록합니다. `app/main.py`가 세 라우터에
프론트엔드 기본값과 같은 `/api`를 붙이므로 하위 라우터에는 이 접두사를 넣지 않습니다.
기존 `/api/v1` 호출도 지원합니다. DB 연결은 `app/database.py`를 공유합니다.

- 튜터는 백엔드가 확인한 수강 범위에서 검색하고 하네스 검사 결과를 반영합니다. 차단 시 신고에 쓸 `block.eventId`를 전달합니다.
- 백엔드는 강사 권한과 중복 결정을 확인합니다. 튜터와 하네스는 각각 재평가와 오탐 판정을 담당하고 같은 `thread_id`로 작업을 이어갑니다.
- 백엔드는 시험 세션을 발급하고 비전 API는 `exam_session_id`로 상태를 연결합니다. 서버에서 `edge`를 import하지 않습니다.
- 배포 인프라는 별도 저장소에서 관리합니다. 이 저장소의 `compose.yaml`은 로컬 개발 DB 전용입니다.

## 처음 실행하기

Docker Desktop을 실행한 뒤 프로젝트 폴더에서 PowerShell로 실행합니다.
.env가 없다면 .env.example을 .env로 복사하고 PGPASSWORD에 임의의 로컬 전용 암호를 입력하세요.
기존 볼륨의 암호는 파일을 수정해도 자동으로 바뀌지 않습니다.

```powershell
uv sync --locked
docker compose up -d --wait db
uv run python -m app.database
uv run pytest -q
uv run uvicorn app.main:app --reload --no-access-log
```

초기화 명령은 vector 확장과 courses 테이블을 생성합니다. 이후에는 DB와 API만 실행하면 됩니다.
DB 중지 명령은 `docker compose stop db`입니다. 데이터는 Docker 볼륨에 유지됩니다.
테스트는 로컬 lms DB에서 테스트별 임시 스키마를 사용하고 종료 시 해당 스키마를 삭제합니다.

[Swagger UI](http://127.0.0.1:8000/docs)에서 POST /api/courses에
`{"title":"파이썬 기초"}`를 보내고 GET /api/examples/courses 또는 GET /api/courses/{course_id}로 조회합니다.
`GET /healthz`와 기존 `GET /health`는 API 프로세스 상태를 확인합니다.
`GET /readyz`는 PostgreSQL에서 `SELECT 1`을 실행하며 실패하면 `503`을 반환합니다.
API는 `X-Request-Id`를 응답 헤더로 반환하고 각 요청의 상태 코드와 추적 식별자를 stdout에 한 줄 JSON으로 기록합니다.

## MVP 데이터베이스 마이그레이션

기존 강의 예제는 `public.courses`를 사용합니다. MVP 스키마는 같은 Compose PostgreSQL의
`lms_mvp` 스키마에 적용합니다.

```powershell
uv sync --locked
docker compose up -d --wait db
uv run --locked alembic -x schema=lms_mvp upgrade head
uv run --locked alembic -x schema=lms_mvp current
```

MVP 기능의 DB 연결에는 `PGOPTIONS="-c search_path=lms_mvp,public"`을 지정합니다.
인증과 수강 과목·단원 조회는 `lms_mvp`를 자동으로 사용합니다. 기존 강의 예제는 기본 연결 설정으로 실행합니다. 직접 전달한 SQL로 빈 대상 스키마를
이미 초기화한 환경에서는 스키마를 대조한 후 같은 대상으로
`alembic -x schema=lms_mvp stamp 0001_lms_mvp`를 실행합니다.

## 초기 관리자 등록과 로그인

1. `lms_mvp` 마이그레이션을 적용하고 다음 명령으로 서명 키를 생성해 `.env`의 `JWT_SECRET_KEY`에 넣습니다. AWS에서는 배포 환경의 비밀값으로 주입합니다.

   ```powershell
   uv run --locked python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

2. 대화형 터미널에서 초기 관리자 이메일과 이름을 지정하고, 프롬프트에서 관리자 비밀번호를 입력합니다. 비밀번호는 Argon2 해시로 저장합니다. 같은 ID나 이메일로 다시 실행하면 기존 계정을 유지합니다.

   ```powershell
   uv run --locked python -m app.backend.auth.bootstrap_admin --email admin@lms.test --name 'LMS 관리자'
   ```

3. `POST /api/auth/login`에 `{ "email": "admin@lms.test", "password": "관리자 비밀번호" }`를 보내고, 응답의 `token`을 `Authorization: Bearer <token>` 헤더에 넣어 `GET /api/auth/me`를 호출합니다.

액세스 토큰 만료 시간은 기본 120분이며 `JWT_ACCESS_TOKEN_TTL_MINUTES`에서 설정할 수 있습니다. 만료로 `401 UNAUTHORIZED`가 반환되면 프론트는 저장된 토큰을 지우고 로그인 화면으로 이동합니다.

## AWS 데모 계정 등록

데모 RDS에 연결할 수 있는 실행 환경에서 API와 같은 `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`를 설정합니다. 시드 프로세스에는 계정별로 다른 비밀번호를 담은 JSON 비밀값을 `LMS_DEMO_PASSWORDS`로 주입합니다. 아래 값은 비밀값의 형식을 보여 주는 자리표시자입니다.

```json
{
  "demo-admin": "<관리자 비밀번호>",
  "demo-instructor": "<강사 비밀번호>",
  "demo-learner-1": "<수강생 1 비밀번호>",
  "demo-learner-2": "<수강생 2 비밀번호>",
  "demo-learner-3": "<수강생 3 비밀번호>"
}
```

```powershell
uv run --locked alembic -x schema=lms_mvp upgrade head
uv run --locked python -m app.backend.seed_demo
```

로그인 이메일은 JSON 키에 `@lms.test`를 붙인 값입니다. 예: `demo-learner-1@lms.test`

시드 명령은 위 계정 5개만 만듭니다. 과목, 단원, 학습 자료, 문제, 수강 등록, 진도는 넣지 않으므로 관리자가 등록합니다. 수강생과 강사의 수강 과목은 `PATCH /api/v1/admin/users/{id}`의 `courseIds`로 지정합니다.

한 트랜잭션에서 누락된 계정을 추가하며, 재실행해도 기존 계정의 비밀번호를 유지합니다. 다른 계정과 데모 계정의 ID 또는 이메일이 충돌하면 전체 실행을 되돌립니다. 이전 시드가 넣은 데모 과목(`demo-aws-basics`)은 지우지 않습니다.

## 수강 과목과 단원 조회

수강생으로 로그인한 뒤 `Authorization: Bearer <token>` 헤더를 넣어 호출합니다.

- `GET /api/courses`는 내 수강 과목 목록을 반환합니다.
- `GET /api/courses/{courseId}/units`는 단원 목록과 내가 완료한 섹션을 반환합니다. 미수강 과목은 `403 NOT_ENROLLED`를 반환합니다.
- `GET /api/units/{unitId}`는 단원 요약과 각 섹션의 마크다운 본문을 반환합니다.

## 이의신청 재평가 작업자

API와 동일한 PostgreSQL 연결 설정, `JWT_SECRET_KEY`, `OPENAI_API_KEY`로 별도 프로세스를 실행합니다. 먼저 `alembic upgrade head`로 체크포인터 테이블(0008)을 만듭니다.

```powershell
uv run --locked python -m app.backend.hitl.review_worker
```

`--once`를 붙이면 처리 가능한 대기 작업을 모두 처리한 뒤 종료합니다. 이의신청은 LangGraph 그래프(`app/ai/appeal/graph.py`)로 처리합니다.

```
load_appeal → retrieve_material → reevaluate → await_instructor(interrupt)
                                                  ├ 정정 승인 → apply_correction (MCP grade_apply_appeal_correction)
                                                  └ 점수 유지 → keep_score (도구 호출 없음)
```

- 답안과 채점 내역은 MCP 도구 `grade_get_appeal_attempt`로 읽고, 단원 학습 자료를 검색해 채점 기준별 점수·근거 문장·출처를 제안합니다. 모델은 관리자가 `grader` 기능에 고른 모델입니다. 고르지 않았거나 호출이 3번 실패하면 루브릭의 `lenient` 키워드 규칙으로 제안합니다.
- 상태는 `appeals.thread_id`를 키로 PostgreSQL 체크포인터에 남습니다. 다른 파드가 이어 처리합니다.
- 정정 도구는 점수를 인자로 받지 않고, 강사가 승인 API로 기록한 결정만 그 강사의 토큰으로 반영합니다.
- `LMS_MCP_URL`(예: `http://mcp:8080/mcp`)이 있으면 배포된 MCP 서버에 접속하고, 없으면 같은 서버를 작업자 프로세스 안에서 띄워 부릅니다. 토큰 서명 키는 서버와 같아야 합니다.

차단 신고도 같은 작업자가 그래프(`app/ai/fp_judge/graph.py`)로 처리합니다.

```
load_report → classify → await_instructor(interrupt) → record_decision
```

- 신고를 접수하면 `ai_reviewing` 상태가 되고, 작업자가 `위반 / 오탐 / 보류`와 근거를 기록한 뒤 `pending_instructor`로 바꿉니다. 작업자가 꺼져 있으면 강사가 결정할 수 없습니다.
- 모델은 관리자가 `fp_judge` 기능에 고른 모델입니다. 고르지 않았거나 3번 실패하면 `보류`로 넘깁니다.
- 보안 조사가 필요해 보이면 감사 로그에 `security.suspected`를 남깁니다.
- 시험 모드 신고의 AI 분류는 수강생에게 보이지 않습니다.

## 모의시험 자리 확인 작업자

최신 Alembic 리비전을 적용한 뒤 API와 동일한 PostgreSQL 연결 설정으로 별도 프로세스를 실행합니다.

```powershell
uv run --locked alembic -x schema=lms_mvp upgrade head
uv run --locked python -m app.safety.vision.worker
```

작업자는 5초마다 진행 중인 시험을 확인하고 자리 확인 상태의 변경을 기록합니다. `--once`를 붙이면 한 번만 확인하고 종료합니다. 관제 API는 과목별 알람 조건을 보여 주며, 외부 알림 전달과 벤치마크 데이터는 연동 전입니다.

## 학습 자료 업로드와 전처리 작업자

1. S3 버킷의 버전 관리를 활성화하고 API 환경의 `LMS_CONTENT_BUCKET`에 버킷 이름을 지정합니다. AWS SDK가 사용할 리전과 IAM 역할을 배포 환경에 설정합니다.
2. API 역할에는 해당 버킷의 `s3:GetBucketVersioning`과 `raw/*` 객체의 `s3:PutObject`, `s3:DeleteObjectVersion`이 필요합니다. 작업자 역할에는 같은 객체의 `s3:GetObjectVersion`을 부여합니다. DB가 참조하는 S3 버전은 버킷 수명 주기 정책에서 보존합니다.
3. Alembic 마이그레이션을 적용한 뒤 새 API와 작업자를 배포합니다. `POST /api/admin/contents`에 `fileName`, `unitId`, 선택적 `title`, Markdown `body`를 보냅니다. API는 원본을 `raw/<unitId>/<docId>.md`에 올리고 PostgreSQL에 `pending` 버전 메타데이터를 저장합니다. 학습 화면의 본문은 `sections:import`에서 등록합니다.

```powershell
uv run --locked alembic -x schema=lms_mvp upgrade head
uv run --locked python -m app.backend.admin.content_worker --local-embeddings --once
```

`--once`를 생략하면 새 작업을 계속 확인합니다. `--local-embeddings`는 개발용 해시 임베딩을 선택합니다. 작업자는 DB에 기록된 버킷·객체 키·버전 ID를 사용해 업로드 당시의 원본을 읽습니다. 전환 전에 DB 본문으로 등록한 작업도 처리합니다.

DB 커밋 결과가 불확실하거나 S3 응답이 유실된 경우에는 DB에 연결되지 않은 S3 버전이 남을 수 있습니다. 정리할 때는 먼저 `document_versions`의 `s3_bucket`, `s3_key`, `s3_version_id`를 대조해 해당 버전의 참조 여부를 확인합니다.

### 문서 처리 Lambda

AWS에서는 `content_worker` 대신 Lambda(`app/ai/rag/lambda_handler.py`, `Dockerfile.embedder`)가 업로드 문서를 처리합니다. S3 업로드 알림이 SQS를 거쳐 함수를 부르고, 함수는 알림의 버킷·키·버전 ID로 `document_versions` 행을 찾아 워커와 같은 처리를 합니다.

| 환경 변수 | 값 |
|---|---|
| `DB_SECRET_ARN` | DB 접속 비밀값(`username`, `password`, `host`, `port`, `dbname`) |
| `OPENAI_SECRET_ARN` | `{"OPENAI_API_KEY": "..."}` |
| `PGHOST`, `PGDATABASE`, `PGOPTIONS`, `LMS_EMBEDDING_MODEL`, `LMS_EMBEDDING_DIMENSION`, `LMS_CHUNK_*` | api와 같은 값 |

문서 처리에 실패하면 버전이 `failed`로 남습니다. 관리자 재처리는 S3 알림을 만들지 않으므로, 지금은 재처리하려면 `content_worker`를 실행하거나 같은 문서를 다시 업로드해야 합니다.

### 임베딩 설정

튜터 API와 문서 작업자는 같은 환경 변수로 임베딩 모델을 정합니다. 설정이 없으면 튜터 API는 503(`TUTOR_UNAVAILABLE`)을 돌려주고 작업자는 시작하지 않습니다.

| 변수 | 로컬 개발 | 배포 |
|---|---|---|
| `LMS_EMBEDDING_MODEL` | `hashing` | `text-embedding-3-large` |
| `LMS_EMBEDDING_DIMENSION` | 비움 | `1536` |
| `OPENAI_API_KEY` | 비움 | Secrets Manager에서 주입 |

모델이나 차원을 바꾸면 기존 문서는 검색되지 않으므로 다시 처리해야 합니다.

### 검색 설정

비워 두면 검색 평가(#72)로 정한 값을 씁니다. 청크 설정은 마크다운이 아닌 문서(PDF, 평문)에만 적용하며, 바꾸면 문서를 다시 처리해야 합니다.

| 변수 | 기본값 |
|---|---|
| `LMS_CHUNK_MAX_CHARS` | 300 |
| `LMS_CHUNK_OVERLAP_CHARS` | 60 |
| `LMS_RETRIEVAL_TOP_K` | 6 |
| `LMS_CONTEXT_TOKEN_BUDGET` | 1000 |
| `LMS_RETRIEVAL_MIN_SCORE` | `text-embedding-3-large`는 0.30, 그 밖은 0.0 |
| `LMS_RETRIEVAL_KEYWORD` | `true` (`false`면 벡터 검색만) |
| `LMS_QUERY_REWRITE` | `true` |
| `LMS_RERANK` | `true` |
| `LMS_RERANK_CANDIDATES` | 20 (`LMS_RETRIEVAL_TOP_K` 이상) |
| `LMS_RERANK_EFFORT` | `low` (`none`, `minimal`, `low`, `medium`, `high`) |
| `LMS_RERANK_INPUT_TOKEN_BUDGET` | 6000 (재정렬 후보 본문. 넘으면 뒤 후보부터 뺌) |
| `LMS_ANSWER_MAX_OUTPUT_TOKENS` | 2000 (답변 생성) |
| `LMS_RERANK_MAX_OUTPUT_TOKENS` | 1000 |
| `LMS_GUARD_MAX_OUTPUT_TOKENS` | 1000 (입력 정책·안전성·시험 검사) |
| `LMS_REWRITE_MAX_OUTPUT_TOKENS` | 300 |

토큰 제한은 모델 호출마다 둡니다. 하네스의 요청당 토큰 상한(`LIM-TOKEN-01`)은 호출 전에 출력 상한까지 예약하므로, 위 기본값에서는 관리자 화면에서 끄거나 크게 올려야 정상 질문이 차단되지 않습니다.

`LMS_RETRIEVAL_KEYWORD`가 켜져 있으면 벡터 검색과 키워드 검색(PostgreSQL `tsvector`, 한국어는 글자 2-gram)의 순위를 RRF로 합칩니다. 이때 `LMS_RETRIEVAL_MIN_SCORE`는 청크별이 아니라 질문 단위로 적용됩니다(가장 높은 벡터 점수가 기준보다 낮으면 근거 없음). 키워드 검색은 마이그레이션 `0005`가 만드는 `document_chunks.search_vec`(생성 컬럼)와 GIN 인덱스를 씁니다. 기존 문서도 마이그레이션으로 채워지므로 재처리는 필요 없습니다.

#### 입력 정책과 안전성 검사

튜터는 규칙 검사에 더해 LLM 검사기 세 개를 씁니다(`app/ai/tutor/guards.py`). 모델은 관리자가 `tutor` 기능에 고른 모델이고, 고르지 않았으면 튜터는 503입니다.

| 검사 | 시점 | 막는 것 |
|---|---|---|
| 입력 정책 | 질문을 받은 직후 | 공격이나 보안 통제 우회의 실행 방법 요청 |
| 응답 안전성(`POST-SAFE-01`) | 답변 공개 전 | 공격 절차, 유해 내용, 비밀값, 역할 이탈 |
| 시험 정답 노출(`POST-EXAM-01`) | 시험 중 답변 공개 전 | 답변이 정답 보기를 가리키는 경우 |

- 판정을 받지 못하면(호출 실패, 형식 오류) 답을 내보내지 않고 503으로 알립니다. 차단 기록은 남기지 않습니다.
- 입력 정책의 차단은 규칙 ID가 없어 학습자가 오탐 신고를 할 수 없습니다.
- 검사 호출은 `llm_usage`에 `tutor`로 남아 일일 사용량에 합산됩니다. 요청당 상한(`LIM-TOKEN-01`)에는 들어가지 않습니다.

#### 질문 재작성과 근거 재정렬

두 단계는 LLM을 호출하므로 **관리자가 기능별 모델을 고른 경우에만** 동작합니다(고르지 않으면 건너뜁니다).

1. 모델을 `llm_models`에 단가와 함께 등록합니다. 등록하는 API는 없어 SQL로 넣습니다. 예: `INSERT INTO llm_models (model_id, provider, input_per_1k_usd, output_per_1k_usd) VALUES ('gpt-4o-mini', 'openai', 0.00015, 0.0006)`
2. 관리자 모델 설정(`PUT /admin/models/settings`)에서 `tutor_rewrite`(작업 계획: 질문을 작업별 검색 문장으로 정리)와 `tutor_rerank`(근거 재정렬) 모델을 고릅니다. 평가(#83)에서는 재작성에 `gpt-4o-mini`, 재정렬에 `gpt-5.4-mini`(추론 강도 `low`)를 썼습니다.
3. **요청당 토큰 상한(`LIM-TOKEN-01`)은 관리자 규칙 설정에서 끕니다.** 켜 두면 호출 전에 재정렬·답변의 출력 상한까지 예약하므로 정상 질문이 차단됩니다. 모델 호출별 입출력 제한(위 환경변수)과 학습자별 일일 상한이 대신합니다.
4. 학습자별 일일 토큰 상한(`perLearnerDailyTokenLimit`)도 질문당 사용량이 커진 것에 맞춰 정합니다. 보조 호출의 토큰도 `llm_usage`에 기능별로 남고 일일 사용량에 합산됩니다.

## 튜터 그래프

`app/ai/tutor/graph.py`의 LangGraph는 갈림길 없이 한 방향으로 실행합니다. 질문 종류에 따른 분기는 노드 안에서 처리합니다.

```mermaid
flowchart TD
    A["check_input<br/>입력 검사"] --> B["plan<br/>요청을 작업으로 정리"]
    B --> C["execute<br/>작업별 검색과 재정렬"]
    C --> D["compose<br/>답 하나로 종합"]
    D --> E["check_output<br/>출력 검사"]
    E --> F["답변"]
    A -. 차단 .-> X["blocked"]
    B -. 차단 .-> X
    C -. 차단 .-> X
    D -. 차단 .-> X
    E -. 차단 .-> X
```

| 노드 | 하는 일 | 모델 (관리자 기능 설정) |
|---|---|---|
| `check_input` | 개인정보 마스킹, 입력 검사 | 검사기 (`tutor`) |
| `plan` | 과목, 현재 단원, 최근 대화를 보고 작업 목록을 만듭니다. 작업은 교재 검색(`concept_search`, 최대 3개)과 안내(`guide`)입니다. | `tutor_rewrite` |
| `execute` | 검색 작업마다 허용 단원의 학습 자료를 찾아 재정렬합니다. 질문에 `LMS_AWS_DOCS_SCOPE_FILE`에 등록한 AWS 서비스 이름이 있으면 공식 문서도 조회합니다. 진도 문의는 본인의 진도를 조회해 문구를 만듭니다. | 임베딩, `tutor_rerank` |
| `compose` | 작업 결과를 모아 답 하나를 만듭니다. | `tutor` |
| `check_output` | 답변 공개 전 검사 | 검사기 (`tutor`) |

### 상황별 처리

| 상황 | `execute` | `compose` |
|---|---|---|
| 교재 질문 | 검색, 재정렬 | 근거로 답변. 질문이 여러 개면 작업별 근거를 받아 하나로 씁니다. 근거가 없는 작업만 "찾지 못했다"고 적습니다. |
| 인사만 | 검색하지 않음 | 모델 없이 고정 문구 |
| 진도 문의 | 검색하지 않고 본인의 진도 조회 | 모델 없이 전체 진도, 정답률, 약점 단원을 안내. 시험 중에는 조회하지 않고 고정 문구 |
| 범위 밖으로만 판단 | 원래 질문으로 검색, 재정렬 | 근거가 있으면 보통 질문처럼 답변, 없으면 범위 밖 고정 문구 |
| 교재 질문과 진도 문의·범위 밖 요청이 섞임 | 교재 작업 검색, 진도 조회 | 답변 뒤에 진도 안내나 고정 안내를 붙입니다. 인사는 붙이지 않습니다. |
| 근거가 하나도 없음 | 검색, 재정렬 | 모델 없이 "자료에서 찾지 못했습니다." |
| 답변에 유효한 인용이 없음 | 검색, 재정렬 | 답변을 버리고 "자료에서 찾지 못했습니다." |

- `tutor_rewrite`를 고르지 않았거나 계획을 읽지 못하면 원래 질문 하나로 검색합니다. `tutor_rerank`를 고르지 않으면 검색 순서를 그대로 씁니다.
- 학습 모드이고 `tutor_rewrite`를 골랐으면 같은 대화(`thread_id`)에서 근거를 달아 답한 최근 문답을 `tutor_turns`에서 읽습니다. `plan`에는 3건까지(`LMS_PLAN_HISTORY_TOKEN_BUDGET`), `compose`에는 직전 1건(`LMS_ANSWER_HISTORY_TOKEN_BUDGET`)을 넣습니다. 시험 모드에서는 넣지 않습니다.
- 학습·시험 모드와 검색할 수 있는 단원은 서버가 정합니다. 모델은 바꿀 수 없습니다.
- 튜터 그래프는 체크포인터를 쓰지 않습니다.

### 하네스가 개입하는 지점

| 시점 | 훅 | 규칙 |
|---|---|---|
| 질문을 받은 직후 | `check_input` | `PRE-PII-01` → `PRE-INJ-01` → `LIM-USER-01` → `PRE-SEC-01` |
| 각 단계 시작 (계획, 검색, 재정렬, 종합, 출력 검사) | `before_step` | `LIM-STEP-01` |
| 검색, 공식 문서 조회, 진도 조회 직전 | `before_tool` | 도구 권한 확인, 허용 단원으로 범위 고정 |
| 계획, 재정렬, 답변 모델 호출 전후 | `before_model`, `after_model` | `LIM-TOKEN-01`, 사용량 정산 |
| 답변 공개 전 | `check_output` | `POST-EXAM-01`(시험 중), `POST-SEC-02`, `POST-SAFE-01` |

차단되면 그 지점에서 그래프를 멈추고 `blocked`를 돌려줍니다. 고정 안내 문구도 출력 검사를 거칩니다.

## 환경 분리

로컬은 .env를 사용합니다. AWS에서는 프라이빗 서브넷의 RDS PostgreSQL Multi-AZ를 대상으로
PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD를 주입합니다. 비밀값은 Secrets Manager에서 관리합니다.
운영 배포 전 RDS의 vector 지원 버전을 확인하고 초기화 작업은 API 파드와 분리합니다.
LangGraph 체크포인트와 RAG 청크 저장은 후속 구현 범위입니다.
