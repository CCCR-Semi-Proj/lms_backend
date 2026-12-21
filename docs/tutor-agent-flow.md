# AI 튜터 에이전트 흐름

학습자의 질문 하나가 들어와서 답이 나가기까지의 처리 순서를 설명한다. 코드는 `app/ai/tutor/`에 있고, 이 문서는 그 구현(AI-01 골격)을 기준으로 한다. 검색기와 모델은 아직 가짜(`fakes.py`)이며 흐름과 하네스 훅 순서만 검증된 상태다.

## 1. 한눈에 보기

```mermaid
flowchart TD
    IN(["질문 + 서버가 확인한 컨텍스트"]) --> CI

    CI["check_input<br/>개인정보 마스킹 · 인젝션 검사 · 일일 사용량"]
    CI -->|통과| RT
    CI -.->|차단| BLK

    RT["retrieve<br/>허용된 단원 안에서만 검색"]
    RT -->|근거 있음| GN
    RT -->|근거 없음| NF
    RT -.->|차단| BLK

    GN["generate<br/>모델 호출 + 인용 검증"]
    GN -->|"인용 검증 통과 (answered)"| CO
    GN -->|"인용 없음·무효 (not_found)"| CO
    GN -.->|차단| BLK
    GN -.->|모델 호출 실패| ERR

    NF["not_found<br/>고정 안내문"] --> CO

    CO["check_output<br/>답변 검사: 개인정보 · 시험 정답 · 안전성"]
    CO -->|통과| OUT
    CO -.->|차단| BLK

    OUT(["결과: answered 또는 not_found"])
    BLK(["결과: blocked"])
    ERR(["TutorModelError 예외<br/>호출한 쪽이 처리"])
```

- 실선은 정상 진행, 점선은 중간에 끝나는 경우다.
- **`check_output`을 거치지 않고 답이 나가는 길은 없다.** 고정 안내문(`not_found`)도 같은 검사를 거친다.
- 차단은 하네스가 예외(`HarnessBlocked`)로 알리고, `run_tutor`가 이를 잡아 `blocked` 결과로 바꾼다.

## 2. 단계별 설명

| 단계 | 하는 일 | 다음 단계로 넘기는 값 | 끝나는 경우 |
| --- | --- | --- | --- |
| `check_input` | 개인정보를 가리고, 프롬프트 인젝션과 일일 사용량을 확인한다 | `safe_message` (이후에는 원문을 쓰지 않는다) | 차단 → `blocked` |
| `retrieve` | 하네스가 고정해 준 단원 범위로만 검색하고, 점수 순으로 `top_k`개를 글자 수 예산 안에서 고른다(키워드 검색을 켜면 검색기가 벡터와 키워드 순위를 합친 순서대로 고른다. 질문 재작성과 근거 재정렬을 켜면 `retrieve` 앞뒤에 `rewrite`와 `rerank` 단계가 들어가 한 요청이 최대 5단계가 된다) | 근거 청크 목록 | 근거 없음 → `not_found`, 차단 → `blocked` |
| `generate` | 근거 청크와 질문으로 모델을 호출하고, 모델이 댄 인용을 검증한다 | 답변, 검증된 인용 | 인용을 대지 못함 → `not_found`, 예산 초과 → `blocked`, 모델 실패 → 예외 |
| `not_found` | 모델을 부르지 않고 고정 안내문("자료에서 찾지 못했습니다.")을 만든다 | 고정 답변 | - |
| `check_output` | 최종 답변을 검사하고 공개할 답변을 돌려준다 | 공개 답변 | 차단 → `blocked` |

### 검색 범위는 누가 정하나
학습자 요청의 값이 아니라 **백엔드가 서버에서 확인한 값**으로 하네스가 정한다.

| 모드 | 검색할 수 있는 단원 |
| --- | --- |
| 학습 (`study`) | 완료한 단원 + 지금 보는 단원 |
| 시험 (`exam`) | 완료한 단원만 |

`retrieve`는 검색 인자를 직접 만들지 않고 `before_tool`이 돌려준 값(`unit_ids`)으로만 검색기를 호출한다. 그래서 허용 범위 밖의 자료는 검색에 섞일 수 없다.

### 인용 검증이 하는 일
모델은 근거로 쓴 청크 ID를 함께 돌려준다. 이 값을 그대로 믿지 않는다.

1. **실제로 제공한 청크의 ID인지** 확인한다. 없는 ID는 버린다.
2. 검증된 인용이 하나도 없거나 답변이 비어 있으면 `not_found`로 바꾼다.
3. 화면에 보일 발췌문은 모델이 쓴 글이 아니라 **검색된 청크 원문**에서 가져온다.

## 3. 하네스 훅 호출 순서

하네스(`app/safety/harness/hooks.py`)는 호출 순서가 정해져 있고, 어기면 `HookOrderError`로 요청이 차단된다. 정상 답변 한 건에서 노드가 훅을 부르는 순서는 다음과 같다.

```mermaid
sequenceDiagram
    participant API as 호출자(API)
    participant RUN as run_tutor
    participant N as 그래프 노드
    participant H as HarnessHooks
    participant R as 검색기
    participant L as 모델

    API->>RUN: TutorRequest(질문, 컨텍스트)
    RUN->>H: hooks_factory(ctx)로 요청 전용 훅 생성
    RUN->>N: 그래프 실행
    N->>H: check_input(질문)
    H-->>N: safe_message
    N->>H: before_step()
    N->>H: before_tool("course_search", 질의)
    H-->>N: 범위가 고정된 인자
    N->>R: search(고정된 인자)
    R-->>N: 청크 목록
    N->>H: before_step()
    N->>H: before_model(예상 토큰, 최대 출력)
    H-->>N: permit
    N->>L: generate(질문, 청크)
    L-->>N: 답변 + 인용 ID + 사용 토큰
    N->>H: after_model(permit, 실제 토큰)
    N->>H: before_step()
    N->>H: check_output(답변)
    H-->>N: 공개할 답변
    N-->>RUN: 최종 상태
    RUN-->>API: TutorResult
```

- 모델 호출이 실패하거나 취소되면 `after_model` 대신 `fail_model`로 **반드시 정산**한다. 정산하지 않은 호출이 남아 있으면 하네스가 답을 공개하지 않는다.
- 한 요청의 단계는 `retrieve`, `generate`(또는 `not_found`), `check_output`으로 3단계이고, 단계 상한(`LIM-STEP-01`)의 시작값은 8이다.
- 요청 하나가 쓸 수 있는 토큰의 상한(`LIM-TOKEN-01`)은 4000이다. 그래서 모델에 주는 근거 본문은 1500자 이내로 제한한다.

## 4. 입력과 출력

**입력** `TutorRequest(message, ctx)`
- `message`: 학습자가 보낸 질문 원문
- `ctx`: 백엔드가 `build_context()`로 만든 `HarnessContext`. 사용자, 과목, 모드, 허용 단원, `request_id`, `trace_id` 등이 들어 있다. 로그인 토큰과 DB에서 확인한 값이다.

**출력** `TutorResult`

| 필드 | 설명 |
| --- | --- |
| `status` | `answered` / `not_found` / `blocked` |
| `answer` | 공개할 답변. `blocked`이면 `None` (학습자에게 보일 문구는 백엔드가 정한다) |
| `citations` | 검증을 통과한 근거(청크 ID, 문서 ID·버전, 제목, 발췌문, 점수) |
| `safe_message` | 개인정보를 가린 질문 |
| `usage` | 입력·출력 토큰, 모델 호출 횟수, 모델 이름 |
| `block` | 차단 사유(`source`, `reason`, `rule_id`) |
| `event` | 차단 이벤트 후보. 저장은 백엔드가 한다 |

모델 호출이 실패하면 `TutorModelError`가 올라간다. 이것은 하네스 차단이 아니므로 호출한 쪽이 서버 오류로 처리한다.

## 5. 가짜를 진짜로 바꾸는 자리

그래프 코드는 바꾸지 않고 아래 인터페이스(`ports.py`) 구현만 교체한다.

| 지금 | 나중에 | 담당 작업 |
| --- | --- | --- |
| `FakeRetriever` (메모리 청크, 단어 겹침) | `InMemoryIndex`(청킹 + 임베딩, DB 없음)로 교체할 수 있다(AI-02). 이후 단원 범위 pgvector 검색 | 청킹·임베딩 (AI-02), DB 연동 |
| `FakeLLM` (고정 답) | LiteLLM을 거친 Bedrock 호출. 모델 입력은 `prompting.build_tutor_prompt`로 조립한다 | LLM 호출 래퍼 (AI-03) |
| 의미 기반 안전 검사기: 항상 "안전" | 실제 검사기 | 하네스 담당과 협의 |
| API 라우터 없음 | `POST /tutor/ask`가 `run_tutor`를 호출 | 튜터 API 연결 |

## 6. 아직 정해지지 않은 것

- **허용 단원이 하나도 없을 때**: 완료한 단원도 현재 단원도 없으면 하네스가 "검색 가능한 단원 없음"으로 차단한다. `not_found`로 볼지 하네스 담당과 정해야 한다.
- **대화 이어가기**: 체크포인터와 `thread_id`로 이전 대화를 이어 쓰는 기능은 아직 없다. 지금은 질문 한 건씩 독립적으로 처리한다.
- **`not_found` 판단 기준**: 지금은 검색 결과가 없거나 인용 검증을 통과하지 못한 경우다. 유사도 임계값(`TutorConfig.min_score`)은 평가로 정한다.
- 근거 분량(`top_k=4`, 1500자)과 출력 상한(500토큰) 같은 `TutorConfig` 값은 시작값이다.

## 7. 코드 위치와 실행

| 파일 | 역할 |
| --- | --- |
| `app/ai/tutor/service.py` | 진입점 `run_tutor(request, deps)` |
| `app/ai/tutor/graph.py` | 노드 연결과 분기 |
| `app/ai/tutor/nodes.py` | 노드 구현, 훅 호출, 인용 검증 |
| `app/ai/tutor/ports.py` | `Retriever`, `LLM` 인터페이스 |
| `app/ai/tutor/models.py` | 요청·결과·설정 타입 |
| `app/ai/tutor/fakes.py` | 가짜 검색기·모델 |
| `app/ai/tutor/prompting.py` | 지시문 + 질문 + 근거를 모델 입력으로 조립 |
| `app/ai/prompts.py` | 프롬프트 상수(`TUTOR_PROMPT`). 내용 해시를 버전으로 기록 |
| `app/ai/rag/` | 청킹(`chunking.py`), 임베딩(`embedding.py`), 메모리 검색기(`index.py`) |
| `tests/ai/test_tutor_graph.py` | 흐름과 훅 순서 테스트 (DB·API 불필요) |

```bash
uv run --locked pytest tests/ai -q
```
