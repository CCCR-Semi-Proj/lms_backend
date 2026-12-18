# LMS 백엔드 협업 가이드

**이슈 등록 → 작업 브랜치 생성 → 개발과 테스트 → PR → 동료 리뷰 → 병합**

`main`에 직접 푸시하지 않습니다. 다른 팀원 한 명 이상이 변경 내용을 검토한 뒤 병합합니다.

## 1. 이슈 만들기


- [작업 요청](.github/ISSUE_TEMPLATE/task.md)에는 목표, 작업 범위, 검증 가능한 완료 기준을 적습니다.
- [버그 신고](.github/ISSUE_TEMPLATE/bug.md)에는 발생 환경, 재현 순서, 기대 결과와 실제 결과를 적습니다.

### 이슈와 PR 제목

이슈와 PR 제목은 모두 `[Role] 작업 요약` 형식으로 작성합니다. 여러 패키지를 수정할 때는 작업의 중심이 되는 역할 하나를 선택합니다.

| 역할 | 제목 예시 |
| --- | --- |
| `[AI]` | `[AI] 튜터 답변에 출처 표시` |
| `[Harness]` | `[Harness] 시험 중 정답 요청 차단` |
| `[YOLO]` | `[YOLO] 자리 비움 상태 이벤트 전송` |
| `[Backend]` | `[Backend] 로그인 API 구현` |

### 작업 번호 관리

이슈·PR 본문에 일정표의 작업 번호를 기록합니다. 브랜치 이름에는 구현 내용을 짧은 영문으로 적습니다.

아래는 일정표의 작업 번호가 `T-07`이고 GitHub가 발급한 이슈 번호가 `#3`인 예시입니다. 두 번호는 독립적입니다. 명령어를 실행할 때 실제 구현 내용에 맞는 브랜치 이름을 쓰세요.

| 위치 | 작성 예시 |
| --- | --- |
| 일정표·명세서·작업 내역 | `T-07` |
| 이슈 및 PR 제목 | `[Backend] 로그인 API 구현` |
| 브랜치 | `feat/login-api` |
| 커밋 | `feat: 로그인 API 구현 (#3)` |
| 이슈 본문 | `작업 번호 T-07` |
| PR 본문 | `작업 번호 T-07`과 `Closes #3`을 각각 한 줄에 작성 |

## 2. 작업 범위 합의하기

| 담당자 | 작업 경로 | 주요 기능 |
| --- | --- | --- |
| 도윤혁 | `app/ai/` | AI 튜터, LangGraph, RAG |
| 박소연 | `app/safety/`, `edge/yolo/` | 하네스, 비전 관제, 응시자 PC의 YOLO 추론 |
| 한재윤 | `app/backend/` | 인증·권한, 학습, 평가, 시험, 승인, 관리자 기능 |

기능별 라우터는 담당 패키지의 `router.py`에 등록합니다. 공용 파일인 `app/main.py`와 `app/database.py`를 변경할 때는 관련 담당자와 먼저 조율합니다. 배포 인프라는 별도 저장소에서 관리합니다.

API나 MCP 도구를 함께 개발할 때는 요청·응답 예시, 오류 형식, 권한 범위를 먼저 합의합니다. [API 명세](docs/api-v2.md), 타입, ERD의 변경은 함께 검토하고 다른 저장소의 관련 PR도 연결합니다.

## 3. 최신 main에서 브랜치 만들기

저장소 루트에서 PowerShell을 엽니다. `git status`에 이전 작업이 남아 있다면 먼저 해당 브랜치에서 정리하세요.

```powershell
git status
git switch main
git pull --ff-only origin main
git switch -c feat/login-api
```

브랜치 이름은 `종류/짧은-영문-설명` 형식을 사용합니다. 로그인 API는 `feat/login-api`, 강의 목록 오류 수정은 `fix/course-list-error`처럼 이름을 짓습니다. 커밋에도 같은 종류를 사용하면 변경 목적을 쉽게 찾을 수 있습니다.

| 종류 | 용도 |
| --- | --- |
| `feat` | 기능 추가 |
| `fix` | 오류 수정 |
| `refactor` | 동작을 유지하면서 구조 개선 |
| `test` | 테스트 추가·수정 |
| `docs` | 문서 변경 |
| `chore` | 개발 환경·도구 설정 |

## 4. 검증하고 푸시하기

처음 실행한다면 [README의 로컬 환경 설정](README.md#처음-실행하기)을 따라 DB를 초기화합니다. 백엔드 코드 변경 후에는 로컬 PostgreSQL에서 테스트합니다.

```powershell
docker compose up -d --wait db
uv run --locked pytest -q
```

권한을 변경했다면 허용되는 요청과 거부되어야 하는 요청을 모두 확인합니다. 아래 예시는 로그인 구현에 필요한 파일만 골라 커밋하는 경우입니다. 테스트 파일 등 다른 변경 경로도 확인하고 추가하세요.

```powershell
git status --short
git add -- app/backend/auth/ app/backend/router.py
git diff --cached
git diff --cached --check
```

변경 내역에 비밀번호, 토큰, 개인정보, `.env`, 로컬 DB가 없는지 확인한 뒤 푸시합니다.

```powershell
git commit -m "feat: 로그인 API 구현 (#3)"
git push -u origin feat/login-api
```

## 5. PR 작성과 리뷰

1. [Pull requests](https://github.com/CCCR-Semi-Proj/lms_backend/pulls)에서 **New pull request**를 선택합니다. 대상은 `main`, 비교 브랜치는 본인의 작업 브랜치입니다.
2. [PR 템플릿](.github/pull_request_template.md)에 맞춰 작업 번호, 관련 요구사항, 변경 내용, 검증 결과와 리뷰 요청을 작성합니다. DB 변경이나 새 환경변수가 있다면 적용 순서도 적습니다.
3. 이 PR로 작업이 완료되면 본문에 `Closes #3`을 적습니다. 후속 작업이 남아 있다면 `Refs #3`으로 연결하고 이슈를 열어 둡니다.
4. **Reviewers**에서 다른 팀원에게 리뷰를 요청합니다. 수정 요청은 같은 브랜치에서 반영한 뒤 커밋하고 `git push`하면 기존 PR에 추가됩니다.
5. 리뷰어는 이슈의 완료 기준, 권한 검사, API 호환성, 테스트 결과를 확인합니다. 작성자는 지적 사항을 반영하고 승인과 필수 검사 통과를 확인한 뒤 병합합니다.

### main과 충돌이 발생한 경우

작업 브랜치에서 변경 사항을 커밋하고 다음 명령을 실행합니다.

```powershell
git fetch origin
git merge origin/main
```

충돌이 있으면 `git status`로 파일을 확인하고 양쪽 변경 의도를 반영해 충돌 표시를 제거합니다. 해결한 파일만 `git add`한 뒤 `git merge --continue`로 마칩니다. 테스트를 다시 실행하고 `git push`합니다. 병합을 취소하려면 진행 중에 `git merge --abort`를 사용합니다.

## 6. 병합 후 정리

GitHub에서 PR이 **Merged** 상태인지, 완료한 이슈가 닫혔는지 확인합니다.

```powershell
git switch main
git pull --ff-only origin main
git branch -d feat/login-api
```

로컬 브랜치 삭제가 거부되면 강제로 삭제하기 전에 미반영 커밋이 있는지 확인합니다. 원격 브랜치는 병합된 PR의 **Delete branch**에서 정리할 수 있습니다.

매일 17시 30분에 일정표와 작업자별 내역을 갱신합니다. 작업 번호, 소요 시간, 이슈·PR 링크, 테스트 결과를 3~5줄로 남깁니다. AI 도구를 사용했다면 요청한 내용과 직접 검토·수정한 부분도 기록합니다.
