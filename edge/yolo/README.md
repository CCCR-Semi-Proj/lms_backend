# YOLOX-Nano 좌석 착석 판정

모의시험 중 응시자가 자리에 있는지 응시자 PC 브라우저에서 확인하는 기능입니다. 사람을 검출한 뒤 사용자별로 보정한 좌석 기준과 비교해 착석·이석을 판정하고, 서버에는 상태 값만 보냅니다. 카메라 영상과 이미지는 저장하거나 전송하지 않습니다. 신원, 자세, 집중도, 부정행위는 판단하지 않습니다.

이 폴더(`edge/yolo`)는 모델 변환·평가·판정 원본·실험 도구를 담은 독립 uv 프로젝트입니다. 백엔드의 `pyproject.toml`과 `uv.lock`에는 영향을 주지 않습니다. LMS 시험 화면의 운영 코드는 `lms_frontend/src/features/learner/vision/`에 있습니다.

- 실험·검증 결과 전체: [EVALUATION.md](EVALUATION.md)
- 배포 요구사항(정적 파일, HTTPS, 캐시, 환경 변수): `lms_frontend/docs/VISION_DEPLOYMENT.md`

## 1. 시스템 구조

```text
응시자 PC 브라우저 (lms_frontend 시험 화면)
  카메라 640×480 ─(1초마다 1프레임, 메모리에서만 처리)─▶ 416×416 레터박스
    ─▶ YOLOX-Nano FP32 (onnxruntime-web WASM, 1스레드) ─▶ person 박스
    ─▶ E 공간 판정 (사용자별 E-Single 보정 기준) ─▶ 착석 / 이석 근거 / 판정 보류
    ─▶ E-2 시간 판정 (이석 1.5초 지속 시 확정)
    ─▶ 전송 상태 present / absent / camera_error
           │  POST /api/vision/events (상태 변경 즉시 + 10초마다 heartbeat)
           ▼
백엔드 (app/safety/vision)
  API: 수신 시각 기록 ─▶ 비전 작업자(5초 주기): 연결 끊김 30초 → 카메라 오류
       → 추론 장애 15초 → 자리 비움(absent 7초) → 응시 중
           │  GET /api/admin/vision/board
           ▼
관리자 비전 관제 화면 (5초마다 조회)
```

| 위치 | 역할 |
|---|---|
| `edge/yolo/browser/seat.js`, `seat_profile.js`, `seat_estate.js`, `seat_time_policy.js` | 판정 원본. Python 구현(`postprocess.py`, `seat_profile.py`, `seat_estate.py`, `seat_time_policy.py`)과 같은 입력에 같은 판정을 내는지 테스트합니다 |
| `lms_frontend/src/features/learner/vision/edge/` | 위 원본 4개의 수정 없는 복사본. `pnpm test:vision`이 sha256을 비교합니다 |
| `lms_frontend/src/features/learner/vision/monitor.js` | 운영 설정(`OPERATING`), 보정·판정 호출, 화면 상태 → 전송 상태 변환 |
| `lms_frontend/src/features/learner/vision/runtime.ts` | 카메라, 모델 로딩, 추론 루프, 재연결, 종료 시 해제 |
| `lms_backend/app/safety/vision/` | 이벤트 수신, 서버 상태 판정, 관제 API (백엔드 담당 코드) |

판정을 바꿀 때는 이 폴더의 원본을 고치고 Python·JS 일치 테스트를 통과시킨 뒤 프론트엔드에 다시 복사합니다.

## 2. 최종 운영 설정

| 항목 | 값 | 설정 위치 |
|---|---|---|
| 모델 | YOLOX-Nano FP32 `yolox_nano_fp32.onnx`, 3,713,684 bytes, SHA-256 `24870a955c3b245df22197af2efd95abbbd319aa0cf402f199bcfbd7f2792891` | `models/`(Git 제외), 프론트 `OPERATING.modelSha256` |
| 입력 | `images` float32 `[1, 3, 416, 416]`, BGR, 0~255, 정규화 없음, 레터박스 채움 114 | `config.json`, `preprocess.py` = `browser/seat.js` |
| 출력 | `output` float32 `[1, 3549, 85]` | |
| 사람 검출 | 점수 = objectness × person, 0.30 초과. person 박스만 NMS 0.45 | `config.json` (`status: final`), `postprocess.py` = `browser/seat.js` |
| 추론 엔진 | onnxruntime-web 1.31.1 WASM(SIMD), 1스레드, WebGPU·WebGL 미사용 | 프론트 `runtime.ts`, `package.json` |
| 추론 주기 · 카메라 | 1,000 ms · 640×480 요청 | `OPERATING.intervalMs`, `OPERATING.camera` |
| 초기 보정 | E-Single: 3초 대기 후 정상 착석 10프레임 | `OPERATING.calibration` |
| 공간 판정 | E (아래 4절) | `seat_estate.py` = `browser/seat_estate.js` |
| 시간 판정 | E-2: 이석 확정 1.5초, 착석 유지 2초, 이석 유지 5초, 프레임 간격 상한 1초 | `seat_time_policy.py` = `browser/seat_time_policy.js` |
| 추가 전처리 · 객체 추적 | 사용하지 않음 | 조명 보정(`adaptive*`)은 실험 페이지 전용 |

- `config.json`의 `seat.roi`·`min_overlap`·`method`는 고정 ROI 방식(A~D) 비교 실험용입니다. 운영 판정에는 쓰지 않습니다.
- E 보정 설정의 `conf: 0.3`(`E_DEFAULTS`)은 E 알고리즘 내부 값입니다. 검출 임계값과 값은 같지만 따로 관리합니다.

## 3. 주요 결정과 근거

근거 종류는 정지 사진 평가, 실제 웹캠 측정, 웹캠 로그 재분석, 합성·가상 입력으로 구분합니다. 자세한 수치와 재현 방법은 [EVALUATION.md](EVALUATION.md)에 있습니다.

| 결정 | 근거 종류 | 핵심 결과 |
|---|---|---|
| YOLOX-Nano | 설계 판단 | 사전학습 nano 모델, 3.7 MB, 소스 Apache-2.0. 브라우저 WASM 판정이 Python과 평가 사진 187장 모두 일치. 다른 nano 모델과 정확도를 직접 비교하지는 않았습니다 |
| FP32 (INT8 대신) | 정지 사진 187장, 브라우저·Python 측정 | 1차 INT8은 착석 32장을 놓쳤습니다(FP32 0장). 혼합 정밀도 INT8은 누락 4장까지 줄었지만 브라우저 WASM 추론이 FP32보다 느렸습니다(56.9 vs 42.3 ms). WASM 메모리 최대도 1차 INT8이 더 컸습니다(33.3 vs 27.8 MiB) |
| 추가 전처리 없음 | 정지 사진 | 조명 보정은 FP32 판정을 바꾸지 않았고, CLAHE 전체 적용은 고개 숙임 착석 2장을 놓치게 했습니다 |
| E 공간 판정 | 웹캠 로그 재분석, 정지 사진 | 의자에 기댄 착석을 고정 ROI 보정(C)·자세 범위 보정(D)은 31프레임 모두 놓쳤고 E는 모두 착석으로 판정했습니다. 평가 사진 빈 좌석 72장 중 보정 불가 12장을 뺀 60장에서 오탐 0장, 판정 보류 1장(보류를 `present`로 보내는 서버 전송 기준으로는 오탐 1장) |
| E-2 시간 판정 | 웹캠 로그 재분석, 합성 시퀀스 | 이석 확정 중앙값 1.5초(기존 3초 정책 3.0초), 착석 구간 오확정 0. 1초 연속 검출 실패에는 확정하지 않습니다 |
| confidence 0.30 | 정지 사진 187장, 로그 재분석 | 0.50으로 올려도 물건 오탐은 줄지 않고(0.30에서 이미 0장) 고개 숙임 착석만 2장 더 놓칩니다 |
| 1초 추론 주기 | 실제 웹캠 측정 | 1초 주기 로그 2개 약 10.4분(626프레임): 추론 평균/p95 48.1 / 53.8 ms, 오류 0회. 정상 착석 9분 31초 동안 이석 확정 0회 |

- 평가 사진 187장과 웹캠 로그는 판정 방식, 시간 정책, confidence를 고르는 데 반복해서 썼습니다. **독립적인 최종 평가 데이터가 아닙니다.**
- 실측 CPU 사용률과 추론 시간 비율은 다릅니다. 1초 주기 FP32의 브라우저 renderer CPU는 8.1%(코어 1개 = 100%, 헤드리스 Chrome, 사진 디코딩 포함)로 측정했습니다. 추론 시간 비율(48.4 ms ÷ 1,000 ms ≈ 4.8%)은 계산값입니다.
- 모든 측정은 Apple M1 Mac 1대 결과입니다.

## 4. 착석·이석 판정

### 초기 보정 (E-Single)

시험 시작 전 3초 대기 후 정상 착석 10프레임을 모아, 프레임마다 가장 큰 사람 박스의 중심 범위·면적·너비·높이·종횡비를 저장합니다. 숫자만 저장하며 이미지는 남기지 않습니다.

- 가장 큰 박스 면적의 30% 미만인 박스(배경 인물, 작은 오검출)는 무시합니다.
- 비슷한 크기의 사람이 둘 이상인 프레임이 20%를 넘거나, 사람 1명 프레임이 80% 미만이거나, 면적 변동계수 0.25·중심 표준편차 0.08을 넘으면 보정 실패입니다. 보정이 끝나야 시험을 시작할 수 있습니다.

### 공간 판정 (E)

점수 0.30 초과 박스마다 근거를 따로 판정합니다. 가장 큰 박스 하나로 결정하지 않습니다.

| 근거 | 조건 (정상 착석 보정값 대비) |
|---|---|
| 착석 | ① 자세 프로필 일치: 중심이 범위 ±0.12(가로)·±0.15(세로) 안, 면적 비 0.6~1.8 또는 너비·높이 비 0.75~1.35, 종횡비 비 1/1.4~1.4 (면적 비 0.8 이상이면 종횡비 면제) ② 좌석 안 큰 박스: 중심 x가 범위 ±0.12 안, 면적 비 0.5 이상 (좌석 안에서 일어선 경우 포함) ③ 비율 유지 축소: 중심 x 범위 안, 중심 y ±0.25, 종횡비 비 0.75~1.33, 면적 비 0.25 이상 (의자에 기댄 자세) |
| 이석 | 면적 비 0.25 미만(빈 좌석 물체, 멀리 있는 사람) / 좌석 근처인데 면적 비 0.6 미만이고 종횡비가 정상의 0.65배 미만(의자 뒤에 선 사람) / 모든 중심 범위 밖 |
| 근거 부족 | 위 어디에도 해당하지 않거나 화면 가장자리에 걸려 잘린 박스 |

- 프레임 판정: 착석 근거가 하나라도 있으면 present, 착석 근거 없이 근거 부족 박스가 있으면 uncertain, 그 밖(박스 없음 포함)은 absent입니다.
- 보정 전·보정 실패·해상도나 카메라 변경, 카메라·추론 오류는 unavailable로, 이석이 아닙니다.
- 카메라 위치 변경이 의심되면 재보정 경고를 표시하지만 판정은 바꾸지 않습니다.

### 시간 판정 (E-2)

| 프레임 판정 | 처리 |
|---|---|
| present | 즉시 착석 확정. 이석 근거 시간 초기화 |
| absent | 직전 프레임과의 간격(최대 1초)을 이석 근거 시간에 더합니다. 1.5초 이상이면 이석 확정, 그 전에는 '이석 확인 중' |
| uncertain | 이석 근거 시간을 더하거나 지우지 않습니다. 착석 확정 상태에서 2초, 이석 확정 상태에서 5초를 넘으면 '판정 보류'로 표시합니다. 판정 보류가 5초를 넘으면 쌓인 이석 근거를 버립니다. 판정 보류만으로는 이석을 확정하지 않습니다 |
| unavailable, 탭 비활성 | 시간을 멈춥니다(쌓인 근거 유지). 재개 후 첫 간격은 세지 않습니다 |

### 서버 전송 상태

| 화면 상태 | 전송 상태 |
|---|---|
| E-2로 확정된 이석 | `absent` |
| 카메라 연결 실패·끊김 | `camera_error` |
| 착석, 이석 확인 중, 판정 보류, 판정 일시 중지(탭 비활성, 추론 오류, 보정 중) | `present` (이석이 확정되지 않았다는 뜻) |

## 5. LMS 연동

1. **카메라 사용 동의**: 시험 대기 화면에서 목적·처리 위치·전송 항목을 안내하고 동의를 받습니다. 동의 전에는 카메라를 열지 않습니다.
2. **시험 시작 전 준비**: 카메라 연결 → 모델 로딩 → 첫 추론 → E-Single 보정이 모두 끝나야 시험을 시작할 수 있습니다. 카메라 없이 시작하면 서버가 412 `CAMERA_REQUIRED`로 거부합니다.
3. **브라우저 로컬 추론**: 1초마다 프레임 1장을 추론합니다. 프레임은 메모리에서만 쓰고 저장하지 않습니다. 미리보기를 접어도 추론은 계속됩니다.
4. **전송**: 전송 상태가 바뀌면 즉시 `state_change`를, 그 밖에는 10초마다 `heartbeat`를 시험 화면(`exam_ui`)과 추론(`inference`) 출처별로 보냅니다.
5. **장애 처리**: 카메라가 끊기면 `camera_error`를 보내고 자동 재연결합니다. 재연결 뒤에는 첫 추론이 성공할 때까지 이전 전송 상태를 유지하고, 첫 추론 시각과 함께 상태를 보냅니다. 같은 상태에서 추론이 5초 넘게 끊겼다가 다시 성공하면 최신 추론 시각을 담은 heartbeat를 바로 보냅니다. 탭이 보이지 않으면 추론을 멈추고 `lastInferenceAt`을 갱신하지 않아, 서버가 15초 뒤 추론 장애로 표시합니다. 다시 연결 시도는 자동·수동을 합쳐 한 번에 하나만 실행하고, 시도 중·자동 재연결 횟수·마지막 실패 시각과 이유를 화면에 표시합니다. 브라우저 카메라 권한이 차단되면 자동 재시도를 멈추고 주소창에서 권한을 허용하도록 안내하며, 권한이 허용으로 바뀌면 바로 다시 연결합니다(Permissions API를 지원하는 브라우저). 새로고침하면 진행 중인 시험 세션을 복원하고 카메라를 다시 연결한 뒤 좌석 위치를 다시 보정합니다.
6. **시험 화면 제한**: 카메라 오류, 자리 확인 준비 중(세션 복원 포함), 보정 실패, 모델 오류, 연속 추론 오류일 때는 문항 본문·보기·이동·제출을 렌더링하지 않고 AI 튜터 조작을 막습니다. 카메라 재연결과 첫 정상 추론(필요하면 재보정)이 끝나면 풀립니다. 같은 화면에서 카메라만 다시 연결하면 선택한 답안과 문항 위치가 유지되지만, 새로고침·재로그인으로 세션을 복원하면 같은 세션으로 이어질 뿐 답안과 문항 위치는 복원되지 않으며 제한 화면도 그렇게 안내합니다. 다시 연결 버튼은 제한 화면에 하나만 둡니다. 시험 시간은 멈추지 않습니다. 이석·판정 보류에서는 제한하지 않습니다. 프론트엔드 화면 제어이며 서버의 답안 API를 막지는 않습니다.
7. **서버 판정**: 비전 작업자가 5초마다 연결 끊김 30초 → 카메라 오류 → 추론 장애 15초 → 자리 비움(absent 7초) → 응시 중 순서로 판정해 저장합니다. 판정 순서와 시간 기준은 팀 API 명세를 따르는 백엔드 소유입니다.
8. **관리자 비전 관제**: 관리자 화면이 5초마다 저장된 상태를 조회합니다. 강사와 수강생은 접근할 수 없습니다(403). 같은 과목에서 자리 비움이 2명 이상이면 알람 플래그를 표시합니다. 외부 알림(n8n·Slack)은 연동되어 있지 않습니다.
9. **시험 종료**: 제출하거나 화면을 떠나면 카메라 track, 추론 루프, 타이머, 이벤트 리스너, 전송을 모두 해제합니다. 서버는 세션을 닫고 관제 목록에서 뺍니다.

관리자 화면 반영 지연은 백엔드 `1ed9aec`(자리 비움 7초) 기준입니다. 서버 판정 코드에 가상 입력을 넣은 시뮬레이션(3,000회)에서 이석 후 자리 비움 표시까지 9.5~19.6초(평균 14.7초), 복귀 후 응시 중 표시까지 0.4~10.8초였습니다. 가상 상태 입력을 쓴 로컬 통합 테스트에서는 25초 이석 3회가 16.8~17.5초, 복귀가 6.9~7.6초 뒤 관리자 화면에 반영됐습니다. 같은 실행에서 1~10초 부재는 자리 비움으로 표시되지 않았지만, 시뮬레이션에서는 10초 부재의 20.2%가 표시됩니다. 단계별 시간은 [EVALUATION.md](EVALUATION.md) 9절에 있습니다.

## 6. 개인정보 보호

- 카메라 영상과 사진은 응시자 PC 브라우저 메모리에서만 처리합니다. 서버에 저장하거나 전송하지 않습니다.
- 서버로 보내는 값: 시험 세션 ID, 출처, 메시지 종류, 상태, 상태 시작 시각, 모델 버전, FPS, 마지막 추론 시각, 전송 시각, 착석 근거 점수.
- 얼굴 인식, 신원 확인, 자세·집중도 평가, 부정행위 판정 기능이 없습니다. 자리 확인 결과를 자동 감점이나 실격에 쓰지 않습니다.
- 평가용 사진은 촬영된 팀원 전원의 사용 동의를 받았고 Git에 올리지 않습니다. 실험 페이지의 테스트 로그는 사용자가 허용할 때만 숫자·상태·박스 좌표 비율을 기록하며, 사진·영상·이미지 텐서·얼굴 특징은 기록하지 않습니다.

## 7. 한계와 미검증 범위

- 사진이나 모니터 화면 속 사람과 실제 사람을 구분하지 못합니다. 브라우저 상태 위조도 막지 못합니다.
- 의자·옷·가방·인형을 사람으로 잘못 검출할 수 있습니다. E 판정이 작은 박스를 거르지만, 정상 착석과 비슷한 크기의 오검출은 착석으로 볼 수 있습니다.
- 카메라 가림을 따로 감지하지 않습니다. 실제 LMS 화면 수동 테스트에서 손으로 카메라를 가렸을 때 '응시 중'이 유지된 사례가 있었고, 진단 로그가 없어 원인은 확인하지 못했습니다.
- 같은 수동 테스트에서 빈 의자를 착석으로 본 사례가 있었으나 진단 로그가 없어 원인을 확인하지 못했습니다.
- 판정 보류는 `present`로 전송합니다. 판정 보류가 길게 이어지면 관제에는 응시 중으로 보입니다.
- 카메라가 멀어진 것과 사용자가 좌석 뒤로 간 것은 박스로 구분하지 못합니다. 카메라가 가까운 설치에서는 위치 변경 경고가 생기지 않을 수 있습니다.
- 연결 끊김은 서버 판정 주기(5초)와 화면 조회 주기(5초)가 겹쳐 35초를 넘을 수 있습니다(로컬 측정 35.6초·38.7초).
- 시험 시간이 끝나도 자동 제출되지 않습니다(서버의 시간 만료 처리 없음). 카메라 오류 중 시간이 끝나면 타이머는 00:00으로 표시되고 화면 제한은 유지됩니다.
- 새로고침이나 재로그인으로 시험을 복원하면 같은 시험 세션이 이어지지만, 화면에서 고른 답안과 문항 위치는 저장되지 않아 남지 않습니다. 답안·문항 위치 저장과 복원은 시험 기능 범위이며, 제한 화면의 안내 문구는 현재 동작에 맞춰 작성했습니다.
- 카메라 권한이 차단된 상태에서는 브라우저가 권한 요청 창을 다시 띄우지 않습니다. 응시자가 주소창에서 권한을 허용해야 합니다.
- 평가 사진의 빈 좌석은 72장으로 지침의 100장 기준보다 28장 적습니다.
- 측정 환경은 Apple M1 Mac 1대입니다. 저사양 PC, Windows, Arm 보드는 검증하지 않았습니다. 시험 시간(20분) 이상 연속 실행은 측정하지 않았습니다. 가장 긴 실제 웹캠 연속 실행은 10분 7초이고, 로그가 남은 실제 웹캠 테스트 25개의 합산 시간은 약 33.8분입니다.
- 실제 LMS 화면에서 사람이 착석·이석·복귀·빈 의자·카메라 가림을 수동으로 확인했지만 측정 로그가 없어 반영 시간이나 정확도 수치는 없습니다. 수치가 있는 LMS 연동 결과는 가상 카메라·가상 상태 입력을 쓴 자동화 통합 테스트 결과입니다. 카메라 장애·시험 화면 제한·다시 연결은 실제 웹캠으로 수동 확인했고(EVALUATION 9.6·9.8), 제출 후 카메라 표시등이 꺼지는지는 확인하지 않았습니다.
- 비전 상태·이벤트 보존 기간과 삭제 정책은 정해지지 않았습니다.

## 8. 폴더 구성

| 파일 | 역할 |
|---|---|
| `preprocess.py` | 공식 YOLOX와 같은 레터박스 변환, 원본 좌표 복원 |
| `postprocess.py` | 출력 decode, person 점수 계산, NMS |
| `seat_profile.py`, `seat_estate.py`, `seat_time_policy.py` | **운영 판정 원본** (E-Single 보정, E 공간 판정, E-2 시간 판정). `browser/`의 같은 이름 JS와 짝 |
| `settings.py`, `config.json` | 입력 해상도, 임계값, 실험용 ROI 설정과 검증 |
| `detector.py` | ONNX Runtime CPU 세션 실행과 오류 구분 |
| `export_fp32.py`, `verify_onnx.py` | 공식 가중치 → FP32 ONNX 변환, 구조 검사, PyTorch·공식 데모 출력 비교 |
| `calibration.py`, `quantize_int8.py`, `quant_diagnose.py`, `quant_compare.py` | INT8 정적 양자화, 원인 진단, 후보 비교 |
| `dataset.py`, `dataset_manifest.example.csv`, `build_dataset.py` | 매니페스트 형식·검사, 보정·평가 split 구성 |
| `photo_audit.py`, `photo_augment.py`, `photo_review/`, `serve_photo_review.py` | 사진 검수, 조명 증강, 검수용 로컬 페이지(127.0.0.1:8766) |
| `evaluate.py`, `failure_analysis.py`, `inspect_image.py` | 정지 사진 평가, 실패 원인 분류, 사진별 판정 확인 |
| `benchmark.py`, `runinfo.py`, `memory_compare.py`, `browser/memory_bench.mjs` | 처리 시간·메모리·CPU 측정 |
| `seat.py`, `stabilizer.py`, `seat_rules.py`, `seat_calibration.py`, `seat_experiment.py`, `seat_recompare.py` | 고정 ROI(A)·면적 조건(B)·초기 보정(C)·다수결 안정화 실험 |
| `seat_step7.py`, `seat_step8.py`, `seat_step9.py`, `step6_log_review.py` | D·E 방식과 시간 정책의 사진·웹캠 로그 재분석 |
| `adaptive_preprocess.py`, `preprocess_compare.py` | 조명 분석·적응형 전처리 실험 |
| `confidence_compare.py`, `confidence_compare_logs.py` | confidence 후보 0.3~0.7의 사진·로그 비교 |
| `browser/`, `serve_browser.py`, `browser_reference.py` | ONNX Runtime Web 검증 페이지(웹캠, 판정 방식 비교, 테스트 로그), 브라우저 평가 페이지, Python 기준값 생성 |
| `tests/` | 합성 데이터 단위 테스트, Python·JS 판정 일치 테스트, 실제 모델 추론 확인 |

Git에 올리지 않는 것: 가중치, ONNX, 사진, 영상, `test_photos/`, `data/`의 실제 매니페스트와 사진, `runs/`, 가상환경, `third_party/YOLOX`, `browser/node_modules`.

## 9. 환경과 라이선스

- 확인한 환경: Apple M1(8코어, arm64), macOS 27.0.1, Python 3.12.16, uv 0.13.17, Chrome 156·159
- Python 패키지(`uv.lock`): torch 2.16.0, torchvision 0.29.2, onnx 1.23.2, onnxruntime 1.32.0, numpy 2.5.5, opencv-python-headless 4.14.0.94, psutil 7.2.2
  - 의존성 그룹: 기본(numpy, onnxruntime, opencv), `export`(torch, torchvision, onnx), `bench`(psutil), `dev`(pytest)
  - Linux·Windows는 PyTorch CPU 전용 인덱스를 써서 `uv.lock`에 CUDA 패키지가 없습니다. Linux 설치는 확인하지 않았습니다.
- 브라우저 패키지(`browser/pnpm-lock.yaml`, 프론트 `package.json`): onnxruntime-web 1.31.1
- 라이선스
  - YOLOX 소스(태그 0.3.0)는 Apache-2.0입니다. 변환·비교에만 쓰고 이 저장소에 복사하지 않습니다. 이 폴더의 코드는 공식 동작에 맞춰 새로 작성했습니다.
  - YOLOX-Nano 가중치는 같은 저장소의 공식 릴리스로 배포되지만 가중치 라이선스가 따로 적혀 있지 않습니다. 저장소 라이선스 적용 여부는 확인이 필요합니다.

## 10. 실행 방법

모든 명령은 `edge/yolo`에서 실행합니다.

### 설치와 FP32 변환

```bash
uv sync --locked
git clone https://github.com/Megvii-BaseDetection/YOLOX.git third_party/YOLOX
git -C third_party/YOLOX checkout 419778480ab6ec0590e5d3831b3afb3b46ab2aa3
gh release download 0.1.1rc0 -R Megvii-BaseDetection/YOLOX -p yolox_nano.pth -D models
shasum -a 256 models/yolox_nano.pth   # cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b
uv run python export_fp32.py
uv run python verify_onnx.py --image third_party/YOLOX/assets/dog.jpg
```

| 항목 | 값 |
|---|---|
| 원본 | `yolox_nano.pth` 7,694,953 bytes, SHA-256 `cd28f55f…01feff7b` |
| FP32 | `yolox_nano_fp32.onnx` 3,713,684 bytes, SHA-256 `24870a95…2792891` |
| opset / IR | 13 / 7 |

- 변환 순서는 공식 `tools/export_onnx.py`와 같습니다. 공식 스크립트의 `torch.onnx._export`가 torch 2.16에 없어 `torch.onnx.export(dynamo=False)`를 씁니다. opset 13은 INT8 채널별 양자화 비교를 위해 골랐고, onnxsim 단계는 생략했습니다.

### 테스트

```bash
uv run pytest -q          # 262개. Node.js가 있으면 Python·JS 판정 일치 테스트 포함
```

프론트엔드 복사본 확인은 `lms_frontend`에서 `pnpm test:vision`으로 합니다.

### 검증 페이지

```bash
(cd browser && pnpm install --frozen-lockfile)
uv run python serve_browser.py   # http://127.0.0.1:8765/browser/index.html?interval=1000
```

- 127.0.0.1에서만 제공하며 페이지·모델·설정 외 경로는 막습니다. 카메라 없이 확인하려면 `?source=synthetic`을 붙입니다.
- 웹캠 판정, 판정 방식(A~E) 동시 비교, 시간 정책 후보 비교, 테스트 로그 내보내기를 제공합니다. 운영 LMS 경로와는 별개입니다. 자세한 내용은 [EVALUATION.md 부록](EVALUATION.md#부록-a-검증-페이지와-테스트-로그)에 있습니다.
- `browser/evaluate.html`은 매니페스트와 사진 폴더를 골라 브라우저 안에서 평가합니다. 사진은 서버로 보내지 않습니다.

### 평가와 측정

```bash
uv run python inspect_image.py <사진...> --annotate runs/inspect      # 사진별 박스·판정 확인
uv run python dataset.py test_photos/manifest.csv --first-pass          # 매니페스트 검사
uv run python evaluate.py --manifest test_photos/manifest.csv --first-pass --model models/yolox_nano_fp32.onnx
uv run python memory_compare.py --manifest test_photos/manifest.csv --runs 3
uv run python confidence_compare.py . runs/confidence_photos.json
uv run python confidence_compare_logs.py . runs/confidence_logs.json <웹캠 로그 폴더>
```

실험별 재현 명령은 EVALUATION.md의 각 절에 있습니다. 결과 JSON은 `runs/`에 저장되며 Git에 올리지 않습니다.
