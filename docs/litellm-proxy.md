# LiteLLM 프록시 경유

`LMS_LITELLM_URL`을 주면 채팅 모델 호출(튜터, 계획, 재정렬, 검사기, 재평가, 오탐 판정)이 프록시를 거친다. 비우면
지금처럼 라이브러리가 공급자를 직접 부른다. 임베딩은 항상 직접 부른다(H-2).

| 환경 변수 | 값 |
|---|---|
| `LMS_LITELLM_URL` | 예: `http://litellm.lms:4000` |
| `LMS_LITELLM_API_KEY` | 프록시 키(master key 또는 가상 키). 비밀값 `lms/litellm`에서 주입한다 |

## 프록시 설정

`model_name`은 관리자 화면에서 고르는 모델 ID(DB `llm_models`)와 **글자까지 같아야** 한다. 다르면 호출이 실패해
튜터가 503을 돌려준다.

```yaml
model_list:
  - model_name: bedrock/<모델 ID>
    litellm_params:
      model: bedrock/<모델 ID>
      aws_region_name: ap-northeast-2
  - model_name: gpt-5.4-mini
    litellm_params:
      model: openai/gpt-5.4-mini
      api_key: os.environ/OPENAI_API_KEY
litellm_settings:
  drop_params: true
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

## 인프라에서 할 일

1. LiteLLM 이미지와 위 설정을 만들고 `litellm.enabled: true`로 켠다. Bedrock 권한은 IRSA `litellm` 역할을 쓴다.
2. 모델을 부르는 `api`와 `review-worker`에 `LMS_LITELLM_URL`, `LMS_LITELLM_API_KEY`를 주입한다.
3. 프록시가 응답하는지 확인한 뒤에 주소를 넣는다. 먼저 넣으면 AI 기능이 모두 실패한다.
4. 임베딩 때문에 `api`와 `content-worker`의 임베딩 키·권한은 남긴다.
