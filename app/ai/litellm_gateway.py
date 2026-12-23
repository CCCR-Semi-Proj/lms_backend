"""채팅 모델을 LiteLLM 프록시 컨테이너를 거쳐 부를지 정한다.

LMS_LITELLM_URL이 있으면 프록시에 모델 ID를 그대로 보낸다(프록시의 model_name이 DB의 모델 ID와 같아야 한다).
없으면 지금처럼 라이브러리가 공급자를 직접 부른다. 사용량·비용 기록에는 어느 쪽이든 모델 ID가 남는다.
임베딩은 관문 대상이 아니라 직접 부른다(H-2).
"""

import os


def model_route(model: str) -> dict[str, str]:
    """litellm.completion에 넘길 model, api_base, api_key."""
    url = os.environ.get("LMS_LITELLM_URL", "").strip()
    if not url:
        return {"model": model}
    # 키를 검사하지 않는 프록시에도 SDK는 값을 요구한다
    key = os.environ.get("LMS_LITELLM_API_KEY", "").strip() or "no-key"
    return {
        "model": f"litellm_proxy/{model}", "api_base": url, "api_key": key,
        # 직접 부를 때는 SDK가 모델이 받지 않는 인자(추론 모델의 temperature 등)를 빼지만, 프록시로는 그대로 간다
        "extra_body": {"drop_params": True},
    }
