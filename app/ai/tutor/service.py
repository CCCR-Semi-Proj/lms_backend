"""튜터 진입점. API 라우터는 이 함수만 부르면 된다(HTTP·DB 없이도 호출할 수 있다)."""

from app.ai.tutor.graph import build_graph
from app.ai.tutor.models import BlockInfo, Citation, TutorDeps, TutorRequest, TutorResult, Usage
from app.safety.harness.hooks import HarnessBlocked, HarnessHooks


def _usage(hooks: HarnessHooks, model: str | None = None) -> Usage:
    limits = hooks.limits
    return Usage(limits.input_tokens, limits.output_tokens, limits.llm_calls, model)


def run_tutor(request: TutorRequest, deps: TutorDeps) -> TutorResult:
    """질문 하나를 처리해 answered / not_found / blocked 중 하나를 돌려준다.

    하네스가 차단하면 blocked 결과를 돌려준다. 모델 호출 실패는 TutorModelError로 올린다.
    """
    hooks = deps.hooks_factory(request.ctx)
    graph = build_graph(deps, hooks, request.ctx)
    try:
        final = graph.invoke({"message": request.message})
    except HarnessBlocked as exc:
        block = exc.block
        return TutorResult(
            status="blocked",
            answer=None,
            safe_message=hooks.safe_message,
            usage=_usage(hooks),
            block=BlockInfo(source=block.source, reason=block.reason, rule_id=block.rule_id),
            event=hooks.event,
        )
    return TutorResult(
        status=final["status"],
        answer=final["answer"],
        citations=tuple(Citation(**c) for c in final["citations"]),
        references=tuple(Citation(**c) for c in final.get("references", [])),
        safe_message=final["safe_message"],
        usage=_usage(hooks, final.get("model")),
    )
