"""튜터 LangGraph.

    START → check_input → plan → retrieve → rerank → retrieve_aws → generate or not_found → check_output → END
                              └→ guide ───────────────────────────────────────────────────↗

plan은 발화를 작업으로 정리한다. 검색할 것이 없으면 guide로 간다. plan과 rerank는 보조 모델이 설정돼 있을 때만 동작하고, 없으면 아무것도 하지 않고 지나간다(단계 수도 늘지 않는다).

차단(HarnessBlocked)과 모델 오류(TutorModelError)는 노드에서 예외로 올라가고 service.run_tutor가 처리한다.
"""

from functools import wraps

from langgraph.graph import END, START, StateGraph

from app.ai.tutor.models import TutorDeps
from app.ai.tutor.nodes import TutorNodes
from app.ai.tutor.state import TutorState
from app.safety.harness.context import HarnessContext
from app.safety.harness.hooks import HarnessHooks
from app.tracing import span


def _traced(node):
    @wraps(node)
    def run(state: TutorState) -> dict:
        with span(f"tutor.{node.__name__}"):
            return node(state)

    return run


def build_graph(deps: TutorDeps, hooks: HarnessHooks, ctx: HarnessContext):
    """요청 하나를 처리할 그래프. hooks는 그 요청의 것이므로 요청마다 새로 만든다."""
    nodes = TutorNodes(deps, hooks, ctx)
    graph = StateGraph(TutorState)
    graph.add_node("check_input", _traced(nodes.check_input))
    graph.add_node("plan", _traced(nodes.plan))
    graph.add_node("guide", _traced(nodes.guide))
    graph.add_node("retrieve", _traced(nodes.retrieve))
    graph.add_node("rerank", _traced(nodes.rerank))
    graph.add_node("retrieve_aws", _traced(nodes.retrieve_aws))
    graph.add_node("generate", _traced(nodes.generate))
    graph.add_node("not_found", _traced(nodes.not_found))
    graph.add_node("check_output", _traced(nodes.check_output))

    graph.add_edge(START, "check_input")
    graph.add_edge("check_input", "plan")
    graph.add_conditional_edges("plan", nodes.route_after_plan, {"guide": "guide", "retrieve": "retrieve"})
    graph.add_edge("guide", "check_output")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "retrieve_aws")
    graph.add_conditional_edges("retrieve_aws", nodes.route_after_retrieve, {"generate": "generate", "not_found": "not_found"})
    graph.add_edge("generate", "check_output")
    graph.add_edge("not_found", "check_output")
    graph.add_edge("check_output", END)
    return graph.compile()
