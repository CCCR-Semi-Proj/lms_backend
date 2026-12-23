"""튜터 LangGraph.

    START → check_input → plan → execute → compose → check_output → END

plan은 발화를 작업(교재 검색, 안내)으로 정리한다. execute는 작업을 실행해 작업별 근거를 만들고, compose가 결과를 모아
답 하나를 쓴다. 교재 질문과 안내할 요청이 섞여 있어도 한 길로 처리한다. 작업 종류를 늘릴 때는 그래프가 아니라
execute와 compose에 처리를 더한다. 보조 모델이 설정돼 있지 않으면 계획과 재정렬은 건너뛴다(단계 수도 늘지 않는다).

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
    order = [nodes.check_input, nodes.plan, nodes.execute, nodes.compose, nodes.check_output]
    for node in order:
        graph.add_node(node.__name__, _traced(node))
    for start, end in zip([START, *(n.__name__ for n in order)], [*(n.__name__ for n in order), END], strict=True):
        graph.add_edge(start, end)
    return graph.compile()
