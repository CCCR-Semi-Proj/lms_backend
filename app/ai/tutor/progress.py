"""progress 작업: 학습자 본인의 진도를 조회해 안내 문구를 만든다. 문구는 모델이 쓰지 않는다.

진도 보기 화면과 같은 계산(app.backend.learning.progress)을 쓴다. 학습 이력 MCP를 부르지 않는 것은, 튜터 요청이
시험 시작과 겹치지 않도록 사용자 행을 잠그고 있는데 MCP 도구도 같은 행을 잠가 서로 기다리게 되기 때문이다.
"""

from app.backend.learning.progress import WEAK_ACCURACY
from app.backend.learning.schemas import ProgressReport
from app.safety.harness.context import Feature
from app.safety.harness.hooks import ToolPolicy

# hooks_factory가 tool_policies에 이 정책을 넣고 TutorDeps.progress를 주어야 조회한다. 시험 중에는 조회하지 않는다.
PROGRESS_POLICY = ToolPolicy(
    "learning_progress",
    features={Feature.TUTOR},
    allowed_args={"course_id"},
    course_arg="course_id",
)

_MAX_WEAK_UNITS = 5


def progress_message(report: ProgressReport) -> str:
    lines = [
        f"전체 진도는 {report.overallProgress:.0%}입니다"
        f"(단원 {report.totalUnits}개 중 {report.completedUnits}개 완료)."
    ]
    if report.quizAccuracy is None:
        lines.append("아직 채점된 단원 문제가 없어 약점 단원은 알 수 없습니다.")
    else:
        lines.append(f"단원 문제 정답률은 {report.quizAccuracy:.0%}입니다.")
        weak = sorted((u for u in report.units if u.unitId in report.weakUnitIds), key=lambda u: u.quizAccuracy)
        if not weak:
            lines.append(f"정답률이 {WEAK_ACCURACY:.0%} 미만인 약점 단원은 없습니다.")
        else:
            names = ", ".join(f"「{u.title}」 {u.quizAccuracy:.0%}" for u in weak[:_MAX_WEAK_UNITS])
            rest = f" 외 {len(weak) - _MAX_WEAK_UNITS}개" if len(weak) > _MAX_WEAK_UNITS else ""
            lines.append(f"약점 단원(정답률 {WEAK_ACCURACY:.0%} 미만)은 {names}{rest}입니다.")
    lines.append("단원별 내용은 '진도 보기' 화면에서 확인할 수 있습니다.")
    return "\n".join(lines)
