"""실시간 착석 판정 안정화 (최근 N프레임 다수결). browser/stabilizer.js와 같은 규칙이다.

- 입력은 프레임별 판정(present/absent)만 받는다. 추론 오류, 카메라 종료, 권한 거부는 판정이 아니므로
  넣지 않고 그대로 보고한다. 이런 일이 생기거나 카메라 재연결, 모델·설정 변경이 있으면 reset()으로 기록을 비운다.
- 기록이 비어 있으면 첫 프레임 판정을 그대로 쓴다.
- 안정 상태는 최근 window개 판정 중 다른 상태가 window의 과반(window // 2 + 1개) 이상일 때만 바뀐다.
  window=1이면 안정화 없음과 같다.
- 상태가 실제로 바뀐 뒤 안정 판정이 따라 바뀌기까지 추가 지연은 최대 (window // 2) × 추론 주기다.
  서버의 자리 비움 10초 기준은 이 지연이 더해진 뒤부터 세므로, 지연이 짧도록 window를 작게 둔다.
- 정식 이미지 평가(evaluate.py, browser/evaluate.html)는 안정화 없이 프레임별 판정으로 비교한다.
"""

from __future__ import annotations

from collections import deque

STATES = ("present", "absent")


def max_added_delay_ms(window: int, interval_ms: float) -> float:
    """상태 변화 후 안정 판정이 따라오기까지 더해지는 최대 지연."""
    _check_window(window)
    return (window // 2) * interval_ms


def _check_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1 or window % 2 == 0:
        raise ValueError("window는 1 이상의 홀수여야 합니다.")


class SeatStabilizer:
    def __init__(self, window: int = 3) -> None:
        _check_window(window)
        self.window = window
        self._history: deque[str] = deque(maxlen=window)
        self.state: str | None = None

    def reset(self) -> None:
        self._history.clear()
        self.state = None

    @property
    def history(self) -> tuple[str, ...]:
        return tuple(self._history)

    def update(self, frame_state: str) -> str:
        if frame_state not in STATES:
            raise ValueError(f"프레임 판정은 present 또는 absent여야 합니다: {frame_state}")
        self._history.append(frame_state)
        if self.state is None:
            self.state = frame_state
        elif frame_state != self.state and self._history.count(frame_state) > self.window // 2:
            self.state = frame_state
        return self.state
