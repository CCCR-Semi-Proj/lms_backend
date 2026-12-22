"""테스트용 합성 모델 출력과 가짜 ONNX 세션."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from postprocess import NUM_OUTPUTS, PERSON_CLASS_ID, num_anchors

INPUT_SIZE = (416, 416)
STRIDE8_GRID = 416 // 8  # 52


def empty_raw(input_size=INPUT_SIZE) -> np.ndarray:
    """모든 점수가 0이고 박스 크기가 stride인 (1, N, 85) 출력."""
    return np.zeros((1, num_anchors(input_size), NUM_OUTPUTS), dtype=np.float32)


def put_box(
    raw: np.ndarray,
    *,
    cx: float,
    cy: float,
    w: float,
    h: float,
    obj: float,
    cls_scores: dict[int, float] | None = None,
) -> int:
    """입력 좌표(416 기준) 중심 (cx, cy)에 가장 가까운 stride 8 앵커에 박스를 넣는다."""
    stride = 8
    gx, gy = int(cx // stride), int(cy // stride)
    idx = gy * STRIDE8_GRID + gx
    raw[0, idx, 0] = cx / stride - gx
    raw[0, idx, 1] = cy / stride - gy
    raw[0, idx, 2] = np.log(w / stride)
    raw[0, idx, 3] = np.log(h / stride)
    raw[0, idx, 4] = obj
    for cls, score in (cls_scores or {PERSON_CLASS_ID: 1.0}).items():
        raw[0, idx, 5 + cls] = score
    return idx


@dataclass
class FakeArg:
    name: str
    shape: list


class FakeSession:
    """onnxruntime.InferenceSession을 흉내 낸다."""

    def __init__(self, raw: np.ndarray | None = None, *, error: Exception | None = None,
                 in_shape=None, out_shape=None) -> None:
        self.raw = empty_raw() if raw is None else raw
        self.error = error
        self.in_shape = in_shape or [1, 3, *INPUT_SIZE]
        self.out_shape = out_shape or [1, num_anchors(INPUT_SIZE), NUM_OUTPUTS]
        self.calls: list[dict] = []

    def get_inputs(self):
        return [FakeArg("images", self.in_shape)]

    def get_outputs(self):
        return [FakeArg("output", self.out_shape)]

    def run(self, output_names, feeds):
        self.calls.append(feeds)
        if self.error is not None:
            raise self.error
        return [self.raw]
