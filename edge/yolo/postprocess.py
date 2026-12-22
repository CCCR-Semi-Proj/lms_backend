"""YOLOX ONNX 출력(decode_in_inference=False)을 person 검출 결과로 바꾼다.

출력 (1, N, 85)의 열 구성은 공식 YOLOXHead 기준이다.
  [cx, cy, log_w, log_h](격자 기준, decode 전) + objectness(sigmoid 적용) + 80개 클래스(sigmoid 적용)

decode는 공식 `demo_postprocess`, NMS는 공식 `nms`(numpy, 좌표 +1 면적)와 같은 식을 쓴다.
점수는 공식 데모와 같이 objectness × person 클래스 점수다.

공식 데모의 기본 NMS는 클래스 구분 없이(class-agnostic) 가장 높은 클래스만 남긴다.
여기서는 person 점수만 따로 보고 person끼리만 NMS 한다(공식 class-aware 방식의 person 부분과 같음).
의자나 책상 박스가 사람 박스를 지우거나, 다른 클래스 점수가 조금 높다는 이유로 사람을 놓치지 않게 하기 위해서다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from preprocess import Letterbox, clip_boxes, restore_boxes, validate_input_size

STRIDES = (8, 16, 32)
NUM_CLASSES = 80
PERSON_CLASS_ID = 0  # COCO 클래스 0번 = person
NUM_OUTPUTS = 5 + NUM_CLASSES


class OutputError(ValueError):
    """모델 출력이 예상한 구조나 값이 아님."""


@dataclass(frozen=True)
class Detection:
    """원본 이미지 좌표의 person 검출 결과."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@lru_cache(maxsize=8)
def _grids(input_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = input_size
    grids, strides = [], []
    for stride in STRIDES:
        xv, yv = np.meshgrid(np.arange(w // stride), np.arange(h // stride))
        grid = np.stack((xv, yv), 2).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), stride))
    return (
        np.concatenate(grids).astype(np.float32),
        np.concatenate(strides).astype(np.float32),
    )


def num_anchors(input_size: tuple[int, int]) -> int:
    return int(_grids(validate_input_size(input_size))[0].shape[0])


def validate_output(raw: object, input_size: tuple[int, int]) -> np.ndarray:
    """(1, N, 85) 또는 (N, 85) 출력을 검사해 (N, 85) float32로 돌려준다."""
    if not isinstance(raw, np.ndarray):
        raise OutputError("모델 출력이 numpy 배열이 아닙니다.")
    out = raw
    if out.ndim == 3:
        if out.shape[0] != 1:
            raise OutputError(f"배치 크기 1만 지원합니다: {out.shape}")
        out = out[0]
    expected = (num_anchors(input_size), NUM_OUTPUTS)
    if out.ndim != 2 or out.shape != expected:
        raise OutputError(f"출력 shape이 {expected}가 아닙니다: {raw.shape}")
    out = out.astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise OutputError("출력에 NaN 또는 무한대가 있습니다.")
    return out


def decode(raw: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    """격자 기준 예측을 입력 이미지 픽셀 기준 (cx, cy, w, h)로 바꾼 복사본을 돌려준다."""
    size = validate_input_size(input_size)
    out = validate_output(raw, size).copy()
    grids, strides = _grids(size)
    out[:, :2] = (out[:, :2] + grids) * strides
    out[:, 2:4] = np.exp(out[:, 2:4]) * strides
    return out


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return xyxy


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """단일 클래스 NMS. 공식 YOLOX `nms`와 같은 식(좌표 +1 면적)을 쓴다."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort(kind="stable")[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_threshold]
    return keep


def person_detections(
    raw: np.ndarray,
    letterbox: Letterbox,
    *,
    score_threshold: float,
    nms_threshold: float,
) -> list[Detection]:
    """모델 출력에서 person 검출만 골라 원본 좌표로 돌려준다. 점수 높은 순."""
    if not 0.0 <= score_threshold < 1.0:
        raise ValueError("score_threshold는 0 이상 1 미만이어야 합니다.")
    if not 0.0 < nms_threshold <= 1.0:
        raise ValueError("nms_threshold는 0 초과 1 이하여야 합니다.")
    input_size = (letterbox.input_h, letterbox.input_w)
    pred = decode(raw, input_size)
    scores = pred[:, 4] * pred[:, 5 + PERSON_CLASS_ID]
    mask = scores > score_threshold
    if not mask.any():
        return []
    # 공식 데모처럼 원본 좌표로 되돌린 뒤 NMS 한다. NMS 면적 식의 +1 때문에 좌표 크기에 따라 결과가 달라진다.
    boxes = restore_boxes(cxcywh_to_xyxy(pred[mask, :4]), letterbox, clip=False)
    kept_scores = scores[mask]
    keep = nms(boxes, kept_scores, nms_threshold)
    restored = clip_boxes(boxes[keep], letterbox)
    return [
        Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s))
        for b, s in zip(restored, kept_scores[keep])
    ]
