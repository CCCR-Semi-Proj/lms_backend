"""좌석 ROI 기준 착석(있음/없음) 판정.

판정 방식(method)
- overlap(기본): 사람 박스 면적 중 좌석 ROI와 겹치는 비율이 min_overlap 이상이면 좌석 안 사람으로 본다.
- center: 사람 박스 중심점이 좌석 ROI 안(경계 포함)에 있으면 좌석 안 사람으로 본다. min_overlap은 쓰지 않는다.
좌석 안 사람이 한 명이라도 있으면 present다. browser/seat.js의 decide와 같은 규칙이다.
신원, 자세, 집중도는 판단하지 않는다. 카메라 오류와 추론 실패는 detector에서 예외로 구분한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from postprocess import Detection

SeatState = Literal["present", "absent"]
SeatMethod = Literal["overlap", "center"]
SEAT_METHODS: tuple[str, ...] = ("overlap", "center")


@dataclass(frozen=True)
class SeatRoi:
    """이미지 너비·높이에 대한 비율(0~1) 좌표."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        values = (self.x1, self.y1, self.x2, self.y2)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            raise ValueError("좌석 ROI 좌표는 숫자여야 합니다.")
        if not all(0.0 <= v <= 1.0 for v in values):
            raise ValueError("좌석 ROI 좌표는 0~1 비율이어야 합니다.")
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("좌석 ROI는 x1 < x2, y1 < y2여야 합니다.")

    def to_pixels(self, image_w: int, image_h: int) -> tuple[float, float, float, float]:
        if image_w <= 0 or image_h <= 0:
            raise ValueError("이미지 크기는 양수여야 합니다.")
        return (self.x1 * image_w, self.y1 * image_h, self.x2 * image_w, self.y2 * image_h)


@dataclass(frozen=True)
class SeatDecision:
    state: SeatState
    confidence: float | None  # 좌석 안 사람 중 가장 높은 점수. 없으면 None
    persons_in_seat: int
    persons_total: int


def overlap_ratio(det: Detection, roi_px: tuple[float, float, float, float]) -> float:
    """사람 박스 면적 대비 ROI와 겹친 면적 비율."""
    area = det.area
    if area <= 0:
        return 0.0
    ix1, iy1 = max(det.x1, roi_px[0]), max(det.y1, roi_px[1])
    ix2, iy2 = min(det.x2, roi_px[2]), min(det.y2, roi_px[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / area


def center_in_roi(det: Detection, roi_px: tuple[float, float, float, float]) -> bool:
    """사람 박스 중심점이 ROI 안(경계 포함)에 있는지."""
    cx, cy = (det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2
    return roi_px[0] <= cx <= roi_px[2] and roi_px[1] <= cy <= roi_px[3]


def in_seat(det: Detection, roi_px: tuple[float, float, float, float], *, min_overlap: float, method: str) -> bool:
    if method == "overlap":
        return overlap_ratio(det, roi_px) >= min_overlap
    if method == "center":
        return det.area > 0 and center_in_roi(det, roi_px)
    raise ValueError(f"알 수 없는 판정 방식입니다: {method}")


def decide(
    detections: Sequence[Detection],
    roi: SeatRoi,
    image_w: int,
    image_h: int,
    *,
    min_overlap: float,
    method: str = "overlap",
) -> SeatDecision:
    if not 0.0 < min_overlap <= 1.0:
        raise ValueError("min_overlap은 0 초과 1 이하여야 합니다.")
    if method not in SEAT_METHODS:
        raise ValueError(f"알 수 없는 판정 방식입니다: {method}")
    roi_px = roi.to_pixels(image_w, image_h)
    inside = [d for d in detections if in_seat(d, roi_px, min_overlap=min_overlap, method=method)]
    if not inside:
        return SeatDecision("absent", None, 0, len(detections))
    return SeatDecision("present", max(d.score for d in inside), len(inside), len(detections))
