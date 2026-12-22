"""YOLOX 공식 전처리(`yolox.data.data_augment.preproc`, 0.3.0)와 같은 방식의 입력 변환.

- 입력은 OpenCV로 읽은 BGR uint8 (H, W, 3) 배열이다. 색 순서를 바꾸지 않는다.
- 비율을 유지해 INTER_LINEAR로 줄이거나 늘린 뒤 왼쪽 위에 붙이고 나머지는 114로 채운다.
- 정규화(평균·표준편차, /255)는 하지 않는다. 공식 0.3.0 모델은 0~255 값을 그대로 받는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAD_VALUE = 114


class PreprocessError(ValueError):
    """추론할 수 없는 입력 이미지."""


@dataclass(frozen=True)
class Letterbox:
    """원본 좌표 복원에 필요한 값."""

    ratio: float
    image_h: int
    image_w: int
    input_h: int
    input_w: int


def validate_input_size(input_size: tuple[int, int]) -> tuple[int, int]:
    if len(input_size) != 2:
        raise PreprocessError("입력 크기는 (높이, 너비) 두 값이어야 합니다.")
    h, w = (int(v) for v in input_size)
    if h <= 0 or w <= 0 or h % 32 or w % 32:
        raise PreprocessError("입력 크기는 32의 배수인 양수여야 합니다.")
    return h, w


def validate_image(image: object) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise PreprocessError("이미지는 numpy 배열이어야 합니다.")
    if image.dtype != np.uint8:
        raise PreprocessError(f"이미지 자료형은 uint8이어야 합니다: {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise PreprocessError(f"이미지는 (H, W, 3) BGR 배열이어야 합니다: {image.shape}")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise PreprocessError("빈 이미지입니다.")
    return image


def preprocess(image: np.ndarray, input_size: tuple[int, int]) -> tuple[np.ndarray, Letterbox]:
    """BGR 이미지를 (1, 3, H, W) float32 텐서와 복원 정보로 바꾼다."""
    image = validate_image(image)
    input_h, input_w = validate_input_size(input_size)
    image_h, image_w = image.shape[:2]

    ratio = min(input_h / image_h, input_w / image_w)
    resized_w, resized_h = int(image_w * ratio), int(image_h * ratio)
    if resized_w < 1 or resized_h < 1:
        raise PreprocessError("이미지 비율이 너무 극단적이라 축소할 수 없습니다.")

    padded = np.full((input_h, input_w, 3), PAD_VALUE, dtype=np.uint8)
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    padded[:resized_h, :resized_w] = resized

    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, Letterbox(ratio, image_h, image_w, input_h, input_w)


def restore_boxes(boxes_xyxy: np.ndarray, letterbox: Letterbox, *, clip: bool = True) -> np.ndarray:
    """모델 입력 좌표의 (N, 4) 박스를 원본 이미지 좌표로 되돌린다."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4) / letterbox.ratio
    return clip_boxes(boxes, letterbox) if clip else boxes


def clip_boxes(boxes_xyxy: np.ndarray, letterbox: Letterbox) -> np.ndarray:
    """(N, 4) 원본 좌표 박스를 이미지 경계 안으로 자른 복사본."""
    boxes = np.array(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, letterbox.image_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, letterbox.image_h)
    return boxes
