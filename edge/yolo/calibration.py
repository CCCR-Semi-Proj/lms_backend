"""INT8 정적 양자화용 보정 데이터 읽기.

FP32 추론과 같은 preprocess()로 만든 텐서를 ONNX Runtime CalibrationDataReader 형식으로 넘긴다.
정식 양자화는 매니페스트의 calibration split만 쓰고, 평가용 사진은 절대 넣지 않는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
from onnxruntime.quantization import CalibrationDataReader

from preprocess import preprocess


class CalibrationError(ValueError):
    """보정 데이터를 만들 수 없음."""


class ImageCalibrationReader(CalibrationDataReader):
    """이미지 경로 목록을 한 장씩 (1, 3, H, W) 텐서로 돌려준다."""

    def __init__(self, image_paths: Iterable[Path], input_name: str, input_size: tuple[int, int],
                 transform=None) -> None:
        """transform: 추론 때와 같은 영상 전처리(BGR→BGR). 주면 보정 입력에도 똑같이 적용한다."""
        self.paths = [Path(p) for p in image_paths]
        self.transform = transform
        if not self.paths:
            raise CalibrationError("보정 이미지가 없습니다.")
        self.input_name = input_name
        self.input_size = input_size
        self._index = 0

    def get_next(self) -> dict | None:
        if self._index >= len(self.paths):
            return None
        path = self.paths[self._index]
        self._index += 1
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise CalibrationError(f"보정 이미지를 읽지 못했습니다: {path.name}")
        if self.transform is not None:
            image = self.transform(image)
        tensor, _ = preprocess(image, self.input_size)
        return {self.input_name: tensor}

    def rewind(self) -> None:
        self._index = 0

    def __len__(self) -> int:
        return len(self.paths)
