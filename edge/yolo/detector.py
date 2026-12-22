"""ONNX Runtime CPU 세션으로 person 검출과 좌석 판정을 실행한다.

입력 오류는 PreprocessError(ValueError), 모델 로드·실행·출력 오류는 InferenceError로 구분한다.
호출하는 쪽은 InferenceError가 이어지면 추론 장애로 보고, 판정 결과를 present/absent로 만들지 않는다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from postprocess import NUM_OUTPUTS, Detection, OutputError, num_anchors, person_detections
from preprocess import preprocess
from seat import SeatDecision, decide
from settings import Settings

PROVIDERS = ["CPUExecutionProvider"]


class InferenceError(RuntimeError):
    """모델 로드 또는 추론 실패."""


def create_session(model_path: Path, *, intra_op_threads: int | None = None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    if intra_op_threads is not None:
        options.intra_op_num_threads = intra_op_threads
    try:
        return ort.InferenceSession(str(model_path), sess_options=options, providers=PROVIDERS)
    except Exception as exc:  # onnxruntime은 여러 종류의 예외를 던진다
        raise InferenceError(f"모델을 불러오지 못했습니다 ({type(exc).__name__})") from None


class PersonDetector:
    def __init__(self, session: ort.InferenceSession, settings: Settings) -> None:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise InferenceError("입력과 출력이 각각 하나인 모델이어야 합니다.")
        expected_in = [1, 3, *settings.input_size]
        if list(inputs[0].shape) != expected_in:
            raise InferenceError(f"모델 입력 shape {inputs[0].shape}이 설정 {expected_in}과 다릅니다.")
        expected_out = [1, num_anchors(settings.input_size), NUM_OUTPUTS]
        if list(outputs[0].shape) != expected_out:
            raise InferenceError(f"모델 출력 shape {outputs[0].shape}이 {expected_out}과 다릅니다.")
        self._session = session
        self._input_name = inputs[0].name
        self.settings = settings

    @classmethod
    def from_file(cls, model_path: Path, settings: Settings, *, intra_op_threads: int | None = None) -> "PersonDetector":
        return cls(create_session(model_path, intra_op_threads=intra_op_threads), settings)

    def detect(self, image: np.ndarray) -> list[Detection]:
        tensor, letterbox = preprocess(image, self.settings.input_size)
        try:
            raw = self._session.run(None, {self._input_name: tensor})[0]
        except Exception as exc:
            raise InferenceError(f"추론에 실패했습니다 ({type(exc).__name__})") from None
        try:
            return person_detections(
                raw,
                letterbox,
                score_threshold=self.settings.score_threshold,
                nms_threshold=self.settings.nms_threshold,
            )
        except OutputError as exc:
            raise InferenceError(f"모델 출력이 올바르지 않습니다: {exc}") from None

    def check_seat(self, image: np.ndarray) -> SeatDecision:
        detections = self.detect(image)
        h, w = image.shape[:2]
        return decide(detections, self.settings.seat_roi, w, h, min_overlap=self.settings.min_overlap, method=self.settings.seat_method)
