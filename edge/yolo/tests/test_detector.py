from pathlib import Path

import cv2
import numpy as np
import pytest

from detector import InferenceError, PersonDetector
from preprocess import PreprocessError
from settings import load_settings
from synthetic import FakeSession, empty_raw, put_box

ROOT = Path(__file__).resolve().parents[1]
FP32_MODEL = ROOT / "models" / "yolox_nano_fp32.onnx"
NO_PERSON_IMAGE = ROOT / "third_party" / "YOLOX" / "assets" / "dog.jpg"
SETTINGS = load_settings()


def frame(h=416, w=416):
    return np.full((h, w, 3), 128, dtype=np.uint8)


def test_seat_present_through_detector():
    raw = empty_raw()
    put_box(raw, cx=208, cy=250, w=120, h=300, obj=0.9)
    session = FakeSession(raw)
    result = PersonDetector(session, SETTINGS).check_seat(frame())
    assert result.state == "present"
    assert result.confidence == pytest.approx(0.9)
    feed = session.calls[0]["images"]
    assert feed.shape == (1, 3, 416, 416) and feed.dtype == np.float32


def test_seat_absent_when_person_outside_roi():
    raw = empty_raw()
    put_box(raw, cx=30, cy=250, w=50, h=300, obj=0.9)  # ROI x 0.15~0.85 밖
    assert PersonDetector(FakeSession(raw), SETTINGS).check_seat(frame()).state == "absent"


def test_seat_absent_without_person():
    assert PersonDetector(FakeSession(), SETTINGS).check_seat(frame()).state == "absent"


def test_input_shape_mismatch_is_rejected():
    with pytest.raises(InferenceError):
        PersonDetector(FakeSession(in_shape=[1, 3, 640, 640]), SETTINGS)


def test_output_shape_mismatch_is_rejected():
    with pytest.raises(InferenceError):
        PersonDetector(FakeSession(out_shape=[1, 8400, 85]), SETTINGS)


def test_runtime_failure_becomes_inference_error():
    detector = PersonDetector(FakeSession(error=RuntimeError("secret detail")), SETTINGS)
    with pytest.raises(InferenceError) as exc:
        detector.detect(frame())
    assert "secret detail" not in str(exc.value)


def test_invalid_model_output_becomes_inference_error():
    raw = empty_raw()
    raw[0, 10, 4] = np.inf
    with pytest.raises(InferenceError):
        PersonDetector(FakeSession(raw), SETTINGS).detect(frame())


def test_invalid_image_is_input_error_not_inference_error():
    detector = PersonDetector(FakeSession(), SETTINGS)
    with pytest.raises(PreprocessError):
        detector.detect(np.zeros((10, 10), dtype=np.uint8))


def test_missing_model_file_is_inference_error(tmp_path):
    with pytest.raises(InferenceError):
        PersonDetector.from_file(tmp_path / "missing.onnx", SETTINGS)


@pytest.mark.skipif(not FP32_MODEL.exists(), reason="FP32 ONNX 모델이 없음 (README의 변환 절차 참고)")
def test_real_fp32_model_runs_on_cpu():
    detector = PersonDetector.from_file(FP32_MODEL, SETTINGS)
    assert detector.detect(frame(480, 640)) == []  # 단색 화면


@pytest.mark.skipif(
    not (FP32_MODEL.exists() and NO_PERSON_IMAGE.exists()), reason="모델 또는 YOLOX 예제 이미지가 없음"
)
def test_real_fp32_model_reports_absent_on_image_without_people():
    detector = PersonDetector.from_file(FP32_MODEL, SETTINGS)
    result = detector.check_seat(cv2.imread(str(NO_PERSON_IMAGE)))
    assert result.state == "absent" and result.persons_total == 0
