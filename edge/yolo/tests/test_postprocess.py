import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from postprocess import (
    PERSON_CLASS_ID,
    OutputError,
    cxcywh_to_xyxy,
    decode,
    nms,
    num_anchors,
    person_detections,
)
from preprocess import Letterbox
from synthetic import INPUT_SIZE, empty_raw, put_box

DOG = 16
LB_IDENTITY = Letterbox(1.0, 416, 416, 416, 416)
YOLOX_SRC = Path(__file__).resolve().parents[1] / "third_party" / "YOLOX"


def dets(raw, lb=LB_IDENTITY, score=0.3, iou=0.45):
    return person_detections(raw, lb, score_threshold=score, nms_threshold=iou)


def test_anchor_count_for_416():
    assert num_anchors(INPUT_SIZE) == 52 * 52 + 26 * 26 + 13 * 13 == 3549


def test_decode_restores_center_and_size():
    raw = empty_raw()
    idx = put_box(raw, cx=100, cy=60, w=40, h=80, obj=0.9)
    pred = decode(raw, INPUT_SIZE)
    np.testing.assert_allclose(pred[idx, :4], [100, 60, 40, 80], rtol=1e-5)
    # 입력을 바꾸지 않는다
    assert raw[0, idx, 0] == pytest.approx(100 / 8 - 12)


def test_decode_uses_stride_32_grid_for_last_anchors():
    raw = empty_raw()
    pred = decode(raw, INPUT_SIZE)
    # 마지막 앵커 = stride 32 격자 (12, 12), 크기 exp(0)*32
    np.testing.assert_allclose(pred[-1, :4], [12 * 32, 12 * 32, 32, 32])


def test_cxcywh_to_xyxy():
    np.testing.assert_allclose(cxcywh_to_xyxy(np.array([[10.0, 20.0, 4.0, 6.0]])), [[8, 17, 12, 23]])


def test_person_is_detected_with_score_obj_times_class():
    raw = empty_raw()
    put_box(raw, cx=200, cy=200, w=100, h=200, obj=0.8, cls_scores={PERSON_CLASS_ID: 0.9})
    result = dets(raw)
    assert len(result) == 1
    d = result[0]
    assert d.score == pytest.approx(0.72)
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((150, 100, 250, 300), rel=1e-5)


def test_non_person_classes_are_filtered_out():
    raw = empty_raw()
    put_box(raw, cx=200, cy=200, w=100, h=100, obj=0.9, cls_scores={DOG: 0.95, PERSON_CLASS_ID: 0.1})
    assert dets(raw) == []


def test_person_is_kept_even_when_another_class_scores_higher():
    raw = empty_raw()
    put_box(raw, cx=200, cy=200, w=100, h=200, obj=0.9, cls_scores={DOG: 0.95, PERSON_CLASS_ID: 0.6})
    assert len(dets(raw)) == 1


def test_threshold_is_strictly_greater():
    raw = empty_raw()
    put_box(raw, cx=200, cy=200, w=50, h=50, obj=0.5, cls_scores={PERSON_CLASS_ID: 0.5})
    assert dets(raw, score=0.25) == []  # 0.5*0.5 = 0.25는 초과가 아니다
    assert len(dets(raw, score=0.2499)) == 1


def test_nms_removes_overlapping_duplicates_and_keeps_separate_people():
    raw = empty_raw()
    put_box(raw, cx=100, cy=200, w=80, h=200, obj=0.9)
    put_box(raw, cx=104, cy=200, w=80, h=200, obj=0.7)  # 같은 사람 중복
    put_box(raw, cx=300, cy=200, w=80, h=200, obj=0.8)  # 다른 사람
    result = dets(raw)
    assert [round(d.score, 2) for d in result] == [0.9, 0.8]


def test_nms_function_matches_expected_keep_order():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.5, 0.9, 0.7], dtype=np.float32)
    assert nms(boxes, scores, 0.45) == [1, 2]


def test_boxes_are_restored_to_original_image_with_letterbox():
    lb = Letterbox(0.65, 480, 640, 416, 416)
    raw = empty_raw()
    put_box(raw, cx=208, cy=156, w=65, h=130, obj=0.9)
    d = dets(raw, lb)[0]
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((270, 140, 370, 340), rel=1e-4)


def test_boxes_outside_image_are_clipped():
    lb = Letterbox(1.0, 300, 300, 416, 416)
    raw = empty_raw()
    put_box(raw, cx=290, cy=150, w=60, h=100, obj=0.9)
    d = dets(raw, lb)[0]
    assert d.x2 == 300


def test_no_people_returns_empty_list():
    assert dets(empty_raw()) == []


@pytest.mark.parametrize(
    "raw",
    [
        np.zeros((2, 3549, 85), np.float32),
        np.zeros((1, 3549, 84), np.float32),
        np.zeros((1, 100, 85), np.float32),
        np.zeros((3549,), np.float32),
        [[0.0]],
    ],
)
def test_invalid_output_shape_is_rejected(raw):
    with pytest.raises(OutputError):
        dets(raw)


def test_nan_output_is_rejected():
    raw = empty_raw()
    raw[0, 0, 4] = np.nan
    with pytest.raises(OutputError):
        dets(raw)


@pytest.mark.parametrize("score,iou", [(-0.1, 0.45), (1.0, 0.45), (0.3, 0.0), (0.3, 1.1)])
def test_invalid_thresholds_are_rejected(score, iou):
    with pytest.raises(ValueError):
        dets(empty_raw(), score=score, iou=iou)


@pytest.mark.skipif(not YOLOX_SRC.is_dir(), reason="YOLOX 공식 소스가 없음")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_official_decode_and_class_aware_nms(seed):
    """무작위 출력에 대해 공식 demo_postprocess + class-aware NMS의 person 결과와 같아야 한다."""
    sys.path.insert(0, str(YOLOX_SRC))
    spec = importlib.util.spec_from_file_location("official_demo_utils", YOLOX_SRC / "yolox/utils/demo_utils.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    rng = np.random.default_rng(seed)
    raw = empty_raw()
    raw[0, :, :2] = rng.uniform(-0.5, 1.5, size=(raw.shape[1], 2))
    raw[0, :, 2:4] = rng.uniform(-1, 2, size=(raw.shape[1], 2))
    raw[0, :, 4:] = rng.uniform(0, 1, size=(raw.shape[1], 81)) ** 4
    lb = Letterbox(0.65, 480, 640, 416, 416)

    ours = person_detections(raw, lb, score_threshold=0.2, nms_threshold=0.45)

    pred = official.demo_postprocess(raw.copy(), INPUT_SIZE)[0]
    boxes = cxcywh_to_xyxy(pred[:, :4]) / lb.ratio
    scores = pred[:, 4:5] * pred[:, 5:]
    out = official.multiclass_nms_class_aware(boxes, scores, nms_thr=0.45, score_thr=0.2)
    expected = out[out[:, 5] == PERSON_CLASS_ID][:, :5]
    expected[:, [0, 2]] = expected[:, [0, 2]].clip(0, lb.image_w)
    expected[:, [1, 3]] = expected[:, [1, 3]].clip(0, lb.image_h)

    actual = np.array([[d.x1, d.y1, d.x2, d.y2, d.score] for d in ours])
    assert len(ours) > 5
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)
