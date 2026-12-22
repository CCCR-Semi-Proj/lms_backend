"""1차 평가용 코드(build_dataset, first-pass 수량, 지표 확장, 실패 분류) 테스트. 모든 데이터는 가상 값."""

import pytest

from build_dataset import exclusions, ground_truth, split_units
from dataset import FIRST_PASS_COUNTS, REQUIRED_COUNTS, required_counts_for
from evaluate import confusion
from failure_analysis import analyze, cause


def img(image_id, *, label="present", lighting="bright", tags=(), flags=(), sha=None, path=None,
        dup=None, time=None, family="numbered", decodable=True):
    return {
        "image_id": image_id, "label": label, "original_lighting": lighting, "condition_tags": list(tags),
        "review_flags": list(flags), "sha256": sha or image_id, "source_path": path or f"{lighting}/{image_id}.jpg",
        "duplicate_group_id": dup, "capture_time": time, "capture_time_source": "filename" if time else "birthtime",
        "filename_family": family, "decodable": decodable,
    }


def test_ground_truth_tag_rules_override_folder():
    assert ground_truth(img("a", tags=["standing_in_roi"], label="absent")) == ("seated", "tag:standing_in_roi")
    assert ground_truth(img("b", tags=["person_outside_roi"], label="present")) == ("empty", "tag:person_outside_roi")
    assert ground_truth(img("c", label="absent")) == ("empty", "folder")
    # 두 태그가 같이 있으면 폴더 기준 (제외 대상으로 따로 표시)
    assert ground_truth(img("d", tags=["standing_in_roi", "person_outside_roi"]))[1] == "folder"


def test_exclusions_reasons():
    images = [
        img("bad", decodable=False),
        img("mismatch", flags=["filename_finder_tag_mismatch"]),
        img("both", tags=["standing_in_roi", "person_outside_roi"]),
        img("same1", sha="s1", path="a/1.jpg"), img("same2", sha="s1", path="b/1.jpg"),
        img("lowl", sha="s2", lighting="low_light"), img("back", sha="s2", lighting="backlight"),
        img("ok"),
    ]
    out = exclusions(images)
    assert out == {
        "bad": "decode_failed", "mismatch": "filename_finder_tag_conflict", "both": "label_tag_conflict",
        "same2": "same_file_duplicate", "lowl": "same_file_conflicting_folders", "back": "same_file_conflicting_folders",
    }


def test_split_units_join_similar_and_close_capture_times():
    images = [
        img("a", time="2026-12-20T17:03:23", family="windows_camera"),
        img("b", time="2026-12-20T17:04:30", family="windows_camera"),   # 67초 → 같은 단위
        img("c", time="2026-12-20T17:30:00", family="windows_camera"),   # 떨어짐
        img("d", dup="dup_g001"), img("e", dup="dup_g001"), img("f"),
    ]
    u = split_units(images)
    assert u["a"] == u["b"] != u["c"]
    assert u["d"] == u["e"] != u["f"]
    assert len(set(u.values())) == 4


def test_first_pass_counts_keep_formal_counts():
    assert required_counts_for(False) is REQUIRED_COUNTS
    assert required_counts_for(True) is FIRST_PASS_COUNTS
    assert REQUIRED_COUNTS[("evaluation", "empty")] == 100
    assert FIRST_PASS_COUNTS[("calibration", "seated")] == REQUIRED_COUNTS[("calibration", "seated")]


def test_confusion_extended_metrics():
    pairs = [(True, True)] * 8 + [(True, False)] * 2 + [(False, True)] * 1 + [(False, False)] * 9
    m = confusion(pairs)
    assert m["accuracy"] == pytest.approx(17 / 20, abs=1e-4)
    assert m["f1"] == pytest.approx(16 / 19, abs=1e-4)
    assert m["present_to_absent_rate"] == 0.2
    assert m["absent_to_present_rate"] == 0.1
    assert m["balanced_accuracy"] == pytest.approx((0.8 + 0.9) / 2, abs=1e-4)
    only_empty = confusion([(False, False)])
    assert only_empty["present_to_absent_rate"] is None and only_empty["balanced_accuracy"] is None


def row(model_ok, *, label="seated", boxes=(), tags=("normal",), row_no=2):
    return {"row": row_no, "image_id": f"img_{row_no}", "file_path": "x.jpg", "label": label, "lighting": "bright",
            "condition_tags": list(tags), "image_size": [100, 100], "roi_px": [15, 10, 85, 100],
            "predicted": ("present" if label == "seated" else "absent") if model_ok else
                         ("absent" if label == "seated" else "present"),
            "correct": model_ok, "confidence": None, "persons_total": len(boxes), "persons_in_seat": 0,
            "boxes": list(boxes)}


def test_failure_cause_categories():
    box = {"box": [0, 0, 10, 10], "score": 0.4, "overlap": 0.2, "center_in_roi": False}
    assert cause(row(True)) is None
    assert cause(row(False)) == "person_not_detected"
    assert cause(row(False, boxes=[box])) == "roi_decision"
    assert cause(row(False, label="empty", tags=["person_outside_roi"])) == "person_outside_roi"
    assert cause(row(False, label="empty", tags=["bag"])) == "object_misdetected"


def test_analyze_marks_quantization_degradation_only_when_fp32_correct():
    details = {
        "yolox_nano_fp32.onnx": [row(True, row_no=2), row(False, row_no=3)],
        "yolox_nano_int8_firstpass.onnx": [row(False, row_no=2), row(False, row_no=3)],
    }
    out = analyze(details)
    assert out["count"] == 2
    assert out["summary"]["yolox_nano_int8_firstpass.onnx"] == {"person_not_detected": 2, "quantization_degradation": 1}
    assert "quantization_degradation" not in out["summary"]["yolox_nano_fp32.onnx"]
