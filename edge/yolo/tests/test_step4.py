"""STEP 4 코드(좌석 후보 규칙, 양자화 진단, 실패 사례 v2) 테스트. 모든 데이터는 가상 값."""

import csv
import math

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from failure_analysis import analyze_rules, explain
from quant_diagnose import bypass_activation_qdq, calibration_halves, sqnr
from quantize_int8 import nodes_matching
from seat_rules import PRESELECTED, Rule, Seat, box_features, decide, rule_name, score_rules

W, H = 1000, 500
SEAT = Seat()


def feat(box, score=0.9):
    return box_features(box, score, W, H, SEAT)


def test_box_features_ratios():
    f = feat([250, 50, 750, 500])  # 너비 50%, 높이 90%
    assert f["area_frame"] == pytest.approx(0.45)
    assert f["height_frame"] == pytest.approx(0.9)
    assert f["area_roi"] == pytest.approx(0.45 / (0.7 * 0.9), abs=1e-3)
    assert f["overlap"] == pytest.approx(1.0)
    assert f["center_dist"] == pytest.approx(math.hypot(0, 0.55 - 0.6), abs=1e-4)
    assert f["core_hit"] and f["center_in_roi"]


def test_decide_area_rule_and_reasons():
    small = feat([400, 300, 500, 450])     # 면적 3%
    big = feat([200, 50, 800, 500])         # 면적 54%
    rule = Rule("area≥0.2", min_area=0.2)
    assert decide([small], Rule("baseline"), 0.3)[0] is True
    present, log = decide([small], rule, 0.3)
    assert present is False and log[0]["why"] == ["area"]
    assert decide([small, big], rule, 0.3)[0] is True
    low = feat([200, 50, 800, 500], score=0.2)
    assert decide([low], rule, 0.3)[1][0]["why"] == ["score"]


def test_largest_target_ignores_other_boxes():
    big_outside_rules = feat([200, 50, 800, 500])
    small = feat([400, 300, 500, 450])
    rule = Rule("largest+h", min_height=0.95, target="largest")
    present, log = decide([big_outside_rules, small], rule, 0.3)
    assert present is False
    assert log[1]["why"] == ["not_target"] and log[0]["why"] == ["height"]


def test_rule_names_and_scoring():
    assert rule_name(Rule("", min_area=0.2, target="largest")) == "area≥0.2+largest"
    assert PRESELECTED[0].name == "baseline" and PRESELECTED[0].conditions() == 0
    samples = [
        {"label": "seated", "tags": ["normal"], "features": [feat([200, 50, 800, 500])]},
        {"label": "empty", "tags": ["person_outside_roi"], "features": [feat([400, 300, 500, 450])]},
    ]
    base, area = score_rules(samples, [Rule("baseline"), Rule("area≥0.2", min_area=0.2)], 0.3)
    assert (base["tp"], base["fp"]) == (1, 1)
    assert (area["tp"], area["fp"], area["fn"]) == (1, 0, 0)


def write_manifest(path, rows):
    cols = ["image_path", "split", "split_unit", "source_type", "label", "lighting"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(dict(zip(cols, r)))


def test_calibration_halves_keeps_units_and_drops_dev_augmented(tmp_path):
    rows = [
        ("a1.jpg", "calibration", "u1", "real", "seated", "bright"),
        ("a1_aug.png", "calibration", "u1", "augmented", "seated", "backlight"),
        ("b1.jpg", "calibration", "u2", "real", "seated", "bright"),
        ("b2.jpg", "calibration", "u2", "real", "seated", "bright"),
        ("c1.jpg", "calibration", "u3", "real", "empty", "dim"),
        ("e1.jpg", "evaluation", "u9", "real", "empty", "dim"),
    ]
    m = tmp_path / "m.csv"
    write_manifest(m, rows)
    h = calibration_halves(m)
    side = h["unit_side"]
    assert set(side) == {"u1", "u2", "u3"}
    assert side["u1"] != side["u2"]  # 같은 층(seated/bright)은 번갈아
    for name in ("calib", "dev"):
        units = {r["split_unit"] for r in h[name]}
        assert all(side[u] == name for u in units)
    assert all(r["split"] == "calibration" for r in h["calib"] + h["dev"])
    assert all(r["source_type"] == "real" for r in h["dev"])


def tiny_qdq_model():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    inits = [helper.make_tensor("s", TensorProto.FLOAT, [], [0.5]), helper.make_tensor("z", TensorProto.INT8, [], [0])]
    nodes = [
        helper.make_node("Relu", ["x"], ["r"], name="/backbone/backbone/stem/act"),
        helper.make_node("QuantizeLinear", ["r", "s", "z"], ["rq"], name="q"),
        helper.make_node("DequantizeLinear", ["rq", "s", "z"], ["rdq"], name="dq"),
        helper.make_node("Identity", ["rdq"], ["y"], name="/head/out"),
    ]
    g = helper.make_graph(nodes, "t", [x], [y], inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])


def test_bypass_activation_qdq_and_node_patterns():
    m = tiny_qdq_model()
    assert nodes_matching(m, [r"^/backbone/backbone/stem/"]) == ["/backbone/backbone/stem/act"]
    b = bypass_activation_qdq(m, {"/backbone/backbone/stem/act"})
    ident = next(n for n in b.graph.node if n.name == "/head/out")
    assert ident.input[0] == "r"
    assert next(n for n in m.graph.node if n.name == "/head/out").input[0] == "rdq"  # 원본은 그대로


def test_sqnr():
    a = np.ones(10)
    assert sqnr(a, a) == float("inf")
    assert sqnr(a, a * 0.9) == pytest.approx(20.0, abs=0.01)


def details_row(row, label, boxes, tags=("normal",)):
    return {"row": row, "image_id": f"img_{row}", "file_path": "x.jpg", "label": label, "lighting": "bright",
            "condition_tags": list(tags), "image_size": [W, H], "boxes": boxes}


def test_explain_and_analyze_rules_separate_evidence_and_causes():
    big = {"box": [200, 50, 800, 500], "score": 0.9}
    small = {"box": [400, 300, 500, 450], "score": 0.9}
    details = {
        "yolox_nano_fp32.onnx": [details_row(2, "seated", [big]), details_row(3, "empty", [small], ["person_outside_roi"])],
        "int8_x.onnx": [details_row(2, "seated", []), details_row(3, "empty", [small], ["person_outside_roi"])],
    }
    out = analyze_rules(details, Rule("baseline"), Rule("area≥0.2", min_area=0.2), SEAT, 0.3)
    s = out["summary"]
    assert s["int8_x.onnx"]["baseline_evidence"] == {"no_box_above_conf": 1, "int8_only_error": 1, "box_passed_on_empty": 1}
    assert s["int8_x.onnx"]["baseline_causes"]["quantization_degradation"] == 1
    assert s["yolox_nano_fp32.onnx"]["baseline_causes"] == {"person_outside_seat": 1}
    assert s["yolox_nano_fp32.onnx"]["candidate_causes"] == {}  # 면적 조건으로 해결
    assert out["count"] == 2
    ev, ca = explain("seated", [], {"correct": True, "boxes": []}, [], True, False, 0.3)
    assert ev == [] and ca == []
