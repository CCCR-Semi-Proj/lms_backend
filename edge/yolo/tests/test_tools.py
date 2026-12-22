import numpy as np
import pytest

from detector import PersonDetector
from inspect_image import inspect, parse_roi
from serve_browser import allowed
from settings import load_settings
from synthetic import FakeSession, empty_raw, put_box


@pytest.mark.parametrize(
    "path,ok",
    [
        ("/browser/index.html", True),
        ("/browser/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs", True),
        ("/runs/browser_inputs/reference.json", True),
        ("/models/yolox_nano_fp32.onnx", True),
        ("/models/yolox_nano_int8_tmp.onnx", True),
        ("/models/yolox_nano_int8_webcam5_tmp.onnx", True),
        ("/models/yolox_nano_int8.onnx", True),
        ("/models/yolox_nano_fp32_prep.onnx", False),
        ("/models/yolox_nano_int8_../x_tmp.onnx", False),
        ("/config.json?x=1", True),
        ("/models/yolox_nano.pth", False),
        ("/data/dataset/manifest.csv", False),
        ("/runs/evaluation_details.json", False),
        ("/browser/../data/a.jpg", False),
        ("/browser/%2e%2e/data/a.jpg", False),
        ("/", False),
    ],
)
def test_browser_server_only_exposes_whitelisted_paths(path, ok):
    assert allowed(path) is ok


def test_inspect_reports_boxes_overlap_and_decision():
    raw = empty_raw()
    put_box(raw, cx=208, cy=250, w=120, h=300, obj=0.9)  # 좌석 안
    put_box(raw, cx=20, cy=250, w=40, h=300, obj=0.8)  # 좌석 밖
    detector = PersonDetector(FakeSession(raw), load_settings())
    result = inspect(detector, np.full((416, 416, 3), 128, np.uint8))
    assert result["decision"]["state"] == "present"
    assert result["decision"]["persons_total"] == 2
    in_seat = [p["in_seat"] for p in result["people"]]
    assert in_seat == [True, False]
    assert result["people"][0]["roi_overlap"] == 1.0
    assert result["roi_px"] == [62.4, 41.6, 353.6, 416.0]


@pytest.mark.parametrize("text", ["0.1,0.2,0.3", "a,b,c,d", "0.5,0,0.4,1"])
def test_invalid_roi_argument(text):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        parse_roi(text)


# --- seat_experiment ---
def test_seat_experiment_candidates_cover_requested_grid():
    from seat_experiment import apply, candidates, is_baseline
    from settings import load_settings

    base = load_settings()
    cands = candidates(base)
    # confidence 4 × 여백 3 × (겹침 3 + 중심점 1)
    assert len(cands) == 48
    assert sum(is_baseline(base, c) for c in cands) == 1
    c = next(c for c in cands if c["side_margin"] == 0.2 and c["method"] == "center" and c["score_threshold"] == 0.4)
    s = apply(base, c)
    assert (s.seat_roi.x1, s.seat_roi.x2) == (0.2, 0.8)
    assert (s.seat_roi.y1, s.seat_roi.y2) == (base.seat_roi.y1, base.seat_roi.y2)
    assert (s.score_threshold, s.seat_method) == (0.4, "center")


def test_seat_experiment_refuses_evaluation_split(tmp_path, monkeypatch):
    import sys

    import seat_experiment

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image_path,photographer_id,session_id,label,lighting,condition,consent,split\n"
        "a.jpg,p1,p1-s1,seated,bright,x,yes,evaluation\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["seat_experiment.py", "--manifest", str(manifest), "--output", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit):
        seat_experiment.main()
    assert not (tmp_path / "o.json").exists()
