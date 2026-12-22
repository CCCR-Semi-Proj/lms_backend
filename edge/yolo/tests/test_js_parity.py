"""browser/seat.js, browser/stabilizer.js가 Python과 같은 판정을 내리는지 Node.js로 확인한다."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from postprocess import Detection
from seat import SeatRoi, center_in_roi, decide, overlap_ratio
from settings import DEFAULT_CONFIG, ConfigError, parse_settings
from stabilizer import SeatStabilizer, max_added_delay_ms

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "js" / "parity.mjs"
pytestmark = pytest.mark.skipif(NODE is None, reason="node가 없어 JS 비교를 건너뜁니다.")


def seat_cases():
    rng = random.Random(0)
    cases = []
    rois = [[0.15, 0.1, 0.85, 1.0], [0.2, 0.1, 0.8, 1.0], [0.25, 0.1, 0.75, 1.0], [0.0, 0.0, 1.0, 1.0]]
    for i in range(300):
        w, h = rng.choice([(640, 480), (1440, 960), (300, 500)])
        dets = []
        for _ in range(rng.randint(0, 4)):
            x1, y1 = rng.uniform(-20, w), rng.uniform(-20, h)
            dets.append({"x1": x1, "y1": y1, "x2": x1 + rng.uniform(-5, w), "y2": y1 + rng.uniform(-5, h),
                         "score": round(rng.uniform(0.3, 1.0), 4)})
        cases.append({"dets": dets, "roi": rois[i % len(rois)], "w": w, "h": h,
                      "min_overlap": rng.choice([0.5, 0.6, 0.7, 1.0]), "method": rng.choice(["overlap", "center"])})
    # 경계값: 중심점이 ROI 경계에 정확히 걸림, 겹침이 정확히 0.5
    cases.append({"dets": [{"x1": 100, "y1": 0, "x2": 140, "y2": 300, "score": 0.9}], "roi": [0.3, 0.0, 0.7, 1.0],
                  "w": 400, "h": 300, "min_overlap": 0.5, "method": "center"})
    cases.append({"dets": [{"x1": 100, "y1": 0, "x2": 140, "y2": 300, "score": 0.9}], "roi": [0.3, 0.0, 0.7, 1.0],
                  "w": 400, "h": 300, "min_overlap": 0.5, "method": "overlap"})
    return cases


def stabilizer_cases():
    rng = random.Random(1)
    cases = []
    for _ in range(100):
        frames = [rng.choice(["present", "absent", "present", "absent", "reset"]) for _ in range(rng.randint(1, 20))]
        cases.append({"window": rng.choice([1, 3, 5]), "frames": frames, "interval_ms": rng.choice([500, 1000])})
    return cases


def config_cases():
    base = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    changes = [
        ("detection", "score_threshold", 0.4), ("detection", "score_threshold", 1.0), ("detection", "score_threshold", -0.1),
        ("detection", "nms_threshold", 0), ("seat", "min_overlap", 0), ("seat", "min_overlap", 1.0),
        ("seat", "roi", [0.2, 0.1, 0.8, 1.0]), ("seat", "roi", [0.9, 0.1, 0.8, 1.0]), ("seat", "roi", [0.2, 0.1, 0.8, 1.1]),
        ("seat", "method", "center"), ("seat", "method", "iou"),
    ]
    cases = [base]
    for section, key, value in changes:
        c = json.loads(json.dumps(base))
        c[section][key] = value
        cases.append(c)
    return cases


def python_config(c):
    try:
        return {"ok": True, "method": parse_settings(c).seat_method}
    except ConfigError:
        return {"ok": False}


def python_seat(c):
    dets = [Detection(d["x1"], d["y1"], d["x2"], d["y2"], d["score"]) for d in c["dets"]]
    roi = SeatRoi(*c["roi"])
    roi_px = roi.to_pixels(c["w"], c["h"])
    d = decide(dets, roi, c["w"], c["h"], min_overlap=c["min_overlap"], method=c["method"])
    return {
        "decision": {"state": d.state, "confidence": d.confidence, "persons_in_seat": d.persons_in_seat,
                     "persons_total": d.persons_total},
        "overlaps": [overlap_ratio(x, roi_px) for x in dets],
        "centers": [center_in_roi(x, roi_px) for x in dets],
    }


def python_stabilizer(c):
    s = SeatStabilizer(c["window"])
    states = []
    for f in c["frames"]:
        if f == "reset":
            s.reset()
            states.append(None)
        else:
            states.append(s.update(f))
    return {"states": states, "delay": max_added_delay_ms(c["window"], c["interval_ms"])}


def test_python_and_js_make_same_decisions():
    cases = {"seat": seat_cases(), "stabilizer": stabilizer_cases(), "configs": config_cases()}
    out = subprocess.run([NODE, str(SCRIPT)], input=json.dumps(cases), capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    for c, got in zip(cases["seat"], js["seat"], strict=True):
        want = python_seat(c)
        assert got["decision"] == want["decision"], c
        assert got["centers"] == want["centers"], c
        assert got["overlaps"] == pytest.approx(want["overlaps"], abs=1e-12), c
    for c, got in zip(cases["stabilizer"], js["stabilizer"], strict=True):
        assert got == python_stabilizer(c), c
    assert js["configs"] == [python_config(c) for c in cases["configs"]]
