"""STEP 6 웹캠 검증 준비 코드 확인. 모든 박스·사진 정보는 가상 데이터."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from seat_calibration import CalibrationConfig, calibrate, update_drift
from seat_recompare import metrics, per_image, summarize
from seat_rules import Rule, Seat, box_features
from seat_rules import decide as rule_decide

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "js" / "step6.mjs"


def box(cx, cy, area=None, w=None, h=None, score=0.9, fw=640, fh=480):
    if area is not None:
        w = h = (area * fw * fh) ** 0.5
    return {"box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], "score": score}


def calib_frames(n=10):
    return [{"size": [640, 480], "boxes": [box(320 + (i % 2), 300, area=0.3)], "lighting": {"p50": 100}} for i in range(n)]


def test_drift_ignores_leaving_and_detects_shift():
    cfg = CalibrationConfig()
    c = calibrate(calib_frames(), cfg)
    assert c.status == "ok"
    # 자리 이탈: 작은 박스 몇 프레임 후 사람 없음 → 카운트 초기화, 재보정 권고 없음
    for _ in range(3):
        update_drift(c, [box(320, 300, area=0.05)], 640, 480, cfg)
    assert c.drift_count == 3 and c.drift_reason == "size"
    assert not update_drift(c, [], 640, 480, cfg) and c.drift_count == 0
    # 같은 크기 박스가 사용자 ROI 밖으로 계속 이동 → shift
    side = box(80, 300, area=0.3)
    got = [update_drift(c, [side], 640, 480, cfg) for _ in range(cfg.drift_frames)]
    assert got[-1] and not got[-2] and c.drift_reason == "shift"
    # 옆에 선 사람(키가 훨씬 큼)은 위치 이동으로 보지 않음
    c2 = calibrate(calib_frames(), cfg)
    standing = box(80, 240, w=120, h=470)
    assert not any(update_drift(c2, [standing], 640, 480, cfg) for _ in range(40)) and c2.drift_count == 0
    # 이유가 바뀌면 처음부터 센다
    c3 = calibrate(calib_frames(), cfg)
    for _ in range(10):
        update_drift(c3, [box(320, 300, area=0.05)], 640, 480, cfg)
    update_drift(c3, [side], 640, 480, cfg)
    assert c3.drift_count == 1 and c3.drift_reason == "shift"


def test_recompare_counts_unknown_and_same_set():
    def sample(i, g, label, tags, boxes):
        return {"image_id": f"{g}_{i:02d}", "group": g, "label": label, "tags": tags, "size": [640, 480],
                "boxes": boxes, "lighting_features": {"p50": 100}}

    s = [sample(i, "g1", "seated", ["normal"], [box(320, 300, area=0.3)]) for i in range(5)]
    s += [sample(10, "g1", "seated", ["head_down"], [box(320, 320, area=0.22)]),
          sample(11, "g1", "empty", ["clothes"], [box(320, 300, area=0.21, score=0.5)]),  # B 오탐, C(0.5)는 0.21/0.3=0.7 → 오탐
          sample(12, "g1", "empty", ["bag"], [box(320, 300, area=0.12)])]                   # A만 오탐
    s += [sample(i, "g2", "empty", ["clothes"], [box(320, 300, area=0.25)]) for i in range(3)]  # 보정 불가 그룹
    rows = per_image(s, [0.5, 0.8], "reference")
    out = summarize(rows, [0.5, 0.8])
    cov = out["C0.5"]["coverage"]
    assert out["total_images"] == 11
    assert cov["calibration_frames"] == 5 and cov["unknown"] == 3 and cov["decidable"] == 3
    assert cov["unknown_ratio"] == round(3 / 11, 3) and cov["unknown_reasons"] == {"프레임 부족 (0/3)": 3}
    same = out["C0.5"]["same_decidable_set"]
    assert all(v["n"] == 3 for v in same.values())
    assert same["A_overlap"]["fp"] == 2 and same["B_fixed_area_0.2"]["fp"] == 1 and same["C_relative_0.5"]["fp"] == 1
    assert out["C0.8"]["same_decidable_set"]["C_relative_0.8"]["fp"] == 0
    assert out["C0.8"]["same_decidable_set"]["C_relative_0.8"]["fn"] == 1  # 고개 숙임 0.22/0.3=0.73 < 0.8 → 누락
    assert out["all_images"]["A_overlap"]["n"] == 11


def test_metrics():
    m = metrics([(True, True), (True, False), (False, True), (False, False)])
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["accuracy"]) == (1, 1, 1, 1, 0.5)
    assert metrics([])["accuracy"] is None


@pytest.mark.skipif(NODE is None, reason="node가 없어 JS 비교를 건너뜁니다.")
def test_js_step6():
    import random

    rng = random.Random(1)
    cfg = CalibrationConfig()
    seqs = []
    for k in range(12):
        seq = []
        for _ in range(40):
            r = rng.random()
            if r < 0.15:
                seq.append([])
            elif r < 0.4:
                seq.append([box(rng.uniform(40, 120), 300, area=rng.uniform(0.25, 0.35))])
            elif r < 0.7:
                seq.append([box(320, 300, area=rng.uniform(0.02, 0.9))])
            else:
                seq.append([box(rng.uniform(0, 640), rng.uniform(100, 400), w=rng.uniform(40, 300), h=rng.uniform(40, 470),
                                score=rng.choice([0.2, 0.9]))])
        seqs.append({"frames": calib_frames(), "seq": seq})
    seat = Seat()
    settings = {"scoreThreshold": 0.3, "nmsThreshold": 0.45, "roi": list(seat.roi), "minOverlap": 0.5, "method": "overlap"}
    fixed = [[box(rng.uniform(0, 640), rng.uniform(0, 480), w=rng.uniform(20, 500), h=rng.uniform(20, 480),
                  score=rng.choice([0.25, 0.6, 0.9])) for _ in range(rng.randint(0, 3))] for _ in range(300)]
    fixed[:6] = [[box(320, 300, area=0.3)], [], [box(320, 300, area=0.3)], [box(320, 300, area=0.3)], [], [box(320, 300, area=0.3)]]
    js = json.loads(subprocess.run([NODE, str(SCRIPT)], input=json.dumps({"drift": seqs, "settings": settings, "fixed": fixed}),
                                   capture_output=True, text=True, check=True).stdout)
    # 위치 변경 감지: Python과 같음
    for c, got in zip(seqs, js["drift"], strict=True):
        cal = calibrate(c["frames"], cfg)
        want = []
        for boxes in c["seq"]:
            flag = update_drift(cal, boxes, 640, 480, cfg)
            want.append([flag, cal.drift_count, cal.drift_reason])
        assert got == want
    # B 고정 면적: seat_rules Rule('area≥0.2')와 같음
    rule = Rule("area≥0.2", min_area=0.2)
    for boxes, got in zip(fixed, js["fixed"], strict=True):
        feats = [box_features(b["box"], b["score"], 640, 480, seat) for b in boxes]
        assert got == ("present" if rule_decide(feats, rule, 0.3)[0] else "absent")
    # 비교기: 보정 전 C unknown·안정화 없음, 보정 후 판정, 카메라 변경 시 unknown
    seq = js["seq"]
    assert [x["raw"]["C"] for x in seq] == ["unknown", "unknown", "unknown", "present", "absent", "unknown"]
    assert [x["stabilized"]["C"] for x in seq] == [None, None, None, "present", "present", None]
    assert [x["raw"]["A"] for x in seq] == ["present", "absent", "present", "present", "absent", "present"]
    assert seq[5]["cReason"] == "카메라 변경 - 재보정 필요"
    # 로그
    assert js["refused"]
    banned = ("image", "pixel", "tensor", "face", "landmark", "jpeg", "png")
    assert not any(b in c for c in js["columns"] for b in banned)
    assert js["csv_header"] == ",".join(js["columns"]) and js["csv_rows"] == 9
    sm = js["summary"]
    assert sm["inference"]["count"] == 8 and sm["inference"]["error_frames"] == 1 and sm["errors"] == {"inference_error": 1}
    assert sm["inference"]["interval_ms"]["p50"] == 500
    lat = sm["latency_after_marks"][0]
    assert lat["kind"] == "leave" and lat["A"]["raw_latency_s"] == 0 and lat["A"]["stabilized_latency_s"] == 0.5
    assert sm["by_condition"]["seated_normal"]["A"]["stab_wrong"] == 0
    assert sm["max_fps_from_processing"] == round(1000 / 45, 1)
    assert set(js["json_keys"]) == {"summary", "events", "marks", "columns", "frames"}
