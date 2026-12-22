"""STEP 7 D 방식(자세 범위 보정·공간 판정·재보정 경고) 확인. 모든 박스는 가상 데이터.

카메라가 가까운 환경(정상 착석 박스가 화면의 약 86%)을 흉내 낸다. STEP 6 웹캠 로그에서 관찰된 크기 비율을 참고했지만
실제 사람·영상 데이터는 쓰지 않는다.
"""

import json
import math
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from seat_profile import ProfileConfig, calibrate_profile, decide_profile, new_drift_state, update_profile_drift

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "js" / "step7.mjs"
FW, FH = 640, 480


def nbox(cx, cy, w, h, score=0.9):
    """프레임 비율 중심·크기 → 픽셀 박스"""
    return {"box": [(cx - w / 2) * FW, (cy - h / 2) * FH, (cx + w / 2) * FW, (cy + h / 2) * FH], "score": score}


NORMAL = (0.5, 0.52, 0.92, 0.94)      # 면적 약 0.86
LEAN_BACK = (0.5, 0.5, 0.6, 0.62)     # 면적 약 0.37 (정상의 약 43%)
HEAD_DOWN = (0.5, 0.6, 0.9, 0.8)
LEAN_SIDE = (0.36, 0.55, 0.62, 0.85)
BACKGROUND = (0.8, 0.35, 0.12, 0.3)   # 작은 배경 인물(면적 0.036)


def frames(spec, n, jitter=0.004, extra=None):
    out = []
    for i in range(n):
        cx, cy, w, h = spec
        d = jitter * ((i % 3) - 1)
        boxes = [nbox(cx + d, cy, w, h)]
        if extra:
            boxes.append(nbox(*extra))
        out.append({"size": [FW, FH], "boxes": boxes})
    return out


def multi_frames():
    return {"normal": frames(NORMAL, 10, extra=BACKGROUND), "head_down": frames(HEAD_DOWN, 6),
            "lean_back": frames(LEAN_BACK, 6), "lean_side": frames(LEAN_SIDE, 6)}


def state(boxes, prof, cfg=ProfileConfig()):
    return decide_profile(boxes, FW, FH, prof, cfg)["state"]


def test_profile_single_vs_multi_and_region_warning():
    cfg = ProfileConfig()
    single = calibrate_profile({"normal": frames(NORMAL, 10, extra=BACKGROUND)}, cfg)
    multi = calibrate_profile(multi_frames(), cfg)
    assert single["status"] == multi["status"] == "ok"
    assert single["mode"] == "single" and multi["mode"] == "multi"
    assert multi["used_poses"] == ["normal", "head_down", "lean_back", "lean_side"]
    # 박스가 화면에 가까우면 좌석 영역은 전체 화면이 되지만, 판정에 쓰는 중심 구역은 전체 화면이 아니다
    assert single["region_full_frame"] and any("화면 전체" in w for w in single["warnings"])
    assert single["zone"]["cx"][1] - single["zone"]["cx"][0] < 0.5
    # 다중 자세: 기대기 최소 면적을 재서 허용 범위에 넣는다
    assert multi["ranges"]["area"][0] == pytest.approx(0.6 * 0.62, abs=0.01)
    lean_back = [nbox(*LEAN_BACK)]
    assert state(lean_back, multi) == "present"
    # 단일 자세: 기대기 범위를 모르므로 기본 허용폭(정상 면적의 40%)에 기대는 결과가 갈린다
    assert single["area_lo"] == pytest.approx(0.4 * 0.92 * 0.94, abs=0.01)


def test_d_decisions_expected_behaviour():
    prof = calibrate_profile(multi_frames(), ProfileConfig())
    seated = nbox(*NORMAL)
    assert state([seated], prof) == "present"
    assert state([nbox(*HEAD_DOWN)], prof) == "present"
    assert state([nbox(*LEAN_SIDE)], prof) == "present"
    # 좌석 영역 안에서 일어서기(중심이 위로, 키가 큼)
    assert state([nbox(0.5, 0.42, 0.7, 0.84)], prof) == "present"
    # 같은 사람 크기라도 좌석 밖(오른쪽)으로 나가면 absent
    assert state([nbox(0.9, 0.5, 0.2, 0.95)], prof) == "absent"
    # 의자 뒤쪽으로 이동(중심은 같고 매우 작음) → absent
    assert state([nbox(0.5, 0.45, 0.3, 0.45)], prof) == "absent"
    # 빈 좌석·배경 인물만 → absent, 사용자 착석 중 배경 인물 → present
    assert state([], prof) == "absent"
    assert state([nbox(*BACKGROUND)], prof) == "absent"
    assert state([nbox(0.5, 0.4, 0.2, 0.5)], prof) == "absent"   # 이석 중 뒤에 선 사람(중앙, 작음)
    assert state([seated, nbox(*BACKGROUND)], prof) == "present"
    # 해상도 변경·보정 전은 unknown (absent 아님)
    assert decide_profile([seated], 1280, 720, prof)["state"] == "unknown"
    assert decide_profile([seated], FW, FH, None)["state"] == "unknown"
    # chosen = 통과한 박스 중 가장 큰 것
    d = decide_profile([nbox(*BACKGROUND), seated], FW, FH, prof)
    assert d["chosen"] == 1 and d["boxes"][0]["checks"]["area"] is False


def test_calibration_target_rules():
    cfg = ProfileConfig()
    # 비슷한 크기의 사람이 둘 → 임의로 고르지 않고 실패
    twin = calibrate_profile({"normal": frames(NORMAL, 10, extra=(0.3, 0.5, 0.7, 0.9))}, cfg)
    assert twin["status"] == "failed" and "여러 명" in twin["reason"]
    # 작은 배경 인물은 보정을 막지 않는다
    assert calibrate_profile({"normal": frames(NORMAL, 10, extra=BACKGROUND)}, cfg)["status"] == "ok"
    # 추가 자세 수집 중 사용자 대신 다른 곳의 사람만 보이면 그 자세는 제외(정상 착석 기준 박스와 겹치지 않음)
    f = {"normal": frames((0.45, 0.55, 0.4, 0.6), 10), "lean_side": frames((0.9, 0.5, 0.15, 0.5), 6)}
    p = calibrate_profile(f, cfg)
    assert p["status"] == "ok" and not p["poses"]["lean_side"]["used"] and p["poses"]["lean_side"]["unlinked"] == 6
    # 정상 착석 중 크게 흔들리면 실패
    shaky = [{"size": [FW, FH], "boxes": [nbox(0.5, 0.52, 0.92 if i % 2 else 0.5, 0.94)]} for i in range(10)]
    assert calibrate_profile({"normal": shaky}, cfg)["status"] == "failed"
    # 사람 없음 → 실패
    assert calibrate_profile({"normal": [{"size": [FW, FH], "boxes": []}] * 10}, cfg)["status"] == "failed"


def test_profile_drift_warning_and_clear():
    cfg = ProfileConfig()
    prof = calibrate_profile(multi_frames(), cfg)
    st = new_drift_state()
    # 기대기·이탈(작은 박스)·사람 없음은 경고를 만들지 않는다
    for boxes in [[nbox(*LEAN_BACK)]] * 80 + [[nbox(0.5, 0.45, 0.3, 0.45)]] * 80 + [[]] * 10:
        update_profile_drift(st, boxes, FW, FH, prof, cfg)
        assert not st["warning"]
    # 같은 크기 사람이 계속 구역 밖 → shift (shift_frames 연속)
    side = [nbox(0.9, 0.5, 0.5, 0.95)]
    events = [update_profile_drift(st, side, FW, FH, prof, cfg)["last_event"] for _ in range(cfg.shift_frames)]
    assert events[-1] == "warn" and events.count("warn") == 1 and st["warning_reason"] == "shift"
    # 정상 범위로 돌아오면 clear_frames 연속 후 해제
    ev = [update_profile_drift(st, [nbox(*NORMAL)], FW, FH, prof, cfg)["last_event"] for _ in range(cfg.clear_frames)]
    assert ev[-1] == "clear" and not st["warning"]
    # 카메라가 가까워짐(구역 안, 면적이 최대의 1.5배 초과) → size_large, drift_frames 연속
    big = calibrate_profile({"normal": frames((0.5, 0.5, 0.5, 0.5), 10)}, cfg)
    st2 = new_drift_state()
    ev2 = [update_profile_drift(st2, [nbox(0.5, 0.5, 0.75, 0.75)], FW, FH, big, cfg)["last_event"] for _ in range(cfg.drift_frames)]
    assert ev2[-1] == "warn" and st2["warning_reason"] == "size_large"


def run_js(payload):
    proc = subprocess.run([NODE, str(SCRIPT)], input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def close(a, b, tol=1e-4):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, abs_tol=tol)
    return a == b


@pytest.mark.skipif(NODE is None, reason="node 없음")
def test_js_parity_profile_decision_drift_and_log():
    cfg = ProfileConfig()
    cases = {
        "multi": multi_frames(),
        "single": {"normal": frames(NORMAL, 10, extra=BACKGROUND)},
        "twin": {"normal": frames(NORMAL, 10, extra=(0.3, 0.5, 0.7, 0.9))},
        "unlinked": {"normal": frames((0.45, 0.55, 0.4, 0.6), 10), "lean_side": frames((0.9, 0.5, 0.15, 0.5), 6)},
    }
    probes = [[nbox(*NORMAL)], [nbox(*LEAN_BACK)], [nbox(*LEAN_SIDE)], [nbox(0.9, 0.5, 0.2, 0.95)], [nbox(*BACKGROUND)],
              [nbox(*BACKGROUND), nbox(*NORMAL)], [nbox(0.5, 0.45, 0.3, 0.45)], []]
    drift_seq = [[nbox(*LEAN_BACK)]] * 30 + [[]] * 3 + [[nbox(0.9, 0.5, 0.5, 0.95)]] * 62 + [[nbox(*NORMAL)]] * 8
    js = run_js({"cases": cases, "probes": probes, "drift": drift_seq})
    for name, fr in cases.items():
        py = calibrate_profile(fr, cfg)
        assert close(py, js["profiles"][name]), name
        if py["status"] == "ok":
            for i, b in enumerate(probes):
                d = decide_profile(b, FW, FH, py, cfg)
                assert d["state"] == js["decisions"][name][i]["state"] and d["chosen"] == js["decisions"][name][i]["chosen"]
                assert close(d["boxes"], js["decisions"][name][i]["boxes"])
    prof = calibrate_profile(cases["multi"], cfg)
    st = new_drift_state()
    py_drift = [dict(update_profile_drift(st, b, FW, FH, prof, cfg)) for b in drift_seq]
    assert py_drift == js["drift"]

    # 비교기·로그: A/B/C 판정은 그대로, D 열 추가, 판정 불가 구간은 정상 주기 통계에서 제외, 영상 관련 열 없음
    cmp = js["comparator"]
    assert [c["raw"]["D"] for c in cmp] == ["unknown", "present", "absent", "present"]
    assert [c["stabilized"]["D"] for c in cmp] == [None, "present", "present", "present"]
    assert cmp[1]["chosen"]["D"] == 0 and cmp[2]["chosen"]["D"] is None
    assert all(set(c["raw"]) == {"A", "B", "C", "D", "E"} for c in cmp)  # STEP 8: E 열 추가(A~D는 그대로)
    s = js["summary"]
    assert s["unavailable"]["total_s"] == pytest.approx(3.0) and len(s["unavailable"]["periods"]) == 1
    assert s["unavailable"]["periods"][0]["reason"].startswith("camera_error")
    assert s["inference"]["interval_ms"]["max"] == 500  # 오류 구간을 지난 간격(3.5초)은 빠진다
    assert s["method_ms"]["D"]["n"] == s["inference"]["count"]
    cols = js["columns"]
    for banned in ("image", "pixel", "tensor", "face", "video", "photo", "jpeg", "png"):
        assert not any(banned in c for c in cols)
    assert {"D_raw", "D_stab", "chosen_D", "boxes", "D_warning", "D_ms"} <= set(cols)
    assert js["boxes_string"] == "0.5 0.25 0.75 0.75 0.9"
    assert js["by_condition"]["seated_normal"]["D"]["unknown_reasons"] == {"보정 전": 1}


def test_step7_photo_simulation_leave_one_out_and_unknown():
    """사진 시뮬레이션: 판정할 사진은 보정에 쓰지 않고, 같은 그룹에 정상 착석 사진이 없으면 C·D는 unknown."""
    from seat_step7 import calibrations, decide_all, summarize

    def sample(i, g, label, tags, boxes):
        return {"image_id": f"{g}_{i:02d}", "group": g, "label": label, "tags": tags, "size": [FW, FH], "boxes": boxes}

    s = [sample(i, "g1", "seated", ["normal"], [nbox(0.5 + 0.005 * i, 0.55, 0.5, 0.8)]) for i in range(4)]
    s += [sample(10, "g1", "seated", ["head_down"], [nbox(0.5, 0.62, 0.5, 0.65)]),
          sample(11, "g1", "empty", ["person_outside_roi"], [nbox(0.78, 0.5, 0.2, 0.9)]),
          sample(12, "g1", "empty", ["empty_seat"], []),
          sample(0, "g2", "seated", ["side_view"], [nbox(0.5, 0.5, 0.5, 0.8)])]
    prep = calibrations(s)
    rows = {r["image_id"]: r for r in decide_all(prep, ProfileConfig())}
    one = next(p for p in prep if p["sample"]["image_id"] == "g1_00")
    assert len(one["pools"]["normal"]) == 3   # 자기 자신 제외
    assert rows["g2_00"]["C"] is None and rows["g2_00"]["D_multi"] is None
    assert rows["g1_11"]["A"] is True and rows["g1_11"]["D_multi"] is False
    assert rows["g1_12"]["D_single"] is False
    summ = summarize(list(rows.values()))
    assert summ["unknown"]["D_multi"] == 1 and summ["decidable_all_methods"] == 7
