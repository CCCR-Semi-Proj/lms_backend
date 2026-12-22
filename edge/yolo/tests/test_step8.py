"""STEP 8 E 방식(자세별 독립 프로필·박스별 근거·판정 유보·시간 기반 이석 확정·재보정 경고) 확인. 모든 박스는 가상 데이터.

크기·위치는 STEP 7 웹캠 로그에서 관찰된 비율(정상 착석 면적 약 0.89, 기대기 약 0.32·종횡비 유지, 의자 뒤 좁은 박스)을
참고해 만든 가상 박스다. 실제 사람·영상 데이터는 쓰지 않는다.
"""

import json
import math
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from seat_estate import (EConfig, box_verdict, calibrate_e, decide_e, new_confirm_state, new_e_drift_state, update_confirm,
                         update_e_drift)

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "js" / "step8.mjs"
FW, FH = 640, 480


def nbox(cx, cy, w, h, score=0.9):
    return {"box": [(cx - w / 2) * FW, (cy - h / 2) * FH, (cx + w / 2) * FW, (cy + h / 2) * FH], "score": score}


NORMAL = (0.48, 0.515, 0.93, 0.955)      # 면적 약 0.89
LEAN_BACK = (0.49, 0.70, 0.53, 0.60)     # 면적 약 0.32, 종횡비 약 0.88 (정상과 비슷)
BEHIND = (0.48, 0.56, 0.40, 0.85)        # 의자 뒤에 선 사람: 좁고 김 (종횡비 약 0.47)
BEHIND_SMALL = (0.42, 0.68, 0.28, 0.60)  # 더 뒤쪽 (면적 약 0.17)
SIDE = (0.80, 0.50, 0.42, 0.99)          # 좌석 옆에 선 사람
STAND = (0.50, 0.50, 0.70, 1.00)         # 좌석 안에서 일어섬 (면적 0.70)
HEAD_DOWN = (0.48, 0.60, 0.90, 0.80)
LEAN_SIDE = (0.38, 0.55, 0.70, 0.88)
BACKGROUND = (0.05, 0.70, 0.10, 0.25)    # 왼쪽 작은 배경 박스(물체·멀리 있는 사람)
EDGE_PART = (0.85, 0.6, 0.30, 0.75)      # 화면 오른쪽 가장자리에 걸려 잘린 사람 일부 (근거 부족)
FAR = (0.5, 0.55, 0.4, 0.5)              # 카메라가 먼 환경의 정상 착석 (재보정 경고 확인용)
FAR_MOVED = (0.75, 0.55, 0.4, 0.5)       # 같은 크기·모양이 좌석 범위 밖 (카메라 방향이 바뀐 것처럼)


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


def single():
    return calibrate_e({"normal": frames(NORMAL, 10, extra=BACKGROUND)}, EConfig(), ["normal"])


def multi():
    return calibrate_e({"normal": frames(NORMAL, 10, extra=BACKGROUND), "head_down": frames(HEAD_DOWN, 6),
                        "lean_back": frames(LEAN_BACK, 6), "lean_side": frames(LEAN_SIDE, 6)}, EConfig())


def st(boxes, prof):
    return decide_e(boxes, FW, FH, prof)["state"]


def test_calibration_reports_requested_used_and_missing_poses():
    empty = [{"size": [FW, FH], "boxes": []}] * 6
    p = calibrate_e({"normal": frames(NORMAL, 10), "lean_back": [], "lean_side": empty},
                    EConfig(), ["normal", "head_down", "lean_back", "lean_side"])
    assert p["status"] == "ok" and p["mode"] == "single"
    assert p["requested_poses"] == ["normal", "head_down", "lean_back", "lean_side"]
    assert p["used_poses"] == ["normal"]
    # 실패·건너뜀이 조용히 사라지지 않고 이유와 함께 남는다
    assert p["missing_poses"] == ["head_down", "lean_back", "lean_side"]
    assert p["poses"]["head_down"]["status"] == "skipped" and p["poses"]["lean_back"]["status"] == "skipped"
    assert p["poses"]["lean_side"]["status"] == "failed" and "대상 박스" in p["poses"]["lean_side"]["reason"]
    assert "누락 자세" in p["reason"]
    m = multi()
    assert m["mode"] == "multi" and m["used_poses"] == ["normal", "head_down", "lean_back", "lean_side"] and not m["missing_poses"]
    # 추가 자세가 정상과 거의 같으면(자세를 실제로 안 바꿨을 가능성) 경고
    same = calibrate_e({"normal": frames(NORMAL, 10), "lean_back": frames(NORMAL, 6)}, EConfig())
    assert same["poses"]["lean_back"]["status"] == "ok" and same["warnings"]
    # 정상 착석 실패: 비슷한 크기 두 사람
    twin = calibrate_e({"normal": frames(NORMAL, 10, extra=(0.3, 0.5, 0.7, 0.9))}, EConfig())
    assert twin["status"] == "failed" and "여러 명" in twin["reason"] and twin["missing_poses"] == ["normal"]
    assert calibrate_e({"normal": frames(NORMAL, 2)}, EConfig())["status"] == "failed"


def test_e_single_separates_lean_back_from_behind_side_and_absent():
    p = single()
    assert st([nbox(*NORMAL)], p) == "present"
    assert st([nbox(*LEAN_BACK)], p) == "present"                 # 비율 유지 축소 (기대기)
    assert decide_e([nbox(*LEAN_BACK)], FW, FH, p)["reason"] == "shrunk_proportional"
    assert st([nbox(*STAND)], p) == "present"                     # 좌석 안 일어서기 = 착석
    assert st([nbox(*HEAD_DOWN)], p) == "present"
    assert st([nbox(*BEHIND)], p) == "absent"                     # 의자 뒤 좁은 박스
    assert decide_e([nbox(*BEHIND)], FW, FH, p)["reason"] == "narrow_small"
    assert st([nbox(*BEHIND_SMALL)], p) == "absent"
    assert st([nbox(*SIDE)], p) == "absent"
    assert st([nbox(*BACKGROUND)], p) == "absent"                 # 빈 좌석 + 작은 배경 박스
    assert st([], p) == "absent"
    assert st([nbox(*EDGE_PART)], p) == "uncertain"               # 화면 가장자리에 걸린 일부: 근거 부족
    assert st([nbox(0.5, 0.5, 0.6, 0.62, score=0.2)], p) == "absent"   # 점수 미달은 무시


def test_each_box_is_evaluated_not_only_the_largest():
    p = single()
    # 큰 박스(좌석 옆 사람)가 이석 근거여도, 작은 박스가 착석 근거면 present
    d = decide_e([nbox(*SIDE), nbox(*LEAN_BACK)], FW, FH, p)
    assert d["state"] == "present" and d["chosen"] == 1
    assert [v["verdict"] for v in d["boxes"]] == ["reject", "match"]
    # 착석 근거 없음 + 근거 부족 박스 → uncertain (absent 아님)
    assert st([nbox(*SIDE), nbox(*EDGE_PART)], p) == "uncertain"


def test_e_multi_lean_back_profile_does_not_accept_person_behind_chair():
    """회귀: 작은 자세(기대기) 프로필 기준으로 모양 검사를 면제하면 의자 뒤 좁은 박스가 통과했다."""
    m = multi()
    assert box_verdict(nbox(*LEAN_BACK)["box"], 0.9, FW, FH, m)["matches"] == ["lean_back"]
    for spec in (BEHIND, BEHIND_SMALL, (0.48, 0.56, 0.47, 0.85)):
        v = box_verdict(nbox(*spec)["box"], 0.9, FW, FH, m)
        assert v["verdict"] == "reject" and "lean_back" not in v["matches"], spec


def test_unavailable_when_not_calibrated_or_resolution_changed():
    assert decide_e([nbox(*NORMAL)], FW, FH, None)["state"] == "unavailable"
    p = single()
    d = decide_e([nbox(*NORMAL)], 1280, 720, p)
    assert d["state"] == "unavailable" and d["needs_recalibration"]
    bad = calibrate_e({"normal": frames(NORMAL, 2)}, EConfig())
    assert decide_e([nbox(*NORMAL)], FW, FH, bad)["state"] == "unavailable"


def run_confirm(seq, confirm_s):
    s, out = new_confirm_state(), []
    for raw, t in seq:
        update_confirm(s, raw, t, confirm_s)
        out.append((s["output"], s["absent_run_s"], s["event"]))
    return out


def test_time_based_absent_confirmation():
    seq = [("present", 0.0)] + [("absent", 0.5 * i) for i in range(1, 9)]   # 0.5 ~ 4.0 s
    out = run_confirm(seq, 3.0)
    assert out[0] == ("present", 0.0, "present")
    assert [o[0] for o in out[1:7]] == ["absent_pending"] * 6               # 0, 0.5 … 2.5 s
    assert out[7] == ("absent", 3.0, "absent_confirmed")
    assert out[8][0] == "absent" and out[8][2] is None
    for c, n in ((1.0, 3), (2.0, 5), (5.0, None)):   # 확정 시간이 길수록 늦게 확정 (5초는 이 4초 구간에서 미확정)
        r = run_confirm(seq, c)
        assert next((i for i, o in enumerate(r) if o[0] == "absent"), None) == n, c
    # 오류(unavailable) 시간은 세지 않는다: 1초 absent → 10초 오류 → 복구 후 absent 이어짐
    seq2 = [("absent", 0.0), ("absent", 0.5), ("absent", 1.0), ("unavailable", 1.5), ("unavailable", 11.0),
            ("absent", 11.5), ("absent", 12.0), ("absent", 12.5)]
    r2 = run_confirm(seq2, 3.0)
    assert r2[3][0] == "unavailable" and r2[2][1] == 1.0
    assert r2[5][1] == 1.0 and r2[6][1] == 1.5 and r2[7][0] == "absent_pending"
    # 프레임 사이가 길면(추론 지연) dt_cap만큼만 더한다
    r3 = run_confirm([("absent", 0.0), ("absent", 10.0)], 3.0)
    assert r3[1][1] == 1.5 and r3[1][0] == "absent_pending"
    # 유보는 연속을 끊고, 아무리 길어도 absent로 바뀌지 않는다
    seq4 = [("absent", 0.0), ("absent", 2.0)] + [("uncertain", 2.5 + 0.5 * i) for i in range(120)] + [("absent", 63.0)]
    r4 = run_confirm(seq4, 3.0)
    assert all(o[0] == "uncertain" for o in r4[2:-1])
    assert r4[-1] == ("absent_pending", 0.0, None)
    # 복귀는 바로 반영
    r5 = run_confirm([("absent", 0.0), ("absent", 1.0), ("absent", 2.0), ("absent", 3.0), ("present", 3.5)], 1.0)
    assert r5[-1] == ("present", 0.0, "present")


def test_recalibration_warning_separate_and_clears():
    p = single()
    cfg = EConfig()
    s = new_e_drift_state()
    # 기대기·좌우 기울임·사람 없음·좁은 박스는 경고 후보가 아니다
    for b in [[nbox(*LEAN_BACK)]] * 40 + [[]] * 5 + [[nbox(*LEAN_SIDE)]] * 40 + [[nbox(*BEHIND)]] * 40:
        update_e_drift(s, b, FW, FH, p, cfg)
        assert not s["warning"] and s["reason"] is None
    # 정상 박스가 화면의 약 90%면 같은 크기 박스가 잘리지 않고 좌석 밖으로 갈 수 없다 → shift 경고가 생기지 않는다(한계)
    for _ in range(cfg.shift_frames):
        update_e_drift(s, [nbox(0.82, 0.52, 0.62, 0.64)], FW, FH, p, cfg)
    assert not s["warning"]
    # 카메라가 먼 환경: 같은 크기·모양의 사람이 좌석 범위 밖(카메라 방향 변경 흉내) shift_frames 연속 → 경고
    far = calibrate_e({"normal": frames(FAR, 10)}, cfg)
    s = new_e_drift_state()
    ev = [update_e_drift(s, [nbox(*FAR_MOVED)], FW, FH, far, cfg)["last_event"] for _ in range(cfg.shift_frames)]
    assert ev[-1] == "warn" and s["warning_reason"] == "shift" and ev.count("warn") == 1
    # 일시적 변화가 풀리면(판정 근거 있는 정상 범위 clear_frames 연속) 해제
    ev2 = [update_e_drift(s, [nbox(*FAR)], FW, FH, far, cfg)["last_event"] for _ in range(cfg.clear_frames)]
    assert ev2[-1] == "clear" and not s["warning"]
    # 경고는 판정과 별개: 경고 중에도 판정은 그대로 계산
    assert st([nbox(*NORMAL)], p) == "present"
    # 카메라가 먼 환경에서 좌석 안 큰 박스(카메라가 가까워짐) → size_large
    s2 = new_e_drift_state()
    ev3 = [update_e_drift(s2, [nbox(0.5, 0.5, 0.7, 0.9)], FW, FH, far, cfg)["last_event"] for _ in range(cfg.drift_frames)]
    assert ev3[-1] == "warn" and s2["warning_reason"] == "size_large"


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
def test_js_parity_e_calibration_decision_confirm_drift_and_browser_flow():
    cfg = EConfig()
    cases = {
        "single": ({"normal": frames(NORMAL, 10, extra=BACKGROUND)}, ["normal"]),
        "multi": ({"normal": frames(NORMAL, 10, extra=BACKGROUND), "head_down": frames(HEAD_DOWN, 6),
                   "lean_back": frames(LEAN_BACK, 6), "lean_side": frames(LEAN_SIDE, 6)}, ["normal", "head_down", "lean_back", "lean_side"]),
        "missing": ({"normal": frames(NORMAL, 10), "lean_back": [], "lean_side": [{"size": [FW, FH], "boxes": []}] * 6},
                    ["normal", "head_down", "lean_back", "lean_side"]),
        "far": ({"normal": frames(FAR, 10)}, ["normal"]),
        "twin": ({"normal": frames(NORMAL, 10, extra=(0.3, 0.5, 0.7, 0.9))}, ["normal"]),
    }
    probes = [[nbox(*x)] for x in (NORMAL, LEAN_BACK, BEHIND, BEHIND_SMALL, SIDE, STAND, HEAD_DOWN, LEAN_SIDE, BACKGROUND, EDGE_PART)]
    probes += [[], [nbox(*SIDE), nbox(*LEAN_BACK)], [nbox(*SIDE), nbox(*EDGE_PART)], [nbox(0.5, 0.5, 0.6, 0.62, score=0.2)]]
    confirm_seq = ([("present", 0.0)] + [("absent", 0.5 * i) for i in range(1, 6)] + [("unavailable", 3.0), ("unavailable", 9.0)]
                   + [("absent", 9.5 + 0.5 * i) for i in range(5)] + [("uncertain", 12.5), ("absent", 13.0), ("absent", 20.0), ("present", 20.5)])
    drift_seq = [[nbox(*FAR)]] * 10 + [[]] * 2 + [[nbox(*FAR_MOVED)]] * 62 + [[nbox(*FAR)]] * 8 + [[nbox(0.5, 0.5, 0.7, 0.9)]] * 22
    js = run_js({"cases": {k: {"frames": v[0], "requested": v[1]} for k, v in cases.items()}, "probes": probes,
                 "confirm": confirm_seq, "drift": drift_seq,
                 "flow": {"normal": frames(NORMAL, 10)[0], "lean_back": frames(LEAN_BACK, 1)[0], "behind": frames(BEHIND, 1)[0],
                          "head_down": frames(HEAD_DOWN, 1)[0], "lean_side": frames(LEAN_SIDE, 1)[0],
                          "bad_side": {"size": [FW, FH], "boxes": []}, "twin": frames(NORMAL, 1, extra=(0.3, 0.5, 0.7, 0.9))[0],
                          "edge": frames(EDGE_PART, 1)[0]}})
    profs = {}
    for name, (fr, req) in cases.items():
        py = calibrate_e(fr, cfg, req)
        profs[name] = py
        assert close(py, js["profiles"][name]), name
        if py["status"] == "ok":
            for i, b in enumerate(probes):
                d = decide_e(b, FW, FH, py, cfg)
                j = js["decisions"][name][i]
                assert d["state"] == j["state"] and d["reason"] == j["reason"] and d["chosen"] == j["chosen"], (name, i)
                assert close(d["boxes"], j["boxes"]), (name, i)
    for c in (1, 2, 3, 5):
        s = new_confirm_state()
        py = [dict(update_confirm(s, raw, t, c, cfg.dt_cap_s)) for raw, t in confirm_seq]
        assert close(py, js["confirm"][str(c)]), c
    s = new_e_drift_state()
    py_drift = [dict(update_e_drift(s, b, FW, FH, profs["far"], cfg)) for b in drift_seq]
    assert py_drift == js["drift"]
    assert [d["last_event"] for d in py_drift].count("warn") == 2 and [d["last_event"] for d in py_drift].count("clear") == 1

    # 브라우저 보정 흐름(ECalibrator): 자세별 즉시 결과, 건너뜀·실패는 누락으로 남고, 누락 자세만 다시 수집
    f = js["flow"]
    assert f["single"]["state"] == "ok" and f["single"]["mode"] == "single" and f["single"]["used"] == ["normal"]
    assert f["multi_first"]["state"] == "ok"
    assert f["multi_first"]["used"] == ["normal", "lean_back"]
    assert f["multi_first"]["missing"] == ["head_down", "lean_side"]
    assert f["multi_first"]["pose_results"]["head_down"]["status"] == "skipped"
    assert f["multi_first"]["pose_results"]["lean_side"]["status"] == "failed"
    assert f["after_retry"]["missing"] == [] and f["after_retry"]["retries"] == 1
    assert f["after_retry"]["used"] == ["normal", "head_down", "lean_back", "lean_side"]
    assert f["normal_fail"]["state"] == "failed" and f["normal_fail"]["pose_results"]["normal"]["status"] == "failed"
    assert "e_pose_result" in f["event_types"] and "e_profile_result" in f["event_types"] and "e_profile_retry" in f["event_types"]

    # 비교기·로그: A~D는 그대로, E 열·상태·확정 비교·유보 집계 추가, 오류 구간은 이석 시간에서 제외, 영상 관련 열 없음
    cmp = js["comparator"]
    assert [c["raw"]["E"] for c in cmp] == ["unavailable", "present", "absent", "absent", "absent", "absent", "absent", "absent", "absent", "uncertain"]
    assert [c["stabilized"]["E"] for c in cmp][:3] == ["unavailable", "present", "absent_pending"]
    assert cmp[8]["stabilized"]["E"] == "absent" and cmp[8]["e"]["event"] == "absent_confirmed"
    assert cmp[9]["stabilized"]["E"] == "uncertain"
    assert cmp[1]["chosen"]["E"] == 0 and cmp[2]["e"]["by_confirm"]["1"] == "absent_pending"
    assert all(set(c["raw"]) == {"A", "B", "C", "D", "E"} for c in cmp)
    cols = js["columns"]
    for banned in ("image", "pixel", "tensor", "face", "video", "photo", "jpeg", "png"):
        assert not any(banned in c for c in cols)
    assert {"E_raw", "E_stab", "E_reason", "E_absent_run_s", "E_conf1", "E_conf5", "E_stab3", "E_verdicts", "E_ms", "E_warning"} <= set(cols)
    s = js["summary"]
    assert s["method_ms"]["E"]["n"] == s["inference"]["count"]
    es = s["e_states"]
    assert es["absent_confirmed_events"] == 1 and es["runs_s"]["uncertain"]["count"] == 1
    assert s["unavailable"]["total_s"] == pytest.approx(3.0)
    # 오류 3초 동안 이석 시간이 늘지 않았다: 오류 전 0.5초 + 복구 후 프레임들
    assert js["absent_run_after_error"] == pytest.approx(1.0)
    e = js["by_condition"]["away_behind"]["E"]
    assert e["by_confirm"]["1"]["absent"] >= e["by_confirm"]["5"]["absent"]
    assert "raw_uncertain" in e and "stab3" in e


def test_step8_log_loader_segments_and_reclassifies(tmp_path):
    """로그 재분석: 표시 없는 로그를 pre/transition/target/post로 나누고, 지정 파일은 분석에서만 재분류(원본 불변)."""
    from seat_step8 import RECLASSIFY, load

    def row(t, boxes):
        return {"t_s": t, "condition": "leave_full", "frame_w": FW, "frame_h": FH, "error": None,
                "boxes": ";".join(" ".join(str(round(v, 4)) for v in (b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2, 0.9)) for b in boxes)}
    fr = [row(0.5 * i, [NORMAL]) for i in range(6)] + [row(3 + 0.5 * i, [BEHIND]) for i in range(10)] + [row(8 + 0.5 * i, [NORMAL]) for i in range(5)]
    name = next(iter(RECLASSIFY))
    p = tmp_path / name
    raw = json.dumps({"summary": {"meta": {}}, "frames": fr})
    p.write_text(raw, encoding="utf-8")
    lg = load(p)
    assert lg["condition"] == "away_behind_far" and lg["original_condition"] == "leave_full"
    assert lg["phases"] == {"pre": 6, "transition": 4, "target": 6, "post": 5}
    assert [f["_expected"] for f in lg["frames"]][:7] == ["present"] * 6 + [None]
    assert p.read_text(encoding="utf-8") == raw
