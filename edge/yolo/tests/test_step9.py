"""STEP 9 E 시간 판정 후보(E-0 기존 / E-1·E-2·E-3 개선) 확인. 입력은 가상 E 프레임 판정 시퀀스(500 ms 간격)."""

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from seat_estate import new_confirm_state, update_confirm
from seat_step9 import synthetic
from seat_time_policy import CANDIDATES, new_policy_state, run_sequence, update_policy

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "js" / "step9.mjs"
P = {p.name: p for p in CANDIDATES}


def seq(*parts, start=0.0):
    out, t = [], start
    for raw, n in parts:
        for _ in range(n):
            out.append((raw, round(t, 3)))
            t += 0.5
    return out


def outs(s, name):
    return [o["output"] for o in run_sequence(s, P[name])]


@pytest.fixture(scope="module")
def syn():
    return synthetic()


def test_e0_is_exactly_the_existing_e_confirmation():
    s = seq(("present", 4), ("absent", 3), ("uncertain", 2), ("absent", 8), ("unavailable", 4), ("absent", 2), ("present", 2))
    st = new_confirm_state()
    old = [update_confirm(st, r, t, 3.0, 1.5)["output"] for r, t in s]
    assert outs(s, "E-0") == old


def test_momentary_detection_failure(syn):
    for n in (1, 2):
        for name in P:
            assert syn[f"착석 중 순간 검출 실패 {n}프레임"][name]["absent_confirmed_frames"] == 0
    three = syn["착석 중 순간 검출 실패 3프레임"]
    assert three["E-1"]["absent_confirmed_frames"] == 1          # 1초 후보는 3프레임(1초) 연속 실패를 이석으로 확정
    assert all(three[n]["absent_confirmed_frames"] == 0 for n in ("E-0", "E-2", "E-3"))


def test_short_and_long_uncertain(syn):
    short = syn["짧은 유보 후 정상"]
    assert short["E-0"]["uncertain_frames"] == 3                 # 기존: 유보 1프레임부터 바로 '유보' 표시
    for n in ("E-1", "E-2", "E-3"):
        assert short[n]["display_changes"] == 0                   # 개선: 2초 미만 유보는 착석 유지
    long = syn["긴 유보 60초"]
    for n in P:
        assert long[n]["absent_confirmed_frames"] == 0            # 유보가 길다는 이유로 이석 확정 안 함
        assert long[n]["final"] == "present"
    for n in ("E-1", "E-2", "E-3"):
        assert long[n]["uncertain_frames"] > 100                  # 이전 착석 상태를 무기한 유지하지 않음 (2초 뒤 유보 표시)
        assert long[n]["sequence"].startswith("P" * 14 + "u")


def test_sustained_absence_and_return(syn):
    x = syn["지속 이석 10초 후 복귀"]
    assert {n: x[n]["confirm_after_first_absent_s"] for n in P} == {"E-0": 3.0, "E-1": 1.0, "E-2": 1.5, "E-3": 2.0}
    for n in P:
        assert x[n]["final"] == "present" and x[n]["display_changes"] == 3
        assert x[n]["sequence"].endswith("A" + "P" * 10)        # 복귀는 첫 착석 프레임에 바로


def test_uncertain_mixed_into_absence(syn):
    alt = syn["이석 중 유보 섞임(번갈아)"]
    assert alt["E-0"]["absent_confirmed_frames"] == 0 and alt["E-0"]["display_changes"] > 15   # 기존: 확정 못 하고 흔들림
    assert {n: alt[n]["confirm_after_first_absent_s"] for n in ("E-1", "E-2", "E-3")} == {"E-1": 2.0, "E-2": 3.0, "E-3": 4.0}
    three = syn["이석 확정 뒤 유보 3초"]
    assert three["E-0"]["uncertain_frames"] == 6
    for n in ("E-1", "E-2", "E-3"):
        assert three[n]["uncertain_frames"] == 0 and three[n]["display_changes"] == 3   # 확정 이석 유지
    eight = syn["이석 확정 뒤 유보 8초"]
    for n in ("E-1", "E-2", "E-3"):
        assert 0 < eight[n]["uncertain_frames"] < 16              # 5초 넘으면 유보로 (이석 무기한 유지 안 함)


def test_repeated_transitions(syn):
    two = syn["반복 착석·이석(2초씩)"]
    assert two["E-3"]["absent_confirmed_frames"] == 0 and two["E-0"]["absent_confirmed_frames"] == 0
    assert two["E-1"]["absent_confirmed_frames"] == 10 and two["E-2"]["absent_confirmed_frames"] == 5
    four = syn["반복 착석·이석(4초씩)"]
    for n in P:
        assert four[n]["sequence"].count("PA") == 0 and four[n]["sequence"].count("AP") == 4


def test_camera_error_inference_gap_and_suspension(syn):
    cam = syn["카메라 오류 10초 (이석 중)"]
    for n in P:
        assert cam[n]["sequence"].count("x") == 20
    # 오류 10초는 세지 않는다: 확정까지 걸린 '세어진' 시간은 확정 시간과 같다
    assert cam["E-2"]["confirm_after_first_absent_s"] == pytest.approx(1.0 + 10.5 + 0.5)
    s = seq(("present", 4), ("absent", 2)) + [("unavailable", 3.0 + 0.5 * i) for i in range(10)] + seq(("absent", 2), start=8.0)
    r = run_sequence(s, P["E-2"])
    assert r[5]["absent_s"] == 0.5 and r[-2]["absent_s"] == 0.5 and r[-1]["absent_s"] == 1.0
    assert all(o["event"] is None for o in r[6:])
    gap = syn["추론 중단 12초 공백 후 absent 2프레임"]
    for n in P:
        assert gap[n]["absent_confirmed_frames"] == 0
    # 다음 프레임 간격이 커도 dt_cap(1초)만 센다
    r2 = run_sequence([("absent", 0.0), ("absent", 0.5), ("absent", 30.0)], P["E-3"])
    assert r2[-1]["absent_s"] == 1.5 and r2[-1]["output"] == "absent_pending"
    sus = syn["탭 비활성 중 absent"]
    for n in P:
        assert sus[n]["absent_confirmed_frames"] == 0 and sus[n]["final"] == "present"


def test_unavailable_keeps_evidence_and_resumes():
    st = new_policy_state()
    p = P["E-1"]
    update_policy(st, "present", 0.0, p)
    update_policy(st, "absent", 0.5, p)
    update_policy(st, "absent", 1.0, p)
    assert st["absent_s"] == 0.5
    update_policy(st, "absent", 1.5, p, suspended=True)
    assert st["output"] == "unavailable" and st["absent_s"] == 0.5
    update_policy(st, "absent", 9.0, p)          # 재개 첫 간격은 세지 않음
    assert st["absent_s"] == 0.5 and st["output"] == "absent_pending"
    update_policy(st, "absent", 9.5, p)
    assert st["output"] == "absent" and st["event"] == "absent_confirmed"


def run_js(payload):
    proc = subprocess.run([NODE, str(SCRIPT)], input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def close(a, b, tol=1e-6):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, abs_tol=tol)
    return a == b


@pytest.mark.skipif(NODE is None, reason="node 없음")
def test_js_parity_policies_comparator_and_log():
    cases = {
        "mixed": seq(("present", 4), ("absent", 3), ("uncertain", 2), ("absent", 8), ("uncertain", 12), ("absent", 1), ("present", 2)),
        "alt": seq(("present", 2), *[("absent", 1), ("uncertain", 1)] * 8, ("present", 2)),
        "unavail": seq(("present", 2), ("absent", 2)) + [("unavailable", 2.0 + 0.5 * i) for i in range(6)] + seq(("absent", 4), start=9.0),
        "gap": [("present", 0.0), ("absent", 0.5), ("absent", 20.0), ("absent", 20.5), ("uncertain", 21.0), ("absent", 40.0)],
        "suspend": seq(("present", 2)) + [("absent", 1.0 + 0.5 * i, True) for i in range(6)] + seq(("absent", 3), start=4.5),
    }
    js = run_js({"cases": cases})
    for name, s in cases.items():
        for p in CANDIDATES:
            st, py = new_policy_state(), []
            for item in s:
                x = update_policy(st, item[0], item[1], p, item[2] if len(item) > 2 else False)
                py.append({k: x[k] for k in ("output", "confirmed", "event", "absent_s", "uncertain_s")})
            assert close(py, js["policies"][name][p.name]), (name, p.name)

    # 비교기·로그: 후보 열·이벤트·요약, 탭 비활성 프레임은 시간 정지·판정 불가 구간을 닫지 않음
    cols = js["columns"]
    for k in ("E0", "E1", "E2", "E3"):
        assert {f"{k}_state", f"{k}_absent_s", f"{k}_uncertain_s", f"{k}_event"} <= set(cols)
    assert {"suspended", "policy_ms"} <= set(cols)
    for banned in ("image", "pixel", "tensor", "face", "video", "photo", "jpeg", "png"):
        assert not any(banned in c for c in cols)
    fr = js["frames"]
    assert [f["E1_state"] for f in fr] == ["present", "absent_pending", "absent_pending", "absent", "unavailable", "unavailable", "absent", "present"]
    assert [f["E0_state"] for f in fr][:4] == ["present", "absent_pending", "absent_pending", "absent_pending"]
    s = js["summary"]
    assert s["e_policies"]["E-1"]["absent_confirmed"] == 1 and s["e_policies"]["E-0"]["absent_confirmed"] == 0
    assert s["unavailable"]["periods"][0]["reason"] == "page_hidden"
    assert s["unavailable"]["periods"][0]["end_s"] == pytest.approx(3.5)   # 탭이 다시 보인 뒤 첫 프레임에서 종료
    assert s["policy_ms"]["n"] == len(fr)
    types = {e["type"] for e in js["events"]}
    assert {"e_policy_change", "e_policy_event"} <= types
    assert s["by_condition"]["away_side"]["E"]["policies"]["E-1"]["absent"] >= 2
