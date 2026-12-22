"""STEP 9: E 시간 판정 후보(E-0 기존 3초 / E-1 1초 / E-2 1.5초 / E-3 2초) 비교 — 실제 웹캠 로그 재생 + 합성 시퀀스.

    uv run python seat_step9.py ~/Downloads/webcam_test_2026-12-21T*.json   # → runs/step9/seat_step9.json

로그 사용 기준 (원본 로그는 읽기만 한다)
- STEP 8 로그(E_raw 열 있음): 기록된 E 프레임 판정을 그대로 입력으로 쓴다. 같은 로그 meta의 E 보정 결과로 박스를 다시 판정해 일치하는지 확인한다.
- STEP 7 로그(boxes 열 있음, E 없음): STEP 8과 같은 방식(기대기 로그 pre 구간 앞 10프레임으로 E-Single 보정)으로 E를 다시 계산한다.
  보정에 쓴 프레임은 평가에서 뺀다. E 임계값이 이 로그를 보고 설계되었으므로 공간 판정 자체는 독립 평가가 아니다(시간 정책 비교 목적).
- STEP 6 로그(boxes 없음): E를 재현할 수 없어 제외한다.
- 행동 전환 표시(mark)가 있는 로그가 없다. 그래서 '실제 이석 시점 기준 지연'은 계산하지 않고,
  ① raw 근거 기준 지연(조건 구간에서 첫 raw absent → 확정), ② 복귀 근거 기준 지연(마지막 이석 뒤 첫 raw present → 표시 present)만 낸다.
  구간(pre/target/post)은 seat_step8의 박스 기반 추정을 쓴다.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from seat_estate import EConfig, calibrate_e, decide_e
from seat_step8 import TARGET_EXPECTED, load
from seat_time_policy import CANDIDATES, TimePolicy, new_policy_state, update_policy

ROOT = Path(__file__).resolve().parent


def px(b, w, h):
    return {"box": [b["box"][0] * w, b["box"][1] * h, b["box"][2] * w, b["box"][3] * h], "score": b["score"]}


def e_raws(logs: list[dict]) -> tuple[dict, dict]:
    """로그별 E raw 판정. 반환: (raws, notes)"""
    cfg = EConfig()
    raws, notes = {}, {}
    step7 = [lg for lg in logs if not lg["has_e"]]
    calib_ex = set()
    prof7 = None
    if step7:
        first = next((lg for lg in step7 if lg["condition"] == "lean_back"), None)
        if first:
            W, H = first["frames"][0]["frame_w"], first["frames"][0]["frame_h"]
            pre = [i for i, f in enumerate(first["frames"]) if f["_phase"] == "pre"][:10]
            prof7 = calibrate_e({"normal": [{"size": [W, H], "boxes": [px(b, W, H) for b in first["frames"][i]["_boxes"]]} for i in pre]}, cfg, ["normal"])
            calib_ex = {(first["name"], i) for i in pre}
    for lg in logs:
        W, H = lg["frames"][0]["frame_w"], lg["frames"][0]["frame_h"]
        if lg["has_e"]:
            raws[lg["name"]] = [f["E_raw"] for f in lg["frames"]]
            prof = lg["meta"].get("e_profile")
            mism = None
            if prof and prof.get("status") == "ok":
                full = {**prof, "frame_size": [W, H]}
                mism = sum(decide_e([px(b, W, H) for b in f["_boxes"]], W, H, full, cfg)["state"] != f["E_raw"] for f in lg["frames"])
            notes[lg["name"]] = {"source": "logged E_raw (STEP 8)", "recompute_mismatch_frames": mism}
        else:
            raws[lg["name"]] = [decide_e([px(b, W, H) for b in f["_boxes"]], W, H, prof7, cfg)["state"] for f in lg["frames"]]
            notes[lg["name"]] = {"source": "recomputed E-Single (STEP 7 boxes)", "calibration_frames_excluded": sum(1 for n, _ in calib_ex if n == lg["name"])}
    return raws, notes, calib_ex


def replay(raw: list[str], ts: list[float], p: TimePolicy) -> list[dict]:
    st, out = new_policy_state(), []
    for r, t in zip(raw, ts):
        s = update_policy(st, r, t, p)
        out.append({"output": s["output"], "confirmed": s["confirmed"], "event": s["event"], "absent_s": s["absent_s"], "uncertain_s": s["uncertain_s"]})
    return out


def runs_of(seq: list[str], ts: list[float], state: str) -> list[float]:
    out, start = [], None
    for s, t in zip(seq + [None], ts + [ts[-1] if ts else 0]):
        if s == state and start is None:
            start = t
        elif s != state and start is not None:
            out.append(round(t - start, 2))
            start = None
    return out


def metrics(lg: dict, raw: list[str], out: list[dict], excluded: set) -> dict:
    fr = lg["frames"]
    ts = [f["t_s"] for f in fr]
    keep = [i for i in range(len(fr)) if (lg["name"], i) not in excluded]
    outs = [out[i]["output"] for i in keep]
    kts = [ts[i] for i in keep]
    expected_absent = TARGET_EXPECTED.get(lg["condition"]) == "absent"
    m = {"condition": lg["condition"], "frames": len(keep)}
    # 착석이어야 하는 프레임(pre/post 전체, 착석 조건이면 target 포함)에서 확정 이석
    pres_idx = [i for i in keep if fr[i]["_expected"] == "present"]
    m["seated_frames"] = len(pres_idx)
    m["false_absent_confirmed_frames"] = sum(out[i]["output"] == "absent" for i in pres_idx)
    m["false_absent_events"] = sum(out[i]["event"] == "absent_confirmed" for i in pres_idx)
    m["seated_pending_frames"] = sum(out[i]["output"] == "absent_pending" for i in pres_idx)
    m["seated_uncertain_frames"] = sum(out[i]["output"] == "uncertain" for i in pres_idx)
    m["absent_confirm_events"] = sum(out[i]["event"] == "absent_confirmed" for i in keep)
    m["confirmed_changes"] = sum(1 for a, b in zip(keep, keep[1:]) if out[a]["confirmed"] and out[b]["confirmed"] != out[a]["confirmed"])
    m["display_changes"] = sum(1 for a, b in zip(outs, outs[1:]) if a != b)
    tgt = [i for i in keep if fr[i]["_phase"] == "target"]
    if expected_absent and tgt:
        first_raw_absent = next((i for i in tgt if raw[i] == "absent"), None)
        conf = next((i for i in keep if i >= (first_raw_absent or 0) and out[i]["event"] == "absent_confirmed"), None) if first_raw_absent is not None else None
        m["latency_from_first_raw_absent_s"] = None if conf is None else round(ts[conf] - ts[first_raw_absent], 2)
        m["latency_from_est_target_start_s"] = None if conf is None else round(ts[conf] - ts[tgt[0]], 2)
        tout = [out[i]["output"] for i in tgt]
        m["target_absent_frames"] = tout.count("absent")
        m["target_present_frames"] = tout.count("present")
        m["target_pending_frames"] = tout.count("absent_pending")
        m["target_uncertain_frames"] = tout.count("uncertain")
        after = [i for i in tgt if conf is not None and i > conf]
        m["flips_after_confirm"] = sum(1 for a, b in zip(after, after[1:]) if out[a]["output"] != out[b]["output"])
        # 복귀: 마지막 확정 이석 뒤 첫 raw present → 표시 present
        post = [i for i in keep if fr[i]["_phase"] == "post"]
        rp = next((i for i in keep if conf is not None and i > conf and raw[i] == "present"), None)
        shown = next((i for i in keep if rp is not None and i >= rp and out[i]["output"] == "present"), None)
        m["return_latency_from_first_raw_present_s"] = None if shown is None else round(ts[shown] - ts[rp], 2)
        m["post_frames"] = len(post)
    m["uncertain_display_runs_s"] = runs_of(outs, kts, "uncertain")
    m["raw_uncertain_frames"] = sum(raw[i] == "uncertain" for i in keep)
    return m


def synthetic() -> dict:
    """로그에 없는 상황: 500 ms 간격 가상 E raw 시퀀스."""
    def seq(*parts, start=0.0):
        out, t = [], start
        for raw, n in parts:
            for _ in range(n):
                out.append((raw, round(t, 3)))
                t += 0.5
        return out
    cases = {
        "착석 중 순간 검출 실패 1프레임": seq(("present", 10), ("absent", 1), ("present", 10)),
        "착석 중 순간 검출 실패 2프레임": seq(("present", 10), ("absent", 2), ("present", 10)),
        "착석 중 순간 검출 실패 3프레임": seq(("present", 10), ("absent", 3), ("present", 10)),
        "짧은 유보 후 정상": seq(("present", 10), ("uncertain", 3), ("present", 10)),
        "긴 유보 60초": seq(("present", 10), ("uncertain", 120), ("present", 4)),
        "지속 이석 10초 후 복귀": seq(("present", 10), ("absent", 20), ("present", 10)),
        "이석 중 유보 섞임(번갈아)": seq(("present", 4), *[("absent", 1), ("uncertain", 1)] * 10, ("present", 4)),
        "이석 확정 뒤 유보 3초": seq(("present", 4), ("absent", 10), ("uncertain", 6), ("absent", 4), ("present", 4)),
        "이석 확정 뒤 유보 8초": seq(("present", 4), ("absent", 10), ("uncertain", 16), ("present", 4)),
        "반복 착석·이석(2초씩)": seq(*[("present", 4), ("absent", 4)] * 5, ("present", 4)),
        "반복 착석·이석(4초씩)": seq(*[("present", 8), ("absent", 8)] * 4, ("present", 4)),
    }
    # 카메라 오류: absent 1초 → 오류 10초(unavailable 프레임) → absent 계속
    cam = seq(("present", 4), ("absent", 3)) + [("unavailable", 3.5 + 0.5 * i) for i in range(20)] + [(r, t + 10) for r, t in seq(("absent", 6), start=3.5)]
    cases["카메라 오류 10초 (이석 중)"] = cam
    # 추론 중단: 프레임 없이 12초 공백 (착석 중 → 공백 → absent 2프레임)
    cases["추론 중단 12초 공백 후 absent 2프레임"] = seq(("present", 4)) + [("absent", 14.0), ("absent", 14.5)]
    # 탭 비활성(suspended) 동안 absent가 들어와도 세지 않음
    cases["탭 비활성 중 absent"] = seq(("present", 4)) + [("absent", 2.0 + 0.5 * i, True) for i in range(20)] + [("present", 12.5)]
    out = {}
    for name, s in cases.items():
        out[name] = {}
        for p in CANDIDATES:
            st, outs = new_policy_state(), []
            for item in s:
                r = update_policy(st, item[0], item[1], p, item[2] if len(item) > 2 else False)
                outs.append(r["output"])
            ts = [x[1] for x in s]
            conf = next((x[1] for x, o in zip(s, outs) if o == "absent"), None)
            first_abs = next((x[1] for x in s if x[0] == "absent"), None)
            out[name][p.name] = {
                "absent_confirmed_frames": outs.count("absent"), "uncertain_frames": outs.count("uncertain"),
                "pending_frames": outs.count("absent_pending"),
                "confirm_after_first_absent_s": None if conf is None or first_abs is None else round(conf - first_abs, 2),
                "display_changes": sum(1 for a, b in zip(outs, outs[1:]) if a != b),
                "final": outs[-1], "max_uncertain_run_s": max(runs_of(outs, ts, "uncertain"), default=0),
                "sequence": "".join({"present": "P", "absent": "A", "absent_pending": "p", "uncertain": "u", "unavailable": "x"}[o] for o in outs),
            }
    return out


def bench() -> dict:
    seq = [("present", 0.5 * i) for i in range(10)] + [("absent", 5 + 0.5 * i) for i in range(10)] + [("uncertain", 10 + 0.5 * i) for i in range(10)]
    res = {}
    for p in CANDIDATES:
        n = 20000
        st = new_policy_state()
        t0 = time.perf_counter()
        for k in range(n):
            r, t = seq[k % len(seq)]
            update_policy(st, r, t + 15 * (k // len(seq)), p)
        res[p.name] = round((time.perf_counter() - t0) / n * 1e6, 3)
    return {"python_us_per_frame": res, "note": "CPython 마이크로벤치마크(가상 시퀀스). 브라우저 측정은 README 참고."}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, default=ROOT / "runs" / "step9" / "seat_step9.json")
    args = ap.parse_args()
    logs, skipped = [], []
    for p in sorted(args.logs):
        d = json.loads(p.read_text(encoding="utf-8"))
        cols = d.get("columns", [])
        if "boxes" not in cols:
            skipped.append({"name": p.name, "reason": "박스 좌표 없음(STEP 6) → E 재현 불가"})
            continue
        lg = load(p)
        lg["has_e"] = "E_raw" in cols
        lg["meta"] = d["summary"]["meta"]
        logs.append(lg)
    raws, notes, excluded = e_raws(logs)
    result = {"note": __doc__.split("\n\n")[1].strip(), "skipped_logs": skipped, "candidates": [p.__dict__ for p in CANDIDATES], "logs": {}}
    for lg in logs:
        ts = [f["t_s"] for f in lg["frames"]]
        e = {"condition": lg["condition"], "original_condition": lg["original_condition"], "phases": lg["phases"], **notes[lg["name"]],
             "raw": "".join({"present": "P", "absent": "a", "uncertain": "u", "unavailable": "x"}[r] for r in raws[lg["name"]])}
        for p in CANDIDATES:
            out = replay(raws[lg["name"]], ts, p)
            e[p.name] = metrics(lg, raws[lg["name"]], out, excluded)
            e[p.name]["display"] = "".join({"present": "P", "absent": "A", "absent_pending": "p", "uncertain": "u", "unavailable": "x"}[o["output"]] for o in out)
        result["logs"][lg["name"]] = e
    agg = {}
    for p in CANDIDATES:
        ms = [v[p.name] for v in result["logs"].values()]
        lat = [m["latency_from_first_raw_absent_s"] for m in ms if "latency_from_first_raw_absent_s" in m]
        ret = [m["return_latency_from_first_raw_present_s"] for m in ms if m.get("return_latency_from_first_raw_present_s") is not None]
        unc = [r for m in ms for r in m["uncertain_display_runs_s"]]
        agg[p.name] = {
            "seated_frames": sum(m["seated_frames"] for m in ms),
            "false_absent_events": sum(m["false_absent_events"] for m in ms),
            "seated_pending_frames": sum(m["seated_pending_frames"] for m in ms),
            "seated_uncertain_frames": sum(m["seated_uncertain_frames"] for m in ms),
            "absent_logs": len(lat), "absent_confirmed_logs": sum(x is not None for x in lat),
            "latency_from_first_raw_absent_s": lat,
            "latency_median_s": statistics.median([x for x in lat if x is not None]) if any(x is not None for x in lat) else None,
            "return_latency_s": ret,
            "flips_after_confirm": sum(m.get("flips_after_confirm", 0) for m in ms),
            "confirmed_changes": sum(m["confirmed_changes"] for m in ms),
            "display_changes": sum(m["display_changes"] for m in ms),
            "uncertain_display_runs": len(unc), "uncertain_display_total_s": round(sum(unc), 2), "uncertain_display_max_s": max(unc, default=0),
            "target_absent_frames": sum(m.get("target_absent_frames", 0) for m in ms),
            "target_pending_frames": sum(m.get("target_pending_frames", 0) for m in ms),
            "target_uncertain_frames": sum(m.get("target_uncertain_frames", 0) for m in ms),
        }
    result["aggregate_real_logs"] = agg
    result["synthetic"] = synthetic()
    result["bench"] = bench()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("제외:", skipped and f"{len(skipped)}개 (STEP 6, 박스 없음)")
    for n, v in result["logs"].items():
        print(f"\n{n} [{v['condition']}] {v['source']} {('재계산 불일치 ' + str(v.get('recompute_mismatch_frames'))) if 'recompute_mismatch_frames' in v else ''}")
        print(f"   raw     {v['raw']}")
        for p in CANDIDATES:
            m = v[p.name]
            print(f"   {p.name} {m['display']}  착석중확정 {m['false_absent_events']} 지연 {m.get('latency_from_first_raw_absent_s')} 복귀 {m.get('return_latency_from_first_raw_present_s')} 확정후흔들림 {m.get('flips_after_confirm')}")
    print("\n집계:")
    for k, v in agg.items():
        print(" ", k, v)
    print("\n합성:")
    for name, v in result["synthetic"].items():
        print(" ", name)
        for k, x in v.items():
            print(f"     {k} {x['sequence']}  확정 {x['confirm_after_first_absent_s']} 유보최장 {x['max_uncertain_run_s']} 표시변경 {x['display_changes']}")
    print("\n", result["bench"])
    print("저장:", args.output)


if __name__ == "__main__":
    main()
