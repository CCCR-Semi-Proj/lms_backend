"""STEP 8: STEP 7 웹캠 로그 공간 특징 분석 + A/B/C/D/E-Single/E-Multi 비교 (로그·사진, 참고값).

로그 파일은 사용자 다운로드 폴더에 두고 경로만 받는다(원본 로그는 읽기만 하고 수정·복사하지 않음).

    uv run python seat_step8.py ~/Downloads/webcam_test_2026-12-21T08-*.json   # → runs/step8/seat_step8.json

구간(phase) 추정 — 로그에 행동 전환 표시(mark)가 없으므로 정답 라벨이 아니라 추정이다:
- 테스트는 '착석 → 조건 행동 → 착석 복귀' 순서로 진행되었다고 보고, 가장 큰 박스가 정상 착석처럼 보이는 프레임
  (면적 ≥ 0.75, 중심 x 0.35~0.65)이 처음·끝에서 이어지는 구간을 pre/post(착석, 기대 present)로 둔다.
- 그 사이 첫 2프레임·마지막 2프레임은 transition(전환, 평가 제외), 나머지는 target(조건 행동, 기대는 조건별).
- 마지막 leave_full 로그(…T08-24-55)는 사용자가 좌석 뒤로 이동한 테스트라 away_behind_far(좌석 뒤 이동)로 재분류한다.

E 보정(로그 재생용):
- 정상 착석: 첫 로그(lean_back, …T08-13-37)의 pre 구간 앞 10프레임. 이 10프레임은 평가에서 뺀다.
- E-Multi(부분): 위 정상 착석 + 같은 로그 target 구간 앞 6프레임을 '의자에 기대기' 보정으로 사용(평가에서 뺌).
  같은 로그로 보정과 평가를 하므로 E-Multi의 기대기 결과는 낙관적이다. 고개 숙임·좌우 기울임은 STEP 7 로그가 없어 보정 불가.
- E 임계값은 이 로그를 본 뒤 설계했다. 이 로그로 한 E 평가는 독립 평가가 아니다.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

from seat_estate import EConfig, box_verdict, calibrate_e, decide_e, new_confirm_state, update_confirm
from seat_profile import ProfileConfig, decide_profile

ROOT = Path(__file__).resolve().parent
RECLASSIFY = {"webcam_test_2026-12-21T08-24-55.json": "away_behind_far"}
TARGET_EXPECTED = {"lean_back": "present", "away_behind": "absent", "away_side": "absent", "leave_full": "absent",
                   "away_behind_far": "absent", "seated_normal": "present", "head_down_writing": "present",
                   "lean_side": "present", "stand_in_seat": "present", "other_person_user_away": "absent"}
CONFIRMS = ["stab3", 1.0, 2.0, 3.0, 5.0]
METHODS = ["A", "B", "C", "D", "E_single", "E_multi"]
BASE_ROI = (0.15, 0.1, 0.85, 1.0)


def parse_boxes(s: str | None) -> list[dict]:
    out = []
    for part in (s or "").split(";"):
        if part.strip():
            v = [float(x) for x in part.split()]
            out.append({"box": v[:4], "score": v[4]})
    return out


def feat(b: dict) -> dict:
    x1, y1, x2, y2 = b["box"]
    w, h = x2 - x1, y2 - y1
    iw = max(0.0, min(x2, BASE_ROI[2]) - max(x1, BASE_ROI[0]))
    ih = max(0.0, min(y2, BASE_ROI[3]) - max(y1, BASE_ROI[1]))
    return {"area": w * h, "w": w, "h": h, "aspect": w / h if h else 0.0, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
            "top": y1, "bottom": y2, "roi_overlap": iw * ih / (w * h) if w * h else 0.0, "score": b["score"]}


def load(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    frames = [f for f in d["frames"] if not f.get("error")]
    cond = RECLASSIFY.get(path.name, frames[0]["condition"])
    for f in frames:
        f["_boxes"] = [b for b in parse_boxes(f.get("boxes")) if b["score"] > 0.3]
        f["_big"] = max(f["_boxes"], key=lambda b: feat(b)["area"]) if f["_boxes"] else None
    seated = [bool(f["_big"]) and feat(f["_big"])["area"] >= 0.75 and 0.35 <= feat(f["_big"])["cx"] <= 0.65 for f in frames]
    pre = next((i for i, s in enumerate(seated) if not s), len(frames))
    post = len(frames) - next((i for i, s in enumerate(reversed(seated)) if not s), len(frames))
    for i, f in enumerate(frames):
        if i < pre:
            f["_phase"] = "pre"
        elif i >= post:
            f["_phase"] = "post"
        elif i < pre + 2 or i >= post - 2:
            f["_phase"] = "transition"
        else:
            f["_phase"] = "target"
        f["_expected"] = "present" if f["_phase"] in ("pre", "post") else (TARGET_EXPECTED.get(cond) if f["_phase"] == "target" else None)
    return {"name": path.name, "condition": cond, "original_condition": frames[0]["condition"], "frames": frames,
            "meta": d["summary"]["meta"], "phases": {p: sum(1 for f in frames if f["_phase"] == p) for p in ("pre", "transition", "target", "post")}}


def dist(v: list[float]) -> dict | None:
    if not v:
        return None
    return {"n": len(v), "min": round(min(v), 3), "p10": round(sorted(v)[int(0.1 * (len(v) - 1))], 3),
            "median": round(statistics.median(v), 3), "p90": round(sorted(v)[int(0.9 * (len(v) - 1))], 3), "max": round(max(v), 3)}


def feature_tables(logs: list[dict], normal: dict) -> dict:
    groups: dict[str, list[dict]] = {}
    for lg in logs:
        for f in lg["frames"]:
            if f["_phase"] in ("pre", "post"):
                key = "seated_normal(pre/post)"
            elif f["_phase"] == "target":
                key = lg["condition"]
            else:
                continue
            if f["_big"] and not (lg["condition"] == "leave_full" and f["_phase"] == "target"):
                groups.setdefault(key, []).append(feat(f["_big"]))
            others = [b for b in f["_boxes"] if b is not f["_big"]]
            if lg["condition"] == "leave_full" and f["_phase"] == "target":
                others = f["_boxes"]   # 사용자 없음: 남은 박스는 빈 의자·물체 오검출
                groups.setdefault("empty_seat_objects(leave_full target)", []).extend(feat(b) for b in others)
            else:
                groups.setdefault("secondary_boxes(가장 큰 박스 외)", []).extend(feat(b) for b in others)
    keys = ["area", "w", "h", "aspect", "cx", "cy", "top", "bottom", "roi_overlap", "score"]
    out = {}
    for g, fs in groups.items():
        e = {k: dist([f[k] for f in fs]) for k in keys}
        e["rel_area"] = dist([f["area"] / normal["area"] for f in fs])
        e["rel_w"] = dist([f["w"] / normal["w"] for f in fs])
        e["rel_h"] = dist([f["h"] / normal["h"] for f in fs])
        e["rel_aspect"] = dist([f["aspect"] / normal["aspect"] for f in fs])
        out[g] = e
    # 기대기 vs 의자 뒤: 특징별 범위 겹침
    sep = {}
    a, b = groups.get("lean_back", []), groups.get("away_behind", []) + groups.get("away_behind_far", [])
    for k in keys:
        if a and b:
            amin, amax = min(f[k] for f in a), max(f[k] for f in a)
            in_a = sum(1 for f in b if amin <= f[k] <= amax)
            sep[k] = {"lean_back": [round(amin, 3), round(amax, 3)], "behind": [round(min(f[k] for f in b), 3), round(max(f[k] for f in b), 3)],
                      "behind_frames_inside_lean_range": in_a, "behind_frames": len(b)}
    out["_lean_back_vs_behind"] = sep
    return out


def area_relaxation(logs: list[dict], d_profile: dict) -> list[dict]:
    """D의 중심 구역은 그대로 두고 면적 하한만 낮췄을 때: 기대기 수용 vs 좌석 밖·뒤 사람 수용."""
    z = d_profile["zone"]
    rows = []
    for t in (0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15):
        lean = acc_lean = wrong = acc_wrong = 0
        for lg in logs:
            for f in lg["frames"]:
                if f["_phase"] != "target":
                    continue
                ok = any(z["cx"][0] <= feat(b)["cx"] <= z["cx"][1] and z["cy"][0] <= feat(b)["cy"] <= z["cy"][1]
                         and feat(b)["area"] >= t for b in f["_boxes"])
                if lg["condition"] == "lean_back":
                    lean += 1
                    acc_lean += ok
                elif TARGET_EXPECTED.get(lg["condition"]) == "absent":
                    wrong += 1
                    acc_wrong += ok
        rows.append({"area_lo": t, "lean_back_present": f"{acc_lean}/{lean}", "absent_target_present(오탐)": f"{acc_wrong}/{wrong}"})
    return rows


def stab3(raw: list[str | None]) -> list[str | None]:
    hist, out = [], []
    for r in raw:
        if r in ("present", "absent"):
            hist = (hist + [r])[-3:]
            out.append(max(set(hist), key=lambda s: (hist.count(s), hist[::-1].index(s) * -1)) if len(hist) else r)
        else:
            out.append("uncertain" if r == "uncertain" else None)
    return out


def confirm_seq(raw: list[str], ts: list[float], c, cfg: EConfig) -> list[str | None]:
    if c == "stab3":
        return stab3(raw)
    st, out = new_confirm_state(), []
    for r, t in zip(raw, ts):
        out.append(update_confirm(st, r, t, c, cfg.dt_cap_s)["output"])
    return out


def evaluate(logs: list[dict], seqs: dict[str, dict[str, list]], excluded: set) -> dict:
    """seqs[method][log] = 프레임별 raw. 반환: 방식·확정 방식별 지표."""
    res = {}
    for m, per_log in seqs.items():
        res[m] = {}
        for c in (CONFIRMS if m.startswith("E") else ["stab3"]):   # A~D는 기존 3프레임 안정화만
            e = {"present_expected": 0, "false_absent_confirmed": 0, "absent_expected": 0, "missed_absent(present)": 0,
                 "absent_detected": 0, "uncertain": 0, "pending": 0, "transitions": 0, "latency_s": [], "uncertain_runs_s": []}
            for lg in logs:
                raw = per_log[lg["name"]]
                ts = [f["t_s"] for f in lg["frames"]]
                out = confirm_seq(raw, ts, c, EConfig()) if m.startswith("E") else stab3(raw)
                prev, run_start = None, None
                for i, (f, o) in enumerate(zip(lg["frames"], out)):
                    if (lg["name"], i) in excluded:
                        continue
                    if o != prev and prev is not None and o is not None:
                        e["transitions"] += 1
                    if o == "uncertain" and run_start is None:
                        run_start = f["t_s"]
                    if o != "uncertain" and run_start is not None:
                        e["uncertain_runs_s"].append(round(f["t_s"] - run_start, 1))
                        run_start = None
                    prev = o
                    ex = f["_expected"]
                    if ex == "present":
                        e["present_expected"] += 1
                        e["false_absent_confirmed"] += o == "absent"
                    elif ex == "absent":
                        e["absent_expected"] += 1
                        e["missed_absent(present)"] += o == "present"
                        e["absent_detected"] += o == "absent"
                    e["uncertain"] += (o == "uncertain") and ex is not None
                    e["pending"] += (o == "absent_pending") and ex is not None
                if run_start is not None:
                    e["uncertain_runs_s"].append(round(lg["frames"][-1]["t_s"] - run_start, 1))
                if TARGET_EXPECTED.get(lg["condition"]) == "absent":
                    tgt = [i for i, f in enumerate(lg["frames"]) if f["_phase"] == "target"]
                    if tgt:
                        t0 = lg["frames"][tgt[0]]["t_s"]
                        hit = next((lg["frames"][i]["t_s"] for i in tgt if out[i] == "absent"), None)
                        e["latency_s"].append(None if hit is None else round(hit - t0, 2))
            e["uncertain_max_run_s"] = max(e["uncertain_runs_s"], default=0)
            res[m][str(c)] = e
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--photos", action="store_true", help="평가 187장·개발 41장 사진 비교도 실행")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "step8" / "seat_step8.json")
    args = parser.parse_args()
    logs = [load(p) for p in sorted(args.logs)]
    W, H = logs[0]["frames"][0]["frame_w"], logs[0]["frames"][0]["frame_h"]
    cfg = EConfig()
    first = next(lg for lg in logs if lg["condition"] == "lean_back")
    pre = [i for i, f in enumerate(first["frames"]) if f["_phase"] == "pre"][:10]
    tgt = [i for i, f in enumerate(first["frames"]) if f["_phase"] == "target"][:6]
    px = lambda b: {"box": [b["box"][0] * W, b["box"][1] * H, b["box"][2] * W, b["box"][3] * H], "score": b["score"]}  # noqa: E731
    fr = lambda idx: [{"size": [W, H], "boxes": [px(b) for b in first["frames"][i]["_boxes"]]} for i in idx]  # noqa: E731
    e_single = calibrate_e({"normal": fr(pre)}, cfg, ["normal"])
    e_multi = calibrate_e({"normal": fr(pre), "lean_back": fr(tgt)}, cfg, ["normal", "lean_back"])
    excluded = {(first["name"], i) for i in pre} | {(first["name"], i) for i in tgt}
    normal = e_single["poses"]["normal"]["profile"]
    d_prof = first["meta"]["profile"]
    d_full = {"status": "ok", "frame_size": [W, H], "zone": d_prof["zone"], "area_lo": d_prof["area_lo"], "height_lo": d_prof["height_lo"],
              "region": d_prof["region"]}

    seqs = {m: {} for m in METHODS}
    d_mismatch = 0
    verdict_rules = {"E_single": {}, "E_multi": {}}
    for lg in logs:
        for m in "ABCD":
            seqs[m][lg["name"]] = [f[f"{m}_raw"] for f in lg["frames"]]
        for name, prof in (("E_single", e_single), ("E_multi", e_multi)):
            raws = []
            for f in lg["frames"]:
                d = decide_e([px(b) for b in f["_boxes"]], W, H, prof, cfg)
                raws.append(d["state"])
                key = f"{lg['condition']}:{f['_phase']}"
                for v in d["boxes"]:
                    verdict_rules[name].setdefault(key, {}).setdefault(f"{v['verdict']}:{v['rule']}", 0)
                    verdict_rules[name][key][f"{v['verdict']}:{v['rule']}"] += 1
            seqs[name][lg["name"]] = raws
        for f in lg["frames"]:
            d = decide_profile([px(b) for b in f["_boxes"]], W, H, d_full, ProfileConfig())
            d_mismatch += d["state"] != f["D_raw"]
    d_fail = {}
    for lg in logs:
        for f in lg["frames"]:
            if f["_phase"] == "target" and lg["condition"] == "lean_back":
                d_fail[f["D_checks_largest"]] = d_fail.get(f["D_checks_largest"], 0) + 1

    raw_table = {}
    for m in METHODS:
        for lg in logs:
            for ph in ("pre", "transition", "target", "post"):
                vals = [r for r, f in zip(seqs[m][lg["name"]], lg["frames"]) if f["_phase"] == ph and (lg["name"], lg["frames"].index(f)) not in excluded]
                key = f"{lg['condition']}:{ph}"
                raw_table.setdefault(key, {})[m] = {s: vals.count(s) for s in ("present", "absent", "uncertain", "unavailable", "unknown") if vals.count(s)}
    result = {
        "note": "STEP 7 로그 재분석. 구간은 추정(행동 표시 없음). E 임계값은 이 로그를 본 뒤 설계 → 독립 평가 아님. E-Multi는 정상+기대기(같은 로그) 부분 보정.",
        "logs": [{"name": lg["name"], "condition": lg["condition"], "original_condition": lg["original_condition"], "phases": lg["phases"],
                  "d_used_poses": lg["meta"]["profile"]["used_poses"] if lg["meta"].get("profile") else None} for lg in logs],
        "e_single_profile": e_single, "e_multi_profile": e_multi,
        "features": feature_tables(logs, normal),
        "d_replay_mismatch_frames": d_mismatch,
        "d_lean_back_target_fail_checks": d_fail,
        "area_relaxation_with_d_zone": area_relaxation(logs, d_full),
        "raw_by_phase": raw_table,
        "e_verdict_rules": verdict_rules,
        "confirm_comparison": evaluate(logs, seqs, excluded),
    }
    if args.photos:
        result["photos"] = photos(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print_report(result)
    print("저장:", args.output)


def photos(cfg: EConfig) -> dict:
    from seat_calibration import load_samples
    from seat_step7 import calibrations, decide_all, summarize

    out = {}
    pcfg = replace(cfg, gated=False)
    for split, name in (("calibration", "dev"), ("evaluation", "evaluation")):
        prep = calibrations(load_samples(ROOT / "test_photos" / "manifest.csv", split, ROOT / "models" / "yolox_nano_fp32.onnx"))
        rows = decide_all(prep, ProfileConfig())
        for item, row in zip(prep, rows):
            s, p = item["sample"], item["pools"]
            w, h = s["size"]
            for nm, frames in (("E_single", {"normal": p["normal"]}), ("E_multi", {k: v for k, v in p.items() if v})):
                prof = calibrate_e(frames, pcfg, list(frames)) if p["normal"] else None
                row[nm] = decide_e(s["boxes"], w, h, prof, pcfg)["state"]
        base = summarize([{**r, "E_single": None, "E_multi": None} for r in rows])
        dec = [r for r in rows if r["C"] is not None]
        e = {}
        for nm in ("E_single", "E_multi"):
            st = [(r["seated"], r[nm]) for r in dec]
            e[nm] = {"n": len(st), "seated_present": sum(1 for y, s in st if y and s == "present"),
                     "seated_absent(착석 누락)": sum(1 for y, s in st if y and s == "absent"),
                     "seated_uncertain": sum(1 for y, s in st if y and s == "uncertain"),
                     "empty_present(오탐)": sum(1 for y, s in st if not y and s == "present"),
                     "empty_absent": sum(1 for y, s in st if not y and s == "absent"),
                     "empty_uncertain": sum(1 for y, s in st if not y and s == "uncertain"),
                     "by_tag_errors": {}}
            for r in dec:
                bad = (r["seated"] and r[nm] == "absent") or (not r["seated"] and r[nm] == "present")
                unc = r[nm] == "uncertain"
                for t in r["tags"]:
                    bt = e[nm]["by_tag_errors"].setdefault(t, {"n": 0, "wrong": 0, "uncertain": 0})
                    bt["n"] += 1
                    bt["wrong"] += bad
                    bt["uncertain"] += unc
        out[name] = {"A_to_D_same_set": {m: base["same_set"][m] for m in ("A", "B", "C", "D_single", "D_multi")},
                     "decidable": len(dec), "unknown_C_D": base["unknown"]["C"], "E": e}
    return out


def print_report(r: dict) -> None:
    print("로그:", [(x["condition"], x["phases"]) for x in r["logs"]])
    print("D 재생 불일치 프레임:", r["d_replay_mismatch_frames"], "| D 기대기 target 실패 조건:", r["d_lean_back_target_fail_checks"])
    print("E-Single 정상 프로필:", r["e_single_profile"]["poses"]["normal"]["profile"])
    print("E-Multi 기대기 프로필:", r["e_multi_profile"]["poses"]["lean_back"].get("profile"))
    print("면적 하한만 낮출 때(D 중심 구역 유지):")
    for x in r["area_relaxation_with_d_zone"]:
        print("  ", x)
    print("기대기 vs 의자 뒤 특징 범위:")
    for k, v in r["features"]["_lean_back_vs_behind"].items():
        print(f"   {k:12s} lean {v['lean_back']} behind {v['behind']} 기대기 범위 안 뒤쪽 프레임 {v['behind_frames_inside_lean_range']}/{v['behind_frames']}")
    print("구간별 raw (방식: 상태 수):")
    for k, v in r["raw_by_phase"].items():
        if k.split(":")[1] == "transition":
            continue
        print(f"   {k:28s} " + " | ".join(f"{m} {v[m]}" for m in METHODS))
    print("확정 방식 비교:")
    for m, cs in r["confirm_comparison"].items():
        for c, e in cs.items():
            print(f"   {m:8s} {c:5s} 착석중 이석확정 {e['false_absent_confirmed']}/{e['present_expected']} · 이석구간 present {e['missed_absent(present)']}/{e['absent_expected']} "
                  f"absent {e['absent_detected']} · 유보 {e['uncertain']} (최장 {e['uncertain_max_run_s']}s) · 확인중 {e['pending']} · 전환 {e['transitions']} · 지연 {e['latency_s']}")
    if "photos" in r:
        for split, v in r["photos"].items():
            print(f"사진 {split}: 같은 집합 {v['decidable']}")
            for m, x in v["A_to_D_same_set"].items():
                print(f"   {m:9s} tp {x['tp']} fp {x['fp']} tn {x['tn']} fn {x['fn']}")
            for m, x in v["E"].items():
                print(f"   {m:9s}", {k: x[k] for k in x if k != "by_tag_errors"})
                print("      태그:", {t: b for t, b in x["by_tag_errors"].items() if b["wrong"] or b["uncertain"]})


if __name__ == "__main__":
    main()
