"""person confidence 후보별 사진 비교 (평가 split 187장, 숫자 결과만).

    uv run python confidence_compare.py . runs/confidence_photos.json

검출 단계(박스 유무·ROI A)와 E-Single(leave-one-out) 판정을 후보 0.3~0.7로 비교한다. 사진·경로는 결과에 넣지 않는다.
"""
import sys, json, copy, collections
from dataclasses import replace
ROOT = sys.argv[1]; sys.path.insert(0, ROOT)
from pathlib import Path
from seat_calibration import load_samples
from seat_step7 import calibrations, decide_all
from seat_profile import ProfileConfig
from seat_estate import EConfig, calibrate_e, decide_e

THRS = [0.3, 0.4, 0.5, 0.6, 0.7]
base = load_samples(Path(ROOT) / "test_photos" / "manifest.csv", "evaluation", Path(ROOT) / "models" / "yolox_nano_fp32.onnx")
assert len(base) == 187, len(base)
OBJ = {"clothes", "bag", "doll", "object_on_seat", "fans"}
def cond(s):
    t = set(s["tags"])
    if s["label"] == "seated":
        c = [f"seated_{s['lighting']}"]
        if t & {"head_down"}: c.append("pose_head_down")
        if t & {"side_view", "lean_left", "lean_right"}: c.append("pose_side_lean")
        if "partial_visible" in t: c.append("partial_visible")
        if "standing_in_roi" in t: c.append("standing_in_roi")
        if "normal" in t and not (t - {"normal"} - {x for x in t if x.startswith("aug:")}): c.append("normal_pose")
        return c
    if t & OBJ: return ["empty_objects"] + [f"obj_{x}" for x in sorted(t & {"clothes", "bag", "doll", "fans"})]
    if "person_outside_roi" in t: return ["outside_person"]
    return ["empty_seat_plain"]
def metr(pairs):
    tp = sum(y and p for y, p in pairs); fp = sum((not y) and p for y, p in pairs)
    fn = sum(y and not p for y, p in pairs); tn = sum((not y) and not p for y, p in pairs); n = len(pairs)
    pr = tp / (tp + fp) if tp + fp else None; rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * pr * rc / (pr + rc) if pr and rc else None
    r3 = lambda x: None if x is None else round(x, 3)
    return {"n": n, "TP": tp, "FP": fp, "TN": tn, "FN": fn, "acc": r3((tp + tn) / n if n else None), "P": r3(pr), "R": r3(rc), "F1": r3(f1)}
out = {}
pcfg = replace(EConfig(), gated=False)
for thr in THRS:
    samples = copy.deepcopy(base)
    for s in samples: s["boxes"] = [b for b in s["boxes"] if b["score"] > thr]
    prep = calibrations(samples); rows = decide_all(prep, ProfileConfig())
    recs = []
    for item, row in zip(prep, rows):
        s, p = item["sample"], item["pools"]; w, h = s["size"]
        prof = calibrate_e({"normal": p["normal"]}, pcfg, ["normal"]) if p["normal"] else None
        e = decide_e(s["boxes"], w, h, prof, pcfg)
        recs.append({"id": s["image_id"], "y": s["label"] == "seated", "conds": cond(s), "any": bool(s["boxes"]), "A": bool(row["A"]),
                     "E": e["state"], "E_reason": e.get("reason"), "cal_ok": bool(prof and prof.get("status") == "ok"),
                     "max_score": max([b["score"] for b in s["boxes"]], default=0)})
    r = {"detection_any_box": metr([(x["y"], x["any"]) for x in recs]),
         "detection_roi_A": metr([(x["y"], x["A"]) for x in recs])}
    dec = [x for x in recs if x["E"] != "unavailable"]
    r["E_unavailable(보정 실패)"] = len(recs) - len(dec)
    r["E_strict(uncertain=absent)"] = metr([(x["y"], x["E"] == "present") for x in dec])
    r["E_server(uncertain=present)"] = metr([(x["y"], x["E"] in ("present", "uncertain")) for x in dec])
    r["E_uncertain"] = {"seated": sum(x["y"] and x["E"] == "uncertain" for x in dec), "empty": sum((not x["y"]) and x["E"] == "uncertain" for x in dec)}
    bc = {}
    for x in recs:
        for c in x["conds"]:
            d = bc.setdefault(c, {"n": 0, "det_any_wrong": 0, "A_wrong": 0, "E_present": 0, "E_uncertain": 0, "E_absent": 0, "E_unavail": 0})
            d["n"] += 1
            d["det_any_wrong"] += x["any"] != x["y"]; d["A_wrong"] += x["A"] != x["y"]
            d[{"present": "E_present", "uncertain": "E_uncertain", "absent": "E_absent"}.get(x["E"], "E_unavail")] += 1
    r["by_condition"] = dict(sorted(bc.items()))
    r["E_reason_seated_absent"] = dict(collections.Counter(x["E_reason"] for x in recs if x["y"] and x["E"] == "absent"))
    out[str(thr)] = r
# 경계: 착석 사진의 최고 박스 점수 분포
sc = sorted(max([b["score"] for b in s["boxes"]], default=0) for s in base if s["label"] == "seated")
out["seated_max_score_quantiles"] = {q: round(sc[int(q * (len(sc) - 1))], 3) for q in (0, 0.01, 0.05, 0.1, 0.25, 0.5)}
out["seated_max_score_lowest10"] = [round(x, 3) for x in sc[:10]]
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
for thr in THRS:
    r = out[str(thr)]
    print(thr, "any", {k: r["detection_any_box"][k] for k in ("TP","FP","TN","FN","P","R","F1")}, "| A", {k: r["detection_roi_A"][k] for k in ("TP","FP","TN","FN","F1")})
    print("    E strict", {k: r["E_strict(uncertain=absent)"][k] for k in ("n","TP","FP","TN","FN","acc","P","R","F1")}, "unc", r["E_uncertain"], "unavail", r["E_unavailable(보정 실패)"])
    print("    E server", {k: r["E_server(uncertain=present)"][k] for k in ("TP","FP","TN","FN","acc","P","R","F1")}, "seated absent reasons", r["E_reason_seated_absent"])
print(out["seated_max_score_quantiles"], out["seated_max_score_lowest10"])
