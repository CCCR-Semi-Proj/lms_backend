"""웹캠 숫자 로그를 confidence 후보별로 재생 (원본 로그는 읽기만).

    uv run python confidence_compare_logs.py . runs/confidence_logs.json [로그 폴더, 기본 ~/Downloads]

박스 좌표가 없는 로그(W1)는 최고 confidence만 있어 검출 유지 여부만, 박스가 있는 로그(W2~W4)는 E·E-2를 다시 돌린다 (EVALUATION.md 1.2).
"""
import sys, json, glob, collections, os
ROOT = sys.argv[1]; sys.path.insert(0, ROOT)
from pathlib import Path
from seat_estate import EConfig, calibrate_e, decide_e
from seat_step8 import load, TARGET_EXPECTED
from seat_step9 import px, replay, runs_of
from seat_time_policy import CANDIDATES
E2 = next(p for p in CANDIDATES if p.name == "E-2")
THRS = [0.3, 0.4, 0.5, 0.6, 0.7]
DL = os.path.expanduser(sys.argv[3] if len(sys.argv) > 3 else "~/Downloads")
cfg = EConfig()
out = {"step6_confidence_only": {}, "box_logs": {}}
# W1: 프레임별 최고 confidence만 있음 → 검출 유지 여부만 판단 가능
for f in sorted(glob.glob(f"{DL}/webcam_test_2026-12-21T0[67]-*.json")):
    d = json.load(open(f)); fr = [x for x in d["frames"] if not x.get("error")]
    cond = fr[0]["condition"]
    det = [x for x in fr if (x.get("persons") or 0) > 0 and x.get("confidence") is not None]
    out["step6_confidence_only"][Path(f).name] = {"condition": cond, "frames": len(fr), "frames_with_person": len(det),
        **{f"lost_at_{t}": sum(x["confidence"] <= t for x in det) for t in THRS[1:]},
        "min_conf": min((x["confidence"] for x in det), default=None),
        "conf_lt_0.5_area": sorted({round(x["area"], 2) for x in det if x["confidence"] <= 0.5 and x.get("area") is not None})[:8]}
# W2~W4: 박스 있음 → E·E-2 재실행
paths = sorted(Path(p) for p in glob.glob(f"{DL}/webcam_test_2026-12-21T0[89]-*.json"))
logs = [load(p) for p in paths]
for lg in logs: lg["has_e"] = "E_raw" in lg["frames"][0]
step7 = [lg for lg in logs if not lg["has_e"]]
first = next(lg for lg in step7 if lg["condition"] == "lean_back")
W7, H7 = first["frames"][0]["frame_w"], first["frames"][0]["frame_h"]
pre7 = [i for i, f in enumerate(first["frames"]) if f["_phase"] == "pre"][:10]
calib_ex = {(first["name"], i) for i in pre7}
base_raw = {}
for t in THRS:
    filt = lambda bs: [b for b in bs if b["score"] > t]
    prof7 = calibrate_e({"normal": [{"size": [W7, H7], "boxes": [px(b, W7, H7) for b in filt(first["frames"][i]["_boxes"])]} for i in pre7]}, cfg, ["normal"])
    out.setdefault("step7_calibration_status", {})[str(t)] = prof7["status"]
    for lg in logs:
        W, H = lg["frames"][0]["frame_w"], lg["frames"][0]["frame_h"]
        prof = {**lg["meta"]["e_profile"], "frame_size": [W, H]} if lg["has_e"] else prof7
        raw = [decide_e([px(b, W, H) for b in filt(f["_boxes"])], W, H, prof, cfg)["state"] for f in lg["frames"]]
        ts = [f["t_s"] for f in lg["frames"]]
        o = replay(raw, ts, E2)
        keep = [i for i in range(len(raw)) if (lg["name"], i) not in calib_ex]
        fr = lg["frames"]
        base_raw.setdefault(lg["name"], raw)
        exp_abs = TARGET_EXPECTED.get(lg["condition"]) == "absent"
        pres = [i for i in keep if fr[i]["_expected"] == "present"]
        tgt = [i for i in keep if fr[i]["_phase"] == "target"]
        outs = [o[i]["output"] for i in keep]; kts = [ts[i] for i in keep]
        m = {"condition": lg["condition"], "frames": len(keep),
             "boxes_removed": sum(len(f["_boxes"]) - len(filt(f["_boxes"])) for f in fr),
             "raw_changed_vs_0.3": sum(a != b for a, b in zip(raw, base_raw[lg["name"]])),
             "raw": dict(collections.Counter(raw[i] for i in keep)),
             "seated_frames": len(pres),
             "false_absent_confirmed_frames(착석 중 이석 확정)": sum(o[i]["output"] == "absent" for i in pres),
             "raw_uncertain_frames": sum(raw[i] == "uncertain" for i in keep),
             "uncertain_display_runs_s": runs_of(outs, kts, "uncertain"),
             "absent_confirm_events": sum(o[i]["event"] == "absent_confirmed" for i in keep),
             "display_changes": sum(1 for a, b in zip(outs, outs[1:]) if a != b)}
        if exp_abs and tgt:
            m["target_frames"] = len(tgt)
            m["away_but_present_or_uncertain(이석 중 착석 유지)"] = sum(o[i]["output"] in ("present", "uncertain") for i in tgt)
        out["box_logs"].setdefault(lg["name"][12:31], {})[str(t)] = m
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print("STEP7 보정:", out["step7_calibration_status"])
for n, v in out["step6_confidence_only"].items():
    print(n[12:31], v["condition"], v["frames_with_person"], "/", v["frames"], {k: v[k] for k in v if k.startswith("lost")}, "min", v["min_conf"], v["conf_lt_0.5_area"])
for n, byt in out["box_logs"].items():
    print(n, byt["0.3"]["condition"])
    for t, m in byt.items():
        print(f"   {t} rm{m['boxes_removed']} chg{m['raw_changed_vs_0.3']} raw{m['raw']} 착석중확정 {m['false_absent_confirmed_frames(착석 중 이석 확정)']}/{m['seated_frames']} "
              f"unc{m['raw_uncertain_frames']} runs{m['uncertain_display_runs_s']} ev{m['absent_confirm_events']} chg_disp{m['display_changes']}"
              + (f" 이석중유지 {m['away_but_present_or_uncertain(이석 중 착석 유지)']}/{m['target_frames']}" if "target_frames" in m else ""))
