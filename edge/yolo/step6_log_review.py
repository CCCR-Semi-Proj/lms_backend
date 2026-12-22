"""STEP 7: STEP 6 웹캠 테스트 로그(JSON) 재검증. 로그 파일은 사용자 다운로드 폴더에 두고 경로만 받는다(저장소에 복사하지 않음).

STEP 6 로그에는 프레임마다 '가장 큰 사람 박스'의 면적·기준 ROI 겹침·상대 면적만 있고,
모든 박스의 좌표·중심점과 C 보정 결과(사용자 ROI·기준 면적)는 없다.
따라서 이 스크립트는
- 로그 안에서 재현 가능한 것: 가장 큰 박스 숫자로 A·B·C의 raw 판정과 기록된 판정이 맞는지(일치 여부만)
- 조건별 가장 큰 박스 숫자의 분포(최소·중앙값·최대)와, raw 판정이 기대와 다른 프레임의 숫자
만 계산한다. D는 박스 중심 좌표·모든 박스·D 보정 정보가 필요해 재현할 수 없으며, 누락 정보를 추정하지 않는다.

    uv run python step6_log_review.py ~/Downloads/webcam_test_2026-12-21T*.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {"seated_normal": "present", "head_down_writing": "present", "lean_side": "present", "lean_back": "present",
            "stand_in_seat": "present", "empty_clothes_bag": "absent", "other_person_user_seated": "present",
            "other_person_user_away": "absent", "lighting_change": "present", "free": "present"}


def dist(values: list[float]) -> dict | None:
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "min": round(min(v), 4), "median": round(statistics.median(v), 4), "max": round(max(v), 4)}


def review(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    frames = [f for f in d["frames"] if not f.get("error")]
    meta = d["summary"]["meta"]
    cond = sorted({f["condition"] for f in frames})
    out = {"file": path.name, "conditions": cond, "frames": len(frames), "has_all_boxes": "boxes" in d.get("columns", []),
           "has_calibration_result": any(e.get("user_roi") for e in d["events"] if e["type"] == "calibration_state"),
           "area_ratio": meta.get("area_ratio"), "min_overlap": meta.get("min_overlap"), "fixed_min_area": meta.get("fixed_min_area")}
    # 가장 큰 박스만으로 판정을 다시 계산: 그 박스가 통과하면 present는 확실, 통과하지 않으면 다른 박스가 통과했을 수 있음(확인 불가)
    check = {m: {"consistent": 0, "largest_fails_but_logged_present": 0, "contradiction": 0} for m in "ABC"}
    for f in frames:
        if f["persons"] in (None, 0):
            got = {m: "absent" for m in "ABC"}
        else:
            ov, area, uov, rel = f["roi_overlap"], f["area"], f["user_roi_overlap"], f["relative_area"]
            got = {"A": ov >= meta["min_overlap"], "B": ov >= meta["min_overlap"] and area >= meta["fixed_min_area"],
                   "C": None if uov is None else (uov >= 0.5 and rel >= meta["area_ratio"])}
            got = {m: (None if v is None else ("present" if v else "absent")) for m, v in got.items()}
        for m in "ABC":
            logged = f[f"{m}_raw"]
            if got[m] is None or logged == "unknown":
                continue
            if got[m] == logged:
                check[m]["consistent"] += 1
            elif got[m] == "absent" and logged == "present":
                check[m]["largest_fails_but_logged_present"] += 1   # 다른 박스가 통과했을 수 있음 (로그로 확인 불가)
            else:
                check[m]["contradiction"] += 1
    out["recompute_from_largest_box"] = check
    by = {}
    for c in cond:
        rows = [f for f in frames if f["condition"] == c]
        e = {"frames": len(rows), "expected": EXPECTED.get(c)}
        for key in ("persons", "area", "roi_overlap", "relative_area", "confidence"):
            e[key] = dist([f[key] for f in rows])
        if e["expected"]:
            for m in "ABC":
                wrong = [f for f in rows if f[f"{m}_raw"] in ("present", "absent") and f[f"{m}_raw"] != e["expected"]]
                e[f"{m}_raw_wrong"] = len(wrong)
                e[f"{m}_wrong_features"] = {k: dist([f[k] for f in wrong]) for k in ("area", "roi_overlap", "relative_area")} if wrong else None
        e["C_drift_frames"] = sum(1 for f in rows if f.get("drift_reason"))
        e["C_needs_recalibration_frames"] = sum(1 for f in rows if f.get("needs_recalibration"))
        by[c] = e
    out["by_condition"] = by
    out["D_reproducible"] = False
    out["D_not_reproducible_because"] = "모든 박스 좌표·중심점과 D 보정(자세 범위) 정보가 로그에 없음"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "step7" / "step6_log_review.json")
    args = parser.parse_args()
    results = [review(p) for p in sorted(args.logs)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"note": "STEP 6 로그 재검증. 숫자만 다룸. D는 재현 불가.", "logs": results},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        for c, e in r["by_condition"].items():
            w = " ".join(f"{m}{e.get(f'{m}_raw_wrong', '-')}" for m in "ABC")
            print(f"{c:26s} n {e['frames']:4d} 기대 {e['expected'] or '-':7s} raw 오판정 {w} | 면적 {e['area']} | 기준ROI겹침 {e['roi_overlap']} | 상대면적 {e['relative_area']} | C 위치변화 {e['C_drift_frames']} 재보정필요 {e['C_needs_recalibration_frames']}")
        print(f"   재계산 일치(가장 큰 박스 기준): {r['recompute_from_largest_box']} · 모든 박스 {r['has_all_boxes']} · 보정 결과 {r['has_calibration_result']}")
    print("저장:", args.output)


if __name__ == "__main__":
    main()
