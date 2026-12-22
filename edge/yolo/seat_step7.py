"""STEP 7: D 방식(자세 범위 보정) 후보 선택(개발 사진)과 A/B/C/D 개선 전후 비교(평가 187장, 참고값).

정지 사진 시뮬레이션이며 연속 프레임 안정성 검사는 건너뛴 참고용 보정(gated=False)이다.
보정은 촬영 그룹마다 '판정할 사진 1장을 뺀 나머지'로 한다(leave-one-out). 판정할 사진이 보정에 섞이지 않는다.
  C        : 같은 그룹의 정상 착석(normal) 사진으로 보정, 상대 면적 ≥ 0.5 (STEP 5·6 방식)
  D-single : 같은 그룹의 normal 사진만으로 프로필 보정 (넓은 기본 허용폭)
  D-multi  : normal + head_down + lean_left/right 사진으로 프로필 보정 (측정 범위 + 좁은 여유)
사진 데이터에는 '의자에 기대기' 자세 사진이 없어 lean_back 보정은 시뮬레이션할 수 없다.
같은 그룹에 normal 사진이 없으면(다른 사진이 없으면) C·D는 판정 불가(unknown)로 따로 센다. 임의 보정값을 만들지 않는다.

후보·임계값 선택은 개발 사진(calibration split)만 쓴다. 평가 187장은 1차 평가에서 이미 본 사진이므로
개선 전후 비교용(improvement_comparison)이며 독립 최종 평가가 아니다.

    uv run python seat_step7.py            # 개발 사진에서 선택 → 평가 사진 비교
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

from seat_calibration import ROOT, CalibrationConfig, calibrate, decide, load_samples
from seat_profile import ProfileConfig, calibrate_profile, decide_profile
from seat_recompare import metrics

EXTRA_POSE_TAGS = {"head_down": ("head_down",), "lean_side": ("lean_left", "lean_right")}


def pools(items: list[dict], test: dict) -> dict[str, list[dict]]:
    others = [s for s in items if s["image_id"] != test["image_id"] and s["label"] == "seated"]
    frame = lambda s: {"size": s["size"], "boxes": s["boxes"]}  # noqa: E731
    out = {"normal": [frame(s) for s in others if "normal" in s["tags"]]}
    for pose, tags in EXTRA_POSE_TAGS.items():
        out[pose] = [frame(s) for s in others if any(t in s["tags"] for t in tags)]
    return out


def calibrations(samples: list[dict]) -> list[dict]:
    """사진마다 leave-one-out 보정 입력과 C 보정을 미리 만든다."""
    groups: dict[str, list[dict]] = {}
    for s in samples:
        groups.setdefault(s["group"], []).append(s)
    ccfg = replace(CalibrationConfig(), gated=False)
    out = []
    for g, items in sorted(groups.items()):
        for s in sorted(items, key=lambda x: x["image_id"]):
            p = pools(items, s)
            calib = calibrate(p["normal"], ccfg) if p["normal"] else None
            out.append({"sample": s, "pools": p, "calib_c": calib})
    return out


def decide_all(prepared: list[dict], pcfg: ProfileConfig) -> list[dict]:
    from seat_rules import Rule, Seat, box_features
    from seat_rules import decide as rule_decide

    rule_a, rule_b, seat = Rule("overlap"), Rule("area≥0.2", min_area=0.2), Seat()
    cfg = replace(pcfg, gated=False)
    rows = []
    for item in prepared:
        s, p, calib = item["sample"], item["pools"], item["calib_c"]
        w, h = s["size"]
        feats = [box_features(b["box"], b["score"], w, h, seat) for b in s["boxes"]]
        row = {"image_id": s["image_id"], "group": s["group"], "seated": s["label"] == "seated", "tags": s["tags"],
               "A": rule_decide(feats, rule_a, 0.3)[0], "B": rule_decide(feats, rule_b, 0.3)[0]}
        if calib is None:
            row["C"] = None
        else:
            d = decide(s["boxes"], w, h, calib, CalibrationConfig())
            row["C"] = None if d["state"] == "unknown" else d["state"] == "present"
        for name, frames in (("D_single", {"normal": p["normal"]}), ("D_multi", p)):
            prof = calibrate_profile(frames, cfg) if p["normal"] else None
            d = decide_profile(s["boxes"], w, h, prof, cfg)
            row[name] = None if d["state"] == "unknown" else d["state"] == "present"
            if name == "D_multi":
                row["D_multi_mode"] = prof["mode"] if prof else None
        rows.append(row)
    return rows


METHODS = ("A", "B", "C", "D_single", "D_multi")
# 선택 전 설계 초기값 (비교용). 선택 결과는 ProfileConfig 기본값에 반영되어 있다.
INITIAL_GUESS = {"center_margin": 0.08, "center_y_margin": 0.08, "area_factor": 0.7, "single_center_margin": 0.15, "single_area_factor": 0.4,
                 "use_height": True, "use_region": False}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    decidable = [r for r in rows if all(r[m] is not None for m in METHODS)]
    out = {"total": n, "unknown": {m: sum(1 for r in rows if r[m] is None) for m in METHODS},
           "decidable_all_methods": len(decidable),
           "same_set": {m: metrics([(r["seated"], r[m]) for r in decidable]) for m in METHODS},
           "all_photos_A_B": {m: metrics([(r["seated"], r[m]) for r in rows]) for m in ("A", "B")},
           "by_tag": {}}
    tags = sorted({t for r in decidable for t in r["tags"]})
    for t in tags:
        sub = [r for r in decidable if t in r["tags"]]
        out["by_tag"][t] = {"n": len(sub), "seated": sub[0]["seated"],
                            **{m: sum(1 for r in sub if r[m] != r["seated"]) for m in METHODS}}
    return out


GRID = {
    "center_margin": [0.05, 0.08, 0.12],
    "center_y_margin": [0.05, 0.1, 0.15, 0.25],
    "area_factor": [0.5, 0.6, 0.7, 0.8],
    "single_center_margin": [0.1, 0.15, 0.2],
    "single_area_factor": [0.3, 0.4, 0.5],
    "use_height": [True, False],
    "use_region": [False, True],
}


def select(prepared: list[dict]) -> tuple[ProfileConfig, list[dict], int]:
    """개발 사진에서 D 후보 비교. 기준: D-single·D-multi 판정 가능 사진의 오판정 합 최소 → 착석 누락 최소 → 설계 초기값에 가까움."""
    base = replace(ProfileConfig(), **INITIAL_GUESS)
    results = []
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        cfg = replace(base, **dict(zip(keys, values)))
        rows = decide_all(prepared, cfg)
        dec = [r for r in rows if r["D_multi"] is not None]
        err = {m: sum(1 for r in dec if r[m] != r["seated"]) for m in ("D_single", "D_multi")}
        fn = {m: sum(1 for r in dec if r["seated"] and not r[m]) for m in ("D_single", "D_multi")}
        dist = sum(abs(getattr(cfg, k) - getattr(base, k)) for k in keys if not isinstance(getattr(base, k), bool))
        dist += sum(getattr(cfg, k) != getattr(base, k) for k in keys if isinstance(getattr(base, k), bool))
        results.append({"params": dict(zip(keys, values)), "decidable": len(dec), "errors": err, "fn": fn,
                        "_key": (err["D_single"] + err["D_multi"], fn["D_single"] + fn["D_multi"], round(dist, 4))})
    results.sort(key=lambda r: r["_key"])
    best = results[0]
    ties = sum(1 for r in results if r["_key"][:2] == best["_key"][:2])
    for r in results:
        r["key"] = list(r.pop("_key"))
    return replace(base, **best["params"]), results, ties


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolox_nano_fp32.onnx")
    parser.add_argument("--manifest", type=Path, default=ROOT / "test_photos" / "manifest.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "step7" / "seat_step7.json")
    args = parser.parse_args()

    dev = calibrations(load_samples(args.manifest, "calibration", args.model))
    chosen, grid, ties = select(dev)
    initial = replace(ProfileConfig(), **INITIAL_GUESS)
    dev_default = summarize(decide_all(dev, initial))
    dev_chosen = summarize(decide_all(dev, chosen))
    ev = calibrations(load_samples(args.manifest, "evaluation", args.model))
    ev_default = summarize(decide_all(ev, initial))
    ev_rows = decide_all(ev, chosen)
    ev_chosen = summarize(ev_rows)
    result = {
        "run_type": "experiment(dev selection) + improvement_comparison(evaluation)",
        "note": "정지 사진 leave-one-out 참고용 보정(안정성 검사 생략). 촬영 그룹(추정값)을 같은 카메라 설치로 가정. lean_back 사진 없음.",
        "model": args.model.name,
        "selection": {"criterion": "개발 사진에서 D-single+D-multi 오판정 합 최소 → 착석 누락 최소 → 설계 초기값에 가까움",
                      "initial_guess": INITIAL_GUESS, "chosen_params": asdict(chosen),
                      "chosen_equals_profileconfig_default": asdict(chosen) == asdict(ProfileConfig()), "ties_on_errors": ties,
                      "grid_size": len(grid), "top10": grid[:10]},
        "dev": {"initial_guess": dev_default, "chosen": dev_chosen},
        "evaluation": {"initial_guess": ev_default, "chosen": ev_chosen},
        "evaluation_rows": ev_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("선택 = ProfileConfig 기본값:", asdict(chosen) == asdict(ProfileConfig()))
    print("선택 파라미터:", {k: getattr(chosen, k) for k in GRID}, f"(오판정 동률 후보 {ties}개 / {len(grid)})")
    for name, s in (("dev 초기값", dev_default), ("dev 선택", dev_chosen), ("eval 초기값", ev_default), ("eval 선택", ev_chosen)):
        print(f"== {name}: 전체 {s['total']} 판정가능(전 방식) {s['decidable_all_methods']} unknown {s['unknown']}")
        for m in METHODS:
            x = s["same_set"][m]
            print(f"   {m:9s} tp {x['tp']:3d} fp {x['fp']:3d} tn {x['tn']:3d} fn {x['fn']:3d} acc {x['accuracy']}")
    print("eval 태그별 오판정(같은 집합):")
    for t, v in ev_chosen["by_tag"].items():
        print(f"   {t:20s} n {v['n']:3d} {'seated' if v['seated'] else 'empty '} " + " ".join(f"{m} {v[m]}" for m in METHODS))
    print("저장:", args.output)


if __name__ == "__main__":
    main()
