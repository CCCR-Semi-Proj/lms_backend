"""STEP 6: 좌석 판정 방식 재비교 (정지 사진 시뮬레이션, 참고값).

세 방식을 같은 사진 집합에서 비교한다.
  A  기존 ROI overlap (config.json 기준 ROI, 겹침 ≥ 0.5)
  B  A + 고정 면적 ≥ 0.2
  C  사용자별 초기 보정 + 상대 면적 ≥ ratio (사용자 ROI 겹침 ≥ 0.5)

C는 촬영 그룹마다 정상 착석 사진 앞쪽 최대 5장으로 보정하므로 그 사진은 판정 대상에서 빠지고(보정용),
보정이 안 되는 그룹(정상 착석 사진 없음 등)의 사진은 판정 불가(unknown)가 된다.
- 보정 모드 protocol: 안정성·다인 검사를 적용한 실제 프로토콜. 정지 사진은 연속 프레임이 아니라 대부분 실패한다.
- 보정 모드 reference: 안정성 검사를 건너뛴 참고용 보정. 판정 비교 수치는 이쪽이며 참고값이다.

보고:
- 전체 사진 기준: 보정용 / 판정 불가 / 판정 가능 건수와 비율(처리 가능 비율)
- 판정 가능 사진(세 방식 모두 판정한 같은 집합)에서의 정확도
- A·B는 전체 사진에서도 따로 계산 (처리 가능 비율 100%)

평가 사진은 1차 평가에서 이미 본 사진이므로 run_type은 improvement_comparison이다(독립 최종 평가 아님).

    uv run python seat_recompare.py evaluation
    uv run python seat_recompare.py dev
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from seat_calibration import ROOT, CalibrationConfig, calibrate, decide, load_samples


def metrics(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs: (정답 seated, 예측 present)"""
    tp = sum(1 for y, p in pairs if y and p)
    fp = sum(1 for y, p in pairs if not y and p)
    tn = sum(1 for y, p in pairs if not y and not p)
    fn = sum(1 for y, p in pairs if y and not p)
    n = len(pairs)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    r = lambda v: None if v is None else round(v, 3)  # noqa: E731
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": r((tp + tn) / n if n else None),
            "precision": r(prec), "recall": r(rec), "f1": r(f1)}


def per_image(samples: list[dict], ratios: list[float], mode: str) -> list[dict]:
    from seat_rules import Rule, Seat, box_features
    from seat_rules import decide as rule_decide

    rule_a, rule_b, seat = Rule("overlap"), Rule("area≥0.2", min_area=0.2), Seat()
    groups: dict[str, list[dict]] = {}
    for s in samples:
        groups.setdefault(s["group"], []).append(s)
    rows = []
    for g, items in sorted(groups.items()):
        items = sorted(items, key=lambda s: s["image_id"])
        base_cfg = CalibrationConfig()
        calib_items = [s for s in items if s["label"] == "seated" and "normal" in s["tags"]][: max(base_cfg.min_frames, 5)]
        frames = [{"size": s["size"], "boxes": s["boxes"], "lighting": s.get("lighting_features")} for s in calib_items]
        protocol = calibrate(frames, base_cfg)
        calib = protocol if mode == "protocol" or protocol.status == "ok" else calibrate(frames, replace(base_cfg, gated=False))
        used = {s["image_id"] for s in calib_items}
        for s in items:
            w, h = s["size"]
            feats = [box_features(b["box"], b["score"], w, h, seat) for b in s["boxes"]]
            row = {"image_id": s["image_id"], "group": g, "seated": s["label"] == "seated", "tags": s["tags"],
                   "role": "calibration" if s["image_id"] in used else "test",
                   "calibration_status": calib.status, "calibration_reason": calib.reason,
                   "A": rule_decide(feats, rule_a, base_cfg.conf)[0], "B": rule_decide(feats, rule_b, base_cfg.conf)[0]}
            for ratio in ratios:
                if row["role"] == "calibration":
                    row[f"C{ratio}"] = None
                    continue
                d = decide(s["boxes"], w, h, calib, replace(base_cfg, area_ratio=ratio))
                row[f"C{ratio}"] = None if d["state"] == "unknown" else d["state"] == "present"
            rows.append(row)
    return rows


def summarize(rows: list[dict], ratios: list[float]) -> dict:
    total = len(rows)
    out = {"total_images": total}
    calib_n = sum(r["role"] == "calibration" for r in rows)
    pct = lambda k: round(k / total, 3) if total else None  # noqa: E731
    for ratio in ratios:
        key = f"C{ratio}"
        unknown = [r for r in rows if r["role"] == "test" and r[key] is None]
        decided = [r for r in rows if r[key] is not None]
        reasons: dict[str, int] = {}
        for r in unknown:
            reasons[r["calibration_reason"]] = reasons.get(r["calibration_reason"], 0) + 1
        out[key] = {
            "coverage": {"calibration_frames": calib_n, "calibration_frames_ratio": pct(calib_n),
                         "unknown": len(unknown), "unknown_ratio": pct(len(unknown)), "unknown_reasons": reasons,
                         "decidable": len(decided), "decidable_ratio": pct(len(decided))},
            "same_decidable_set": {
                "A_overlap": metrics([(r["seated"], r["A"]) for r in decided]),
                "B_fixed_area_0.2": metrics([(r["seated"], r["B"]) for r in decided]),
                f"C_relative_{ratio}": metrics([(r["seated"], r[key]) for r in decided]),
            },
            "C_unknown_by_label": {"seated": sum(r["seated"] for r in unknown), "empty": sum(not r["seated"] for r in unknown)},
        }
    out["all_images"] = {"A_overlap": metrics([(r["seated"], r["A"]) for r in rows]),
                         "B_fixed_area_0.2": metrics([(r["seated"], r["B"]) for r in rows]),
                         "coverage": 1.0}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=("dev", "evaluation"))
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolox_nano_fp32.onnx")
    parser.add_argument("--manifest", type=Path, default=ROOT / "test_photos" / "manifest.csv")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.65])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples = load_samples(args.manifest, "calibration" if args.split == "dev" else "evaluation", args.model)
    result = {"run_type": "experiment" if args.split == "dev" else "improvement_comparison",
              "note": "정지 사진 시뮬레이션(참고값). 촬영 그룹을 같은 카메라 설치로 가정. 실시간 안정성은 검증하지 않음. "
                      "evaluation은 1차 평가에서 본 사진이라 독립 최종 평가가 아님.",
              "model": args.model.name, "modes": {}}
    for mode in ("reference", "protocol"):
        rows = per_image(samples, args.ratios, mode)
        result["modes"][mode] = {"summary": summarize(rows, args.ratios),
                                 "groups": sorted({(r["group"], r["calibration_status"], r["calibration_reason"]) for r in rows}),
                                 "images": rows}
    for mode, m in result["modes"].items():
        s = m["summary"]
        print(f"[{mode}] 전체 {s['total_images']}장 | 전체 사진 A {s['all_images']['A_overlap']} | B {s['all_images']['B_fixed_area_0.2']}")
        for ratio in args.ratios:
            c = s[f"C{ratio}"]
            print(f"  C{ratio} coverage {c['coverage']}")
            for k, v in c["same_decidable_set"].items():
                print(f"    {k}: {v}")
        for g in m["groups"]:
            print("   ", g)
    out = args.output or ROOT / "runs" / "step6" / f"seat_recompare_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
