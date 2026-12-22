"""STEP 5: 모델 × 영상 전처리 정책 비교 (실험용).

- dev: 보정 split 실제 사진 41장(Q+D)과 증강 사진. 정책 선택에 쓴다.
- evaluation: 평가 사진 187장. 정책을 고른 뒤 개선 비교에만 쓴다(독립 최종 평가 아님).

정책(조명 분류별 전처리, adaptive_preprocess.py 기본 파라미터):
    none       원본
    clahe_all  모든 사진에 Y 채널 CLAHE
    adaptive   dim·backlight로 분류된 사진만 CLAHE (normal·uncertain·오류는 원본)

판정은 config.json 기본값(conf 0.3, ROI overlap 0.5)과 STEP 4 후보 규칙(면적≥0.2)을 함께 기록한다.

    uv run python preprocess_compare.py dev
    uv run python preprocess_compare.py evaluation --models ... --policies none adaptive
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from adaptive_preprocess import Preprocess, apply, classify, lighting_features
from postprocess import person_detections
from preprocess import preprocess
from quant_diagnose import PHOTOS, session
from seat import decide
from settings import load_settings

ROOT = Path(__file__).resolve().parent
POLICIES = {"none": {}, "clahe_all": {"*": Preprocess("clahe")},
            "adaptive": {"dim": Preprocess("clahe"), "backlight": Preprocess("clahe")}}
DEFAULT_MODELS = ["models/yolox_nano_fp32.onnx", "models/yolox_nano_int8_firstpass.onnx",
                  "models/yolox_nano_int8_step4_candidate.onnx"]
FOCUS_TAGS = ("normal", "head_down", "lean_left", "lean_right", "partial_visible", "standing_in_roi", "side_view",
              "clothes", "object_on_seat", "bag", "doll", "person_outside_roi", "empty_seat")


def rows_for(split: str, manifest: Path) -> list[dict]:
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)]
    if split == "dev":
        return [r for r in rows if r["split"] == "calibration"]
    return [r for r in rows if r["split"] == "evaluation"]


def metrics(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(y and p for y, p in pairs)
    fp = sum((not y) and p for y, p in pairs)
    tn = sum((not y) and (not p) for y, p in pairs)
    fn = sum(y and (not p) for y, p in pairs)
    def r(a, b):
        return round(a / b, 4) if b else None
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "count": len(pairs), "accuracy": r(tp + tn, len(pairs)),
            "precision": r(tp, tp + fp), "recall": r(tp, tp + fn), "f1": r(2 * tp, 2 * tp + fp + fn),
            "absent_to_present_rate": r(fp, fp + tn), "present_to_absent_rate": r(fn, tp + fn)}


def run(split: str, models: list[Path], policies: list[str], manifest: Path) -> dict:
    settings = load_settings()
    rows = rows_for(split, manifest)
    images = {r["image_path"]: cv2.imread(str(PHOTOS / r["image_path"]), cv2.IMREAD_COLOR) for r in rows}
    light = {}
    for k, im in images.items():
        t = time.perf_counter()
        f = lighting_features(im)
        label, why = classify(f)
        light[k] = {"class": label, "why": why, "features": f, "ms": (time.perf_counter() - t) * 1e3}
    processed, pp_ms, applied = {}, {}, {}
    for pol in policies:
        for k, im in images.items():
            p = POLICIES[pol].get("*") or POLICIES[pol].get(light[k]["class"]) or Preprocess()
            t = time.perf_counter()
            processed[(pol, k)] = apply(im, p)[0]
            pp_ms[(pol, k)] = (time.perf_counter() - t) * 1e3
            applied[(pol, k)] = p.method
    out = {"run_type": "experiment" if split == "dev" else "improvement_comparison",
           "note": ("보정 split(Q/D·증강) 사진으로 한 정책 선택용 실험입니다." if split == "dev" else
                    "정책을 고른 뒤 평가 사진으로 한 개선 비교입니다. 1차 평가에서 이미 본 사진이라 독립 최종 평가가 아닙니다."),
           "split": split, "images": len(rows), "settings": {"conf": settings.score_threshold, "roi": str(settings.seat_roi),
                                                               "min_overlap": settings.min_overlap},
           "lighting_tag_vs_class": {}, "results": {}, "details": {}}
    for r in rows:
        key = f"{r['lighting']}→{light[r['image_path']]['class']}"
        out["lighting_tag_vs_class"][key] = out["lighting_tag_vs_class"].get(key, 0) + 1
    fp32_scores = {}
    for model in models:
        sess = session(model)
        name = model.stem
        for pol in policies:
            pairs, area_pairs, by_light, by_tag, ms, det = [], [], {}, {}, [], []
            for r in rows:
                k = r["image_path"]
                im = processed[(pol, k)]
                h, w = im.shape[:2]
                t = time.perf_counter()
                tensor, lb = preprocess(im, settings.input_size)
                raw = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
                ms.append((time.perf_counter() - t) * 1e3)
                dets = person_detections(raw, lb, score_threshold=settings.score_threshold, nms_threshold=settings.nms_threshold)
                d = decide(dets, settings.seat_roi, w, h, min_overlap=settings.min_overlap)
                present = d.state == "present"
                area_ok = any(((x.x2 - x.x1) * (x.y2 - x.y1)) / (w * h) >= 0.2 for x in dets if x.score > settings.score_threshold
                              and decide([x], settings.seat_roi, w, h, min_overlap=settings.min_overlap).state == "present")
                y = r["label"] == "seated"
                top = float((raw[0][:, 4] * raw[0][:, 5]).max())
                pairs.append((y, present))
                area_pairs.append((y, area_ok))
                by_light.setdefault(r["lighting"], []).append((y, present))
                for tag in [t for t in r["condition"].split(";") if t in FOCUS_TAGS]:
                    by_tag.setdefault(tag, []).append((y, present))
                ref = fp32_scores.get((pol, k))
                if "fp32" in name:
                    fp32_scores[(pol, k)] = top
                det.append({"image": k, "label": r["label"], "lighting": r["lighting"], "source": r["source_type"],
                            "class": light[k]["class"], "applied": applied[(pol, k)], "present": present,
                            "present_area02": area_ok, "top_score": round(top, 4),
                            "fp32_top_score": None if ref is None else round(ref, 4),
                            "boxes": [[round(x.x1 / w, 4), round(x.y1 / h, 4), round(x.x2 / w, 4), round(x.y2 / h, 4),
                                       round(x.score, 4)] for x in dets]})
            seated_scores = [x["top_score"] for x in det if x["label"] == "seated"]
            drops = [x["fp32_top_score"] - x["top_score"] for x in det if x["fp32_top_score"] is not None]
            out["results"][f"{name}|{pol}"] = {
                "model": name, "policy": pol, "applied_images": sum(applied[(pol, r['image_path'])] != "none" for r in rows),
                "baseline_rule": metrics(pairs), "area02_rule": metrics(area_pairs),
                "by_lighting": {k: metrics(v) for k, v in sorted(by_light.items())},
                "by_condition": {k: metrics(v) for k, v in sorted(by_tag.items())},
                "seated_top_score_mean": round(float(np.mean(seated_scores)), 4) if seated_scores else None,
                "fp32_top_score_drop_median": round(float(np.median(drops)), 4) if drops else None,
                "python_ms_mean": round(float(np.mean(ms)), 2),
                "image_preprocess_ms_mean": round(float(np.mean([pp_ms[(pol, r['image_path'])] for r in rows])), 2),
            }
            out["details"][f"{name}|{pol}"] = det
    out["lighting_analysis_ms_mean"] = round(float(np.mean([v["ms"] for v in light.values()])), 3)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=("dev", "evaluation"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    parser.add_argument("--manifest", type=Path, default=PHOTOS / "manifest.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    models = [ROOT / m if not Path(m).is_absolute() else Path(m) for m in args.models]
    out = run(args.split, models, args.policies, args.manifest)
    path = args.output or ROOT / "runs" / "step5" / f"preprocess_{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("조명 태그→분류", out["lighting_tag_vs_class"], "분석 ms", out["lighting_analysis_ms_mean"])
    for key, r in out["results"].items():
        b, a = r["baseline_rule"], r["area02_rule"]
        bl = r["by_lighting"]
        lt = " ".join(f"{k}:{v['tp']}/{v['tp'] + v['fn']}착석,{v['fp']}FP" for k, v in bl.items())
        hd = r["by_condition"].get("head_down")
        print(f"{key:48s} 적용 {r['applied_images']:3d} | 기존 {b['tp']}/{b['fp']}/{b['tn']}/{b['fn']} acc {b['accuracy']} f1 {b['f1']}"
              f" | 면적≥0.2 {a['tp']}/{a['fp']}/{a['tn']}/{a['fn']} acc {a['accuracy']} | {lt}"
              f" | 고개숙임 {hd and hd['tp']}/{hd and hd['count']} | 착석점수 {r['seated_top_score_mean']} drop {r['fp32_top_score_drop_median']}"
              f" | 전처리 {r['image_preprocess_ms_mean']}ms")


if __name__ == "__main__":
    main()
