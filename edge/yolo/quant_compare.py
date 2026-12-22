"""양자화 후보를 개발(D) 사진으로 비교한다. 평가(evaluation) 사진은 쓰지 않는다.

D = quant_diagnose.calibration_halves()의 dev 쪽(보정 split의 실제 사진 중 Q 보정에 쓰지 않은 단위).
지표: FP32 대비 사람 점수 충실도, 기본 좌석 판정(config.json)의 정답 수·FP32 일치 수, 조명별 결과,
Python CPU 1스레드 추론 시간(중앙값·p95).

사용법:
    uv run python quant_compare.py models/step4/*.onnx
결과: runs/step4/quant_compare.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from postprocess import person_detections
from preprocess import preprocess
from quant_diagnose import FP32_MODEL, PHOTOS, ROOT, calibration_halves, run_all, score_fidelity, session
from seat import decide
from settings import load_settings


def decisions(outputs, letterboxes, sizes, settings) -> list[bool]:
    out = []
    for raw, lb, (w, h) in zip(outputs, letterboxes, sizes):
        dets = person_detections(raw, lb, score_threshold=settings.score_threshold, nms_threshold=settings.nms_threshold)
        out.append(decide(dets, settings.seat_roi, w, h, min_overlap=settings.min_overlap,
                          method=settings.seat_method).state == "present")
    return out


def timing(sess, tensors, warmup: int = 3, repeat: int = 2) -> dict:
    name = sess.get_inputs()[0].name
    for t in tensors[:warmup]:
        sess.run(None, {name: t})
    ms = []
    for _ in range(repeat):
        for t in tensors:
            t0 = time.perf_counter_ns()
            sess.run(None, {name: t})
            ms.append((time.perf_counter_ns() - t0) / 1e6)
    return {"mean": round(float(np.mean(ms)), 2), "p50": round(float(np.median(ms)), 2),
            "p95": round(float(np.percentile(ms, 95)), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path, default=PHOTOS / "manifest.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "step4" / "quant_compare.json")
    parser.add_argument("--image-preprocess", default="none", choices=("none", "clahe", "adaptive_gamma", "shadow_lift"),
                        help="모든 모델(기준 FP32 포함)의 추론 입력에 같은 영상 전처리를 적용")
    args = parser.parse_args()

    settings = load_settings()
    dev = calibration_halves(args.manifest)["dev"]
    images = [cv2.imread(str(PHOTOS / r["image_path"]), cv2.IMREAD_COLOR) for r in dev]
    if args.image_preprocess != "none":
        from adaptive_preprocess import Preprocess, apply

        images = [apply(im, Preprocess(args.image_preprocess))[0] for im in images]
    prepped = [preprocess(im, settings.input_size) for im in images]
    tensors, lbs = [t for t, _ in prepped], [lb for _, lb in prepped]
    sizes = [(im.shape[1], im.shape[0]) for im in images]
    labels = [r["label"] == "seated" for r in dev]
    lights = [r["lighting"] for r in dev]

    fp32 = session(FP32_MODEL)
    ref = run_all(fp32, tensors)
    ref_dec = decisions(ref, lbs, sizes, settings)
    results = []
    for path in [FP32_MODEL, *args.models]:
        sess = session(path)
        out = run_all(sess, tensors)
        dec = decisions(out, lbs, sizes, settings)
        by_light = {}
        for light in sorted(set(lights)):
            idx = [i for i, x in enumerate(lights) if x == light]
            by_light[light] = {
                "n": len(idx),
                "correct": sum(dec[i] == labels[i] for i in idx),
                "seated_detected": f"{sum(dec[i] for i in idx if labels[i])}/{sum(labels[i] for i in idx)}",
            }
        results.append({
            "model": str(path.resolve().relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "fidelity": score_fidelity(ref, out, settings.score_threshold),
            "correct": sum(d == y for d, y in zip(dec, labels)),
            "same_as_fp32": sum(d == r for d, r in zip(dec, ref_dec)),
            "seated_detected": f"{sum(d for d, y in zip(dec, labels) if y)}/{sum(labels)}",
            "empty_false_present": f"{sum(d for d, y in zip(dec, labels) if not y)}/{len(labels) - sum(labels)}",
            "by_lighting": by_light,
            "python_inference_ms": timing(sess, tensors),
        })
    output = {"run_type": "experiment", "data": "보정 split의 D 절반(실제 사진만)", "images": len(dev),
              "image_preprocess": args.image_preprocess,
              "settings": settings.describe(), "models": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        f = r["fidelity"]
        print(f"{Path(r['model']).stem:30s} correct {r['correct']}/{len(dev)} sameFP32 {r['same_as_fp32']} "
              f"seated {r['seated_detected']} FP {r['empty_false_present']} | objSQNR {f['obj_sqnr_median']:5.1f} "
              f"drop {f['top_anchor_score_drop_median']} | "
              + " ".join(f"{k}:{v['seated_detected']}" for k, v in r["by_lighting"].items())
              + f" | {r['python_inference_ms']['p50']} ms")


if __name__ == "__main__":
    main()
