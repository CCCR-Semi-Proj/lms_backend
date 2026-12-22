"""매니페스트의 평가용 사진으로 착석 판정 정확도를 계산한다.

- 양성은 '좌석에 사람 있음(seated)'이다. 예측 present = 양성.
- TP: 착석을 present로, FN: 착석을 absent로(놓친 착석자), FP: 빈 좌석을 present로, TN: 빈 좌석을 absent로.
- 정밀도 = TP/(TP+FP), 재현율 = TP/(TP+FN), F1 = 2·P·R/(P+R), 정확도 = (TP+TN)/전체. 분모가 0이면 null(N/A).
- present_to_absent_rate = FN/(TP+FN) (실제 착석을 absent로), absent_to_present_rate = FP/(FP+TN) (실제 빈 좌석을 present로).
- 조명별, 조건 태그별(매니페스트 condition, ';' 구분) 결과를 함께 낸다.
- evaluation split만 사용한다. calibration 사진은 보지 않는다.
- 모든 모델에 같은 사진, 전처리, 후처리, ROI, 임계값, 세션 설정을 쓴다.
- 사진 한 장씩 판정한다(프레임 기준). 실시간 안정화(stabilizer.py)는 적용하지 않는다.
- 브라우저 WASM 평가는 browser/evaluate.html에서 따로 실행하며 runtime 필드로 구분한다.

정식 실행은 매니페스트 검사(수량·동의·회차 분리)를 통과해야 하며 결과를 results/에 저장한다.
--first-pass는 1차 평가 수량 기준(dataset.FIRST_PASS_COUNTS)으로 검사하고 runs/first_pass/에 저장한다.
--trial은 검사 결과와 관계없이 돌리고 runs/에 저장한다. 임시 결과는 최종 성능으로 쓰지 않는다.

사용법:
    uv run python evaluate.py --manifest data/dataset/manifest.csv
    uv run python evaluate.py --manifest data/test_photos/manifest.csv --trial
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from dataset import ValidationReport, required_counts_for, validate
from detector import PersonDetector
from export_fp32 import display_path, sha256
from runinfo import ROOT, environment, ratio
from seat import center_in_roi, decide, overlap_ratio
from settings import Settings, load_settings

DEFAULT_MODELS = [ROOT / "models" / "yolox_nano_fp32.onnx", ROOT / "models" / "yolox_nano_int8.onnx"]


def confusion(pairs: list[tuple[bool, bool]]) -> dict:
    """(실제 착석, 예측 present) 목록으로 지표를 계산한다."""
    tp = sum(1 for y, p in pairs if y and p)
    fn = sum(1 for y, p in pairs if y and not p)
    fp = sum(1 for y, p in pairs if not y and p)
    tn = sum(1 for y, p in pairs if not y and not p)
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    tpr, tnr = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "missed_seated": fn,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, len(pairs)),
        "balanced_accuracy": None if tpr is None or tnr is None else round((tpr + tnr) / 2, 4),
        "present_to_absent_rate": ratio(fn, tp + fn),
        "absent_to_present_rate": ratio(fp, fp + tn),
        "count": len(pairs),
    }


def manifest_extras(path: Path) -> dict[int, dict]:
    """행 번호(헤더=1) → dataset.py 열 밖의 추가 열(image_id, file_path 등). 없으면 빈 dict."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return {i: row for i, row in enumerate(csv.DictReader(f), start=2)}


def evaluate_model(model_path: Path, report: ValidationReport, settings: Settings, threads: int,
                   extras: dict[int, dict] | None = None) -> tuple[dict, list]:
    detector = PersonDetector.from_file(model_path, settings, intra_op_threads=threads)
    pairs, by_lighting, by_condition, rows, errors = [], defaultdict(list), defaultdict(list), [], 0
    extras = extras or {}
    for sample in report.split("evaluation"):
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            errors += 1
            continue
        h, w = image.shape[:2]
        detections = detector.detect(image)
        decision = decide(detections, settings.seat_roi, w, h, min_overlap=settings.min_overlap,
                          method=settings.seat_method)
        predicted = decision.state == "present"
        pairs.append((sample.seated, predicted))
        by_lighting[sample.lighting].append((sample.seated, predicted))
        tags = [t for t in sample.condition.split(";") if t] or ["(none)"]
        for t in tags:
            by_condition[t].append((sample.seated, predicted))
        roi_px = settings.seat_roi.to_pixels(w, h)
        extra = extras.get(sample.row, {})
        rows.append(
            {
                "row": sample.row,
                "image_id": extra.get("image_id"),
                "file_path": extra.get("file_path"),
                "session_id": sample.session_id,
                "label": sample.label,
                "lighting": sample.lighting,
                "condition_tags": tags,
                "predicted": decision.state,
                "correct": predicted == sample.seated,
                "confidence": decision.confidence,
                "persons_total": decision.persons_total,
                "persons_in_seat": decision.persons_in_seat,
                "image_size": [w, h],
                "roi_px": [round(v, 1) for v in roi_px],
                "boxes": [
                    {"box": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
                     "score": round(d.score, 4),
                     "overlap": round(overlap_ratio(d, roi_px), 4),
                     "center_in_roi": center_in_roi(d, roi_px)}
                    for d in detections
                ],
            }
        )
    summary = {
        "model": display_path(model_path),
        "sha256": sha256(model_path),
        "bytes": model_path.stat().st_size,
        "unreadable_images": errors,
        "metrics": confusion(pairs),
        "by_lighting": {k: confusion(v) for k, v in sorted(by_lighting.items())},
        "by_condition": {k: confusion(v) for k, v in sorted(by_condition.items())},
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", help="평가할 모델 (여러 번 지정 가능)")
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op 스레드 수 (모든 모델 동일)")
    parser.add_argument("--trial", action="store_true", help="매니페스트 검사 실패와 관계없이 임시로 실행")
    parser.add_argument("--first-pass", action="store_true", help="1차 평가 수량 기준으로 검사하고 runs/first_pass/에 저장")
    parser.add_argument("--improvement", action="store_true",
                        help="1차 평가 결과를 보고 만든 개선안의 비교 평가 (독립 최종 평가 아님). --first-pass와 함께, runs/step4/에 저장")
    parser.add_argument("--output", type=Path, help="요약 JSON 경로")
    args = parser.parse_args()

    models = args.model or [m for m in DEFAULT_MODELS if m.exists()]
    if not models:
        parser.error("평가할 모델이 없습니다.")
    report = validate(args.manifest, required_counts=required_counts_for(args.first_pass))
    if not report.ok and not args.trial:
        print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
        raise SystemExit("매니페스트 검사를 통과하지 못했습니다. 임시 실행은 --trial을 사용하세요.")
    if args.trial:
        run_type = "trial"
    else:
        run_type = "first_pass" if args.first_pass else "formal"
        if args.improvement:
            if not args.first_pass:
                parser.error("--improvement는 --first-pass와 함께 씁니다.")
            run_type = "improvement_comparison"
    if run_type == "formal" and any("tmp" in m.stem for m in models):
        parser.error("임시(tmp) 모델은 정식 평가에 쓸 수 없습니다.")
    extras = manifest_extras(args.manifest)

    settings = load_settings()
    results, details = [], {}
    for model in models:
        summary, rows = evaluate_model(model, report, settings, args.threads, extras)
        summary["temporary_model"] = "tmp" in model.stem
        results.append(summary)
        details[model.name] = rows

    output = {
        "run_type": run_type,
        "note": {
            "formal": None,
            "first_pass": "1차 평가 결과입니다. 평가 수량이 목표(200장)보다 적고 팀원·회차가 확정되지 않았습니다. 최종 모델·설정 결정에 단독으로 쓰지 않습니다.",
            "trial": "임시 실행 결과입니다. 최종 성능으로 기록하지 않습니다.",
            "improvement_comparison": "같은 평가 사진(1차 평가에서 결과를 이미 본 사진)으로 한 개선 비교입니다. 독립적인 최종 평가가 아닙니다.",
        }[run_type],
        "environment": environment(),
        "manifest": {
            "sha256": sha256(args.manifest),
            "validation_ok": report.ok,
            "validation_errors": len(report.errors),
            "counts": report.counts,
        },
        "runtime": "onnxruntime-python-cpu",
        "decision_basis": "frame",
        "settings": {
            **settings.describe(),
            "threads": args.threads,
            "providers": ["CPUExecutionProvider"],
        },
        "models": results,
    }
    default_dir = ROOT / {"formal": "results", "first_pass": "runs/first_pass", "trial": "runs",
                          "improvement_comparison": "runs/step4"}[run_type]
    out_path = args.output or default_dir / "evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 사진별 결과(경로·박스 포함)는 로컬(runs/)에만 둔다
    detail_path = out_path.with_name(out_path.stem + "_details.json") if run_type != "formal" else ROOT / "runs" / "evaluation_details.json"
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
