"""좌석 판정 후보 설정 비교 (개발용 사진 또는 보정용 데이터 전용).

config.json 설정을 기준값으로 두고 아래 후보 조합의 판정을 한 번에 비교한다. 설정을 바꾸거나 자동으로 고르지 않는다.
- 사람 검출 confidence: 0.3, 0.4, 0.5, 0.6
- 좌석 ROI 좌우 여백: 15%, 20%, 25% (위아래는 config.json 값 유지)
- 판정 방식: overlap(최소 겹침 0.5, 0.6, 0.7), center(박스 중심점)

정식 평가(evaluation split) 사진은 임계값 결정에 쓰지 않으므로 받지 않는다.
매니페스트를 주면 calibration split만 쓴다. 결과는 runs/에 저장하며 정식 성능 수치가 아니다.

사용법:
    uv run python seat_experiment.py --sample data/test_photos/seated_bright.jpg=seated \\
        --sample data/test_photos/empty_seat.jpg=empty ...
    uv run python seat_experiment.py --manifest data/dataset/manifest.csv   # calibration split만
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import replace
from pathlib import Path

import cv2

from dataset import read_manifest
from detector import PersonDetector
from export_fp32 import display_path
from postprocess import person_detections
from preprocess import preprocess
from runinfo import ROOT
from seat import SeatRoi, decide
from settings import Settings, load_settings

SCORE_THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
SIDE_MARGINS = (0.15, 0.2, 0.25)
OVERLAPS = (0.5, 0.6, 0.7)
DEFAULT_MODELS = [ROOT / "models" / "yolox_nano_fp32.onnx", ROOT / "models" / "yolox_nano_int8_webcam5_tmp.onnx"]
LABELS = {"seated": True, "empty": False}


def candidates(base: Settings) -> list[dict]:
    """비교할 설정 목록. center 방식은 min_overlap을 쓰지 않으므로 기준값 하나만 둔다."""
    out = []
    for thr, margin in itertools.product(SCORE_THRESHOLDS, SIDE_MARGINS):
        for method, overlap in [("overlap", o) for o in OVERLAPS] + [("center", base.min_overlap)]:
            out.append({"score_threshold": thr, "side_margin": margin, "method": method, "min_overlap": overlap})
    return out


def apply(base: Settings, c: dict) -> Settings:
    roi = SeatRoi(c["side_margin"], base.seat_roi.y1, round(1 - c["side_margin"], 6), base.seat_roi.y2)
    return replace(base, score_threshold=c["score_threshold"], seat_roi=roi, min_overlap=c["min_overlap"],
                   seat_method=c["method"])


def is_baseline(base: Settings, c: dict) -> bool:
    return (c["score_threshold"] == base.score_threshold and c["method"] == base.seat_method
            and c["min_overlap"] == base.min_overlap and c["side_margin"] == base.seat_roi.x1
            and round(1 - c["side_margin"], 6) == base.seat_roi.x2)


def run_model(model: Path, samples: list[tuple[Path, bool]], base: Settings) -> dict:
    detector = PersonDetector.from_file(model, base)
    raws = []
    for path, seated in samples:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"이미지를 읽지 못했습니다: {path.name}")
        tensor, letterbox = preprocess(image, base.input_size)
        raw = detector._session.run(None, {detector._input_name: tensor})[0]
        raws.append((path.name, seated, raw, letterbox, image.shape[1], image.shape[0]))

    rows = []
    for c in candidates(base):
        s = apply(base, c)
        per_image, tp, fn, fp, tn = [], 0, 0, 0, 0
        for name, seated, raw, letterbox, w, h in raws:
            dets = person_detections(raw, letterbox, score_threshold=s.score_threshold, nms_threshold=s.nms_threshold)
            d = decide(dets, s.seat_roi, w, h, min_overlap=s.min_overlap, method=s.seat_method)
            present = d.state == "present"
            tp += seated and present
            fn += seated and not present
            fp += (not seated) and present
            tn += (not seated) and not present
            per_image.append({"image": name, "label": "seated" if seated else "empty", "state": d.state,
                              "confidence": None if d.confidence is None else round(d.confidence, 4),
                              "persons_total": d.persons_total, "correct": present == seated})
        rows.append({**c, "baseline": is_baseline(base, c), "missed_seated": fn, "false_present": fp,
                     "correct": tp + tn, "total": len(raws), "images": per_image})
    return {"model": display_path(model), "candidates": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--sample", action="append", metavar="PATH=seated|empty", help="개발용 사진과 실제 상태")
    src.add_argument("--manifest", type=Path, help="매니페스트 (calibration split만 사용)")
    parser.add_argument("--model", type=Path, action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "seat_experiment.json")
    args = parser.parse_args()

    if args.manifest:
        rows, errors = read_manifest(args.manifest)
        if errors:
            raise SystemExit("매니페스트 형식 오류:\n" + "\n".join(errors))
        # 증강본(source_type=augmented)은 보정 전용이므로 설정 비교에서 뺀다
        with args.manifest.open(encoding="utf-8-sig", newline="") as f:
            augmented = {i for i, r in enumerate(csv.DictReader(f), start=2) if r.get("source_type") == "augmented"}
        samples = [(s.image_path, s.seated) for s in rows if s.split == "calibration" and s.row not in augmented]
        source = "manifest-calibration"
    else:
        samples = []
        for item in args.sample:
            path, _, label = item.rpartition("=")
            if label not in LABELS or not path:
                parser.error(f"--sample은 PATH=seated 또는 PATH=empty 형식이어야 합니다: {item}")
            samples.append((Path(path), LABELS[label]))
        source = "development-photos"
    if not samples:
        parser.error("비교할 사진이 없습니다.")
    models = args.model or [m for m in DEFAULT_MODELS if m.exists()]

    base = load_settings()
    report = {
        "note": "후보 설정 비교용 임시 결과입니다. 정식 성능 수치가 아니며 설정을 확정하지 않습니다.",
        "source": source,
        "baseline": base.describe(),
        "images": len(samples),
        "models": [run_model(m, samples, base) for m in models],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for m in report["models"]:
        print(f"\n## {m['model']}  (놓친 착석 / 빈 좌석 present / 정답 수)")
        for r in m["candidates"]:
            how = f"overlap≥{r['min_overlap']}" if r["method"] == "overlap" else "center"
            wrong = ", ".join(f"{i['image']}→{i['state']}" for i in r["images"] if not i["correct"]) or "-"
            mark = " ← 기준" if r["baseline"] else ""
            print(f"conf>{r['score_threshold']} 여백{int(r['side_margin'] * 100)}% {how:<12} "
                  f"{r['missed_seated']} / {r['false_present']} / {r['correct']}/{r['total']}  오판: {wrong}{mark}")
    print(f"\n저장: {display_path(args.output)}")


if __name__ == "__main__":
    main()
