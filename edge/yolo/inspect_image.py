"""사진 한 장씩 person 검출과 좌석 판정 과정을 보여 준다. 성능 측정용이 아니다.

출력 항목
- 이미지 크기, 좌석 ROI(픽셀), 판정에 쓴 임계값
- 사람 박스마다 좌표, confidence(물체 점수 × person 점수), ROI 겹침 비율, 좌석 안 여부
- 최종 판정(present/absent)

--annotate DIR을 주면 박스와 ROI를 그린 사진을 DIR에 저장한다.
저장 위치는 Git에서 제외되는 runs/ 아래를 쓰고, 확인 후 지운다.

사용법:
    uv run python inspect_image.py data/test_photos/seated_01.jpg
    uv run python inspect_image.py data/test_photos/*.jpg --annotate runs/inspect
    uv run python inspect_image.py photo.jpg --roi 0.2,0.1,0.8,1.0 --min-overlap 0.6
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2

from detector import PersonDetector
from seat import SEAT_METHODS, SeatRoi, decide, in_seat, overlap_ratio
from settings import load_settings

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "yolox_nano_fp32.onnx"


def parse_roi(text: str) -> SeatRoi:
    try:
        return SeatRoi(*(float(v) for v in text.split(",")))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"ROI는 x1,y1,x2,y2 비율 네 개여야 합니다: {exc}") from None


def inspect(detector: PersonDetector, image) -> dict:
    s = detector.settings
    h, w = image.shape[:2]
    roi_px = s.seat_roi.to_pixels(w, h)
    detections = detector.detect(image)
    decision = decide(detections, s.seat_roi, w, h, min_overlap=s.min_overlap, method=s.seat_method)
    people = []
    for d in detections:
        ratio = overlap_ratio(d, roi_px)
        people.append(
            {
                "box": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
                "confidence": round(d.score, 4),
                "roi_overlap": round(ratio, 4),
                "in_seat": in_seat(d, roi_px, min_overlap=s.min_overlap, method=s.seat_method),
            }
        )
    return {
        "image_size": [w, h],
        "roi_px": [round(v, 1) for v in roi_px],
        "people": people,
        "decision": {
            "state": decision.state,
            "confidence": None if decision.confidence is None else round(decision.confidence, 4),
            "persons_in_seat": decision.persons_in_seat,
            "persons_total": decision.persons_total,
        },
    }


def annotate(image, result: dict, path: Path) -> None:
    out = image.copy()
    x1, y1, x2, y2 = (int(v) for v in result["roi_px"])
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
    for p in result["people"]:
        bx1, by1, bx2, by2 = (int(v) for v in p["box"])
        color = (0, 200, 0) if p["in_seat"] else (0, 0, 255)
        cv2.rectangle(out, (bx1, by1), (bx2, by2), color, 2)
        label = f"{p['confidence']:.2f} / {p['roi_overlap']:.2f}"
        label_y = by1 - 5 if by1 >= 20 else by1 + 20  # 위쪽이 잘리면 박스 안에 쓴다
        cv2.putText(out, label, (bx1 + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    state = result["decision"]["state"]
    h = out.shape[0]
    cv2.rectangle(out, (0, h - 36), (180, h), (0, 0, 0), -1)
    cv2.putText(out, state, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--roi", type=parse_roi, help="config.json 대신 쓸 ROI 비율 x1,y1,x2,y2")
    parser.add_argument("--min-overlap", type=float, help="config.json 대신 쓸 최소 겹침 비율")
    parser.add_argument("--score-threshold", type=float, help="config.json 대신 쓸 사람 검출 점수 임계값")
    parser.add_argument("--method", choices=SEAT_METHODS, help="config.json 대신 쓸 판정 방식")
    parser.add_argument("--annotate", type=Path, help="박스를 그린 사진을 저장할 폴더 (runs/ 아래 권장)")
    args = parser.parse_args()

    settings = load_settings()
    overrides = {}
    if args.roi is not None:
        overrides["seat_roi"] = args.roi
    if args.min_overlap is not None:
        if not 0.0 < args.min_overlap <= 1.0:
            parser.error("--min-overlap은 0 초과 1 이하여야 합니다.")
        overrides["min_overlap"] = args.min_overlap
    if args.score_threshold is not None:
        if not 0.0 <= args.score_threshold < 1.0:
            parser.error("--score-threshold는 0 이상 1 미만이어야 합니다.")
        overrides["score_threshold"] = args.score_threshold
    if args.method is not None:
        overrides["seat_method"] = args.method
    settings = replace(settings, **overrides)
    detector = PersonDetector.from_file(args.model, settings)

    report = {
        "model": args.model.name,
        "settings": {**settings.describe(), "overrides": sorted(overrides)},
        "images": [],
    }
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            report["images"].append({"image": path.name, "error": "이미지를 읽지 못했습니다."})
            continue
        result = {"image": path.name, **inspect(detector, image)}
        if args.annotate:
            annotate(image, result, args.annotate / f"{path.stem}_inspect.jpg")
        report["images"].append(result)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
