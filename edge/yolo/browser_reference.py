"""브라우저 비교용 입력과 Python 기준값을 runs/browser_inputs/에 만든다.

이미지마다 PNG(브라우저와 OpenCV가 같은 픽셀을 읽도록 무손실 저장), Python 전처리 텐서,
모델별 Python CPU 출력과 낮은 임계값 person 후보, 설정 임계값 기준 좌석 판정을 저장한다.
runs/는 Git에서 제외된다. 사람이 나온 사진을 넣었다면 확인 후 폴더를 지운다.

사용법:
    uv run python browser_reference.py third_party/YOLOX/assets/dog.jpg
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from detector import PersonDetector
from postprocess import person_detections
from preprocess import preprocess
from runinfo import ROOT
from seat import decide
from settings import load_settings

OUT = ROOT / "runs" / "browser_inputs"
MODELS = {
    "fp32": ROOT / "models" / "yolox_nano_fp32.onnx",
    "int8_tmp": ROOT / "models" / "yolox_nano_int8_tmp.onnx",
    "int8_webcam5_tmp": ROOT / "models" / "yolox_nano_int8_webcam5_tmp.onnx",
}
COMPARE_SCORE_THRESHOLD = 0.001


def synthetic_image() -> np.ndarray:
    """세로로 긴 합성 그라디언트 이미지. 레터박스 오른쪽 패딩과 보간 경로를 확인한다."""
    h, w = 500, 300
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([(x * 255 // w), (y * 255 // h), ((x + y) % 256)], axis=2).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="*", type=Path)
    args = parser.parse_args()

    settings = load_settings()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    detectors = {name: PersonDetector.from_file(path, settings) for name, path in MODELS.items() if path.exists()}

    sources = [(p.stem, cv2.imread(str(p), cv2.IMREAD_COLOR)) for p in args.images]
    sources.append(("synthetic_gradient", synthetic_image()))
    reference = {"compare_score_threshold": COMPARE_SCORE_THRESHOLD, "models": list(detectors), "images": []}
    for i, (stem, image) in enumerate(sources):
        if image is None:
            raise SystemExit(f"이미지를 읽지 못했습니다: {stem}")
        name = f"{i:02d}_{stem}"
        cv2.imwrite(str(OUT / f"{name}.png"), image)
        tensor, letterbox = preprocess(image, settings.input_size)
        tensor.tofile(OUT / f"{name}_tensor.f32")
        entry = {"png": f"{name}.png", "tensor": f"{name}_tensor.f32", "models": {}}
        h, w = image.shape[:2]
        for model_name, detector in detectors.items():
            raw = detector._session.run(None, {detector._input_name: tensor})[0]
            raw.astype(np.float32).tofile(OUT / f"{name}_{model_name}_raw.f32")
            low = person_detections(raw, letterbox, score_threshold=COMPARE_SCORE_THRESHOLD,
                                    nms_threshold=settings.nms_threshold)
            dets = person_detections(raw, letterbox, score_threshold=settings.score_threshold,
                                     nms_threshold=settings.nms_threshold)
            d = decide(dets, settings.seat_roi, w, h, min_overlap=settings.min_overlap, method=settings.seat_method)
            entry["models"][model_name] = {
                "raw": f"{name}_{model_name}_raw.f32",
                "detections": [{"x1": c.x1, "y1": c.y1, "x2": c.x2, "y2": c.y2, "score": c.score} for c in dets],
                "candidates": [{"x1": c.x1, "y1": c.y1, "x2": c.x2, "y2": c.y2, "score": c.score} for c in low],
                "decision": {"state": d.state, "confidence": d.confidence,
                             "persons_in_seat": d.persons_in_seat, "persons_total": d.persons_total},
            }
        reference["images"].append(entry)
    (OUT / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "images": [e["png"] for e in reference["images"]],
                      "models": list(detectors)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
