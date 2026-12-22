"""FP32 ONNX 모델 구조와 실제 CPU 추론을 검증한다. 성능 측정은 하지 않는다.

1. onnx.checker(full_check)와 입력·출력 텐서 이름/shape, opset 확인
2. ONNX Runtime CPUExecutionProvider로 실제 추론
3. 같은 입력에 대해 원본 PyTorch 출력과 ONNX 출력 비교
4. 공식 YOLOX 데모 전처리·decode·class-aware NMS 결과와 이 폴더 구현 결과 비교

사용법:
    uv run python verify_onnx.py --image third_party/YOLOX/assets/dog.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from export_fp32 import ROOT, YOLOX_SRC, display_path, load_model, sha256
from postprocess import PERSON_CLASS_ID, cxcywh_to_xyxy, decode, person_detections
from preprocess import preprocess
from settings import load_settings

RTOL, ATOL = 1e-3, 1e-3
COMPARE_SCORE_THRESHOLD = 0.001


def describe(value_infos) -> list[dict]:
    result = []
    for v in value_infos:
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]
        result.append({"name": v.name, "elem_type": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type), "shape": dims})
    return result


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "max_abs_diff": float(diff.max()),
        "allclose": bool(np.allclose(a, b, rtol=RTOL, atol=ATOL)),
        "rtol": RTOL,
        "atol": ATOL,
    }


def _load_official_preproc():
    """yolox.data 패키지는 pycocotools를 요구하므로 data_augment.py 파일만 직접 불러온다."""
    import importlib.util

    path = YOLOX_SRC / "yolox" / "data" / "data_augment.py"
    spec = importlib.util.spec_from_file_location("yolox_official_data_augment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.preproc


def official_person_dets(raw: np.ndarray, image: np.ndarray, input_size, score_thr: float, nms_thr: float):
    """공식 데모 코드 경로(class-aware NMS)로 person 결과만 뽑는다."""
    preproc = _load_official_preproc()
    from yolox.utils.demo_utils import demo_postprocess, multiclass_nms_class_aware

    official_tensor, ratio = preproc(image, input_size)
    pred = demo_postprocess(raw.copy(), input_size)[0]
    boxes = cxcywh_to_xyxy(pred[:, :4]) / ratio
    scores = pred[:, 4:5] * pred[:, 5:]
    dets = multiclass_nms_class_aware(boxes, scores, nms_thr=nms_thr, score_thr=score_thr)
    if dets is None:
        return official_tensor, np.zeros((0, 5), np.float32)
    person = dets[dets[:, 5] == PERSON_CLASS_ID][:, :5]
    return official_tensor, person


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, default=ROOT / "models" / "yolox_nano_fp32.onnx")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "models" / "yolox_nano.pth")
    parser.add_argument("--image", type=Path, action="append", default=[])
    args = parser.parse_args()

    settings = load_settings()
    model = onnx.load(str(args.onnx))
    onnx.checker.check_model(model, full_check=True)
    report: dict = {
        "onnx": display_path(args.onnx),
        "onnx_sha256": sha256(args.onnx),
        "checker": "passed",
        "ir_version": model.ir_version,
        "opset": [{"domain": o.domain or "ai.onnx", "version": o.version} for o in model.opset_import],
        "inputs": describe(model.graph.input),
        "outputs": describe(model.graph.output),
        "onnxruntime": ort.__version__,
        "providers": ["CPUExecutionProvider"],
    }

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    report["session_providers"] = session.get_providers()
    input_name = session.get_inputs()[0].name

    import torch

    torch_model, _ = load_model(args.ckpt)
    sys.path.insert(0, str(YOLOX_SRC))

    def run_both(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ort_out = session.run(None, {input_name: tensor})[0]
        with torch.no_grad():
            torch_out = torch_model(torch.from_numpy(tensor)).numpy()
        return ort_out, torch_out

    rng = np.random.default_rng(0)
    synthetic = rng.integers(0, 256, size=(1, 3, *settings.input_size)).astype(np.float32)
    ort_out, torch_out = run_both(synthetic)
    report["synthetic_input"] = {
        "output_shape": list(ort_out.shape),
        "finite": bool(np.isfinite(ort_out).all()),
        "pytorch_vs_onnx": compare(ort_out, torch_out),
    }

    images = []
    for image_path in args.image:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"이미지를 읽지 못했습니다: {image_path}")
        tensor, letterbox = preprocess(image, settings.input_size)
        ort_out, torch_out = run_both(tensor)
        ours = person_detections(
            ort_out, letterbox, score_threshold=settings.score_threshold, nms_threshold=settings.nms_threshold
        )
        # 설정 임계값에서는 person이 0건일 수 있어, 낮은 임계값으로 후보를 늘려 공식 경로와 비교한다
        ours_low = person_detections(
            ort_out, letterbox, score_threshold=COMPARE_SCORE_THRESHOLD, nms_threshold=settings.nms_threshold
        )
        official_tensor, official = official_person_dets(
            ort_out, image, settings.input_size, COMPARE_SCORE_THRESHOLD, settings.nms_threshold
        )
        ours_arr = np.array([[d.x1, d.y1, d.x2, d.y2, d.score] for d in ours_low], np.float32).reshape(-1, 5)
        # 공식 경로는 좌표를 자르지 않으므로 같은 기준으로 자른 뒤 비교한다
        official_clipped = official.copy()
        official_clipped[:, [0, 2]] = official_clipped[:, [0, 2]].clip(0, image.shape[1])
        official_clipped[:, [1, 3]] = official_clipped[:, [1, 3]].clip(0, image.shape[0])

        # 전체 80개 클래스 중 가장 높은 결과도 기록한다 (모델이 실제로 동작하는지 확인용)
        pred = decode(ort_out, settings.input_size)
        cls_scores = pred[:, 4:5] * pred[:, 5:]
        top = np.unravel_index(np.argsort(cls_scores, axis=None)[::-1][:3], cls_scores.shape)
        images.append(
            {
                "image": image_path.name,
                "image_size": [int(image.shape[0]), int(image.shape[1])],
                "preprocess_equals_official": bool(np.array_equal(tensor[0], official_tensor)),
                "pytorch_vs_onnx": compare(ort_out, torch_out),
                "person_detections": len(ours),
                "compare_score_threshold": COMPARE_SCORE_THRESHOLD,
                "person_candidates_compared": int(ours_arr.shape[0]),
                "person_matches_official": bool(
                    ours_arr.shape == official_clipped.shape and np.allclose(ours_arr, official_clipped, atol=1e-3)
                ),
                "top_class_scores": [
                    {"class_id": int(c), "score": round(float(cls_scores[a, c]), 3)} for a, c in zip(*top)
                ],
            }
        )
    report["images"] = images
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
