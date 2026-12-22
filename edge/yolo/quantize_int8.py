"""FP32 ONNX를 ONNX Runtime 정적 INT8(QDQ)로 직접 양자화한다.

설정 (우선 검증용)
- quant_format=QDQ: ORT 1.11 이후 CPU 권장 형식, 브라우저 WASM에서도 표준 연산(QuantizeLinear/DequantizeLinear)만 쓴다
- activation=QInt8, weight=QInt8, reduce_range=False: ORT 문서의 ARM CPU 권장값
- per_channel=True: Conv 가중치를 출력 채널별로 양자화한다 (opset 13 이상 필요)
- calibrate_method=MinMax: ORT 기본값

모드
- 임시: --images로 허가된 소량 이미지를 받아 models/yolox_nano_int8_tmp.onnx를 만든다. 파이프라인 확인용이며 성능 비교에 쓰지 않는다.
- 정식: --manifest의 calibration split만 사용해 models/yolox_nano_int8.onnx를 만든다. 매니페스트 검사를 통과해야 한다.
- 1차: --manifest --first-pass는 1차 수량 기준으로 검사하고 models/yolox_nano_int8_firstpass.onnx를 만든다.

사용법:
    uv run python quantize_int8.py --images data/test_photos/a.jpg data/test_photos/b.jpg
    uv run python quantize_int8.py --manifest data/dataset/manifest.csv
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from calibration import ImageCalibrationReader
from export_fp32 import ROOT, display_path, sha256
from settings import load_settings

FP32_MODEL = ROOT / "models" / "yolox_nano_fp32.onnx"
PREPROCESSED_MODEL = ROOT / "models" / "yolox_nano_fp32_prep.onnx"
TMP_INT8_MODEL = ROOT / "models" / "yolox_nano_int8_tmp.onnx"
FINAL_INT8_MODEL = ROOT / "models" / "yolox_nano_int8.onnx"
FIRST_PASS_INT8_MODEL = ROOT / "models" / "yolox_nano_int8_firstpass.onnx"  # 1차 평가용 (확정 모델 아님)

QUANT_OPTIONS = {
    "quant_format": "QDQ",
    "activation_type": "QInt8",
    "weight_type": "QInt8",
    "per_channel": True,
    "reduce_range": False,
    "calibrate_method": "MinMax",
}

# 출력 head의 마지막 sigmoid·결합·reshape·transpose. 박스 값(-수~수)과 점수(0~1)가 한 텐서로 합쳐지는 구간이다.
HEAD_OUTPUT_NODES = re.compile(r"^/head/(Sigmoid(_\d+)?|Concat(_\d+)?|Reshape(_\d+)?|Transpose)$")

CALIBRATE_METHODS = ("MinMax", "Percentile", "Entropy")

INT8_TYPES = {onnx.TensorProto.INT8, onnx.TensorProto.UINT8}
SHAPE_OPS = {"Shape", "Constant", "Reshape", "Slice", "Concat", "Transpose"}


def analyze_qdq(model: onnx.ModelProto) -> dict:
    """QDQ 노드, INT8 가중치, DequantizeLinear를 거치지 않는 실수 연산을 센다."""
    graph = model.graph
    ops = Counter(n.op_type for n in graph.node)
    init_by_name = {i.name: i for i in graph.initializer}
    dq_weight_names = {n.input[0] for n in graph.node if n.op_type == "DequantizeLinear"}
    int8_inits = [init_by_name[n] for n in dq_weight_names if n in init_by_name and init_by_name[n].data_type in INT8_TYPES]
    producer = {out: n for n in graph.node for out in n.output}

    per_channel, int32_bias = 0, 0
    for n in graph.node:
        if n.op_type != "DequantizeLinear" or len(n.input) < 2:
            continue
        data, scale = init_by_name.get(n.input[0]), init_by_name.get(n.input[1])
        if data is not None and data.data_type == onnx.TensorProto.INT32:
            int32_bias += 1
        if data is not None and data.data_type in INT8_TYPES and scale is not None and len(scale.dims) == 1 and scale.dims[0] > 1:
            per_channel += 1

    not_quantized = Counter()
    for n in graph.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        data_inputs = [i for i in n.input if i and i in producer or i == graph.input[0].name]
        if not data_inputs:
            continue
        if not all(i in producer and producer[i].op_type == "DequantizeLinear" for i in data_inputs):
            not_quantized[n.op_type] += 1

    output_names = [o.name for o in graph.output]
    output_from_dq = all(o in producer and producer[o].op_type == "DequantizeLinear" for o in output_names)
    return {
        "op_counts": dict(sorted(ops.items())),
        "quantize_linear": ops.get("QuantizeLinear", 0),
        "dequantize_linear": ops.get("DequantizeLinear", 0),
        "int8_weight_tensors": len(int8_inits),
        "int8_weight_bytes": int(sum(np.prod(i.dims) for i in int8_inits)),
        "per_channel_weight_tensors": per_channel,
        "int32_bias_tensors": int32_bias,
        "ops_with_float_inputs": dict(sorted(not_quantized.items())),
        "graph_output_from_dequantize": output_from_dq,
    }


def head_output_nodes(model: onnx.ModelProto) -> list[str]:
    return [n.name for n in model.graph.node if HEAD_OUTPUT_NODES.match(n.name)]


def nodes_matching(model: onnx.ModelProto, patterns: list[str]) -> list[str]:
    """노드 이름이 정규식 중 하나와 맞는 노드 (예: ^/backbone/backbone/stem/)."""
    compiled = [re.compile(p) for p in patterns]
    return [n.name for n in model.graph.node if any(c.search(n.name) for c in compiled)]


def quantize(
    fp32: Path,
    output: Path,
    image_paths: list[Path],
    *,
    exclude_nodes: list[str] | None = None,
    keep_head_float: bool = False,
    calibrate_method: str = "MinMax",
    exclude_patterns: list[str] | None = None,
    quant_format: str = "QDQ",
    per_channel: bool = True,
    image_preprocess: str = "none",
) -> dict:
    settings = load_settings()
    quant_pre_process(str(fp32), str(PREPROCESSED_MODEL), skip_symbolic_shape=False)
    exclude_nodes = list(exclude_nodes or [])
    if keep_head_float:
        exclude_nodes += head_output_nodes(onnx.load(str(PREPROCESSED_MODEL)))
    if exclude_patterns:
        exclude_nodes += nodes_matching(onnx.load(str(PREPROCESSED_MODEL)), exclude_patterns)
    input_name = onnx.load(str(PREPROCESSED_MODEL)).graph.input[0].name
    transform = None
    if image_preprocess != "none":
        from adaptive_preprocess import Preprocess, apply

        p = Preprocess(image_preprocess)
        transform = lambda im: apply(im, p)[0]  # noqa: E731
    reader = ImageCalibrationReader(image_paths, input_name, settings.input_size, transform=transform)
    quantize_static(
        str(PREPROCESSED_MODEL),
        str(output),
        reader,
        quant_format=getattr(QuantFormat, quant_format),
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=False,
        calibrate_method=getattr(CalibrationMethod, calibrate_method),
        nodes_to_exclude=exclude_nodes or None,
    )
    model = onnx.load(str(output))
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    tensor = np.zeros((1, 3, *settings.input_size), dtype=np.float32)
    out = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    return {
        "fp32": display_path(fp32),
        "fp32_sha256": sha256(fp32),
        "fp32_bytes": fp32.stat().st_size,
        "int8": display_path(output),
        "int8_sha256": sha256(output),
        "int8_bytes": output.stat().st_size,
        "size_reduction": round(1 - output.stat().st_size / fp32.stat().st_size, 4),
        "options": QUANT_OPTIONS | {"quant_format": quant_format, "per_channel": per_channel,
                                    "calibrate_method": calibrate_method, "keep_head_float": keep_head_float,
                                    "exclude_patterns": exclude_patterns or [],
                                    "nodes_to_exclude_count": len(exclude_nodes),
                                    "image_preprocess": image_preprocess},
        "quant_pre_process": "onnxruntime.quantization.shape_inference.quant_pre_process (기본 최적화와 shape inference)",
        "calibration_images": len(reader),
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "checker": "passed",
        "cpu_run": {
            "providers": session.get_providers(),
            "output_shape": list(out.shape),
            "finite": bool(np.isfinite(out).all()),
        },
        "qdq": analyze_qdq(model),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, nargs="+", help="임시 양자화용 허가 이미지")
    source.add_argument("--manifest", type=Path, help="정식 양자화용 매니페스트 (calibration split만 사용)")
    parser.add_argument("--fp32", type=Path, default=FP32_MODEL)
    parser.add_argument("--exclude-node", action="append", default=[], help="양자화에서 뺄 노드 이름")
    parser.add_argument("--keep-head-float", action="store_true", help="출력 head 결합 구간을 FP32로 둔다")
    parser.add_argument("--output", type=Path, help="결과 모델 경로 (기본: 임시/정식 이름)")
    parser.add_argument("--report", type=Path, help="결과 JSON 저장 경로")
    parser.add_argument("--calibrate-method", choices=CALIBRATE_METHODS, default="MinMax",
                        help="보정 범위 계산 방식 (기본 MinMax)")
    parser.add_argument("--first-pass", action="store_true", help="1차 평가 수량 기준, 결과 이름 yolox_nano_int8_firstpass.onnx")
    parser.add_argument("--exclude-pattern", action="append", default=[],
                        help="이름이 이 정규식과 맞는 노드를 FP32로 둔다 (예: ^/backbone/backbone/stem/)")
    parser.add_argument("--format", choices=("QDQ", "QOperator"), default="QDQ")
    parser.add_argument("--per-tensor", action="store_true", help="가중치를 텐서 단위로 양자화 (기본 채널 단위)")
    parser.add_argument("--image-preprocess", choices=("none", "clahe", "adaptive_gamma", "shadow_lift"), default="none",
                        help="보정 사진에 추론 때와 같은 영상 전처리를 적용 (adaptive_preprocess 기본값)")
    parser.add_argument("--experiment", action="store_true",
                        help="개선 실험: --manifest의 보정 split 중 Q 절반만 쓰고(quant_diagnose.calibration_halves), "
                             "--output 새 파일에만 저장한다")
    parser.add_argument("--experiment-calibration", choices=("calib", "all"), default="calib",
                        help="--experiment 보정 사진: calib=Q 절반(후보 선택용), all=보정 split 전체(선택한 설정의 최종 보정)")
    args = parser.parse_args()

    if args.manifest:
        from dataset import required_counts_for, validate

        report = validate(args.manifest, required_counts=required_counts_for(args.first_pass))
        if not report.ok:
            print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
            raise SystemExit("매니페스트 검사를 통과하지 못해 양자화를 하지 않습니다.")
        images = [s.image_path for s in report.split("calibration")]
        output, run_type = (FIRST_PASS_INT8_MODEL, "first_pass") if args.first_pass else (FINAL_INT8_MODEL, "formal")
        if args.experiment:
            from quant_diagnose import calibration_halves

            if args.experiment_calibration == "calib":
                images = [args.manifest.parent / r["image_path"] for r in calibration_halves(args.manifest)["calib"]]
            run_type = "experiment"
            if not args.output or args.output.exists() or args.output.resolve() in (FIRST_PASS_INT8_MODEL, FINAL_INT8_MODEL):
                parser.error("실험 결과는 --output으로 기존에 없는 새 파일 이름을 줘야 합니다.")
    else:
        images, output, run_type = args.images, TMP_INT8_MODEL, "trial"

    if args.output:
        if run_type == "trial" and "tmp" not in args.output.stem:
            parser.error("임시 모델 파일명에는 tmp가 들어가야 합니다.")
        output = args.output
    result = {
        "run_type": run_type,
        "experiment_calibration": args.experiment_calibration if args.experiment else None,
        **quantize(args.fp32, output, images, exclude_nodes=args.exclude_node, keep_head_float=args.keep_head_float,
                   calibrate_method=args.calibrate_method, exclude_patterns=args.exclude_pattern,
                   quant_format=args.format, per_channel=not args.per_tensor,
                   image_preprocess=args.image_preprocess),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
