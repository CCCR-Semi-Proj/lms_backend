"""INT8(QDQ) 모델이 FP32와 어디서 달라지는지 진단한다. 평가(evaluation) 사진은 쓰지 않는다.

- 보정 split을 촬영 단위(split_unit)로 둘로 나눈다: Q(양자화 보정용)와 D(후보 선택·진단용).
  증강본은 원본과 같은 쪽에 둔다. 같은 단위가 양쪽에 들어가지 않는다.
- 전처리 일치 검사: 보정 입력과 추론 입력이 같은 preprocess()에서 같은 텐서가 되는지 확인한다.
- 층별 SQNR: FP32와 INT8의 중간 출력을 비교한다(누적 오차, 해당 층 양자화만의 오차).
- 그룹 민감도: QDQ 모델에서 특정 그룹의 활성값 양자화만 빼거나(나머지는 INT8) 그 그룹만 남겨
  D 사진에서 사람 점수가 얼마나 회복·악화되는지 본다. 가중치는 그대로 INT8이다.

사용법:
    uv run python quant_diagnose.py --model models/yolox_nano_int8_firstpass.onnx
결과: runs/step4/quant_diagnose.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from calibration import ImageCalibrationReader
from postprocess import PERSON_CLASS_ID, decode, person_detections
from preprocess import PAD_VALUE, preprocess
from settings import load_settings

ROOT = Path(__file__).resolve().parent
PHOTOS = ROOT / "test_photos"
FP32_MODEL = ROOT / "models" / "yolox_nano_fp32.onnx"
FP32_PREP = ROOT / "models" / "yolox_nano_fp32_prep.onnx"

# 노드 이름 접두어로 나눈 그룹 (YOLOX-Nano: backbone CSPDarknet → PAFPN neck → decoupled head)
GROUPS = [
    ("stem", r"^/backbone/backbone/stem/"),
    ("dark2", r"^/backbone/backbone/dark2/"),
    ("dark3", r"^/backbone/backbone/dark3/"),
    ("dark4", r"^/backbone/backbone/dark4/"),
    ("dark5", r"^/backbone/backbone/dark5/"),
    ("neck", r"^/backbone/(lateral_conv0|C3_p4|reduce_conv1|C3_p3|bu_conv2|C3_n3|bu_conv1|C3_n4|upsample|Concat)"),
    ("head_stems", r"^/head/stems"),
    ("head_cls_convs", r"^/head/cls_convs"),
    ("head_reg_convs", r"^/head/reg_convs"),
    ("head_preds", r"^/head/(cls_preds|obj_preds|reg_preds)"),
    ("head_output", r"^/head/(Sigmoid|Concat|Reshape|Transpose)"),
]


# ---------- 보정 split 나누기 ----------


def calibration_halves(manifest: Path) -> dict:
    """보정 split을 단위별로 Q(보정)와 D(개발)로 나눈다. (라벨, 조명) 층마다 crc32 순서로 D, Q 번갈아."""
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "calibration"]
    units = defaultdict(list)
    for r in rows:
        units[r["split_unit"]].append(r)
    strata = defaultdict(list)
    for unit, members in units.items():
        real = [m for m in members if m["source_type"] == "real"]
        key = max({(m["label"], m["lighting"]) for m in real}, key=lambda k: sum((m["label"], m["lighting"]) == k for m in real))
        strata[key].append(unit)
    side = {}
    for key in sorted(strata):
        for i, unit in enumerate(sorted(strata[key], key=lambda u: zlib.crc32(u.encode()))):
            side[unit] = "dev" if i % 2 == 0 else "calib"
    out = {"calib": [], "dev": [], "unit_side": side}
    for r in rows:
        s = side[r["split_unit"]]
        if s == "dev" and r["source_type"] != "real":
            continue  # D 원본의 증강본은 어디에도 쓰지 않는다
        out[s].append(r)
    return out


def describe_half(rows: list[dict]) -> dict:
    c = defaultdict(int)
    for r in rows:
        c[f"{r['source_type']}/{r['label']}/{r['lighting']}"] += 1
    return dict(sorted(c.items()))


# ---------- 전처리 일치 ----------


def preprocess_check(image_path: Path, input_name: str, input_size: tuple[int, int]) -> dict:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    infer_tensor, lb = preprocess(image, input_size)
    reader = ImageCalibrationReader([image_path], input_name, input_size)
    calib_tensor = reader.get_next()[input_name]
    pad = infer_tensor[0, :, int(lb.image_h * lb.ratio):, :]
    return {
        "same_tensor": bool(np.array_equal(infer_tensor, calib_tensor)),
        "shape": list(infer_tensor.shape),
        "dtype": str(infer_tensor.dtype),
        "channel_order": "BGR (cv2.imread 그대로, 채널 교환 없음)",
        "value_range": [float(infer_tensor.min()), float(infer_tensor.max())],
        "normalization": "없음 (0~255, YOLOX 공식 전처리와 같음)",
        "letterbox": {"ratio": round(lb.ratio, 6), "pad_value": PAD_VALUE,
                      "pad_area_values": sorted({float(v) for v in np.unique(pad)}) if pad.size else []},
    }


# ---------- 모델 조작 ----------


def bypass_activation_qdq(model: onnx.ModelProto, keep_float: set[str]) -> onnx.ModelProto:
    """keep_float 노드들의 출력 활성값에 붙은 Q→DQ를 건너뛰게 한다(가중치 양자화는 그대로)."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    g = m.graph
    producer = {o: n for n in g.node for o in n.output}
    graph_outputs = {o.name for o in g.output}
    rename = {}
    for n in g.node:
        if n.op_type != "QuantizeLinear":
            continue
        src = n.input[0]
        p = producer.get(src)
        if p is None or p.name not in keep_float:
            continue
        for d in g.node:
            # 그래프 출력 직전의 Q→DQ는 이름을 바꿀 수 없어 그대로 둔다
            if d.op_type == "DequantizeLinear" and d.input[0] == n.output[0] and d.output[0] not in graph_outputs:
                rename[d.output[0]] = src
    for n in g.node:
        for i, name in enumerate(n.input):
            if name in rename:
                n.input[i] = rename[name]
    return m


def group_nodes(model: onnx.ModelProto) -> dict[str, set[str]]:
    out = {name: set() for name, _ in GROUPS}
    for n in model.graph.node:
        for name, pattern in GROUPS:
            if re.match(pattern, n.name):
                out[name].add(n.name)
                break
    return out


def session(model, threads: int = 1, opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = opt
    data = model.SerializeToString() if isinstance(model, onnx.ModelProto) else str(model)
    return ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])


# ---------- 비교 지표 ----------


def sqnr(ref: np.ndarray, test: np.ndarray) -> float:
    ref, test = ref.ravel().astype(np.float64), test.ravel().astype(np.float64)
    noise = ((ref - test) ** 2).sum()
    return float("inf") if noise == 0 else round(float(10 * np.log10((ref ** 2).sum() / noise)), 2)


def score_fidelity(ref_out: list[np.ndarray], test_out: list[np.ndarray], threshold: float) -> dict:
    """사람 점수(obj×person) 기준 비교. FP32가 사람을 찾은 사진에서 INT8도 찾는지."""
    kept, found, drops, obj_s, cls_s = 0, 0, [], [], []
    for a, b in zip(ref_out, test_out):
        a, b = a[0], b[0]
        sa, sb = a[:, 4] * a[:, 5 + PERSON_CLASS_ID], b[:, 4] * b[:, 5 + PERSON_CLASS_ID]
        obj_s.append(sqnr(a[:, 4], b[:, 4]))
        cls_s.append(sqnr(a[:, 5 + PERSON_CLASS_ID], b[:, 5 + PERSON_CLASS_ID]))
        if sa.max() > threshold:
            found += 1
            kept += int(sb.max() > threshold)
            i = int(sa.argmax())
            drops.append(float(sa[i] - sb[i]))
    return {
        "fp32_person_images": found,
        "int8_person_kept": kept,
        "top_anchor_score_drop_median": round(float(np.median(drops)), 4) if drops else None,
        "obj_sqnr_median": round(float(np.median(obj_s)), 2),
        "person_cls_sqnr_median": round(float(np.median(cls_s)), 2),
    }


def run_all(sess: ort.InferenceSession, tensors: list[np.ndarray]) -> list[np.ndarray]:
    name = sess.get_inputs()[0].name
    return [sess.run(None, {name: t})[0] for t in tensors]


def nms_compare(ref_out, test_out, letterboxes, settings) -> dict:
    """임계값 통과 후보 수(NMS 전)와 NMS 뒤 사람 박스 수."""
    pre_a = pre_b = post_a = post_b = 0
    for a, b, lb in zip(ref_out, test_out, letterboxes):
        for out, which in ((a, "a"), (b, "b")):
            p = decode(out, (lb.input_h, lb.input_w))
            n_pre = int(((p[:, 4] * p[:, 5 + PERSON_CLASS_ID]) > settings.score_threshold).sum())
            n_post = len(person_detections(out, lb, score_threshold=settings.score_threshold,
                                           nms_threshold=settings.nms_threshold))
            if which == "a":
                pre_a += n_pre
                post_a += n_post
            else:
                pre_b += n_pre
                post_b += n_post
    return {"fp32_candidates_before_nms": pre_a, "int8_candidates_before_nms": pre_b,
            "fp32_boxes_after_nms": post_a, "int8_boxes_after_nms": post_b}


def layer_sqnr(fp32_prep: Path, int8: onnx.ModelProto, tensor: np.ndarray, names: list[str]) -> list[dict]:
    """지정한 중간 텐서의 누적 SQNR(FP32 대비)."""
    def with_outputs(model):
        m = onnx.ModelProto()
        m.CopyFrom(model)
        have = {o.name for o in m.graph.output}
        for n in names:
            if n not in have:
                m.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
        return m
    f = with_outputs(onnx.load(str(fp32_prep)))
    q = with_outputs(int8)
    sf = session(f, opt=ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    sq_ = session(q, opt=ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    name = sf.get_inputs()[0].name
    fo = dict(zip([o.name for o in sf.get_outputs()], sf.run(None, {name: tensor})))
    qo = dict(zip([o.name for o in sq_.get_outputs()], sq_.run(None, {name: tensor})))
    return [{"tensor": n, "cumulative_sqnr_db": sqnr(fo[n], qo[n])} for n in names]


def activation_scales(int8: onnx.ModelProto, ref_ranges: dict[str, tuple[float, float, float]]) -> list[dict]:
    """활성값 QuantizeLinear의 scale·zero point와 FP32 실제 범위(D 사진) 비교. 단계 수가 적은 순."""
    init = {i.name: numpy_helper.to_array(i) for i in int8.graph.initializer}
    out = []
    for n in int8.graph.node:
        if n.op_type != "QuantizeLinear" or n.input[0] not in ref_ranges:
            continue
        scale = float(np.asarray(init[n.input[1]]).ravel()[0])
        zp = int(np.asarray(init[n.input[2]]).ravel()[0]) if len(n.input) > 2 and n.input[2] in init else 0
        lo, hi, p999 = ref_ranges[n.input[0]]
        out.append({"tensor": n.input[0], "scale": round(scale, 6), "zero_point": zp,
                    "fp32_min": round(lo, 3), "fp32_max": round(hi, 3), "fp32_abs_p99_9": round(p999, 3),
                    "levels_in_p99_9": round(p999 / scale, 1)})
    return sorted(out, key=lambda x: x["levels_in_p99_9"])


def tensor_ranges(fp32_prep: Path, tensors: list[np.ndarray], names: list[str]) -> dict:
    m = onnx.load(str(fp32_prep))
    have = {o.name for o in m.graph.output}
    for n in names:
        if n not in have:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
    s = session(m, opt=ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    outs = [o.name for o in s.get_outputs()]
    acc = defaultdict(lambda: [np.inf, -np.inf, []])
    for t in tensors:
        for n, v in zip(outs, s.run(None, {s.get_inputs()[0].name: t})):
            a = acc[n]
            a[0], a[1] = min(a[0], float(v.min())), max(a[1], float(v.max()))
            a[2].append(float(np.percentile(np.abs(v), 99.9)))
    return {n: (a[0], a[1], float(np.median(a[2]))) for n, a in acc.items()}


# ---------- main ----------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=PHOTOS / "manifest.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolox_nano_int8_firstpass.onnx")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "step4" / "quant_diagnose.json")
    args = parser.parse_args()

    settings = load_settings()
    halves = calibration_halves(args.manifest)
    dev = halves["dev"]
    images = [cv2.imread(str(PHOTOS / r["image_path"]), cv2.IMREAD_COLOR) for r in dev]
    prepped = [preprocess(im, settings.input_size) for im in images]
    tensors = [t for t, _ in prepped]
    letterboxes = [lb for _, lb in prepped]

    int8 = onnx.load(str(args.model))
    input_name = int8.graph.input[0].name
    fp32 = session(FP32_MODEL)
    ref = run_all(fp32, tensors)

    result = {
        "model": args.model.name,
        "dev_images": describe_half(dev),
        "calib_images": describe_half(halves["calib"]),
        "preprocess": preprocess_check(PHOTOS / dev[0]["image_path"], input_name, settings.input_size),
    }

    # 런타임 최적화 영향: 그래프 최적화를 끄면 QDQ가 실수 연산 + 반올림(가짜 양자화)으로 돈다
    runtimes = {}
    for label, opt in (("optimized_int8_kernels", ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
                       ("fake_quant_no_optimization", ort.GraphOptimizationLevel.ORT_DISABLE_ALL)):
        runtimes[label] = score_fidelity(ref, run_all(session(int8, opt=opt), tensors), settings.score_threshold)
    result["runtime_paths"] = runtimes

    test = run_all(session(int8), tensors)
    result["nms"] = nms_compare(ref, test, letterboxes, settings)
    result["by_lighting"] = {}
    for light in sorted({r["lighting"] for r in dev}):
        idx = [i for i, r in enumerate(dev) if r["lighting"] == light]
        result["by_lighting"][light] = score_fidelity([ref[i] for i in idx], [test[i] for i in idx], settings.score_threshold)

    # 층별 누적 SQNR (D 사진 첫 착석 사진)
    seated = next(i for i, r in enumerate(dev) if r["label"] == "seated")
    fp32_prep_model = onnx.load(str(FP32_PREP))
    act_names = [n.output[0] for n in fp32_prep_model.graph.node if n.op_type in ("Conv", "Mul", "Sigmoid", "Concat")]
    result["layer_sqnr"] = layer_sqnr(FP32_PREP, int8, tensors[seated], act_names)

    # 활성값 scale과 실제 범위
    ranges = tensor_ranges(FP32_PREP, tensors, act_names)
    scales = activation_scales(int8, ranges)
    result["activation_scales_fewest_levels"] = scales[:15]
    result["activation_levels_median"] = float(np.median([s["levels_in_p99_9"] for s in scales]))

    # 그룹 민감도
    groups = group_nodes(int8)
    sens = []
    all_nodes = set().union(*groups.values())
    for name, nodes in groups.items():
        only_float = score_fidelity(ref, run_all(session(bypass_activation_qdq(int8, nodes)), tensors), settings.score_threshold)
        only_int8 = score_fidelity(ref, run_all(session(bypass_activation_qdq(int8, all_nodes - nodes)), tensors), settings.score_threshold)
        sens.append({"group": name, "nodes": len(nodes), "this_group_float": only_float, "only_this_group_int8": only_int8})
    result["group_sensitivity"] = sens
    result["all_activations_float"] = score_fidelity(ref, run_all(session(bypass_activation_qdq(int8, all_nodes)), tensors), settings.score_threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("layer_sqnr",)}, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
