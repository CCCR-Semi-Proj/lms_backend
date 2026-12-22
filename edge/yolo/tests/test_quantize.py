"""작은 합성 Conv 모델로 양자화·보정 코드와 QDQ 분석을 확인한다."""

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

from calibration import CalibrationError, ImageCalibrationReader
from evaluate import confusion
from quantize_int8 import HEAD_OUTPUT_NODES, analyze_qdq


def tiny_model(path):
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(size=(4, 3, 3, 3)).astype(np.float32), "w")
    b = numpy_helper.from_array(np.zeros(4, np.float32), "b")
    nodes = [
        helper.make_node("Conv", ["images", "w", "b"], ["c"], name="conv", pads=[1, 1, 1, 1]),
        helper.make_node("Sigmoid", ["c"], ["output"], name="/head/Sigmoid"),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 32, 32])],
        [w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))


def images(tmp_path, n=3):
    paths = []
    for i in range(n):
        p = tmp_path / f"calib_{i}.png"
        cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 256, (40, 60, 3), dtype=np.uint8))
        paths.append(p)
    return paths


def test_reader_yields_preprocessed_tensors_and_rewinds(tmp_path):
    reader = ImageCalibrationReader(images(tmp_path, 2), "images", (32, 32))
    first = reader.get_next()["images"]
    assert first.shape == (1, 3, 32, 32) and first.dtype == np.float32
    assert reader.get_next() is not None and reader.get_next() is None
    reader.rewind()
    np.testing.assert_array_equal(reader.get_next()["images"], first)


def test_reader_rejects_empty_and_unreadable(tmp_path):
    with pytest.raises(CalibrationError):
        ImageCalibrationReader([], "images", (32, 32))
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"x")
    with pytest.raises(CalibrationError):
        ImageCalibrationReader([bad], "images", (32, 32)).get_next()


def test_static_qdq_per_channel_quantization_creates_int8_weights(tmp_path):
    fp32, int8 = tmp_path / "fp32.onnx", tmp_path / "int8_tmp.onnx"
    tiny_model(fp32)
    quantize_static(
        str(fp32), str(int8), ImageCalibrationReader(images(tmp_path), "images", (32, 32)),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        per_channel=True, reduce_range=False, calibrate_method=CalibrationMethod.MinMax,
    )
    model = onnx.load(str(int8))
    onnx.checker.check_model(model, full_check=True)
    info = analyze_qdq(model)
    assert info["quantize_linear"] > 0 and info["dequantize_linear"] > 0
    assert info["int8_weight_tensors"] == 1
    assert info["per_channel_weight_tensors"] == 1
    assert info["int32_bias_tensors"] == 1
    assert info["ops_with_float_inputs"] == {}
    out = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"]).run(
        None, {"images": np.zeros((1, 3, 32, 32), np.float32)}
    )[0]
    assert out.shape == (1, 4, 32, 32) and np.isfinite(out).all()


def test_excluded_node_stays_float(tmp_path):
    fp32, int8 = tmp_path / "fp32.onnx", tmp_path / "int8_tmp.onnx"
    tiny_model(fp32)
    quantize_static(
        str(fp32), str(int8), ImageCalibrationReader(images(tmp_path), "images", (32, 32)),
        quant_format=QuantFormat.QDQ, per_channel=True, nodes_to_exclude=["/head/Sigmoid"],
    )
    info = analyze_qdq(onnx.load(str(int8)))
    assert info["graph_output_from_dequantize"] is False


@pytest.mark.parametrize(
    "name,expected",
    [("/head/Sigmoid", True), ("/head/Sigmoid_5", True), ("/head/Concat_6", True), ("/head/Transpose", True),
     ("/head/stems.0/act/Sigmoid", False), ("/backbone/Concat", False)],
)
def test_head_output_node_pattern(name, expected):
    assert bool(HEAD_OUTPUT_NODES.match(name)) is expected


def test_confusion_metrics_and_missed_seated():
    pairs = [(True, True)] * 8 + [(True, False)] * 2 + [(False, True)] * 1 + [(False, False)] * 9
    m = confusion(pairs)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (8, 2, 1, 9)
    assert m["missed_seated"] == 2
    assert m["precision"] == pytest.approx(8 / 9, abs=1e-4)
    assert m["recall"] == 0.8


def test_confusion_zero_denominator_is_none():
    m = confusion([(False, False)])
    assert m["precision"] is None and m["recall"] is None
