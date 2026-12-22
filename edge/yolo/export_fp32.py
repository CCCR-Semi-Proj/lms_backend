"""공식 YOLOX-Nano 가중치를 FP32 ONNX로 변환한다.

공식 `tools/export_onnx.py`(YOLOX 0.3.0)의 순서를 그대로 따른다.
  1. get_exp("yolox-nano")로 모델 생성
  2. 체크포인트의 "model" state_dict 로드 (strict)
  3. nn.SiLU → yolox SiLU 교체, decode_in_inference=False
  4. 고정 shape (1, 3, 416, 416) 입력으로 ONNX export

공식 스크립트가 쓰는 torch.onnx._export는 현재 torch에 없어서
같은 인자를 torch.onnx.export(dynamo=False)로 넘긴다.
onnxsim 단계는 의존성을 늘리지 않기 위해 생략한다.

사용법:
    uv run python export_fp32.py --ckpt models/yolox_nano.pth --output models/yolox_nano_fp32.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
YOLOX_SRC = ROOT / "third_party" / "YOLOX"

INPUT_NAME = "images"
OUTPUT_NAME = "output"
DEFAULT_OPSET = 13


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(ckpt_path: Path):
    """공식 코드로 YOLOX-Nano를 만들고 가중치를 strict하게 불러온다."""
    if not YOLOX_SRC.is_dir():
        raise SystemExit(f"YOLOX 소스가 없습니다: {YOLOX_SRC} (README의 설치 절차 참고)")
    sys.path.insert(0, str(YOLOX_SRC))

    import torch
    from torch import nn
    from yolox.exp import get_exp
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    exp = get_exp(None, "yolox-nano")
    model = exp.get_model()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model.eval()
    model.load_state_dict(ckpt)
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = False
    return model, tuple(exp.test_size)


def display_path(path: Path) -> str:
    """결과 JSON에 개인 경로가 남지 않도록 이 폴더 기준 상대 경로로 적는다."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def export(ckpt_path: Path, output_path: Path, opset: int) -> dict:
    import torch

    model, test_size = load_model(ckpt_path)
    dummy = torch.zeros(1, 3, *test_size, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        opset_version=opset,
        dynamo=False,
    )
    return {
        "source_checkpoint": display_path(ckpt_path),
        "source_sha256": sha256(ckpt_path),
        "onnx": display_path(output_path),
        "onnx_sha256": sha256(output_path),
        "onnx_bytes": output_path.stat().st_size,
        "opset": opset,
        "input_size": list(test_size),
        "torch": torch.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "models" / "yolox_nano.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "yolox_nano_fp32.onnx")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    args = parser.parse_args()
    print(json.dumps(export(args.ckpt, args.output, args.opset), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
