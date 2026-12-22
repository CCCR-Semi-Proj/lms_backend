"""WASM 확인 페이지를 127.0.0.1에서만 제공하는 정적 서버.

- 페이지, ONNX Runtime Web 파일, FP32·임시 INT8 모델, config.json, 비교용 입력(runs/browser_inputs)만 내보낸다.
  data/ 등 다른 경로는 404로 막는다.
- COOP/COEP 헤더로 crossOriginIsolated를 켜 WASM 멀티스레드를 쓸 수 있게 한다.
- getUserMedia는 보안 컨텍스트가 필요하므로 localhost(127.0.0.1)에서만 확인한다.

사용법:
    uv run python serve_browser.py            # http://127.0.0.1:8765/browser/
"""

from __future__ import annotations

import argparse
import functools
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
ALLOWED_PREFIXES = ("/browser/", "/runs/browser_inputs/")
ALLOWED_FILES = {"/config.json", "/models/yolox_nano_fp32.onnx", "/models/yolox_nano_int8.onnx",
                 "/models/yolox_nano_int8_firstpass.onnx", "/models/yolox_nano_int8_step4_candidate.onnx"}
# STEP 4 양자화 실험 모델(models/step4/eN_이름.onnx)
STEP4_MODEL = re.compile(r"^/models/step4/e\d+_[a-z0-9_]+\.onnx$")
# 임시 INT8 모델(yolox_nano_int8_tmp.onnx, yolox_nano_int8_<이름>_tmp.onnx)
TMP_MODEL = re.compile(r"^/models/yolox_nano_int8(_[a-z0-9]+)?_tmp\.onnx$")


def allowed(path: str) -> bool:
    path = unquote(urlsplit(path).path)
    if ".." in path.split("/"):
        return False
    return (path in ALLOWED_FILES or bool(TMP_MODEL.match(path)) or bool(STEP4_MODEL.match(path))
            or path.startswith(ALLOWED_PREFIXES))


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        if not allowed(self.path):
            self.send_error(404)
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if not allowed(self.path):
            self.send_error(404)
            return
        super().do_HEAD()

    def log_message(self, format: str, *args) -> None:  # 요청 로그 생략
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, directory=str(ROOT)))
    print(f"http://127.0.0.1:{args.port}/browser/")
    server.serve_forever()


if __name__ == "__main__":
    main()
