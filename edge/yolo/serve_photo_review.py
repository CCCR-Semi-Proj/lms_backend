"""사진 검수·증강 비교 페이지를 127.0.0.1에서만 제공하는 로컬 서버 (YOLO 브라우저 페이지와 별도).

- 페이지 파일(photo_review/), 검수 결과(runs/photo_audit/audit.json), 증강 기록(test_photos/augmentation_records.json),
  실패 사례(runs/step4/failures.json), 데이터셋 분리 기록(test_photos/dataset_split.json)만 내보낸다.
- 사진은 경로가 아니라 image_id로 요청하고, 검수 결과·증강 기록에 있는 파일만 돌려준다. 그 밖의 경로는 404.
- 외부 전송 없음. 127.0.0.1에만 바인딩한다.

사용법:
    uv run python serve_photo_review.py          # http://127.0.0.1:8766/photo_review/
"""

from __future__ import annotations

import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
PAGE_DIR = ROOT / "photo_review"
PHOTOS = ROOT / "test_photos"
AUDIT = ROOT / "runs" / "photo_audit" / "audit.json"
RECORDS = PHOTOS / "augmentation_records.json"
FAILURES = ROOT / "runs" / "step4" / "failures.json"  # STEP 4 개선 비교 (1차 결과는 runs/first_pass_snapshot/에 보존)
SPLIT = PHOTOS / "dataset_split.json"
JSON_FILES = {"audit": AUDIT, "records": RECORDS, "failures": FAILURES, "split": SPLIT}

PAGE_FILES = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8"}
IMAGE_ID = re.compile(r"^img_[0-9a-f]{12}(_\d+)?(__[a-z_]+_(weak|medium|strong))?$")
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def route(path: str) -> tuple[str, str] | None:
    """요청 경로 → (종류, 값). 허용하지 않는 경로는 None."""
    path = unquote(urlsplit(path).path)
    if ".." in path.split("/"):
        return None
    if path in ("/photo_review", "/photo_review/"):
        return ("page", "index.html")
    m = re.fullmatch(r"/photo_review/([a-z_]+\.(?:html|js))", path)
    if m and m.group(1) in PAGE_FILES:
        return ("page", m.group(1))
    if path == "/api/audit.json":
        return ("json", "audit")
    if path == "/api/augmentation.json":
        return ("json", "records")
    if path == "/api/failures.json":
        return ("json", "failures")
    if path == "/api/dataset_split.json":
        return ("json", "split")
    m = re.fullmatch(r"/img/(original|augmented)/([A-Za-z0-9_]+)", path)
    if m and IMAGE_ID.match(m.group(2)):
        return (m.group(1), m.group(2))
    return None


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def image_file(kind: str, image_id: str, photos: Path = PHOTOS, audit: Path = AUDIT, records: Path = RECORDS) -> Path | None:
    """검수 결과·증강 기록에 등록된 사진만 찾는다."""
    if kind == "original":
        data = _load(audit)
        rel = next((r["source_path"] for r in (data or {}).get("images", []) if r["image_id"] == image_id), None)
    else:
        data = _load(records)
        rel = next((r["output_path"] for r in (data or {}).get("records", [])
                    if r["image_id"] == image_id and r["source_type"] == "augmented"), None)
    if rel is None:
        return None
    path = (photos / rel).resolve()
    if photos.resolve() not in path.parents or path.suffix.lower() not in IMAGE_TYPES or not path.is_file():
        return None
    return path


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, ctype: str, head: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self'; style-src 'self' 'unsafe-inline'")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _handle(self, head: bool) -> None:
        if urlsplit(self.path).path in ("/", "/photo_review"):
            self.send_response(302)
            self.send_header("Location", "/photo_review/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        r = route(self.path)
        if r is None:
            self._send(404, b"not found", "text/plain; charset=utf-8", head)
            return
        kind, value = r
        if kind == "page":
            self._send(200, (PAGE_DIR / value).read_bytes(), PAGE_FILES[value], head)
            return
        if kind == "json":
            path = JSON_FILES[value]
            if not path.exists():
                self._send(404, b"{}", "application/json", head)
                return
            self._send(200, path.read_bytes(), "application/json; charset=utf-8", head)
            return
        path = image_file(kind, value)
        if path is None:
            self._send(404, b"not found", "text/plain; charset=utf-8", head)
            return
        self._send(200, path.read_bytes(), IMAGE_TYPES[path.suffix.lower()], head)

    def do_GET(self) -> None:
        self._handle(False)

    def do_HEAD(self) -> None:
        self._handle(True)

    def do_POST(self) -> None:  # 업로드·전송 기능 없음
        self._send(HTTPStatus.METHOD_NOT_ALLOWED, b"", "text/plain")

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"http://127.0.0.1:{args.port}/photo_review/")
    server.serve_forever()


if __name__ == "__main__":
    main()
