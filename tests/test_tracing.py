import json
import os
import subprocess
import sys

# 트레이스 설정은 프로세스 전체에 적용되고 되돌릴 수 없어 별도 프로세스에서 확인한다
SCRIPT = """
import json
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http import trace_exporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

exporter = InMemorySpanExporter()
trace_exporter.OTLPSpanExporter = lambda: exporter
from app import tracing

app = FastAPI()
tracing.configure_tracing(app)

@app.get("/ok")
def ok():
    with tracing.span("step"):
        return tracing.new_trace_id()

@app.get("/fail")
def fail():
    with tracing.span("broken"):
        raise ValueError("private text")

@app.get("/healthz")
def healthz():
    with trace.get_tracer("db").start_as_current_span("SELECT", kind=SpanKind.CLIENT):
        return "ok"

client = TestClient(app, raise_server_exceptions=False)
forged = "00-" + "a" * 32 + "-" + "b" * 16 + "-00"
trace_id = client.get("/ok", headers={"traceparent": forged}).json()
client.get("/fail")
client.get("/healthz")
trace.get_tracer_provider().force_flush()
print(json.dumps({"trace_id": trace_id, "spans": [json.loads(s.to_json()) for s in exporter.get_finished_spans()]}))
"""


def test_exports_requests_without_error_text_or_probes():
    env = {**os.environ, "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9"}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.splitlines()[-1])
    spans = {s["name"]: s for s in out["spans"]}
    assert set(spans) == {"step", "GET /ok", "broken", "GET /fail"}  # 헬스체크와 그 DB 조회는 없다
    assert out["trace_id"] != "a" * 32  # 요청 헤더로 trace_id를 정할 수 없다
    assert {spans[n]["context"]["trace_id"] for n in ("step", "GET /ok")} == {"0x" + out["trace_id"]}
    assert spans["broken"]["status"]["status_code"] == "ERROR"
    assert "private text" not in done.stdout


def test_new_trace_id_without_tracing():
    from app.tracing import current_trace_id, new_trace_id

    assert current_trace_id() is None
    assert len(new_trace_id()) == 32
