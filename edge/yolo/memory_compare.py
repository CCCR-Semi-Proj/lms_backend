"""STEP 11-1: Python ONNX Runtime CPU에서 FP32와 INT8의 메모리를 독립 프로세스로 비교한다.

benchmark.py는 평가 사진 187장을 모두 미리 디코딩해 두어 RSS 기준값이 약 1.1 GB가 되고,
모델에 따른 차이가 묻힌다. 여기서는 사진을 한 장씩 디스크에서 읽어(시간 측정에서 제외) 기준값을 낮춘다.

- 모델마다, 반복마다 새 프로세스를 띄운다. 실행 순서는 반복마다 번갈아 바꾼다.
- 같은 평가 사진(evaluation split), 같은 전처리·후처리·좌석 판정, 같은 스레드 수(기본 1), 같은 예열 횟수.
- 메모리: psutil RSS를 세션 생성 전(라이브러리 import 후), 생성 직후, 측정 중(20 ms 간격 표본)에 기록하고,
  프로세스 최대 RSS는 getrusage(ru_maxrss)로 기록한다. macOS RSS는 압축·공유 페이지 영향을 받는다.
- 처리 시간: 전처리·추론·후처리(좌석 판정 포함)·전체의 평균, p50, p95. 최대 처리 가능 FPS = 1000 / 전체 평균.

사용법:
    uv run python memory_compare.py --manifest test_photos/manifest.csv --runs 3
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

MIB = 1024 * 1024
DEFAULT_MODELS = [Path("models/yolox_nano_fp32.onnx"), Path("models/yolox_nano_int8_firstpass.onnx")]


def run_worker(model: Path, images: list[Path], warmup: int, threads: int) -> dict:
    import gc

    import cv2
    import psutil

    from detector import PersonDetector
    from postprocess import person_detections
    from preprocess import preprocess
    from runinfo import stats_ms
    from seat import decide
    from settings import load_settings

    proc = psutil.Process()
    settings = load_settings()
    gc.collect()
    rss_before = proc.memory_info().rss
    t_load = time.perf_counter()
    detector = PersonDetector.from_file(model, settings, intra_op_threads=threads)
    load_ms = (time.perf_counter() - t_load) * 1000
    rss_loaded = proc.memory_info().rss
    session, input_name = detector._session, detector._input_name

    def once(image):
        t0 = time.perf_counter_ns()
        tensor, letterbox = preprocess(image, settings.input_size)
        t1 = time.perf_counter_ns()
        raw = session.run(None, {input_name: tensor})[0]
        t2 = time.perf_counter_ns()
        dets = person_detections(
            raw, letterbox, score_threshold=settings.score_threshold, nms_threshold=settings.nms_threshold
        )
        h, w = image.shape[:2]
        decide(dets, settings.seat_roi, w, h, min_overlap=settings.min_overlap, method=settings.seat_method)
        t3 = time.perf_counter_ns()
        return t1 - t0, t2 - t1, t3 - t2, t3 - t0

    def read(path: Path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"이미지를 읽지 못했습니다: {path.name}")
        return image

    for i in range(warmup):
        once(read(images[i % len(images)]))
    rss_after_warmup = proc.memory_info().rss

    samples: list[int] = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            samples.append(proc.memory_info().rss)
            stop.wait(0.02)

    thread = threading.Thread(target=sampler, daemon=True)
    cpu0, wall0 = proc.cpu_times(), time.perf_counter()
    thread.start()
    timings = [once(read(path)) for path in images]
    stop.set()
    thread.join()
    cpu1, wall1 = proc.cpu_times(), time.perf_counter()
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    max_rss_bytes = max_rss if sys.platform == "darwin" else max_rss * 1024

    total = stats_ms([t[3] for t in timings])
    cpu_s = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)
    return {
        "session_load_ms": round(load_ms, 1),
        "latency_ms": {
            "preprocess": stats_ms([t[0] for t in timings]),
            "inference": stats_ms([t[1] for t in timings]),
            "postprocess": stats_ms([t[2] for t in timings]),
            "total": total,
        },
        "max_fps": round(1000.0 / total["mean"], 2),
        "cpu_percent_one_core": round(100 * cpu_s / (wall1 - wall0), 1),
        "memory_mib": {
            "rss_before_session": round(rss_before / MIB, 1),
            "rss_after_load": round(rss_loaded / MIB, 1),
            "rss_after_warmup": round(rss_after_warmup / MIB, 1),
            "rss_during_mean": round(statistics.fmean(samples) / MIB, 1),
            "rss_during_max_sampled": round(max(samples) / MIB, 1),
            "peak_rss_getrusage": round(max_rss_bytes / MIB, 1),
            "load_delta": round((rss_loaded - rss_before) / MIB, 1),
            "inference_delta_from_before": round((max(samples) - rss_before) / MIB, 1),
        },
        "frames": len(timings),
        "rss_samples": len(samples),
    }


def summarize(values: list[float]) -> dict:
    return {"median": round(statistics.median(values), 1), "min": round(min(values), 1), "max": round(max(values), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--models", type=Path, nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/step11_1/memory_python.json"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--images-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        images = [Path(p) for p in json.loads(args.images_file.read_text())]
        print(json.dumps(run_worker(args.worker, images, args.warmup, args.threads)))
        return

    from dataset import required_counts_for, validate
    from export_fp32 import display_path, sha256
    from runinfo import environment

    report = validate(args.manifest, required_counts=required_counts_for(True))
    images = [str(s.image_path) for s in report.split("evaluation")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images_file = args.output.parent / "memory_python_images.tmp.json"
    images_file.write_text(json.dumps(images))
    runs: dict[str, list[dict]] = {str(m): [] for m in args.models}
    try:
        for r in range(args.runs):
            order = args.models if r % 2 == 0 else list(reversed(args.models))
            for model in order:
                out = subprocess.run(
                    [sys.executable, __file__, "--worker", str(model), "--images-file", str(images_file),
                     "--warmup", str(args.warmup), "--threads", str(args.threads)],
                    check=True, capture_output=True, text=True,
                )
                result = json.loads(out.stdout.strip().splitlines()[-1])
                result["run"] = r + 1
                runs[str(model)].append(result)
                print(f"run {r + 1} {model.name}: {result['memory_mib']} {result['latency_ms']['inference']['mean']} ms",
                      file=sys.stderr)
    finally:
        images_file.unlink(missing_ok=True)

    models = []
    for model in args.models:
        rs = runs[str(model)]
        mem_keys = rs[0]["memory_mib"].keys()
        models.append({
            "model": display_path(model),
            "file_bytes": model.stat().st_size,
            "sha256": sha256(model),
            "summary": {
                "memory_mib": {k: summarize([x["memory_mib"][k] for x in rs]) for k in mem_keys},
                "inference_ms_mean": summarize([x["latency_ms"]["inference"]["mean"] for x in rs]),
                "inference_ms_p50": summarize([x["latency_ms"]["inference"]["p50"] for x in rs]),
                "inference_ms_p95": summarize([x["latency_ms"]["inference"]["p95"] for x in rs]),
                "total_ms_mean": summarize([x["latency_ms"]["total"]["mean"] for x in rs]),
                "total_ms_p95": summarize([x["latency_ms"]["total"]["p95"] for x in rs]),
                "max_fps": summarize([x["max_fps"] for x in rs]),
                "cpu_percent_one_core": summarize([x["cpu_percent_one_core"] for x in rs]),
                "session_load_ms": summarize([x["session_load_ms"] for x in rs]),
            },
            "runs": rs,
        })
    result = {
        "run_type": "step11_1_memory",
        "runtime": "onnxruntime-python-cpu",
        "environment": environment(),
        "conditions": {
            "images": len(images),
            "split": "evaluation",
            "manifest": display_path(args.manifest),
            "manifest_sha256": sha256(args.manifest),
            "warmup": args.warmup,
            "threads": args.threads,
            "runs_per_model": args.runs,
            "order": "반복마다 모델 순서를 번갈아 바꿈, 모델·반복마다 새 프로세스",
            "image_io": "사진을 한 장씩 디스크에서 읽음 (디코딩은 시간 측정 제외, CPU 사용률에는 포함)",
            "memory": "psutil RSS(20 ms 표본), getrusage 최대 RSS. macOS RSS는 공유·압축 페이지 영향을 받음",
            "cpu": "프로세스 CPU 시간 / 경과 시간 (100% = 코어 1개)",
        },
        "models": models,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps([{"model": m["model"], **m["summary"]} for m in models], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
