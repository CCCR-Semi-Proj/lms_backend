"""FP32와 INT8 모델의 CPU 처리 시간과 메모리를 같은 조건에서 측정한다.

- 모델마다 독립 프로세스(같은 Python 인터프리터)를 띄워 메모리가 서로 섞이지 않게 한다.
- 같은 사진 목록, 전처리, 후처리, ROI 판정, 임계값, 스레드 수, 세션 옵션을 쓴다.
- 사진은 측정 전에 모두 디코딩해 두고, 한 반복마다 전처리 → 추론 → 후처리·좌석 판정 시간을 잰다.
- 예열 후 측정 구간의 평균, p50, p95를 기록하고 FPS는 1000 / 전체 처리 평균(ms)으로 계산한다.
- 메모리는 psutil RSS로 세션 생성 전, 생성 직후, 측정 후 값과 프로세스 최대 RSS(getrusage)를 기록한다.

정식 실행(--manifest, 검사 통과)은 results/, 임시 실행(--images 또는 --trial)은 runs/에 저장한다.

사용법:
    uv run python benchmark.py --manifest data/dataset/manifest.csv
    uv run python benchmark.py --images third_party/YOLOX/assets/dog.jpg --models models/yolox_nano_fp32.onnx models/yolox_nano_int8_tmp.onnx
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_WARMUP = 20
DEFAULT_ITERATIONS = 200


def run_worker(model: Path, images: list[Path], warmup: int, iterations: int, threads: int) -> dict:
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
    frames = []
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"이미지를 읽지 못했습니다: {path.name}")
        frames.append(image)

    rss_before = proc.memory_info().rss
    detector = PersonDetector.from_file(model, settings, intra_op_threads=threads)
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

    for i in range(warmup):
        once(frames[i % len(frames)])
    timings = [once(frames[i % len(frames)]) for i in range(iterations)]
    rss_after = proc.memory_info().rss
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    max_rss_bytes = max_rss if sys.platform == "darwin" else max_rss * 1024

    total = stats_ms([t[3] for t in timings])
    mib = 1024 * 1024
    return {
        "latency_ms": {
            "preprocess": stats_ms([t[0] for t in timings]),
            "inference": stats_ms([t[1] for t in timings]),
            "postprocess": stats_ms([t[2] for t in timings]),
            "total": total,
        },
        "fps": round(1000.0 / total["mean"], 2),
        "memory_mib": {
            "rss_before_session": round(rss_before / mib, 1),
            "rss_after_load": round(rss_loaded / mib, 1),
            "rss_after_run": round(rss_after / mib, 1),
            "session_load_delta": round((rss_loaded - rss_before) / mib, 1),
            "peak_rss": round(max_rss_bytes / mib, 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, nargs="+", help="임시 측정용 사진")
    source.add_argument("--manifest", type=Path, help="평가용(evaluation) 사진으로 측정")
    parser.add_argument("--models", type=Path, nargs="+")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op 스레드 수 (모든 모델 동일)")
    parser.add_argument("--trial", action="store_true", help="매니페스트 검사 실패와 관계없이 임시로 실행")
    parser.add_argument("--first-pass", action="store_true", help="1차 평가 수량 기준으로 검사하고 runs/first_pass/에 저장")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.warmup < 0 or args.iterations < 1 or args.threads < 1:
        parser.error("warmup은 0 이상, iterations와 threads는 1 이상이어야 합니다.")

    if args.worker:
        print(json.dumps(run_worker(args.worker, args.images, args.warmup, args.iterations, args.threads)))
        return

    from export_fp32 import display_path, sha256
    from runinfo import ROOT, environment
    from settings import load_settings

    if args.manifest:
        from dataset import required_counts_for, validate

        report = validate(args.manifest, required_counts=required_counts_for(args.first_pass))
        if not report.ok and not args.trial:
            print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
            raise SystemExit("매니페스트 검사를 통과하지 못했습니다. 임시 실행은 --trial을 사용하세요.")
        images = [s.image_path for s in report.split("evaluation")]
        run_type = "trial" if args.trial else ("first_pass" if args.first_pass else "formal")
    else:
        images, run_type = args.images, "trial"
    if not images:
        parser.error("측정할 사진이 없습니다.")

    models = args.models or [ROOT / "models" / "yolox_nano_fp32.onnx", ROOT / "models" / "yolox_nano_int8.onnx"]
    if run_type == "formal" and any("tmp" in m.stem for m in models):
        parser.error("임시(tmp) 모델은 정식 측정에 쓸 수 없습니다.")
    results = []
    for model in models:
        if not model.exists():
            parser.error(f"모델이 없습니다: {model.name}")
        cmd = [
            sys.executable, str(Path(__file__).resolve()), "--worker", str(model),
            "--images", *map(str, images),
            "--warmup", str(args.warmup), "--iterations", str(args.iterations), "--threads", str(args.threads),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if done.returncode != 0:
            raise SystemExit(f"{model.name} 측정 실패:\n{done.stderr[-2000:]}")
        measured = json.loads(done.stdout.strip().splitlines()[-1])
        results.append(
            {"model": display_path(model), "sha256": sha256(model), "bytes": model.stat().st_size, **measured}
        )
    base = results[0]["bytes"]
    for r in results:
        r["size_reduction_vs_first"] = round(1 - r["bytes"] / base, 4)

    settings = load_settings()
    output = {
        "run_type": run_type,
        "note": {"formal": None, "first_pass": "1차 평가 측정입니다. 최종 결정에 단독으로 쓰지 않습니다.",
                 "trial": "임시 실행 결과입니다. 최종 성능으로 기록하지 않습니다."}[run_type],
        "environment": environment(),
        "conditions": {
            "images": len(images),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "threads": args.threads,
            "providers": ["CPUExecutionProvider"],
            "process_per_model": True,
            "order": [r["model"] for r in results],
            **settings.describe(),
            "timing": "time.perf_counter_ns, 사진 디코딩 제외",
            "memory": "psutil RSS, getrusage 최대 RSS",
        },
        "models": results,
    }
    default_dir = ROOT / {"formal": "results", "first_pass": "runs/first_pass", "trial": "runs"}[run_type]
    out_path = args.output or default_dir / "benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
