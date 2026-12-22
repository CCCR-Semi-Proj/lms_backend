"""사용자별 좌석 초기 보정 (실험용). 운영 설정·LMS에는 연결하지 않는다.

웹캠 시작 → 자동 노출 안정화 대기 → 정상 착석 상태에서 여러 프레임(예: 500 ms 간격 10장)의 사람 박스를 모아
사용자 기준(박스 중심, 면적·높이 비율, 변동 범위)과 사용자 ROI를 만든다.

판정(보정 후): 점수 > conf인 박스가 사용자 ROI와 min_overlap 이상 겹치고, 면적이 기준 면적 × area_ratio 이상이면 present.

보정 실패:
- 유효 프레임(사람 박스가 정확히 1개)이 min_valid 비율 미만
- 여러 사람이 검출된 프레임이 multi_person_max 비율 초과
- 박스 면적 변동계수(CV) 또는 중심 이동 표준편차가 기준 초과 (정상 착석을 확인할 수 없음)
- 영상이 너무 어두움 (조명 분석 p50 < dark_p50)

재보정 필요 신호 (needs_recalibration):
- 해상도(프레임 크기) 변경, 카메라 장치 변경
- 위치 변경 추정이 같은 이유로 연속됨: size(ROI 안인데 면적 비가 범위 밖), shift(같은 크기인데 ROI 밖). 사람 없는 프레임은 초기화
정지 사진으로는 실시간 안정성을 검증할 수 없다. 이 모듈의 정지 사진 시뮬레이션은 계산 확인용이다.

사용법(정지 사진 시뮬레이션):
    uv run python seat_calibration.py dev   # 보정 split, 비율 후보 비교
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CalibrationConfig:
    conf: float = 0.3
    min_frames: int = 3            # 실제 웹캠은 10장 권장. 정지 사진 시뮬레이션은 같은 촬영 묶음 사진 수가 적어 3
    min_valid: float = 0.8
    multi_person_max: float = 0.2
    max_area_cv: float = 0.25
    max_center_std: float = 0.08
    dark_p50: float = 15.0
    roi_margin: float = 0.15       # 기준 박스 너비·높이 대비 여유
    area_ratio: float = 0.5        # 판정 시 기준 면적 대비 최소 비율
    min_overlap: float = 0.5
    drift_low: float = 0.5         # 현재/기준 면적 비가 이 범위를 연속으로 벗어나면 재보정 권고
    drift_high: float = 2.0
    drift_frames: int = 20         # 500 ms 간격이면 10초
    shift_tol: float = 1.33        # 위치 이동 판단: 면적·높이 비가 [1/tol, tol] 안(같은 사람 크기)인데 중심이 사용자 ROI 밖
    minor_rel_area: float = 0.3    # 가장 큰 박스 면적의 이 비율 미만인 박스는 '다른 사람'으로 세지 않음(작은 오검출)
    gated: bool = True             # False면 안정성·다인 검사를 건너뛴 참고용 보정(정지 사진 비교 전용)


@dataclass
class Calibration:
    status: str                    # ok | failed
    reason: str
    frames: int
    valid: int
    multi: int
    frame_size: tuple[int, int] | None = None
    center: tuple[float, float] | None = None
    area: float | None = None
    height: float | None = None
    area_cv: float | None = None
    center_std: float | None = None
    user_roi: tuple[float, float, float, float] | None = None   # 프레임 비율
    lighting: str | None = None
    drift_count: int = field(default=0)
    drift_reason: str | None = None


def calibrate(frames: list[dict], cfg: CalibrationConfig = CalibrationConfig()) -> Calibration:
    """frames: {"size": [w, h], "boxes": [{"box": [x1,y1,x2,y2], "score": s}], "lighting": {...}(선택)}."""
    n = len(frames)
    if n < (cfg.min_frames if cfg.gated else 1):
        return Calibration("failed", f"프레임 부족 ({n}/{cfg.min_frames})", n, 0, 0)
    sizes = {tuple(f["size"]) for f in frames}
    if len(sizes) > 1:
        return Calibration("failed", "보정 중 해상도가 바뀜", n, 0, 0)
    w, h = sizes.pop()
    dark = [f for f in frames if f.get("lighting") and f["lighting"].get("p50", 255) < cfg.dark_p50]
    if len(dark) > n * (1 - cfg.min_valid):
        return Calibration("failed", "영상이 너무 어두움", n, 0, 0, frame_size=(w, h))
    picked, multi = [], 0
    def size(b):
        return (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])

    for f in frames:
        people = sorted((b for b in f["boxes"] if b["score"] > cfg.conf), key=size, reverse=True)
        people = [b for b in people if size(b) >= size(people[0]) * cfg.minor_rel_area] if people else []
        if len(people) > 1:
            multi += 1
            if not cfg.gated:
                picked.append(people[0]["box"])
        elif len(people) == 1:
            picked.append(people[0]["box"])
    valid = len(picked)
    base = dict(frames=n, valid=valid, multi=multi, frame_size=(w, h))
    if cfg.gated and multi > n * cfg.multi_person_max:
        return Calibration("failed", "여러 사람이 검출됨", **base)
    if not picked or (cfg.gated and valid < n * cfg.min_valid):
        return Calibration("failed", "정상 착석(사람 1명) 프레임 부족", **base)
    areas = [(b[2] - b[0]) * (b[3] - b[1]) / (w * h) for b in picked]
    heights = [(b[3] - b[1]) / h for b in picked]
    cxs = [(b[0] + b[2]) / 2 / w for b in picked]
    cys = [(b[1] + b[3]) / 2 / h for b in picked]
    area = statistics.median(areas)
    cv = statistics.pstdev(areas) / area if area > 0 else float("inf")
    cstd = max(statistics.pstdev(cxs), statistics.pstdev(cys))
    stats = dict(center=(round(statistics.median(cxs), 4), round(statistics.median(cys), 4)), area=round(area, 4),
                 height=round(statistics.median(heights), 4), area_cv=round(cv, 4), center_std=round(cstd, 4))
    if cfg.gated and (cv > cfg.max_area_cv or cstd > cfg.max_center_std):
        return Calibration("failed", "박스 위치·크기 변동이 커서 정상 착석을 확인할 수 없음", **base, **stats)
    x1 = statistics.median(b[0] for b in picked) / w
    y1 = statistics.median(b[1] for b in picked) / h
    x2 = statistics.median(b[2] for b in picked) / w
    y2 = statistics.median(b[3] for b in picked) / h
    mx, my = (x2 - x1) * cfg.roi_margin, (y2 - y1) * cfg.roi_margin
    roi = (round(max(0.0, x1 - mx), 4), round(max(0.0, y1 - my), 4), round(min(1.0, x2 + mx), 4), round(min(1.0, y2 + my), 4))
    return Calibration("ok", "보정 완료", **base, **stats, user_roi=roi)


def box_check(box: list[float], score: float, w: int, h: int, calib: Calibration, cfg: CalibrationConfig) -> dict:
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = (calib.user_roi[0] * w, calib.user_roi[1] * h, calib.user_roi[2] * w, calib.user_roi[3] * h)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    inter = max(0.0, min(x2, rx2) - max(x1, rx1)) * max(0.0, min(y2, ry2) - max(y1, ry1))
    overlap = inter / area if area else 0.0
    rel = area / (w * h) / calib.area
    why = []
    if score <= cfg.conf:
        why.append("score")
    if overlap < cfg.min_overlap:
        why.append("user_roi")
    if rel < cfg.area_ratio:
        why.append("relative_area")
    return {"overlap": round(overlap, 4), "relative_area": round(rel, 4), "pass": not why, "why": why}


def decide(boxes: list[dict], w: int, h: int, calib: Calibration, cfg: CalibrationConfig = CalibrationConfig()) -> dict:
    """보정 결과로 판정. 보정 실패 상태면 판정 불가(unknown)."""
    if calib.status != "ok":
        return {"state": "unknown", "reason": calib.reason, "boxes": []}
    if calib.frame_size and tuple(calib.frame_size) != (w, h):
        return {"state": "unknown", "reason": "해상도 변경 - 재보정 필요", "boxes": [], "needs_recalibration": True}
    checks = [box_check(b["box"], b["score"], w, h, calib, cfg) for b in boxes]
    present = any(c["pass"] for c in checks)
    return {"state": "present" if present else "absent", "boxes": checks}


def update_drift(calib: Calibration, boxes: list[dict], w: int, h: int, cfg: CalibrationConfig = CalibrationConfig()) -> bool:
    """카메라 거리·각도 변경 추정. True = 재보정 권고 (같은 이유가 drift_frames 프레임 연속).

    - size : 가장 큰 박스 중심이 사용자 ROI 안인데 면적 비가 [drift_low, drift_high] 밖 (거리 변경 추정)
    - shift: 면적·높이 비는 기준과 비슷한데([1/shift_tol, shift_tol]) 중심이 사용자 ROI 밖 (각도·위치 변경 추정)
    사람이 검출되지 않는 프레임(자리 이탈)은 카운트를 0으로 되돌린다: 자리 이탈을 카메라 이동으로 보지 않기 위함.
    """
    people = [b for b in boxes if b["score"] > cfg.conf]
    if not people:
        calib.drift_count, calib.drift_reason = 0, None
        return False
    x1, y1, x2, y2 = max(people, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))["box"]
    ratio = (x2 - x1) * (y2 - y1) / (w * h) / calib.area
    hratio = (y2 - y1) / h / calib.height if calib.height else 1.0
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    rx1, ry1, rx2, ry2 = calib.user_roi
    inside = rx1 <= cx <= rx2 and ry1 <= cy <= ry2
    similar = 1 / cfg.shift_tol <= ratio <= cfg.shift_tol and 1 / cfg.shift_tol <= hratio <= cfg.shift_tol
    reason = None
    if inside and not (cfg.drift_low <= ratio <= cfg.drift_high):
        reason = "size"
    elif not inside and similar:
        reason = "shift"
    calib.drift_count = calib.drift_count + 1 if reason and reason == calib.drift_reason else (1 if reason else 0)
    calib.drift_reason = reason
    return calib.drift_count >= cfg.drift_frames


# ---------- 정지 사진 시뮬레이션 ----------


def simulate(samples: list[dict], group_key: str, cfg: CalibrationConfig, fixed_rule, fixed_seat) -> dict:
    """묶음(촬영 그룹)마다 정상 착석(normal) 사진 앞쪽 몇 장으로 보정하고 나머지 사진을 판정한다."""
    from seat_rules import box_features
    from seat_rules import decide as rule_decide

    groups = {}
    for s in samples:
        groups.setdefault(s[group_key], []).append(s)
    out = {"groups": {}, "relative": {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "unknown": 0},
           "fixed": {"tp": 0, "fp": 0, "tn": 0, "fn": 0}}
    for g, items in sorted(groups.items()):
        items = sorted(items, key=lambda s: s["image_id"])
        calib_frames = [s for s in items if s["label"] == "seated" and "normal" in s["tags"]][: max(cfg.min_frames, 5)]
        frames = [{"size": s["size"], "boxes": s["boxes"], "lighting": s.get("lighting_features")} for s in calib_frames]
        protocol = calibrate(frames, cfg)
        # 정지 사진은 연속 프레임이 아니라 안정성 검사가 의미가 없으므로, 판정 비교는 검사를 건너뛴 참고용 보정으로 한다.
        calib = protocol if protocol.status == "ok" else calibrate(frames, replace(cfg, gated=False))
        used = {s["image_id"] for s in calib_frames}
        test = [s for s in items if s["image_id"] not in used]
        rec = {"protocol": asdict(protocol), "calibration": asdict(calib), "test_images": len(test), "relative": {}, "fixed": {}}
        for s in test:
            w, h = s["size"]
            y = s["label"] == "seated"
            d = decide(s["boxes"], w, h, calib, cfg)
            feats = [box_features(b["box"], b["score"], w, h, fixed_seat) for b in s["boxes"]]
            fx = rule_decide(feats, fixed_rule, cfg.conf)[0]
            for name, pred in (("relative", None if d["state"] == "unknown" else d["state"] == "present"), ("fixed", fx)):
                if pred is None:
                    key = "unknown"
                else:
                    key = ("tp" if pred else "fn") if y else ("fp" if pred else "tn")
                rec[name][key] = rec[name].get(key, 0) + 1
                out[name][key] = out[name].get(key, 0) + 1
        out["groups"][g] = rec
    return out


def load_samples(manifest: Path, split: str, model: Path) -> list[dict]:
    import csv

    import cv2

    from adaptive_preprocess import lighting_features
    from postprocess import person_detections
    from preprocess import preprocess
    from quant_diagnose import PHOTOS, session
    from settings import load_settings

    settings = load_settings()
    sess = session(model)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split and r["source_type"] == "real"]
    out = []
    for r in rows:
        image = cv2.imread(str(PHOTOS / r["image_path"]), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        tensor, lb = preprocess(image, settings.input_size)
        raw = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
        dets = person_detections(raw, lb, score_threshold=settings.score_threshold, nms_threshold=settings.nms_threshold)
        out.append({"image_id": r["image_id"], "label": r["label"], "lighting": r["lighting"],
                    "tags": [t for t in r["condition"].split(";") if t], "group": r["capture_group_id"],
                    "size": [w, h], "lighting_features": lighting_features(image),
                    "boxes": [{"box": [d.x1, d.y1, d.x2, d.y2], "score": d.score} for d in dets]})
    return out


def main() -> None:
    from seat_rules import Rule, Seat

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=("dev", "evaluation"), help="dev=보정 split 실제 사진, evaluation=개선 비교")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolox_nano_fp32.onnx")
    parser.add_argument("--manifest", type=Path, default=ROOT / "test_photos" / "manifest.csv")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples = load_samples(args.manifest, "calibration" if args.split == "dev" else "evaluation", args.model)
    fixed = Rule("area≥0.2", min_area=0.2)
    result = {"run_type": "experiment" if args.split == "dev" else "improvement_comparison",
              "note": "정지 사진 시뮬레이션. 촬영 그룹(추정값)을 같은 카메라 설치로 가정. 실시간 안정성은 검증하지 않음.",
              "model": args.model.name, "fixed_rule": fixed.name, "ratios": {}}
    for ratio in args.ratios:
        cfg = CalibrationConfig(area_ratio=ratio)
        r = simulate(samples, "group", cfg, fixed, Seat())
        result["ratios"][str(ratio)] = r
        print(f"area_ratio {ratio}: relative {r['relative']} | fixed area≥0.2 {r['fixed']}")
    for g, rec in result["ratios"][str(args.ratios[0])]["groups"].items():
        p, c = rec["protocol"], rec["calibration"]
        print(f"  {g}: 프로토콜 보정 {p['status']} ({p['reason']}) | 참고 보정 frames {c['frames']} multi {c['multi']} area {c['area']} cv {c['area_cv']} roi {c['user_roi']} test {rec['test_images']}")
    out = args.output or ROOT / "runs" / "step5" / f"seat_calibration_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=list), encoding="utf-8")


if __name__ == "__main__":
    main()
