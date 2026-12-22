"""좌석 판정 후보 규칙 실험 (FP32·INT8 공통, 정지 사진 기준, 시간 안정화 없음).

기존 판정: 점수 > conf인 사람 박스 중 하나라도 ROI와 겹침(박스 면적 대비) ≥ min_overlap이면 present.
후보 규칙은 아래 조건을 단독·조합으로 더한다. 모든 비율은 원본 프레임 크기로 정규화한다.

- min_area      박스 면적 / 프레임 면적
- min_height    박스 높이 / 프레임 높이
- min_roi_area  박스 면적 / ROI 면적 (ROI가 고정이면 min_area와 순서가 같다)
- max_dist      좌석 기준점과 박스 중심의 정규화 거리 sqrt(dx² + dy²) (dx, dy는 프레임 너비·높이 비율)
- core          좌석 핵심 영역과 박스가 겹치는지
- target        any: 조건을 통과한 박스가 하나라도 있으면 present
                largest: ROI 안 후보 중 가장 큰 박스 하나만 좌석 대상으로 본다

좌석 기준점과 핵심 영역은 개발 사진 착석 박스 분포에서 정하며(초기 보정 방식), config.json은 바꾸지 않는다.

사용법:
    uv run python seat_rules.py dev   --model models/yolox_nano_fp32.onnx      # 개발 사진(보정 split 실제 사진)으로 분포·후보 비교
    uv run python seat_rules.py apply --details runs/step4/evaluation_details.json --rules runs/step4/seat_rules_selected.json
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PHOTOS = ROOT / "test_photos"


@dataclass(frozen=True)
class Rule:
    name: str
    method: str = "overlap"           # overlap | center
    min_overlap: float = 0.5
    min_area: float = 0.0
    min_height: float = 0.0
    min_roi_area: float = 0.0
    max_dist: float = math.inf
    core: bool = False
    target: str = "any"               # any | largest

    def conditions(self) -> int:
        return sum([self.min_area > 0, self.min_height > 0, self.min_roi_area > 0, self.max_dist < math.inf,
                    self.core, self.target != "any", self.method != "overlap" or self.min_overlap != 0.5])


@dataclass(frozen=True)
class Seat:
    roi: tuple[float, float, float, float] = (0.15, 0.1, 0.85, 1.0)
    ref: tuple[float, float] = (0.5, 0.6)
    core: tuple[float, float, float, float] = (0.35, 0.35, 0.65, 0.9)


def box_features(box: list[float], score: float, w: int, h: int, seat: Seat) -> dict:
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = seat.roi[0] * w, seat.roi[1] * h, seat.roi[2] * w, seat.roi[3] * h
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    inter = max(0.0, min(x2, rx2) - max(x1, rx1)) * max(0.0, min(y2, ry2) - max(y1, ry1))
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    cx1, cy1, cx2, cy2 = seat.core
    return {
        "box": [round(v, 1) for v in box],
        "score": round(score, 4),
        "area_frame": round(area / (w * h), 4),
        "height_frame": round((y2 - y1) / h, 4),
        "area_roi": round(area / ((rx2 - rx1) * (ry2 - ry1)), 4),
        "overlap": round(inter / area, 4) if area > 0 else 0.0,
        "center_in_roi": seat.roi[0] <= cx <= seat.roi[2] and seat.roi[1] <= cy <= seat.roi[3],
        "center_dist": round(math.hypot(cx - seat.ref[0], cy - seat.ref[1]), 4),
        "core_hit": x1 / w < cx2 and x2 / w > cx1 and y1 / h < cy2 and y2 / h > cy1,
    }


def in_roi(f: dict, rule: Rule) -> bool:
    return f["center_in_roi"] if rule.method == "center" else f["overlap"] >= rule.min_overlap


def reasons(f: dict, rule: Rule) -> list[str]:
    """박스가 규칙을 통과하지 못한 이유 (빈 목록이면 통과)."""
    out = []
    if not in_roi(f, rule):
        out.append("roi")
    if f["area_frame"] < rule.min_area:
        out.append("area")
    if f["height_frame"] < rule.min_height:
        out.append("height")
    if f["area_roi"] < rule.min_roi_area:
        out.append("roi_area")
    if f["center_dist"] > rule.max_dist:
        out.append("dist")
    if rule.core and not f["core_hit"]:
        out.append("core")
    return out


def decide(features: list[dict], rule: Rule, conf: float) -> tuple[bool, list[dict]]:
    """(present 여부, 박스별 판정 기록)."""
    log = []
    candidates = [f for f in features if f["score"] > conf and in_roi(f, rule)]
    if rule.target == "largest" and candidates:
        target = max(candidates, key=lambda f: f["area_frame"])
        candidates = [target]
    present = False
    for f in features:
        if f["score"] <= conf:
            why = ["score"]
        elif rule.target == "largest" and candidates and f is not candidates[0] and in_roi(f, rule):
            why = ["not_target"]
        else:
            why = reasons(f, rule)
        log.append({"box": f["box"], "pass": not why, "why": why})
        present = present or not why
    return present, log


def rule_grid(conf_ok: bool = True) -> list[Rule]:
    rules = [Rule("baseline")]
    areas, heights, dists = (0.0, 0.1, 0.15, 0.2, 0.25), (0.0, 0.5, 0.6), (math.inf, 0.3, 0.35)
    for method, a, hh, d, core, target in itertools.product(("overlap", "center"), areas, heights, dists,
                                                             (False, True), ("any", "largest")):
        r = Rule("", method=method, min_area=a, min_height=hh, max_dist=d, core=core, target=target)
        if r.conditions() == 0:
            continue
        rules.append(Rule(rule_name(r), **{k: v for k, v in asdict(r).items() if k != "name"}))
    return rules


def rule_name(r: Rule) -> str:
    parts = []
    if r.method == "center":
        parts.append("center")
    if r.min_area:
        parts.append(f"area≥{r.min_area}")
    if r.min_height:
        parts.append(f"h≥{r.min_height}")
    if r.min_roi_area:
        parts.append(f"roiarea≥{r.min_roi_area}")
    if r.max_dist < math.inf:
        parts.append(f"dist≤{r.max_dist}")
    if r.core:
        parts.append("core")
    if r.target != "any":
        parts.append(r.target)
    return "+".join(parts) or "baseline"


def score_rules(samples: list[dict], rules: list[Rule], conf: float) -> list[dict]:
    """samples: {"label": seated|empty, "tags": [...], "features": [...]}."""
    out = []
    for rule in rules:
        tp = fp = tn = fn = 0
        missed_tags, fp_tags = {}, {}
        for s in samples:
            p, _ = decide(s["features"], rule, conf)
            if s["label"] == "seated":
                tp += p
                fn += not p
                if not p:
                    for t in s["tags"]:
                        missed_tags[t] = missed_tags.get(t, 0) + 1
            else:
                fp += p
                tn += not p
                if p:
                    for t in s["tags"]:
                        fp_tags[t] = fp_tags.get(t, 0) + 1
        out.append({"rule": rule.name, "conditions": rule.conditions(), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "missed_tags": missed_tags, "false_present_tags": fp_tags, "params": asdict(rule)})
    return out


# ---------- 개발 사진 ----------


def dev_samples(manifest: Path, model: Path, conf_floor: float = 0.1) -> list[dict]:
    from postprocess import person_detections
    from preprocess import preprocess
    from quant_diagnose import session
    from settings import load_settings

    settings = load_settings()
    seat = Seat(roi=(settings.seat_roi.x1, settings.seat_roi.y1, settings.seat_roi.x2, settings.seat_roi.y2))
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "calibration" and r["source_type"] == "real"]
    sess = session(model)
    out = []
    for r in rows:
        image = cv2.imread(str(PHOTOS / r["image_path"]), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        tensor, lb = preprocess(image, settings.input_size)
        raw = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
        dets = person_detections(raw, lb, score_threshold=conf_floor, nms_threshold=settings.nms_threshold)
        out.append({"image_id": r["image_id"], "label": r["label"], "lighting": r["lighting"],
                    "tags": [t for t in r["condition"].split(";") if t],
                    "size": [w, h],
                    "features": [box_features([d.x1, d.y1, d.x2, d.y2], d.score, w, h, seat) for d in dets]})
    return out


def distribution(samples: list[dict], conf: float) -> dict:
    """착석 사진의 가장 큰 박스, 빈 좌석 사진에서 conf를 넘은 박스의 특징 분포."""
    def stats(vals):
        if not vals:
            return None
        v = np.array(vals)
        return {"n": len(v), "min": round(float(v.min()), 3), "p10": round(float(np.percentile(v, 10)), 3),
                "median": round(float(np.median(v)), 3), "max": round(float(v.max()), 3)}
    groups = {"seated_largest": [], "empty_false_boxes": []}
    for s in samples:
        boxes = [f for f in s["features"] if f["score"] > conf]
        if s["label"] == "seated" and boxes:
            groups["seated_largest"].append(max(boxes, key=lambda f: f["area_frame"]))
        if s["label"] == "empty":
            groups["empty_false_boxes"] += [dict(f, tags=s["tags"]) for f in boxes]
    keys = ("area_frame", "height_frame", "area_roi", "overlap", "center_dist")
    out = {g: {k: stats([f[k] for f in v]) for k in keys} for g, v in groups.items()}
    seated = groups["seated_largest"]
    out["seated_center"] = {"cx_median": round(float(np.median([(f["box"][0] + f["box"][2]) / 2 for f in seated])), 1)} if seated else {}
    out["empty_false_boxes_detail"] = [{k: f[k] for k in ("area_frame", "height_frame", "overlap", "center_dist", "score", "tags")}
                                       for f in groups["empty_false_boxes"]]
    out["seated_detail"] = [{k: f[k] for k in ("area_frame", "height_frame", "overlap", "center_dist", "score")} for f in seated]
    return out


def details_samples(details: list[dict], seat: Seat) -> list[dict]:
    """evaluate.py *_details.json 한 모델의 행 → samples."""
    out = []
    for r in details:
        w, h = r["image_size"]
        out.append({"image_id": r["image_id"], "label": r["label"], "lighting": r["lighting"], "tags": r["condition_tags"],
                    "size": [w, h], "features": [box_features(b["box"], b["score"], w, h, seat) for b in r["boxes"]]})
    return out


PRESELECTED = [
    Rule("baseline"),
    Rule("area≥0.15", min_area=0.15),
    Rule("area≥0.2", min_area=0.2),
    Rule("area≥0.25", min_area=0.25),
    Rule("h≥0.6", min_height=0.6),
    Rule("area≥0.2+largest", min_area=0.2, target="largest"),
]


def apply_rules(args) -> None:
    from evaluate import confusion

    spec = json.loads(args.rules.read_text(encoding="utf-8"))
    rules = [Rule(**r) for r in spec["rules"]]
    seat = Seat(**{k: tuple(v) for k, v in spec["seat"].items()})
    details = json.loads(args.details.read_text(encoding="utf-8"))
    out = {"run_type": "improvement_comparison", "conf": args.conf, "rules_file": str(args.rules.name),
           "note": "규칙은 개발 사진으로 정했고, 평가 사진에는 적용만 했습니다. 같은 평가 사진을 다시 쓴 개선 비교입니다.",
           "models": {}}
    for model, rows in details.items():
        samples = details_samples(rows, seat)
        res = {}
        for rule in rules:
            pairs, by_light, by_tag, per_image = [], {}, {}, []
            for s in samples:
                p, log = decide(s["features"], rule, args.conf)
                pair = (s["label"] == "seated", p)
                pairs.append(pair)
                by_light.setdefault(s["lighting"], []).append(pair)
                for t in s["tags"] or ["(none)"]:
                    by_tag.setdefault(t, []).append(pair)
                per_image.append({"image_id": s["image_id"], "present": p, "boxes": log})
            res[rule.name] = {"metrics": confusion(pairs),
                              "by_lighting": {k: confusion(v) for k, v in sorted(by_light.items())},
                              "by_condition": {k: confusion(v) for k, v in sorted(by_tag.items())},
                              "images": per_image}
        out["models"][model] = res
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for model, res in out["models"].items():
        print("##", model)
        for name, r in res.items():
            m = r["metrics"]
            print(f"   {name:20s} TP {m['tp']} FP {m['fp']} TN {m['tn']} FN {m['fn']} acc {m['accuracy']} "
                  f"p2a {m['present_to_absent_rate']} a2p {m['absent_to_present_rate']} | outside_roi FP "
                  f"{r['by_condition'].get('person_outside_roi', {}).get('fp')} | missed by tag "
                  + str({t: c['fn'] for t, c in r['by_condition'].items() if c.get('fn')}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--model", type=Path, action="append", required=True)
    d.add_argument("--manifest", type=Path, default=PHOTOS / "manifest.csv")
    d.add_argument("--conf", type=float, default=0.3)
    d.add_argument("--output", type=Path, default=ROOT / "runs" / "step4" / "seat_rules_dev.json")
    ap = sub.add_parser("apply", help="개발 사진으로 미리 고른 규칙을 evaluate.py 상세 결과에 적용 (개선 비교용)")
    ap.add_argument("--details", type=Path, required=True)
    ap.add_argument("--rules", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--output", type=Path, default=ROOT / "runs" / "step4" / "seat_rules_eval.json")
    args = parser.parse_args()

    if args.cmd == "apply":
        apply_rules(args)
        return

    result = {"run_type": "experiment", "data": "보정 split의 실제 사진(개발용). 평가 사진은 쓰지 않음",
              "conf": args.conf, "seat": asdict(Seat()), "models": {}}
    for model in args.model:
        samples = dev_samples(args.manifest, model)
        scored = score_rules(samples, rule_grid(), args.conf)
        result["models"][model.name] = {"distribution": distribution(samples, args.conf), "rules": scored}
        base = scored[0]
        keep = [s for s in scored if s["fn"] <= base["fn"]]
        keep.sort(key=lambda s: (s["fp"], s["conditions"], s["rule"]))
        print(f"## {model.name}: baseline TP {base['tp']} FP {base['fp']} TN {base['tn']} FN {base['fn']}")
        for s in keep[:12]:
            print(f"   {s['rule']:40s} TP {s['tp']} FP {s['fp']} TN {s['tn']} FN {s['fn']} fp_tags {s['false_present_tags']}")
        singles = [s for s in scored if s["conditions"] == 1]
        print("   단독 조건:")
        for s in sorted(singles, key=lambda s: (s["fn"], s["fp"])):
            print(f"     {s['rule']:30s} TP {s['tp']} FP {s['fp']} FN {s['fn']} missed {s['missed_tags']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
