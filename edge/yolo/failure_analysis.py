"""evaluate.py 사진별 결과(*_details.json)로 모델별 실패 사례와 원인 후보를 정리한다.

원인 후보 (확정 원인이 아니라 판정 근거로 나눈 분류):
- person_not_detected   착석인데 임계값을 넘는 사람 박스가 없음
- roi_decision          착석인데 사람 박스는 있으나 좌석 판정 기준(겹침·중심점)을 못 넘음
- person_outside_roi    빈 좌석(좌석 밖 사람 태그)인데 그 사람이 좌석 안으로 판정됨
- object_misdetected    빈 좌석(사람 태그 없음)인데 사람 박스가 좌석 안에 잡힘 (물건·의자 등 오인식 후보)
- quantization_degradation  INT8만 틀리고 기준 모델(FP32)은 맞힘 (위 분류와 함께 붙음)

사용법:
    uv run python failure_analysis.py runs/first_pass/evaluation_details.json --tmp runs/first_pass/evaluation_tmp_models_details.json
결과: runs/first_pass/failures.json (사진 경로·박스 포함, Git 제외)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = "yolox_nano_fp32.onnx"


def cause(row: dict) -> str | None:
    if row["correct"]:
        return None
    if row["label"] == "seated":
        return "person_not_detected" if not row["boxes"] else "roi_decision"
    if "person_outside_roi" in row["condition_tags"]:
        return "person_outside_roi"
    return "object_misdetected"


def analyze(details: dict[str, list[dict]]) -> dict:
    by_image = defaultdict(dict)
    meta = {}
    for model, rows in details.items():
        for r in rows:
            key = r["image_id"] or f"row{r['row']}"
            by_image[key][model] = r
            meta[key] = {k: r[k] for k in ("row", "image_id", "file_path", "label", "lighting", "condition_tags",
                                           "image_size", "roi_px")}
    failures, summary = [], defaultdict(Counter)
    for key, per_model in by_image.items():
        ref = per_model.get(REFERENCE)
        results = {}
        for model, r in per_model.items():
            causes = []
            c = cause(r)
            if c:
                causes.append(c)
                if model != REFERENCE and ref is not None and ref["correct"]:
                    causes.append("quantization_degradation")
                for x in causes:
                    summary[model][x] += 1
            results[model] = {"predicted": r["predicted"], "correct": r["correct"], "confidence": r["confidence"],
                              "persons_total": r["persons_total"], "persons_in_seat": r["persons_in_seat"],
                              "boxes": r["boxes"], "causes": causes}
        if any(not v["correct"] for v in results.values()):
            failures.append({**meta[key], "models": results})
    failures.sort(key=lambda f: (f["lighting"], f["label"], f["file_path"] or ""))
    return {"reference_model": REFERENCE, "summary": {m: dict(c) for m, c in summary.items()},
            "count": len(failures), "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("details", type=Path, nargs="+", help="evaluate.py *_details.json (여러 개면 합침)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "first_pass" / "failures.json")
    parser.add_argument("--candidate-rule", help="seat_rules 규칙 이름 (예: area≥0.2). 주면 기존 판정과 비교하는 v2 형식")
    parser.add_argument("--rules", type=Path, default=ROOT / "runs" / "step4" / "seat_rules_selected.json")
    args = parser.parse_args()
    merged = {}
    for p in args.details:
        merged.update(json.loads(p.read_text(encoding="utf-8")))
    if args.candidate_rule:
        from seat_rules import Rule, Seat
        spec = json.loads(args.rules.read_text(encoding="utf-8"))
        rules = {r["name"]: Rule(**r) for r in spec["rules"]}
        seat = Seat(**{k: tuple(v) for k, v in spec["seat"].items()})
        result = analyze_rules(merged, rules["baseline"], rules[args.candidate_rule], seat, spec.get("conf", 0.3))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
        print(f"한 모델·규칙이라도 틀린 사진 {result['count']}장, 저장: {args.output}")
        return
    result = analyze(merged)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    print(f"실패가 하나라도 있는 사진 {result['count']}장, 저장: {args.output}")



# ---------- STEP 4: 기존 판정과 후보 규칙 비교 (판정 근거 = 확정, 원인 = 추정) ----------

EVIDENCE = ("no_box_above_conf", "boxes_failed_roi", "excluded_by_candidate_rule", "box_passed_on_empty",
            "int8_only_error")
ESTIMATED = ("person_detection_failure", "roi_judgment", "person_outside_seat", "object_misrecognition",
             "quantization_degradation")


def explain(label: str, tags: list[str], decision: dict, features: list[dict], ref_correct: bool | None,
            is_reference: bool, conf: float) -> tuple[list[str], list[str]]:
    """(판정 근거, 추정 원인). 판정이 맞으면 둘 다 빈 목록."""
    if decision["correct"]:
        return [], []
    evidence, causes = [], []
    above = [f for f in features if f["score"] > conf]
    if label == "seated":
        if not above:
            evidence.append("no_box_above_conf")
            causes.append("person_detection_failure")
        elif any("roi" not in b["why"] for b in decision["boxes"] if "score" not in b["why"]):
            # ROI는 통과했지만 면적·높이·거리 등 추가 조건에서 빠짐
            evidence.append("excluded_by_candidate_rule")
            causes.append("roi_judgment")
        else:
            evidence.append("boxes_failed_roi")
            causes.append("roi_judgment")
    else:
        evidence.append("box_passed_on_empty")
        causes.append("person_outside_seat" if "person_outside_roi" in tags else "object_misrecognition")
    if not is_reference and ref_correct:
        evidence.append("int8_only_error")
        causes.append("quantization_degradation")
    return evidence, causes


def analyze_rules(details: dict[str, list[dict]], baseline, candidate, seat, conf: float,
                  reference: str = REFERENCE) -> dict:
    from seat_rules import box_features, decide

    by_image = defaultdict(dict)
    meta = {}
    for model, rows in details.items():
        for r in rows:
            key = r["image_id"] or f"row{r['row']}"
            by_image[key][model] = r
            w, h = r["image_size"]
            meta[key] = {"row": r["row"], "image_id": r["image_id"], "file_path": r["file_path"], "label": r["label"],
                         "lighting": r["lighting"], "condition_tags": r["condition_tags"], "image_size": [w, h],
                         "roi_px": [seat.roi[0] * w, seat.roi[1] * h, seat.roi[2] * w, seat.roi[3] * h],
                         "ref_px": [seat.ref[0] * w, seat.ref[1] * h],
                         "core_px": [seat.core[0] * w, seat.core[1] * h, seat.core[2] * w, seat.core[3] * h]}
    summary = {m: {k: Counter() for k in ("baseline_evidence", "baseline_causes", "candidate_evidence", "candidate_causes")}
               for m in details}
    failures = []
    for key, per_model in by_image.items():
        info = meta[key]
        seated = info["label"] == "seated"
        decisions = {}
        for model, r in per_model.items():
            w, h = r["image_size"]
            feats = [box_features(b["box"], b["score"], w, h, seat) for b in r["boxes"]]
            out = {"features": feats}
            for which, rule in (("baseline", baseline), ("candidate", candidate)):
                present, log = decide(feats, rule, conf)
                out[which] = {"present": present, "correct": present == seated, "boxes": log, "rule": rule.name}
            decisions[model] = out
        ref = decisions.get(reference)
        entry_models, any_wrong = {}, False
        for model, d in decisions.items():
            res = {"confidence": max((f["score"] for f in d["features"]), default=None),
                   "boxes": [dict(f, baseline=d["baseline"]["boxes"][i], candidate=d["candidate"]["boxes"][i])
                             for i, f in enumerate(d["features"])]}
            for which in ("baseline", "candidate"):
                ev, ca = explain(info["label"], info["condition_tags"], d[which], d["features"],
                                 ref[which]["correct"] if ref else None, model == reference, conf)
                res[which] = {"present": d[which]["present"], "correct": d[which]["correct"], "evidence": ev, "causes": ca}
                summary[model][f"{which}_evidence"].update(ev)
                summary[model][f"{which}_causes"].update(ca)
                any_wrong = any_wrong or not d[which]["correct"]
            entry_models[model] = res
        if any_wrong:
            failures.append({**info, "models": entry_models})
    failures.sort(key=lambda f: (f["lighting"], f["label"], f["file_path"] or ""))
    return {"version": 2, "reference_model": reference, "conf": conf,
            "baseline_rule": baseline.name, "candidate_rule": candidate.name,
            "summary": {m: {k: dict(v) for k, v in s.items()} for m, s in summary.items()},
            "evidence_labels": list(EVIDENCE), "cause_labels": list(ESTIMATED),
            "count": len(failures), "failures": failures}


if __name__ == "__main__":
    main()
