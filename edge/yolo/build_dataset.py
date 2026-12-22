"""검수 결과(audit.json)로 1차 보정·평가 매니페스트를 만든다. 원본 사진과 Finder 태그는 바꾸지 않는다.

정답 규칙 (2026-12-21 사용자 결정)
- 폴더 present/absent를 기본 정답으로 쓴다.
- standing_in_roi 태그는 present(seated), person_outside_roi 태그는 absent(empty)로 본다.
- 파일 이름과 Finder 태그가 충돌하는 사진은 확인 전까지 제외한다.
- 같은 SHA-256 파일은 한 번만 쓴다. 같은 파일이 다른 조명·라벨 폴더에 있으면 모두 제외하고 확인 대상으로 남긴다.
- 개발용 사진 5장(data/test_photos)은 쓰지 않는다(검수에서 유사 사진 0장 확인).
- 사용 동의: 사용자 확인(전원 동의)에 따라 consent=yes.

분리 규칙
- 분리 단위(unit): 유사 묶음(pHash, dup_g), 파일 이름 촬영 시각이 2분 이내로 이어지는 같은 형식 사진,
  증강본과 원본을 하나로 묶는다. 한 단위는 한 split에만 들어간다.
- 추정 촬영 회차(inferred_g, 파일 생성 시각 기반)는 확정값이 아니므로 분리 기준에 쓰지 않고 교차 여부만 기록한다.
- 보정(calibration) 목표 50행: 실제 사진 34장(착석 22, 비착석 12) 목표 + 증강 9장(착석 6, 비착석 3). 단위를 쪼개지 않으므로 실제 사진은 목표보다 많을 수 있다.
  실제 사진은 조명·라벨 칸별 사용 가능 수량에 비례해 고르고, 작은 단위와 아직 덜 뽑힌 조건 태그를 우선한다.
- 증강: 보정용 저조도·역광 원본에서만 만든다. 저조도 brightness_gamma 약·중, 역광 tone_curve 약·중.
  이미 어두운 원본(p50 < 60 또는 암부 비율 ≥ 0.4)은 쓰지 않고, 잘림 경고·암부 눌림 > 0.3·밝은 영역 유지 < 0.98이면 뺀다.
  강 단계는 만들지 않는다(극한 테스트용은 photo_augment.py의 기존 결과로 따로 관리).
- 평가(evaluation): 보정에 쓰지 않은 사용 가능한 실제 사진 전부. 증강본은 넣지 않는다.
- 개발(ROI·임계값 비교)용은 보정 split의 실제 사진만 쓴다(seat_experiment.py). 평가 사진으로 설정을 고르지 않는다.

결과 (Git 제외):
    test_photos/manifest.csv            dataset.py 형식 + 추가 열
    test_photos/dataset_split.json      규칙, 수량, 제외 목록, 증강 기록

사용법:
    uv run python build_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import photo_augment as aug
from photo_audit import DEFAULT_OUTPUT as DEFAULT_AUDIT
from photo_audit import DEFAULT_PHOTOS, MANIFEST_LABEL, MANIFEST_LIGHTING, histogram, luma, luma_stats

CONSENT_SOURCE = "사용자 확인 2026-12-21: 촬영된 팀원 전원 사용 동의"
CAL_REAL = {"seated": 22, "empty": 12}
CAL_AUG = {"seated": 6, "empty": 3}
TIME_LINK_SECONDS = 120
AUG_PLAN = {"low_light": ("brightness_gamma", ("weak", "medium")), "backlight": ("tone_curve", ("weak", "medium"))}
DARK_P50, DARK_RATIO = 60, 0.4
MAX_CRUSH, MIN_HIGHLIGHT = 0.3, 0.98
EXTRA_COLUMNS = ("image_id", "file_path", "contributor_id", "capture_group_id", "original_lighting", "original_label",
                 "condition_tags", "source_type", "parent_image_id", "sha256", "duplicate_group_id", "split_unit",
                 "label_source", "review_required", "review_reason", "consent_source")
MANIFEST_COLUMNS = ("image_path", "photographer_id", "session_id", "label", "lighting", "condition", "consent", "split")


# ---------- 정답·제외 ----------


def ground_truth(img: dict) -> tuple[str, str]:
    """(seated|empty, 근거). 태그 규칙이 폴더보다 우선한다."""
    tags = set(img["condition_tags"])
    if "standing_in_roi" in tags and "person_outside_roi" not in tags:
        return "seated", "tag:standing_in_roi"
    if "person_outside_roi" in tags and "standing_in_roi" not in tags:
        return "empty", "tag:person_outside_roi"
    return MANIFEST_LABEL[img["label"]], "folder"


def exclusions(images: list[dict]) -> dict[str, str]:
    """image_id → 제외 사유."""
    out = {}
    for img in images:
        if not img["decodable"]:
            out[img["image_id"]] = "decode_failed"
        elif "filename_finder_tag_mismatch" in img["review_flags"]:
            out[img["image_id"]] = "filename_finder_tag_conflict"
        elif {"standing_in_roi", "person_outside_roi"} <= set(img["condition_tags"]):
            out[img["image_id"]] = "label_tag_conflict"
    by_sha = defaultdict(list)
    for img in images:
        by_sha[img["sha256"]].append(img)
    for copies in by_sha.values():
        if len(copies) < 2:
            continue
        kinds = {(c["original_lighting"], ground_truth(c)[0]) for c in copies}
        copies = sorted(copies, key=lambda c: c["source_path"])
        if len(kinds) > 1:
            for c in copies:
                out.setdefault(c["image_id"], "same_file_conflicting_folders")
        else:
            for c in copies[1:]:
                out.setdefault(c["image_id"], "same_file_duplicate")
    return out


# ---------- 분리 단위 ----------


class _Union:
    def __init__(self, ids):
        self.p = {i: i for i in ids}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def split_units(images: list[dict]) -> dict[str, str]:
    """image_id → unit_id. 유사 묶음과 파일 이름 촬영 시각 연속(2분 이내)을 묶는다."""
    u = _Union([i["image_id"] for i in images])
    by_dup = defaultdict(list)
    for img in images:
        if img.get("duplicate_group_id"):
            by_dup[img["duplicate_group_id"]].append(img["image_id"])
    for ids in by_dup.values():
        for other in ids[1:]:
            u.join(ids[0], other)
    timed = defaultdict(list)
    for img in images:
        if img.get("capture_time_source") == "filename":
            timed[img["filename_family"]].append(img)
    for items in timed.values():
        items.sort(key=lambda i: (i["capture_time"], i["source_path"]))
        for a, b in zip(items, items[1:]):
            gap = (datetime.fromisoformat(b["capture_time"]) - datetime.fromisoformat(a["capture_time"])).total_seconds()
            if gap <= TIME_LINK_SECONDS:
                u.join(a["image_id"], b["image_id"])
    roots = defaultdict(list)
    for img in images:
        roots[u.find(img["image_id"])].append(img)
    ordered = sorted(roots.values(), key=lambda m: min(i["source_path"] for i in m))
    return {i["image_id"]: f"unit_{n:03d}" for n, m in enumerate(ordered, start=1) for i in m}


def _stable(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def choose_calibration(usable: list[dict], units: dict[str, str], gt: dict[str, str]) -> set[str]:
    """보정용 실제 사진 단위를 고른다. 조명·라벨 칸별로 사용 가능 수량에 비례한 목표를 채운다."""
    members = defaultdict(list)
    for img in usable:
        members[units[img["image_id"]]].append(img)
    strata = Counter((i["original_lighting"], gt[i["image_id"]]) for i in usable)
    target = {}
    for label, n in CAL_REAL.items():
        cells = {k: v for k, v in strata.items() if k[1] == label}
        total = sum(cells.values())
        raw = {k: n * v / total for k, v in cells.items()}
        base = {k: int(np.floor(x)) for k, x in raw.items()}
        rest = n - sum(base.values())
        for k in sorted(raw, key=lambda k: (-(raw[k] - base[k]), k))[:rest]:
            base[k] += 1
        target.update(base)
    chosen_units, got, tag_seen = set(), Counter(), Counter()
    for cell in sorted(target, key=lambda k: (target[k], k)):
        while got[cell] < target[cell]:
            options = []
            for uid, imgs in members.items():
                if uid in chosen_units:
                    continue
                add = Counter((i["original_lighting"], gt[i["image_id"]]) for i in imgs)
                if add[cell] == 0:
                    continue
                over = sum(max(0, got[k] + v - target.get(k, 0)) for k, v in add.items())
                tags = [t for i in imgs for t in i["condition_tags"]] or ["untagged"]
                rarity = min(tag_seen[t] for t in tags)
                options.append((over, len(imgs), rarity, _stable(uid), uid))
            if not options:
                break
            *_, uid = min(options)
            chosen_units.add(uid)
            for i in members[uid]:
                got[(i["original_lighting"], gt[i["image_id"]])] += 1
                for t in i["condition_tags"]:
                    tag_seen[t] += 1
    return chosen_units


# ---------- 보정용 증강 ----------


def augment_calibration(cal_real: list[dict], photos: Path, gt: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """보정 split 저조도·역광 원본으로 약·중 증강을 만들고 기준을 통과한 것만 후보로 돌려준다."""
    kept, rejected = [], []
    for img in sorted(cal_real, key=lambda i: i["source_path"]):
        plan = AUG_PLAN.get(img["original_lighting"])
        if plan is None:
            continue
        method, levels = plan
        if img["luma"]["p50"] < DARK_P50 or img["luma"]["dark_ratio"] >= DARK_RATIO:
            rejected.append({"parent_image_id": img["image_id"], "reason": "already_dark"})
            continue
        src = photos / img["source_path"]
        if hashlib.sha256(src.read_bytes()).hexdigest() != img["sha256"]:
            raise SystemExit(f"원본이 검수 이후 바뀌었습니다: {img['source_path']}")
        image = cv2.imdecode(np.frombuffer(src.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        before = luma_stats(luma(image))
        for level in levels:
            if method == "brightness_gamma":
                out, params = aug.low_light_transform(image, level)
            else:
                out, params = aug.backlight_transform(image, method, level)
            after = luma_stats(luma(out))
            metrics = aug.compare_metrics(image, out)
            warnings = aug.clip_warning(before, after)
            reason = None
            if warnings:
                reason = "clipping:" + ",".join(warnings)
            elif metrics["crushed_ratio"] > MAX_CRUSH:
                reason = f"shadow_crushed:{metrics['crushed_ratio']}"
            elif method == "tone_curve" and metrics["highlight_retention"] < MIN_HIGHLIGHT:
                reason = f"highlight_loss:{metrics['highlight_retention']}"
            aug_id = f"{img['image_id']}__{method}_{level}"
            if reason:
                rejected.append({"image_id": aug_id, "parent_image_id": img["image_id"], "reason": reason})
                continue
            rel = Path(f"{img['original_lighting']}_augmented") / img["label"] / f"{aug_id}.png"
            dst = photos / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dst), out, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise SystemExit(f"저장 실패: {rel}")
            kept.append({
                "image_id": aug_id, "parent_image_id": img["image_id"], "output_path": rel.as_posix(),
                "label": gt[img["image_id"]], "lighting": img["original_lighting"], "method": method, "level": level,
                "params": params, "metrics": metrics, "luma_stats": after, "histogram": histogram(luma(out)),
                "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
            })
    return kept, rejected


def pick_augmented(cands: list[dict]) -> list[dict]:
    """라벨별 목표 수만큼, 조명·단계가 고르게 되도록 고른다."""
    out = []
    for label, n in CAL_AUG.items():
        pool = sorted((c for c in cands if c["label"] == label), key=lambda c: (_stable(c["image_id"]), c["image_id"]))
        seen, taken = Counter(), 0
        while taken < n and pool:
            best = min(pool, key=lambda c: (seen[(c["lighting"], c["level"])], seen[c["parent_image_id"]],
                                            _stable(c["image_id"])))
            pool.remove(best)
            seen[(best["lighting"], best["level"])] += 1
            seen[best["parent_image_id"]] += 1
            out.append(best)
            taken += 1
    return out


# ---------- 실행 ----------


def build(audit: dict, photos: Path) -> tuple[list[dict], dict]:
    images = audit["images"]
    by_id = {i["image_id"]: i for i in images}
    gt, gt_source = {}, {}
    for img in images:
        gt[img["image_id"]], gt_source[img["image_id"]] = ground_truth(img)
    excluded = exclusions(images)
    usable = [i for i in images if i["image_id"] not in excluded]
    units = split_units(usable)
    cal_units = choose_calibration(usable, units, gt)
    cal_real = [i for i in usable if units[i["image_id"]] in cal_units]
    cands, rejected = augment_calibration(cal_real, photos, gt)
    picked = pick_augmented(cands)
    # 쓰지 않은 증강 후보 파일은 남기지 않는다
    picked_ids = {p["image_id"] for p in picked}
    for c in cands:
        if c["image_id"] not in picked_ids:
            (photos / c["output_path"]).unlink(missing_ok=True)

    rows = []

    def row(img: dict, split: str, **over) -> dict:
        r = {
            "image_path": img["source_path"], "photographer_id": "unknown", "session_id": units[img["image_id"]],
            "label": gt[img["image_id"]], "lighting": MANIFEST_LIGHTING[img["original_lighting"]],
            "condition": ";".join(img["condition_tags"]), "consent": "yes", "split": split,
            "image_id": img["image_id"], "file_path": img["source_path"], "contributor_id": img["contributor_id"],
            "capture_group_id": img["capture_group_id"], "original_lighting": img["original_lighting"],
            "original_label": img["label"], "condition_tags": ";".join(img["condition_tags"]), "source_type": "real",
            "parent_image_id": "", "sha256": img["sha256"], "duplicate_group_id": img.get("duplicate_group_id") or "",
            "split_unit": units[img["image_id"]], "label_source": gt_source[img["image_id"]],
            "review_required": "yes" if img["needs_review"] else "no", "review_reason": ";".join(img["review_flags"]),
            "consent_source": CONSENT_SOURCE,
        }
        r.update(over)
        return r

    for img in sorted(usable, key=lambda i: (units[i["image_id"]] not in cal_units, i["source_path"])):
        rows.append(row(img, "calibration" if units[img["image_id"]] in cal_units else "evaluation"))
    for p in picked:
        parent = by_id[p["parent_image_id"]]
        rows.append(row(parent, "calibration", image_path=p["output_path"], file_path=p["output_path"],
                        image_id=p["image_id"], source_type="augmented", parent_image_id=parent["image_id"],
                        sha256=p["sha256"], duplicate_group_id=parent.get("duplicate_group_id") or "",
                        condition=";".join(parent["condition_tags"] + [f"aug:{p['method']}_{p['level']}"]),
                        review_required="no", review_reason=""))

    split_of_unit = {units[r["image_id"]] if r["source_type"] == "real" else units[r["parent_image_id"]]: r["split"] for r in rows}
    inferred = defaultdict(set)
    for r in rows:
        if r["source_type"] == "real":
            inferred[r["capture_group_id"]].add(r["split"])

    def count(split, key):
        return dict(sorted(Counter(key(r) for r in rows if r["split"] == split).items()))

    tag_counts = {}
    for split in ("calibration", "evaluation"):
        c = Counter()
        for r in rows:
            if r["split"] == split and r["source_type"] == "real":
                for t in r["condition_tags"].split(";"):
                    if t:
                        c[f"{r['label']}/{t}"] += 1
        tag_counts[split] = dict(sorted(c.items()))
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_type": "first_pass",
        "rules": {
            "ground_truth": "폴더 라벨, standing_in_roi → seated, person_outside_roi → empty",
            "excluded": "파일 이름·Finder 태그 충돌, 같은 파일의 조명·라벨 폴더 충돌(모두 제외), 같은 파일 반복(한 장만 사용)",
            "unit": f"유사 묶음(pHash) + 파일 이름 촬영 시각 {TIME_LINK_SECONDS}초 이내 연속 + 증강본·원본",
            "inferred_capture_group": "추정값이라 분리 기준에 쓰지 않음 (교차 여부만 기록)",
            "calibration": {"real": CAL_REAL, "augmented": CAL_AUG},
            "augmentation": {"plan": {k: {"method": m, "levels": list(lv)} for k, (m, lv) in AUG_PLAN.items()},
                             "skip_dark_parent": f"p50 < {DARK_P50} 또는 dark_ratio ≥ {DARK_RATIO}",
                             "reject": f"잘림 경고, crushed_ratio > {MAX_CRUSH}, tone_curve highlight_retention < {MIN_HIGHLIGHT}",
                             "strong_level": "보정·평가에 쓰지 않음 (photo_augment.py 결과는 극한 테스트용)"},
            "evaluation": "보정에 쓰지 않은 사용 가능한 실제 사진 전부, 증강본 제외",
            "development": "보정 split의 실제 사진 (ROI·임계값 비교용). 평가 사진으로 설정을 고르지 않음",
            "consent": CONSENT_SOURCE,
            "dev_photos": "data/test_photos 5장은 포함하지 않음 (검수에서 유사 0건)",
        },
        "counts": {
            "originals": len(images),
            "usable_real": len(usable),
            "excluded": dict(Counter(excluded.values())),
            "calibration": count("calibration", lambda r: f"{r['source_type']}/{r['label']}"),
            "evaluation": count("evaluation", lambda r: r["label"]),
            "calibration_by_lighting": count("calibration", lambda r: f"{r['original_lighting']}/{r['label']}/{r['source_type']}"),
            "evaluation_by_lighting": count("evaluation", lambda r: f"{r['original_lighting']}/{r['label']}"),
            "label_source": dict(Counter(r["label_source"] for r in rows if r["source_type"] == "real")),
            "units": {"total": len(set(units.values())), "calibration": len(cal_units),
                      "evaluation": len({u for u, s in split_of_unit.items() if s == "evaluation"})},
            "tags": tag_counts,
        },
        "inferred_groups_across_splits": sorted(g for g, s in inferred.items() if len(s) > 1),
        "excluded": [{"image_id": k, "file_path": by_id[k]["source_path"], "reason": v} for k, v in sorted(excluded.items(), key=lambda kv: by_id[kv[0]]["source_path"])],
        "augmentation_kept": [{k: v for k, v in p.items() if k != "histogram"} for p in picked],
        "augmentation_rejected": rejected,
        "augmentation_unused": len(cands) - len(picked),
    }
    return rows, info


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS) + list(EXTRA_COLUMNS))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    split_path = args.photos / "dataset_split.json"
    previous = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else {}
    rows, info = build(audit, args.photos)
    # 이전 실행에서 보정용으로 만들었지만 이번에 쓰지 않는 증강 파일 정리 (photo_augment.py 결과는 건드리지 않음)
    records_path = args.photos / "augmentation_records.json"
    protected = set()
    if records_path.exists():
        protected = {r["output_path"] for r in json.loads(records_path.read_text(encoding="utf-8"))["records"] if r["output_path"]}
    now = {p["output_path"] for p in info["augmentation_kept"]}
    for old in previous.get("augmentation_kept", []):
        if old["output_path"] not in now and old["output_path"] not in protected:
            (args.photos / old["output_path"]).unlink(missing_ok=True)
    manifest = args.photos / "manifest.csv"
    write_manifest(manifest, rows)
    info["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    split_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info["counts"], ensure_ascii=False, indent=1))
    print("추정 회차가 양쪽 split에 걸친 것:", info["inferred_groups_across_splits"])
    print(f"저장: {manifest}, {args.photos / 'dataset_split.json'}")


if __name__ == "__main__":
    main()
