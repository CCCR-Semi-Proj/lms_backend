"""대표 샘플만 OpenCV로 조명 증강하고 기록을 남긴다 (생성형 AI 미사용).

- 입력: photo_audit.py 결과(runs/photo_audit/audit.json)의 대표 샘플 목록. 전체 일괄 증강은 하지 않는다.
- bright: 원본 기준 이미지로만 쓰고 증강하지 않는다.
- low_light: output = 255 × brightness × (input / 255)^gamma 를 B·G·R 채널에 같은 LUT로 적용한다.
- backlight: 실제 역광 원본에만 적용한다. Y(휘도) 채널만 바꾸고 색차(Cr·Cb)는 유지한다.
    gamma_shadow   Y' = 255 × (Y/255)^g            (밝은 곳은 거의 유지, 어두운 곳을 더 어둡게)
    luma_contrast  Y' = pivot + k × (Y − pivot)    (pivot = 원본 Y 평균, 0~255로 자름)
    tone_curve     Y < knee: Y' = knee × (Y/knee)^g, Y ≥ knee: 그대로 (knee = 원본 Y P75, 밝은 배경 유지)
  새 광원·물체를 만들거나 특정 영역을 칠하지 않으며, 전체를 균일하게 어둡게 하는 방식은 역광 증강으로 보지 않는다.
- 해상도·구도 유지(크롭·반전·노이즈·블러 없음). 원본 JPEG을 한 번 디코딩해 처리하고 PNG(무손실)로 한 번만 저장한다.
- 같은 입력과 파라미터는 같은 결과(LUT 기반, 난수 없음).
- 원본 폴더(*_original)에는 쓰지 않는다. 결과는 test_photos/{low_light,backlight}_augmented/ 아래에 둔다.

결과 기록: test_photos/augmentation_records.json (사진과 함께 Git 제외)

사용법:
    uv run python photo_augment.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from photo_audit import DEFAULT_OUTPUT as DEFAULT_AUDIT
from photo_audit import DEFAULT_PHOTOS, histogram, luma, luma_stats

LEVELS = ("weak", "medium", "strong")
LOW_LIGHT = {"weak": {"brightness": 0.8, "gamma": 1.2},
             "medium": {"brightness": 0.6, "gamma": 1.5},
             "strong": {"brightness": 0.4, "gamma": 1.8}}
BACKLIGHT = {
    "gamma_shadow": {"weak": {"gamma": 1.3}, "medium": {"gamma": 1.6}, "strong": {"gamma": 2.0}},
    "luma_contrast": {"weak": {"gain": 1.15}, "medium": {"gain": 1.3}, "strong": {"gain": 1.5}},
    "tone_curve": {"weak": {"gamma": 1.4}, "medium": {"gamma": 1.8}, "strong": {"gamma": 2.2}},
}
CLIP_WARN = 0.02  # 0 또는 255로 잘린 픽셀이 원본보다 2%p 넘게 늘면 경고


# ---------- 변환 (테스트 대상) ----------


def _to_lut(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def low_light_lut(brightness: float, gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    return _to_lut(255.0 * brightness * np.power(x, gamma))


def gamma_shadow_lut(gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    return _to_lut(255.0 * np.power(x, gamma))


def luma_contrast_lut(gain: float, pivot: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float64)
    return _to_lut(pivot + gain * (x - pivot))


def tone_curve_lut(gamma: float, knee: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float64)
    knee = max(float(knee), 1.0)
    out = np.where(x < knee, knee * np.power(x / knee, gamma), x)
    return _to_lut(out)


def apply_bgr_lut(image: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return cv2.LUT(image, lut)


def apply_luma_lut(image: np.ndarray, lut: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.LUT(ycc[..., 0], lut)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def backlight_transform(image: np.ndarray, method: str, level: str) -> tuple[np.ndarray, dict]:
    """역광 증강 한 단계. 실제 적용 값(pivot·knee 포함)을 함께 돌려준다."""
    if method not in BACKLIGHT or level not in LEVELS:
        raise ValueError(f"알 수 없는 역광 방법·단계: {method}/{level}")
    params = dict(BACKLIGHT[method][level])
    y = luma(image)
    if method == "gamma_shadow":
        lut = gamma_shadow_lut(params["gamma"])
    elif method == "luma_contrast":
        params["pivot"] = round(float(y.mean()), 2)
        lut = luma_contrast_lut(params["gain"], params["pivot"])
    elif method == "tone_curve":
        params["knee"] = round(float(np.percentile(y, 75)), 2)
        lut = tone_curve_lut(params["gamma"], params["knee"])
    else:  # pragma: no cover - BACKLIGHT 키와 위 분기가 같다
        raise ValueError(f"알 수 없는 역광 방법: {method}")
    params["channel"] = "YCrCb Y"
    return apply_luma_lut(image, lut), params


def low_light_transform(image: np.ndarray, level: str) -> tuple[np.ndarray, dict]:
    params = dict(LOW_LIGHT[level])
    out = apply_bgr_lut(image, low_light_lut(params["brightness"], params["gamma"]))
    params["channel"] = "BGR 각 채널 동일 LUT"
    params["formula"] = "255*brightness*(x/255)^gamma"
    return out, params


def compare_metrics(original: np.ndarray, augmented: np.ndarray) -> dict:
    """원본 대비 변화. 영역은 원본 휘도로 정한다(사람 영역 검출 없음).
    - highlight: 원본 Y ≥ P90 (밝은 배경·광원 쪽) 평균의 유지율
    - shadow: 원본 Y ≤ P25 (어두운 쪽, 역광이면 전경일 가능성) 평균
    - tonal_contrast: highlight 평균 − shadow 평균 (전경·배경 대비의 대리 지표)
    - center/border: 가운데 50% 영역과 나머지 평균 차이
    - crushed: 원본 Y 11~60 픽셀 중 Y ≤ 5로 눌린 비율 (암부 디테일 손실)
    - shadow_levels: shadow 영역에서 서로 다른 Y 값의 수 (계조 수)"""
    y0 = luma(original).astype(np.int16)
    y1 = luma(augmented).astype(np.int16)
    hi = y0 >= np.percentile(y0, 90)
    lo = y0 <= np.percentile(y0, 25)
    h, w = y0.shape
    center = np.zeros_like(hi)
    center[h // 4 : h - h // 4, w // 4 : w - w // 4] = True
    mid = (y0 > 10) & (y0 <= 60)

    def part(y):
        return {"highlight_mean": round(float(y[hi].mean()), 2), "shadow_mean": round(float(y[lo].mean()), 2),
                "tonal_contrast": round(float(y[hi].mean() - y[lo].mean()), 2),
                "border_minus_center": round(float(y[~center].mean() - y[center].mean()), 2),
                "shadow_levels": int(np.unique(y[lo]).size)}

    before, after = part(y0), part(y1)
    return {
        "before": before, "after": after,
        "highlight_retention": round(after["highlight_mean"] / max(before["highlight_mean"], 1e-6), 4),
        "contrast_change": round(after["tonal_contrast"] - before["tonal_contrast"], 2),
        "crushed_ratio": round(float(((y1 <= 5) & mid).sum() / max(int(mid.sum()), 1)), 4),
    }


def clip_warning(before: dict, after: dict) -> list[str]:
    warn = []
    if after["clip_low_ratio"] - before["clip_low_ratio"] > CLIP_WARN:
        warn.append("shadow_clipping_increase")
    if after["clip_high_ratio"] - before["clip_high_ratio"] > CLIP_WARN:
        warn.append("highlight_clipping_increase")
    return warn


# ---------- 실행 ----------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(img: dict, **extra) -> dict:
    return {
        "image_id": img["image_id"],
        "parent_image_id": None,
        "source_path": img["source_path"],
        "contributor_id": img["contributor_id"],
        "capture_group_id": img["capture_group_id"],
        "capture_group_source": img["capture_group_source"],
        "original_lighting": img["original_lighting"],
        "reviewed_lighting": img.get("reviewed_lighting"),
        "target_lighting": img["original_lighting"],
        "label": img["label"],
        "source_type": "real",
        "augmentation_method": None,
        "augmentation_params": None,
        "output_path": None,
        "sha256": img["sha256"],
        **extra,
    }


def augment(audit: dict, photos: Path) -> dict:
    images = {r["image_id"]: r for r in audit["images"]}
    records, skipped = [], []
    for cell, ids in audit["selection"]["samples"].items():
        lighting, label = cell.split("/")
        if not ids:
            skipped.append({"cell": cell, "reason": "대표 샘플(원본) 없음"})
            continue
        for image_id in ids:
            img = images[image_id]
            src = photos / img["source_path"]
            if _sha(src) != img["sha256"]:
                raise SystemExit(f"원본이 검수 이후 바뀌었습니다: {img['source_path']} (photo_audit.py 다시 실행)")
            image = cv2.imdecode(np.frombuffer(src.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            before = luma_stats(luma(image))
            records.append(_record(img, luma_stats=before, histogram=img["histogram"]))
            if lighting == "bright":
                continue
            if lighting == "low_light":
                jobs = [("brightness_gamma", level, *low_light_transform(image, level)) for level in LEVELS]
            else:
                jobs = [(method, level, *backlight_transform(image, method, level))
                        for method in BACKLIGHT for level in LEVELS]
            for method, level, out, params in jobs:
                assert out.shape == image.shape
                rel = Path(f"{lighting}_augmented") / label / f"{image_id}__{method}_{level}.png"
                dst = photos / rel
                if "_original" in dst.parent.parent.name:
                    raise SystemExit("원본 폴더에는 쓰지 않습니다")
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(dst), out, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                    raise SystemExit(f"저장 실패: {rel}")
                y = luma(out)
                after = luma_stats(y)
                records.append(_record(
                    img,
                    image_id=f"{image_id}__{method}_{level}",
                    parent_image_id=image_id,
                    target_lighting=lighting,
                    source_type="augmented",
                    augmentation_method=method,
                    augmentation_level=level,
                    augmentation_params=params,
                    output_path=rel.as_posix(),
                    sha256=_sha(dst),
                    luma_stats=after,
                    histogram=histogram(y),
                    metrics=compare_metrics(image, out),
                    warnings=clip_warning(before, after),
                ))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "opencv": cv2.__version__,
        "output_format": "PNG (무손실, 압축 수준 3)",
        "levels": {"low_light": LOW_LIGHT, "backlight": BACKLIGHT},
        "leakage_rule": "parent_image_id·capture_group_id가 같은 원본·파생·유사 사진은 calibration/evaluation 한쪽에만 둔다.",
        "usage_rule": "증강 데이터는 INT8 보정용 또는 별도 강건성 평가용. 정식 성능 평가는 실제 촬영 원본으로 구성한다.",
        "skipped": skipped,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    if not args.audit.exists():
        raise SystemExit(f"{args.audit} 없음. photo_audit.py 먼저 실행")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    result = augment(audit, args.photos)
    out = args.photos / "augmentation_records.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    aug = [r for r in result["records"] if r["source_type"] == "augmented"]
    print(f"원본 샘플 {len(result['records']) - len(aug)}장, 증강 {len(aug)}장, 건너뜀 {len(result['skipped'])}칸")
    for r in aug:
        s = r["luma_stats"]
        print(f"  {r['output_path']:70s} mean {s['mean']:6.1f} p50 {s['p50']:6.1f} dark {s['dark_ratio']:.3f} {r['warnings']}")
    print(f"기록: {out}")


if __name__ == "__main__":
    main()
