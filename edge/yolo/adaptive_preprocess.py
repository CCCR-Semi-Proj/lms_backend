"""추론용 조명 분석과 밝기 복원 전처리 (실험용, 운영 설정 아님).

데이터 증강(photo_augment.py)은 사진을 어둡게 만드는 처리이고, 이 모듈은 추론 전에 밝기를 되살리는 처리다. 둘을 섞지 않는다.

조명 분석은 사람 검출 결과를 쓰지 않는다(검출 실패 상황에서도 동작). 축소한 휘도(YCrCb Y)만 본다.
웹캠 자동 노출 때문에 실제로 어두운 곳도 밝게 찍힐 수 있으므로 Finder 태그(촬영자가 붙인 조건)와
픽셀 특징(실제로 찍힌 밝기)을 구분해서 기록한다.

전처리 후보 (모두 BGR uint8 → BGR uint8, Y 채널만 바꿔 색상은 유지):
- gamma           고정 감마 LUT (γ<1이면 밝아짐)
- adaptive_gamma  평균 휘도로 감마를 정함 γ = log(target)/log(mean), 범위 제한
- clahe           Y 채널 CLAHE
- shadow_lift     밝은 영역은 거의 그대로, 어두운 영역만 올리는 톤 커브
- none            원본 유지
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

ANALYSIS_WIDTH = 160  # 분석용 축소 너비 (브라우저와 같은 값)
BRIGHT_Y = 230
DARK_Y = 40
SEAT_ROI = (0.15, 0.1, 0.85, 1.0)


# ---------- 조명 분석 ----------


def small_luma(image: np.ndarray, width: int = ANALYSIS_WIDTH) -> np.ndarray:
    h, w = image.shape[:2]
    small = cv2.resize(image, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)


def lighting_features(image: np.ndarray, roi=SEAT_ROI) -> dict:
    y = small_luma(image)
    h, w = y.shape
    x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    mask = np.zeros_like(y, dtype=bool)
    mask[y1:y2, x1:x2] = True
    inside, outside = y[mask], y[~mask]
    # 가운데 1/3과 바깥 테두리, 위 1/3과 아래 1/3
    ch, cw = h // 3, w // 3
    center = y[ch:2 * ch, cw:2 * cw]
    border = np.concatenate([y[:ch].ravel(), y[2 * ch:].ravel(), y[ch:2 * ch, :cw].ravel(), y[ch:2 * ch, 2 * cw:].ravel()])
    # 국소 대비: 8x8 블록 표준편차의 중앙값
    bh, bw = h // 8 * 8, w // 8 * 8
    blocks = y[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).std(axis=(1, 3))
    hist = np.bincount(y.astype(np.uint8).ravel(), minlength=256) / y.size
    nz = hist[hist > 0]
    return {
        "mean": round(float(y.mean()), 2),
        "p5": float(np.percentile(y, 5)),
        "p50": float(np.percentile(y, 50)),
        "p95": float(np.percentile(y, 95)),
        "bright_ratio": round(float((y >= BRIGHT_Y).mean()), 4),
        "dark_ratio": round(float((y <= DARK_Y).mean()), 4),
        "roi_mean": round(float(inside.mean()), 2),
        "outside_mean": round(float(outside.mean()), 2),
        "outside_minus_roi": round(float(outside.mean() - inside.mean()), 2),
        "border_minus_center": round(float(border.mean() - center.mean()), 2),
        "top_minus_bottom": round(float(y[:ch].mean() - y[2 * ch:].mean()), 2),
        "center_p50": float(np.percentile(center, 50)),
        "local_contrast": round(float(np.median(blocks)), 2),
        "entropy": round(float(-(nz * np.log2(nz)).sum()), 3),
    }


@dataclass(frozen=True)
class LightingRule:
    """조명 분류 기준. 값은 보정 split(Q/D) 분포에서 정했다(runs/step5/lighting_qd.json).

    - Q/D의 dim 태그 사진은 p50 22~29, 나머지는 p50 90 이상이라 p50으로 나뉜다.
    - backlight 태그 사진은 밝은 픽셀(Y≥230) 비율이 대부분 0.2 이상이지만, 노출이 높은 bright 사진도 0.25~0.45가 있어
      픽셀만으로 '역광'과 '밝게 날아간 정상 조명'을 구분하지 못한다. 그래서 이 분류의 backlight는 '하이라이트가 많은 장면'이다.
    """

    dim_p50: float = 60.0
    backlight_bright_ratio: float = 0.15
    margin: float = 0.15                # 기준 근처(±15%)면 uncertain → 원본 유지


def classify(f: dict, rule: LightingRule = LightingRule()) -> tuple[str, str]:
    """(분류, 근거). 분류: dim | backlight | normal | uncertain."""
    def near(v, t):
        return abs(v - t) <= abs(t) * rule.margin

    if near(f["p50"], rule.dim_p50):
        return "uncertain", "p50가 dim 기준 근처"
    if f["p50"] < rule.dim_p50:
        return "dim", "p50 낮음"
    if near(f["bright_ratio"], rule.backlight_bright_ratio):
        return "uncertain", "밝은 픽셀 비율이 기준 근처"
    if f["bright_ratio"] >= rule.backlight_bright_ratio:
        return "backlight", "밝은 픽셀(Y≥230) 비율 높음"
    return "normal", "dim·하이라이트 조건 아님"


# ---------- 전처리 ----------


@dataclass(frozen=True)
class Preprocess:
    method: str = "none"          # none | gamma | adaptive_gamma | clahe | shadow_lift
    gamma: float = 1.0            # gamma
    target: float = 0.45          # adaptive_gamma 목표 평균 (0~1)
    gamma_min: float = 0.5
    gamma_max: float = 1.0        # 1이면 어둡게 만들지는 않음
    clip: float = 2.0             # clahe
    tile: int = 8
    lift: float = 0.35            # shadow_lift 세기
    knee: float = 0.6             # shadow_lift: 이 위 밝기는 거의 그대로

    @property
    def name(self) -> str:
        if self.method == "gamma":
            return f"gamma{self.gamma}"
        if self.method == "adaptive_gamma":
            return f"adaptive_gamma(t{self.target})"
        if self.method == "clahe":
            return f"clahe(c{self.clip},t{self.tile})"
        if self.method == "shadow_lift":
            return f"shadow_lift(l{self.lift},k{self.knee})"
        return "none"


def gamma_lut(gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.round(255.0 * x ** gamma), 0, 255).astype(np.uint8)


def shadow_lift_lut(lift: float, knee: float) -> np.ndarray:
    """y = x + lift·x·(1 - x/knee)² (x<knee), 그 위는 원래 값. 단조 증가, 0과 255 유지."""
    x = np.arange(256, dtype=np.float64) / 255.0
    add = np.where(x < knee, lift * x * (1 - x / knee) ** 2, 0.0)
    return np.clip(np.round(255.0 * (x + add)), 0, 255).astype(np.uint8)


def adaptive_gamma_value(mean_y: float, p: Preprocess) -> float:
    m = min(max(mean_y / 255.0, 1e-3), 0.999)
    g = math.log(p.target) / math.log(m)
    return round(min(max(g, p.gamma_min), p.gamma_max), 3)


def apply(image: np.ndarray, p: Preprocess, features: dict | None = None) -> tuple[np.ndarray, dict]:
    """(전처리된 BGR, 사용한 파라미터). Y 채널만 바꾼다."""
    if p.method == "none":
        return image, {"method": "none"}
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycc[..., 0]
    info = {"method": p.method}
    if p.method == "gamma":
        y2 = cv2.LUT(y, gamma_lut(p.gamma))
        info["gamma"] = p.gamma
    elif p.method == "adaptive_gamma":
        mean = features["mean"] if features else float(small_luma(image).mean())
        g = adaptive_gamma_value(mean, p)
        y2 = cv2.LUT(y, gamma_lut(g))
        info["gamma"] = g
    elif p.method == "clahe":
        y2 = cv2.createCLAHE(clipLimit=p.clip, tileGridSize=(p.tile, p.tile)).apply(y)
        info.update(clip=p.clip, tile=p.tile)
    elif p.method == "shadow_lift":
        y2 = cv2.LUT(y, shadow_lift_lut(p.lift, p.knee))
        info.update(lift=p.lift, knee=p.knee)
    else:
        raise ValueError(f"알 수 없는 전처리: {p.method}")
    ycc[..., 0] = y2
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), info


def quality(original: np.ndarray, processed: np.ndarray) -> dict:
    """전처리 부작용: 잘림 증가, 색상 변화, 어두운 영역 노이즈 증폭."""
    a = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    b = cv2.cvtColor(processed, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    dark = a[..., 0] <= 60
    def hf(y):  # 고주파 성분(노이즈 대리 지표): 원본 - 3x3 블러
        return np.abs(y - cv2.blur(y, (3, 3)))
    noise_gain = None
    if dark.any():
        na, nb = hf(a[..., 0])[dark].mean(), hf(b[..., 0])[dark].mean()
        noise_gain = round(float(nb / na), 3) if na > 0 else None
    return {
        "clip_high_added": round(float((b[..., 0] >= 254).mean() - (a[..., 0] >= 254).mean()), 4),
        "clip_low_added": round(float((b[..., 0] <= 1).mean() - (a[..., 0] <= 1).mean()), 4),
        "chroma_shift": round(float(np.abs(b[..., 1:] - a[..., 1:]).mean()), 3),
        "mean_y_change": round(float(b[..., 0].mean() - a[..., 0].mean()), 2),
        "dark_noise_gain": noise_gain,
    }


def adaptive(image: np.ndarray, policy: dict[str, Preprocess], rule: LightingRule = LightingRule()) -> tuple[np.ndarray, dict]:
    """조명을 분류하고 그 분류에 정해진 전처리를 적용한다. uncertain·오류는 원본."""
    try:
        f = lighting_features(image)
        label, why = classify(f, rule)
        p = policy.get(label, Preprocess())
        out, info = apply(image, p, f)
        return out, {"lighting": label, "why": why, **info}
    except Exception as exc:  # 분석·전처리 오류는 원본으로 되돌린다
        return image, {"lighting": "error", "why": type(exc).__name__, "method": "none"}


def describe_rule(rule: LightingRule) -> dict:
    return asdict(rule)
