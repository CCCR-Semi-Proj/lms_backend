"""STEP 5 실험 코드 확인. 모든 영상·박스는 가상 데이터."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from adaptive_preprocess import (LightingRule, Preprocess, adaptive, apply, classify, gamma_lut, lighting_features,
                                 quality, shadow_lift_lut)
from seat_calibration import CalibrationConfig, calibrate, decide, update_drift

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "js" / "step5.mjs"


def scene(w, h, base, bright_patch=0, seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(base, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    if bright_patch:
        img[: h // 3, :] = 250
    return img


def test_lighting_classes():
    assert classify(lighting_features(scene(320, 240, 25)))[0] == "dim"
    assert classify(lighting_features(scene(320, 240, 120)))[0] == "normal"
    assert classify(lighting_features(scene(320, 240, 120, bright_patch=1)))[0] == "backlight"
    # 기준 근처는 uncertain → adaptive가 원본 유지
    f = lighting_features(scene(320, 240, 58))
    assert classify(f)[0] == "uncertain"
    img = scene(320, 240, 58)
    out, info = adaptive(img, {"dim": Preprocess("clahe")})
    assert info["lighting"] == "uncertain" and info["method"] == "none" and out is img


def test_adaptive_falls_back_on_error():
    out, info = adaptive(np.zeros((0, 0, 3), np.uint8), {"dim": Preprocess("clahe")})
    assert info["lighting"] == "error" and info["method"] == "none"


def test_luts_monotonic_and_keep_ends():
    for lut in (gamma_lut(0.7), shadow_lift_lut(0.35, 0.6)):
        assert np.all(np.diff(lut.astype(int)) >= 0) and lut[0] == 0 and lut[255] == 255
    assert shadow_lift_lut(0.35, 0.6)[200] == 200  # knee 위는 그대로


def test_preprocess_keeps_chroma_and_brightens_dark():
    img = scene(320, 240, 30)
    for p in (Preprocess("clahe"), Preprocess("adaptive_gamma"), Preprocess("shadow_lift"), Preprocess("gamma", gamma=0.8)):
        out, _ = apply(img, p)
        q = quality(img, out)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert q["mean_y_change"] > 0 and q["chroma_shift"] < 2.0, (p, q)


def frames(areas, w=640, h=480, extra=None):
    out = []
    for i, a in enumerate(areas):
        bw = bh = (a * w * h) ** 0.5
        cx, cy = 320 + (i % 2), 300
        boxes = [{"box": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], "score": 0.9}]
        if extra:
            boxes.append(extra)
        out.append({"size": [w, h], "boxes": boxes, "lighting": {"p50": 100}})
    return out


def test_calibration_ok_and_failures():
    cfg = CalibrationConfig()
    c = calibrate(frames([0.3, 0.31, 0.29, 0.3, 0.3]), cfg)
    assert c.status == "ok" and abs(c.area - 0.3) < 0.01 and c.user_roi is not None
    assert calibrate(frames([0.3, 0.3]), cfg).status == "failed"  # 프레임 부족
    assert calibrate(frames([0.1, 0.5, 0.2, 0.6, 0.3]), cfg).reason.startswith("박스 위치")  # 변동 큼
    other = {"box": [0, 0, 300, 400], "score": 0.9}
    assert calibrate(frames([0.3] * 5, extra=other), cfg).reason == "여러 사람이 검출됨"
    small = {"box": [0, 0, 20, 20], "score": 0.9}  # 작은 오검출은 다른 사람으로 세지 않음
    assert calibrate(frames([0.3] * 5, extra=small), cfg).status == "ok"
    dark = [dict(f, lighting={"p50": 5}) for f in frames([0.3] * 5)]
    assert calibrate(dark, cfg).reason == "영상이 너무 어두움"
    mixed = frames([0.3] * 4) + [dict(frames([0.3])[0], size=[1280, 720])]
    assert calibrate(mixed, cfg).reason == "보정 중 해상도가 바뀜"


def test_calibrated_decision_relative_area_and_resolution():
    cfg = CalibrationConfig(area_ratio=0.5)
    c = calibrate(frames([0.3] * 5), cfg)
    big = frames([0.3])[0]["boxes"]
    small = frames([0.1])[0]["boxes"]
    assert decide(big, 640, 480, c, cfg)["state"] == "present"
    assert decide(small, 640, 480, c, cfg)["boxes"][0]["why"] == ["relative_area"]
    assert decide(big, 1280, 720, c, cfg)["state"] == "unknown"
    failed = calibrate(frames([0.3]), cfg)
    assert decide(big, 640, 480, failed, cfg)["state"] == "unknown"
    drift = [update_drift(c, frames([0.05])[0]["boxes"], 640, 480, cfg) for _ in range(cfg.drift_frames)]
    assert drift[-1] and not drift[0]


@pytest.mark.skipif(NODE is None, reason="node가 없어 JS 비교를 건너뜁니다.")
def test_js_matches_python():
    rng = random.Random(0)
    imgs = []
    for i, (w, h, base, patch) in enumerate([(320, 240, 25, 0), (320, 240, 120, 1), (300, 200, 90, 0), (640, 480, 160, 1)]):
        bgr = scene(w, h, base, patch, seed=i)
        rgb = bgr[..., ::-1]
        rgba = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=2)
        y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[..., 0]
        imgs.append({"w": w, "h": h, "rgba": rgba.ravel().tolist(), "y": y.ravel().tolist(), "_bgr": bgr, "_y": y})
    cal = []
    for k in range(40):
        areas = [rng.uniform(0.2, 0.6)] * 2 + [rng.uniform(0.1, 0.7) for _ in range(rng.randint(1, 6))]
        extra = {"box": [0, 0, rng.uniform(10, 400), rng.uniform(10, 400)], "score": rng.choice([0.2, 0.9])} if k % 3 == 0 else None
        fr = frames(areas, extra=extra)
        tests = [{"size": [640, 480], "boxes": frames([rng.uniform(0.02, 0.7)])[0]["boxes"]} for _ in range(5)]
        cal.append({"frames": fr, "tests": tests, "area_ratio": rng.choice([0.4, 0.5, 0.65])})
    payload = {"images": [{k: v for k, v in c.items() if not k.startswith("_")} for c in imgs], "calibration": cal}
    js = json.loads(subprocess.run([NODE, str(SCRIPT)], input=json.dumps(payload), capture_output=True, text=True,
                                   check=True).stdout)
    for c, got in zip(imgs, js["images"], strict=True):
        f = lighting_features(c["_bgr"])
        # 정수배 축소(640→160 등)는 cv2.INTER_AREA와 같은 계산, 정수배가 아니면 근사라 허용 오차를 넓힌다
        tol = 1.0 if c["w"] % 160 == 0 else 3.0
        for k in ("p50", "mean", "p95"):
            assert abs(got["features"][k] - f[k]) <= tol, (k, got["features"][k], f[k])
        assert abs(got["features"]["bright_ratio"] - f["bright_ratio"]) <= 0.01
        assert got["class"] == classify(f, LightingRule())[0]
        want_y = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(c["_y"])
        diff = np.abs(np.array(got["clahe_y"], np.int16).reshape(want_y.shape) - want_y.astype(np.int16))
        assert diff.max() <= 1, diff.max()
        want = apply(c["_bgr"], Preprocess("clahe"))[0][..., ::-1]
        got_rgb = np.array(got["clahe_rgba"], np.int16).reshape(c["h"], c["w"], 4)[..., :3]
        d = np.abs(got_rgb - want.astype(np.int16))
        assert d.max() <= 3 and d.mean() < 0.8, (d.max(), d.mean())
    for c, got in zip(cal, js["calib"], strict=True):
        cfg = CalibrationConfig(area_ratio=c["area_ratio"])
        want = calibrate(c["frames"], cfg)
        assert got["calib"]["status"] == want.status and got["calib"]["reason"] == want.reason
        if want.status == "ok":
            assert got["calib"]["user_roi"] == pytest.approx(list(want.user_roi), abs=1e-4)
        assert got["decisions"] == [decide(t["boxes"], 640, 480, want, cfg)["state"] for t in c["tests"]]
