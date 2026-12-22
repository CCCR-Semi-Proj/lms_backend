import hashlib
import json
import os
import unicodedata
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

import photo_audit as pa
import photo_augment as aug
import serve_photo_review as srv


def _scene(seed: int, *, level: int = 128, dark_center: bool = False, w: int = 96, h: int = 64) -> np.ndarray:
    """가상 장면: 결정적 무늬 + 밝기. 사람 사진은 쓰지 않는다."""
    rng = np.random.default_rng(seed)
    base = rng.integers(-40, 40, size=(h // 8, w // 8, 3)).astype(np.int16)
    img = np.clip(cv2.resize(base, (w, h), interpolation=cv2.INTER_NEAREST) + level, 0, 255).astype(np.uint8)
    if dark_center:
        img[h // 4 : h - h // 4, w // 4 : w - w // 4] //= 4
    return img


def _write(path: Path, img: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def photos(tmp_path):
    root = tmp_path / "test_photos"
    _write(root / "bright_original/present/1.png", _scene(1, level=150))
    _write(root / "bright_original/present/2.png", _scene(2, level=140))
    _write(root / "bright_original/absent/1.png", _scene(3, level=150))
    _write(root / "bright_original/absent/2.png", _scene(4, level=145))
    _write(root / "low_light_original/present/1.png", _scene(5, level=170))  # 자동 노출로 밝게 저장된 경우
    _write(root / "low_light_original/present/2.png", _scene(6, level=40))
    _write(root / "low_light_original/absent/1.png", _scene(7, level=50))
    _write(root / "low_light_original/absent/2.png", _scene(8, level=45))
    _write(root / "backlight_original/present/1.png", _scene(9, level=200, dark_center=True))
    _write(root / "backlight_original/present/2.png", _scene(10, level=200))  # 중앙이 어둡지 않음
    _write(root / "backlight_original/absent/1.png", _scene(11, level=210, dark_center=True))
    _write(root / "backlight_original/absent/2.png", _scene(12, level=190, dark_center=True))
    # 같은 파일 복사본, 같은 픽셀(다른 압축), 손상 파일
    (root / "backlight_original/absent/copy.png").write_bytes((root / "backlight_original/absent/1.png").read_bytes())
    cv2.imwrite(str(root / "bright_original/absent/same_pixels.png"), _scene(3, level=150), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    (root / "bright_original/present/broken.jpg").write_bytes(b"not an image")
    return root


def _hashes(root: Path) -> dict:
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file() and "_original" in str(p)}


# ---------- 통계 ----------


def test_luma_stats_on_known_values():
    y = np.array([[0, 50, 100, 255]], dtype=np.uint8)
    s = pa.luma_stats(y)
    assert s["mean"] == pytest.approx(101.25)
    assert s["dark_ratio"] == 0.5  # 0, 50
    assert s["bright_ratio"] == 0.25
    assert s["clip_low_ratio"] == 0.25 and s["clip_high_ratio"] == 0.25
    assert s["p50"] == pytest.approx(75.0)  # numpy 선형 보간


def test_luma_uses_opencv_ycrcb_y():
    img = np.zeros((2, 2, 3), np.uint8)
    img[..., 2] = 255  # 빨강
    assert int(pa.luma(img)[0, 0]) == int(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[0, 0, 0])


def test_region_stats_detects_darker_center():
    y = np.full((40, 40), 200, np.uint8)
    y[10:30, 10:30] = 50
    r = pa.region_stats(y)
    assert r["center_mean"] == 50 and r["border_mean"] == 200
    assert r["border_minus_center"] == 150
    assert len(r["grid3x3_mean"]) == 3 and len(r["grid3x3_mean"][0]) == 3


def test_histogram_counts_every_pixel():
    y = np.array([[0, 0, 255]], np.uint8)
    h = pa.histogram(y)
    assert len(h) == 256 and h[0] == 2 and h[255] == 1 and sum(h) == 3


def test_phash_same_image_zero_and_different_far():
    a, b = _scene(1), _scene(2)
    assert pa.hamming(pa.phash(a), pa.phash(a.copy())) == 0
    assert pa.hamming(pa.phash(a), pa.phash(b)) > pa.PHASH_CANDIDATE
    # 밝기만 조금 바뀐 같은 장면은 가깝다
    assert pa.hamming(pa.phash(a), pa.phash(cv2.add(a, 10))) <= pa.PHASH_CANDIDATE


def test_filename_family_and_time_accept_macos_nfd_names(tmp_path):
    name = unicodedata.normalize("NFD", "사진 2026. 12. 21. 10.20 #2")
    assert pa.filename_family(name) == "photo_booth"
    assert pa.filename_family(unicodedata.normalize("NFD", "어두운 환경 03")) == "named_korean"
    assert pa.filename_family("7") == "numbered"
    p = tmp_path / f"{name}.jpg"
    p.write_bytes(b"x")
    t, source = pa.capture_time(p)
    assert (t, source) == (datetime(2026, 12, 21, 10, 20), "filename")


@pytest.mark.parametrize(
    "lighting,stats,regions,bright_p50,expected",
    [
        ("low_light", {"p50": 170, "dark_ratio": 0.05, "clip_high_ratio": 0}, {"border_minus_center": 0}, None, ["low_light_but_bright_image"]),
        ("low_light", {"p50": 125, "dark_ratio": 0.2, "clip_high_ratio": 0}, {"border_minus_center": 0}, 118, ["low_light_not_darker_than_bright_set"]),
        ("low_light", {"p50": 40, "dark_ratio": 0.5, "clip_high_ratio": 0}, {"border_minus_center": 0}, 118, []),
        ("bright", {"p50": 60, "dark_ratio": 0.1, "clip_high_ratio": 0}, {"border_minus_center": 0}, None, ["bright_but_dark_image"]),
        ("bright", {"p50": 130, "dark_ratio": 0.1, "clip_high_ratio": 0}, {"border_minus_center": 0}, None, []),
        ("backlight", {"p50": 150, "dark_ratio": 0.1, "clip_high_ratio": 0}, {"border_minus_center": 3}, None, ["backlight_but_center_not_darker"]),
        ("backlight", {"p50": 150, "dark_ratio": 0.1, "clip_high_ratio": 0.2}, {"border_minus_center": 60}, None, ["highlight_clipping"]),
    ],
)
def test_review_flags_only_mark_never_relabel(lighting, stats, regions, bright_p50, expected):
    assert pa.review_flags(lighting, stats, regions, bright_p50=bright_p50) == expected


# ---------- 전체 검수 ----------


def test_audit_counts_duplicates_damage_and_keeps_originals(photos):
    before = _hashes(photos)
    result = pa.audit(photos, reference=None)
    assert _hashes(photos) == before  # 원본 수정 없음

    c = result["counts"]
    assert c["total"] == 15 and c["decodable"] == 14
    assert c["by_condition"]["bright/present"] == 3 and c["by_condition"]["backlight/absent"] == 3
    broken = next(r for r in result["images"] if r["source_path"].endswith("broken.jpg"))
    assert broken["decodable"] is False and broken["needs_review"] is True

    d = result["duplicates"]
    assert len(d["sha256_groups"]) == 1 and len(d["sha256_groups"][0]) == 2
    pixel_paths = {next(r["source_path"] for r in result["images"] if r["image_id"] == i) for g in d["pixel_groups"] for i in g}
    assert "bright_original/absent/same_pixels.png" in pixel_paths
    assert all(r["contributor_id"] == "unknown" for r in result["images"])
    assert all(r["reviewed_lighting"] is None for r in result["images"])  # 자동으로 채우지 않음
    # 기존 분류는 그대로
    for r in result["images"]:
        assert r["source_path"].startswith(f"{r['original_lighting']}_original/{r['label']}/")

    flags = {r["source_path"]: r["review_flags"] for r in result["images"]}
    assert "low_light_not_darker_than_bright_set" in flags["low_light_original/present/1.png"]
    assert "backlight_but_center_not_darker" in flags["backlight_original/present/2.png"]
    assert "backlight_but_center_not_darker" not in flags["backlight_original/present/1.png"]


def test_audit_selects_two_per_cell_reproducibly(photos):
    a = pa.audit(photos, reference=None)["selection"]
    b = pa.audit(photos, reference=None)["selection"]
    assert a == b
    for cell, ids in a["samples"].items():
        assert len(ids) == 2 and len(set(ids)) == 2, cell
        assert a["reasons"][cell]


def test_contributors_csv_overrides_inferred_group(photos, tmp_path):
    csv_path = tmp_path / "contributors.csv"
    csv_path.write_text("path_glob,contributor_id,capture_group_id\nbright_original/*,p1,p1-s1\n*,p2,\n", encoding="utf-8")
    result = pa.audit(photos, contributors=csv_path, reference=None)
    for r in result["images"]:
        if r["source_path"].startswith("bright_original/"):
            assert (r["contributor_id"], r["capture_group_id"], r["capture_group_source"]) == ("p1", "p1-s1", "contributors_csv")
        else:
            assert r["contributor_id"] == "p2" and r["capture_group_source"] == "inferred"


def test_dev_reference_match_is_flagged(photos, tmp_path):
    ref = tmp_path / "ref"
    _write(ref / "seated.png", _scene(5, level=170))
    result = pa.audit(photos, reference=ref)
    hits = result["duplicates"]["dev_reference_matches"]
    assert any(h["reference"] == "seated.png" for h in hits)
    hit = next(r for r in result["images"] if r["source_path"] == "low_light_original/present/1.png")
    assert "similar_to_dev_reference" in hit["review_flags"]


def test_infer_groups_split_on_time_gap():
    recs = [pa.ImageRecord(image_id=f"i{n}", source_path=f"x/{n}", original_lighting="bright", label="present",
                           file_bytes=1, sha256="0", decodable=True, width=10, height=10, filename_family="numbered")
            for n in range(3)]
    times = {"i0": datetime(2026, 1, 1, 10, 0), "i1": datetime(2026, 1, 1, 10, 15), "i2": datetime(2026, 1, 1, 11, 0)}
    pa.infer_groups(recs, times)
    assert recs[0].capture_group_id == recs[1].capture_group_id != recs[2].capture_group_id


# ---------- 증강 ----------


def test_low_light_lut_follows_formula():
    lut = aug.low_light_lut(0.6, 1.5)
    for x in (0, 64, 128, 255):
        assert int(lut[x]) == int(np.clip(np.rint(255 * 0.6 * (x / 255) ** 1.5), 0, 255))
    assert lut[255] == 153 and np.all(np.diff(lut.astype(int)) >= 0)


def test_backlight_luts_keep_highlights_and_darken_shadows():
    g = aug.gamma_shadow_lut(1.6)
    assert g[0] == 0 and g[255] == 255 and g[60] < 60
    t = aug.tone_curve_lut(1.8, knee=180)
    assert np.array_equal(t[180:], np.arange(180, 256))  # knee 이상 그대로
    assert t[90] < 90 and t[0] == 0 and np.all(np.diff(t.astype(int)) >= 0)
    c = aug.luma_contrast_lut(1.3, pivot=120)
    assert c[120] == 120 and c[60] < 60 and c[200] > 200


def test_transforms_keep_shape_and_are_deterministic():
    img = _scene(3, level=180, dark_center=True)
    for level in aug.LEVELS:
        a, pa_ = aug.low_light_transform(img, level)
        b, _ = aug.low_light_transform(img, level)
        assert a.shape == img.shape and np.array_equal(a, b)
        assert pa_["brightness"] == aug.LOW_LIGHT[level]["brightness"]
        for method in aug.BACKLIGHT:
            x, params = aug.backlight_transform(img, method, level)
            y, _ = aug.backlight_transform(img, method, level)
            assert x.shape == img.shape and np.array_equal(x, y)
            assert params["channel"] == "YCrCb Y"
    _, p = aug.backlight_transform(img, "tone_curve", "medium")
    assert "knee" in p
    _, p = aug.backlight_transform(img, "luma_contrast", "medium")
    assert "pivot" in p
    with pytest.raises(ValueError):
        aug.backlight_transform(img, "paint_black", "weak")


def test_stronger_levels_are_darker():
    img = _scene(4, level=170)
    means = [pa.luma(aug.low_light_transform(img, lv)[0]).mean() for lv in aug.LEVELS]
    assert means[0] > means[1] > means[2]


def test_augment_writes_only_selected_samples_outside_originals(photos):
    before = _hashes(photos)
    audit = pa.audit(photos, reference=None)
    result = aug.augment(audit, photos)
    assert _hashes(photos) == before

    real = [r for r in result["records"] if r["source_type"] == "real"]
    derived = [r for r in result["records"] if r["source_type"] == "augmented"]
    assert len(real) == 6 * 2
    # bright는 증강 없음, low_light 2칸 × 2장 × 3단계, backlight 2칸 × 2장 × 3방법 × 3단계
    assert len(derived) == 2 * 2 * 3 + 2 * 2 * 3 * 3
    fields = {"image_id", "parent_image_id", "source_path", "contributor_id", "capture_group_id", "original_lighting",
              "reviewed_lighting", "target_lighting", "label", "source_type", "augmentation_method",
              "augmentation_params", "output_path", "sha256"}
    parents = {r["image_id"]: r for r in real}
    for r in derived:
        assert fields <= set(r)
        assert r["output_path"].split("/")[0] in ("low_light_augmented", "backlight_augmented")
        out = photos / r["output_path"]
        assert out.suffix == ".png" and hashlib.sha256(out.read_bytes()).hexdigest() == r["sha256"]
        parent = parents[r["parent_image_id"]]
        assert r["capture_group_id"] == parent["capture_group_id"] and r["label"] == parent["label"]
        src = cv2.imread(str(photos / parent["source_path"]))
        assert cv2.imread(str(out)).shape == src.shape
    assert not any(r["target_lighting"] == "bright" for r in derived)

    # 같은 입력이면 같은 결과
    again = aug.augment(audit, photos)
    assert [r["sha256"] for r in again["records"]] == [r["sha256"] for r in result["records"]]


def test_augment_refuses_changed_original(photos):
    audit = pa.audit(photos, reference=None)
    first = audit["selection"]["samples"]["low_light/present"][0]
    path = photos / next(r["source_path"] for r in audit["images"] if r["image_id"] == first)
    data = path.read_bytes()
    try:
        _write(path, _scene(99))
        with pytest.raises(SystemExit):
            aug.augment(audit, photos)
    finally:
        path.write_bytes(data)


# ---------- 로컬 비교 페이지 서버 ----------


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/photo_review/", ("page", "index.html")),
        ("/photo_review/app.js", ("page", "app.js")),
        ("/api/audit.json", ("json", "audit")),
        ("/api/augmentation.json", ("json", "records")),
        ("/img/original/img_0123456789ab", ("original", "img_0123456789ab")),
        ("/img/augmented/img_0123456789ab__brightness_gamma_weak", ("augmented", "img_0123456789ab__brightness_gamma_weak")),
        ("/photo_review/../serve_photo_review.py", None),
        ("/photo_review/%2e%2e/photo_audit.py", None),
        ("/test_photos/augmentation_records.json", None),
        ("/runs/photo_audit/audit.json", None),
        ("/img/original/../../x", None),
        ("/img/original/bright_original", None),
        ("/browser/index.html", None),
    ],
)
def test_review_server_routes_only_known_paths(path, expected):
    assert srv.route(path) == expected


def test_review_server_serves_only_registered_images(photos, tmp_path):
    audit = pa.audit(photos, reference=None)
    records = aug.augment(audit, photos)
    a, r = tmp_path / "audit.json", tmp_path / "records.json"
    a.write_text(json.dumps(audit), encoding="utf-8")
    r.write_text(json.dumps(records), encoding="utf-8")
    first = audit["images"][0]
    assert srv.image_file("original", first["image_id"], photos, a, r) == (photos / first["source_path"]).resolve()
    derived = next(x for x in records["records"] if x["source_type"] == "augmented")
    assert srv.image_file("augmented", derived["image_id"], photos, a, r) == (photos / derived["output_path"]).resolve()
    assert srv.image_file("augmented", first["image_id"], photos, a, r) is None  # 원본 ID로 증강 경로 요청 불가
    assert srv.image_file("original", "img_000000000000", photos, a, r) is None
    # 기록이 사진 폴더 밖을 가리키면 거부
    bad = dict(audit, images=[dict(first, source_path="../" + a.name)])
    a.write_text(json.dumps(bad), encoding="utf-8")
    assert srv.image_file("original", first["image_id"], photos, a, r) is None


# ---------- 태그·매니페스트·역광 비교 지표 ----------

import plistlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from dataset import COLUMNS, read_manifest  # noqa: E402


def _set_tags(path: Path, tags: list[str]) -> None:
    raw = plistlib.dumps(tags, fmt=plistlib.FMT_BINARY).hex()
    subprocess.run(["xattr", "-wx", pa.FINDER_TAG_ATTR, raw, str(path)], check=True)


def test_parse_finder_tags_strips_color_and_keeps_order():
    raw = plistlib.dumps(["clothes\n6", "bag", unicodedata.normalize("NFD", "가방\n2"), "bag"], fmt=plistlib.FMT_BINARY)
    assert pa.parse_finder_tags(raw) == ["clothes", "bag", "가방"]
    with pytest.raises(Exception):
        pa.parse_finder_tags(plistlib.dumps({"a": 1}, fmt=plistlib.FMT_BINARY))


@pytest.mark.skipif(sys.platform != "darwin", reason="Finder 태그는 macOS 전용")
def test_read_finder_tags_from_xattr(tmp_path):
    p = _write(tmp_path / "a.png", _scene(1))
    assert pa.read_finder_tags(p) == ([], "none")
    _set_tags(p, ["doll", "clothes"])
    assert pa.read_finder_tags(p) == (["doll", "clothes"], "ok")
    subprocess.run(["xattr", "-wx", pa.FINDER_TAG_ATTR, "00ff", str(p)], check=True)
    assert pa.read_finder_tags(p) == ([], "error")


def test_filename_conditions_only_from_explicit_words():
    nfd = lambda t: unicodedata.normalize("NFD", t)  # noqa: E731
    assert pa.filename_conditions(nfd("옆모습 및 몸 기울임 04")) == (["side_view"], None)
    assert pa.filename_conditions(nfd("역광 환경 의자 위 물건 01")) == (["object_on_seat"], "backlight")
    assert pa.filename_conditions(nfd("밝은 환경 빈 좌석 06")) == (["empty_seat"], "bright")
    assert pa.filename_conditions(nfd("좌석 밖에 사람 있음 05")) == (["person_outside_roi"], None)
    assert pa.filename_conditions("WIN_20261220_17_03_28_Pro (2)") == ([], None)
    assert pa.filename_conditions("37") == ([], None)


def test_windows_camera_name_gives_capture_time(tmp_path):
    p = tmp_path / "WIN_20261220_17_03_28_Pro (2).jpg"
    p.write_bytes(b"x")
    assert pa.filename_family(p.stem) == "windows_camera"
    assert pa.capture_time(p) == (datetime(2026, 12, 20, 17, 3, 28), "filename")


@pytest.mark.parametrize(
    "label,lighting,finder,status,name_tags,name_light,expected",
    [
        ("absent", "bright", ["standing_in_roi"], "ok", [], None, ["absent_but_standing_in_roi"]),
        ("present", "bright", ["empty_seat"], "ok", [], None, ["present_with_absent_tag"]),
        ("absent", "bright", ["head_down"], "ok", [], None, ["absent_with_present_tag"]),
        ("absent", "bright", ["standing_in_roi"], "ok", ["person_outside_roi"], None,
         ["absent_but_standing_in_roi", "filename_finder_tag_mismatch"]),
        ("absent", "backlight", ["clothes"], "ok", ["object_on_seat"], "backlight", []),  # 같은 의미
        ("present", "bright", ["lean_right"], "ok", ["side_view"], None, []),
        ("present", "low_light", ["normal"], "ok", [], "bright", ["filename_lighting_mismatch"]),
        ("present", "bright", [], "none", [], None, ["finder_tag_none"]),
        ("present", "bright", ["mystery"], "ok", [], None, ["unknown_finder_tag"]),
        ("absent", "bright", ["clothes", "bag"], "ok", [], None, []),
    ],
)
def test_tag_flags(label, lighting, finder, status, name_tags, name_light, expected):
    assert pa.tag_flags(label, lighting, finder, status, name_tags, name_light) == expected


def test_duplicate_groups_union_links():
    recs = [pa.ImageRecord(image_id=f"i{n}", source_path=f"x/{n}", original_lighting="bright", label="present",
                           file_bytes=1, sha256=str(n), decodable=True) for n in range(5)]
    groups = pa.assign_duplicate_groups(recs, [["i0", "i1"], ["i1", "i2"], ["i3", "i4"]])
    assert groups == {"dup_g001": ["i0", "i1", "i2"], "dup_g002": ["i3", "i4"]}
    assert recs[2].duplicate_group_id == "dup_g001"


@pytest.mark.skipif(sys.platform != "darwin", reason="Finder 태그는 macOS 전용")
def test_audit_reads_tags_and_writes_compatible_manifest(photos, tmp_path):
    _set_tags(photos / "bright_original/absent/1.png", ["standing_in_roi"])
    _set_tags(photos / "bright_original/present/1.png", ["normal", "head_down"])
    before = _hashes(photos)
    result = pa.audit(photos, reference=None)
    assert _hashes(photos) == before
    img = {r["source_path"]: r for r in result["images"]}
    assert img["bright_original/present/1.png"]["condition_tags"] == ["normal", "head_down"]
    assert "absent_but_standing_in_roi" in img["bright_original/absent/1.png"]["review_flags"]
    assert img["bright_original/present/2.png"]["finder_tag_status"] == "none"
    assert result["distribution"]["multi_tag_images"] == 1
    assert result["distribution"]["dataset_feasibility"]["absent"]["need_min"] == 120

    rows = pa.manifest_rows(result)
    assert list(rows[0])[:8] == list(COLUMNS)
    for key in ("image_id", "file_path", "contributor_id", "capture_group_id", "condition_tags", "source_type",
                "sha256", "duplicate_group_id", "review_required", "review_reason"):
        assert key in rows[0]
    path = photos / "manifest_draft.csv"
    pa.write_csv(path, rows)
    samples, errors = read_manifest(path)
    # consent·split만 비워 둔 초안이므로 그 두 오류만 난다
    assert not samples and errors
    assert all(e.endswith(("사용 동의(consent=yes)가 없습니다", "split은 calibration/evaluation 중 하나여야 합니다")) for e in errors)
    row = next(r for r in rows if r["file_path"] == "bright_original/present/1.png")
    assert (row["label"], row["lighting"], row["condition"]) == ("seated", "bright", "normal;head_down")


def test_selection_keeps_pinned_and_skips_label_conflicts(photos):
    first = pa.audit(photos, reference=None)
    cell = "bright/present"
    pinned = {cell: list(reversed(first["selection"]["samples"][cell]))}
    again = pa.audit(photos, reference=None, pinned=pinned)
    assert again["selection"]["samples"][cell] == pinned[cell]
    # 칸에 없는 ID는 무시하고 새로 고른다
    other = pa.audit(photos, reference=None, pinned={cell: ["img_000000000000"]})
    assert other["selection"]["samples"][cell] == first["selection"]["samples"][cell]


def test_compare_metrics_tone_curve_keeps_highlights():
    img = _scene(5, level=150, dark_center=True)
    out, params = aug.backlight_transform(img, "tone_curve", "medium")
    m = aug.compare_metrics(img, out)
    assert m["highlight_retention"] == pytest.approx(1.0, abs=0.02)
    assert m["after"]["shadow_mean"] < m["before"]["shadow_mean"]
    assert m["contrast_change"] > 0
    same = aug.compare_metrics(img, img)
    assert same["crushed_ratio"] == 0 and same["contrast_change"] == 0
