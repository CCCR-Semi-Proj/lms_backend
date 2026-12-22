import csv

import cv2
import numpy as np
import pytest

from dataset import COLUMNS, ManifestError, read_manifest, validate

SMALL = {("calibration", "seated"): 1, ("calibration", "empty"): 1, ("evaluation", "seated"): 1, ("evaluation", "empty"): 1}


def write_image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cv2.imwrite(str(path), rng.integers(0, 256, (32, 48, 3), dtype=np.uint8))


def row(i, session, label, split, **kw):
    base = {
        "image_path": f"photos/{i}.png",
        "photographer_id": "p1",
        "session_id": session,
        "label": label,
        "lighting": "normal",
        "condition": "",
        "consent": "yes",
        "split": split,
    }
    return base | kw


def make(tmp_path, rows, *, images=True):
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    if images:
        for n, r in enumerate(rows):
            write_image(tmp_path / r["image_path"], n)
    return manifest


def good_rows():
    return [
        row(1, "s1", "seated", "calibration"),
        row(2, "s1", "empty", "calibration"),
        row(3, "s2", "seated", "evaluation"),
        row(4, "s2", "empty", "evaluation"),
    ]


def test_valid_manifest_passes(tmp_path):
    report = validate(make(tmp_path, good_rows()), required_counts=SMALL)
    assert report.ok, report.errors
    assert report.counts["evaluation"] == {"seated": 1, "empty": 1}
    assert [s.row for s in report.split("calibration")] == [2, 3]


def test_example_manifest_has_required_columns():
    from pathlib import Path

    samples, errors = read_manifest(Path(__file__).resolve().parents[1] / "dataset_manifest.example.csv")
    assert not errors and len(samples) == 4


def test_session_in_both_splits_is_rejected(tmp_path):
    rows = good_rows()
    rows[2]["session_id"] = "s1"
    report = validate(make(tmp_path, rows), required_counts=SMALL)
    assert any("s1" in e and "함께" in e for e in report.errors)


def test_duplicate_image_content_is_rejected(tmp_path):
    rows = good_rows()
    manifest = make(tmp_path, rows)
    (tmp_path / rows[3]["image_path"]).write_bytes((tmp_path / rows[0]["image_path"]).read_bytes())
    report = validate(manifest, required_counts=SMALL)
    assert any("중복" in e for e in report.errors)
    assert any("보정용과 평가용" in e for e in report.errors)


def test_same_pixels_in_different_file_are_rejected(tmp_path):
    rows = good_rows()
    manifest = make(tmp_path, rows)
    image = cv2.imread(str(tmp_path / rows[0]["image_path"]))
    cv2.imwrite(str(tmp_path / rows[1]["image_path"]), image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    report = validate(manifest, required_counts=SMALL)
    assert any("픽셀이 같은" in e for e in report.errors)


def test_corrupt_and_missing_images_are_rejected(tmp_path):
    rows = good_rows()
    manifest = make(tmp_path, rows)
    (tmp_path / rows[0]["image_path"]).write_bytes(b"not an image")
    (tmp_path / rows[1]["image_path"]).unlink()
    report = validate(manifest, required_counts=SMALL)
    assert any("2행" in e and "읽을 수 없" in e for e in report.errors)
    assert any("3행" in e and "없습니다" in e for e in report.errors)


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", "sitting"),
        ("lighting", "sunny"),
        ("consent", "no"),
        ("split", "test"),
        ("photographer_id", "홍길동"),
        ("image_path", "../outside.png"),
        ("image_path", "/abs/path.png"),
    ],
)
def test_invalid_fields_are_rejected(tmp_path, field, value):
    rows = good_rows()
    rows[0][field] = value
    report = validate(make(tmp_path, rows, images=False), check_images=False, required_counts=SMALL)
    assert any(e.startswith("2행") for e in report.errors)


def test_insufficient_counts_are_reported(tmp_path):
    report = validate(make(tmp_path, good_rows()))
    assert not report.ok
    assert "evaluation seated 수량 부족: 1/100" in report.errors


def test_missing_column_is_rejected(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("image_path,label\na.png,seated\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        read_manifest(manifest)
