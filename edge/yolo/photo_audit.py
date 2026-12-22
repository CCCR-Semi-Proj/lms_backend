"""팀원 웹캠 사진 전체 검수: 수량, 손상, 중복, 휘도 통계, 조명 분류 검토 후보, 대표 샘플 선정.

입력 폴더 구조 (원본은 읽기만 하고 수정·삭제하지 않는다):
    test_photos/{bright,low_light,backlight}_original/{present,absent}/*.jpg

- 휘도는 OpenCV YCrCb의 Y 채널(0~255) 하나로 계산한다.
- 중복: 파일 SHA-256, 디코딩 픽셀 SHA-256, perceptual hash(DCT 64비트) 해밍 거리 후보.
  유사 이미지는 삭제하지 않고 검토 후보로만 기록한다.
- 조명 분류 검토: 아래 경험 규칙에 걸리면 "검토 필요"로만 표시한다. 기존 분류는 바꾸지 않는다.
- 착석 여부는 폴더 분류(present/absent)를 그대로 쓴다. YOLO 결과는 정답으로 쓰지 않으며,
  --person-hint를 주면 "사람 검출 여부" 참고값만 기록한다(좌석 판정 아님).
- 세부 조건: macOS Finder 태그(xattr _kMDItemUserTags)와 파일 이름의 한글 설명에서만 뽑는다. 복수 태그를 유지하고,
  태그가 없거나 읽기에 실패하면 추정하지 않고 finder_tag_status에 none/error로 남긴다.
- 팀원 ID와 촬영 회차는 사진에 들어 있지 않다. --contributors CSV(path_glob,contributor_id,capture_group_id)로
  지정하고, 지정이 없으면 contributor_id는 unknown, capture_group_id는 파일 이름 형식·해상도·촬영 시각으로
  추정한 값(inferred)이다.

결과 (모두 Git 제외):
    runs/photo_audit/audit.json
    test_photos/manifest_draft.csv  dataset.py 열 + 요청 열 (consent·split은 비움)
    test_photos/finder_tags.csv     Finder 태그·파일 이름 태그 원문

사용법:
    uv run python photo_audit.py
    uv run python photo_audit.py --contributors test_photos/contributors.csv --person-hint
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import plistlib
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_PHOTOS = ROOT / "test_photos"
DEFAULT_OUTPUT = ROOT / "runs" / "photo_audit" / "audit.json"
DEFAULT_REFERENCE = ROOT / "data" / "test_photos"  # 개발 검증용 사진 5장 (정식 데이터 제외 대상)

LIGHTINGS = ("bright", "low_light", "backlight")
LABELS = ("present", "absent")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

PERCENTILES = (5, 25, 50, 75, 95)
DARK_Y = 50  # Y ≤ 50: 암부
BRIGHT_Y = 220  # Y ≥ 220: 밝은 영역
CLIP_LOW, CLIP_HIGH = 0, 255
HINT_SCORE = 0.5  # 사람 검출 참고값으로 '좌석 밖 사람 후보'를 고를 때의 최소 점수 (선정에만 사용)
PHASH_CANDIDATE = 10  # 64비트 중 해밍 거리 10 이하를 유사 후보로 기록
GROUP_GAP_MIN = 20  # 같은 형식·해상도에서 촬영 시각이 20분 넘게 벌어지면 다른 회차로 추정

# 조명 분류 검토 규칙 (경험값. 자동 변경 없이 검토 표시만 한다)
LOW_LIGHT_MAX_P50 = 100  # low_light인데 중앙값 휘도가 이보다 높고
LOW_LIGHT_MAX_DARK = 0.15  # 암부 비율이 이보다 낮으면 → 저조도 특성 약함
BRIGHT_MIN_P50 = 90  # bright인데 중앙값 휘도가 이보다 낮거나
BRIGHT_MAX_DARK = 0.25  # 암부 비율이 이보다 높으면 → 밝은 환경 특성 약함
BACKLIGHT_MIN_GAP = 15  # backlight인데 (가장자리 - 중앙) 휘도 차이가 이보다 작으면 → 역광 특성 약함
HIGHLIGHT_WARN = 0.10  # Y=255 비율이 10% 넘으면 밝은 영역 포화

FILENAME_FAMILIES = (
    ("numbered", re.compile(r"^\d+$")),
    ("photo_booth", re.compile(r"^사진 \d{4}\. \d{1,2}\. \d{1,2}\. \d{1,2}\.\d{2}( #\d+)?$")),
    ("windows_camera", re.compile(r"^WIN_\d{8}_\d{2}_\d{2}_\d{2}_Pro( \(\d+\))?$")),
    ("named_korean", re.compile(r"^[가-힣 ]+ \d+$")),
)
PHOTO_BOOTH_TIME = re.compile(r"^사진 (\d{4})\. (\d{1,2})\. (\d{1,2})\. (\d{1,2})\.(\d{2})")
WINDOWS_CAMERA_TIME = re.compile(r"^WIN_(\d{4})(\d{2})(\d{2})_(\d{2})_(\d{2})_(\d{2})_Pro")

# Finder 태그(팀원이 붙인 세부 조건). 이 목록 밖의 태그도 그대로 보존한다.
FINDER_TAG_ATTR = "com.apple.metadata:_kMDItemUserTags"
PRESENT_TAGS = {"normal", "head_down", "side_view", "lean_left", "lean_right", "partial_visible"}
ABSENT_TAGS = {"empty_seat", "person_outside_roi", "standing_in_roi", "clothes", "bag", "doll", "fans", "object_on_seat"}
# 파일 이름의 한글 설명 → 조건 태그 (문구가 있을 때만. 추정해서 채우지 않는다)
FILENAME_CONDITION_WORDS = (
    ("고개 숙임", "head_down"),
    ("얼굴 일부 가림", "partial_visible"),
    ("옆모습", "side_view"),
    ("좌석 밖에 사람", "person_outside_roi"),
    ("빈 좌석", "empty_seat"),
    ("의자 위 물건", "object_on_seat"),
)
FILENAME_LIGHTING_WORDS = (("밝은 환경", "bright"), ("어두운 환경", "low_light"), ("역광 환경", "backlight"))
# 같은 의미로 보는 태그 (파일 이름 태그와 Finder 태그 비교용)
TAG_EQUIVALENT = {"object_on_seat": {"clothes", "bag", "doll", "fans", "object_on_seat"},
                  "side_view": {"side_view", "lean_left", "lean_right"}}


@dataclass
class ImageRecord:
    image_id: str
    source_path: str
    original_lighting: str
    label: str
    file_bytes: int
    sha256: str
    decodable: bool
    error: str | None = None
    width: int | None = None
    height: int | None = None
    aspect: str | None = None
    pixel_sha256: str | None = None
    phash: str | None = None
    filename_family: str = "other"
    capture_time: str | None = None
    capture_time_source: str | None = None
    contributor_id: str = "unknown"
    contributor_source: str = "unassigned"
    capture_group_id: str | None = None
    capture_group_source: str = "inferred"
    luma: dict | None = None
    regions: dict | None = None
    histogram: list[int] | None = None
    review_flags: list[str] = field(default_factory=list)
    needs_review: bool = False
    reviewed_lighting: str | None = None  # 사람이 검토해 정한 값만 넣는다. 자동으로 채우지 않는다.
    duplicate_of: list[str] = field(default_factory=list)
    similar_to: list[dict] = field(default_factory=list)
    person_hint: dict | None = None
    finder_tags: list[str] = field(default_factory=list)
    finder_tag_status: str = "not_read"  # ok / none / error / unavailable
    filename_tags: list[str] = field(default_factory=list)
    filename_lighting: str | None = None
    condition_tags: list[str] = field(default_factory=list)
    duplicate_group_id: str | None = None


# ---------- 계산 함수 (테스트 대상) ----------


def luma(image_bgr: np.ndarray) -> np.ndarray:
    """OpenCV YCrCb의 Y 채널."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)[..., 0]


def luma_stats(y: np.ndarray) -> dict:
    flat = y.reshape(-1).astype(np.float64)
    pct = np.percentile(flat, PERCENTILES)
    n = flat.size
    return {
        "mean": round(float(flat.mean()), 2),
        "median": round(float(np.median(flat)), 2),
        "std": round(float(flat.std()), 2),
        **{f"p{p}": round(float(v), 2) for p, v in zip(PERCENTILES, pct)},
        "dark_ratio": round(float((flat <= DARK_Y).sum() / n), 4),
        "bright_ratio": round(float((flat >= BRIGHT_Y).sum() / n), 4),
        "clip_low_ratio": round(float((flat <= CLIP_LOW).sum() / n), 4),
        "clip_high_ratio": round(float((flat >= CLIP_HIGH).sum() / n), 4),
    }


def region_stats(y: np.ndarray) -> dict:
    """3x3 격자 평균, 중앙(가로·세로 가운데 50%)과 가장자리 평균, 위 1/3과 아래 2/3 평균."""
    h, w = y.shape
    yf = y.astype(np.float64)
    grid = []
    for r in range(3):
        row = []
        for c in range(3):
            cell = yf[r * h // 3 : (r + 1) * h // 3, c * w // 3 : (c + 1) * w // 3]
            row.append(round(float(cell.mean()), 2))
        grid.append(row)
    mask = np.zeros_like(y, dtype=bool)
    mask[h // 4 : h - h // 4, w // 4 : w - w // 4] = True
    center = float(yf[mask].mean())
    border = float(yf[~mask].mean())
    top = float(yf[: h // 3].mean())
    rest = float(yf[h // 3 :].mean())
    return {
        "grid3x3_mean": grid,
        "center_mean": round(center, 2),
        "border_mean": round(border, 2),
        "border_minus_center": round(border - center, 2),
        "top_mean": round(top, 2),
        "lower_mean": round(rest, 2),
    }


def histogram(y: np.ndarray) -> list[int]:
    return np.bincount(y.reshape(-1), minlength=256).astype(int).tolist()


def phash(image_bgr: np.ndarray) -> str:
    """DCT perceptual hash 64비트 (32x32 회색조 → DCT 왼쪽 위 8x8, DC 제외 중앙값 기준)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    block = cv2.dct(small)[:8, :8].reshape(-1)
    med = np.median(block[1:])
    bits = block > med
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def pixel_sha256(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes() + str(image.shape).encode()).hexdigest()


def aspect_text(w: int, h: int) -> str:
    g = np.gcd(w, h)
    return f"{w // g}:{h // g}"


def nfc(text: str) -> str:
    """macOS 파일 이름은 한글이 NFD(자모 분리)로 올 수 있어 NFC로 맞춘 뒤 비교한다."""
    return unicodedata.normalize("NFC", text)


def filename_family(stem: str) -> str:
    stem = nfc(stem)
    for name, pattern in FILENAME_FAMILIES:
        if pattern.match(stem):
            return name
    return "other"


def capture_time(path: Path) -> tuple[datetime, str]:
    """파일 이름의 촬영 시각(사진 앱 형식)을 우선하고, 없으면 파일 생성 시각을 쓴다(복사 시각일 수 있음)."""
    m = PHOTO_BOOTH_TIME.match(nfc(path.stem))
    if m:
        y, mo, d, h, mi = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi), "filename"
    m = WINDOWS_CAMERA_TIME.match(nfc(path.stem))
    if m:
        return datetime(*(int(x) for x in m.groups())), "filename"
    st = path.stat()
    ts = getattr(st, "st_birthtime", st.st_mtime)
    return datetime.fromtimestamp(ts), "file_birthtime"


def parse_finder_tags(raw: bytes) -> list[str]:
    """_kMDItemUserTags(bplist) → 태그 이름 목록. 색 번호("이름\\n6")는 떼고 순서를 유지한다."""
    names = plistlib.loads(raw)
    if not isinstance(names, list):
        raise ValueError("태그 형식이 목록이 아닙니다")
    out = []
    for n in names:
        tag = nfc(str(n).split("\n")[0]).strip()
        if tag and tag not in out:
            out.append(tag)
    return out


def read_finder_tags(path: Path) -> tuple[list[str], str]:
    """macOS Finder 태그를 xattr에서 읽는다. 실패하면 빈 목록과 상태를 돌려주며 추정하지 않는다."""
    if sys.platform != "darwin":
        return [], "unavailable"
    r = subprocess.run(["xattr", "-px", FINDER_TAG_ATTR, str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        return [], "none" if "No such xattr" in r.stderr else "error"
    try:
        tags = parse_finder_tags(bytes.fromhex("".join(r.stdout.split())))
    except Exception:  # noqa: BLE001 - 손상된 태그는 오류로만 기록
        return [], "error"
    return tags, "ok" if tags else "none"


def filename_conditions(stem: str) -> tuple[list[str], str | None]:
    """파일 이름의 한글 설명에서 조건 태그와 조명 문구를 찾는다. 문구가 없으면 빈 값."""
    stem = nfc(stem)
    tags = [tag for word, tag in FILENAME_CONDITION_WORDS if word in stem]
    lighting = next((lt for word, lt in FILENAME_LIGHTING_WORDS if word in stem), None)
    return tags, lighting


def _covered(tag: str, others: set[str]) -> bool:
    return bool(TAG_EQUIVALENT.get(tag, {tag}) & others) or any(tag in TAG_EQUIVALENT.get(o, ()) for o in others)


def tag_flags(label: str, lighting: str, finder: list[str], status: str, from_name: list[str],
              name_lighting: str | None) -> list[str]:
    """태그·파일 이름·폴더 분류가 서로 맞지 않는 경우의 검토 사유. 분류와 태그는 바꾸지 않는다."""
    flags = []
    if status != "ok":
        flags.append(f"finder_tag_{status}")
    tags = set(finder) | set(from_name)
    if label == "absent" and "standing_in_roi" in tags:
        flags.append("absent_but_standing_in_roi")  # 좌석 영역 안 사람 → 현재 판정 규칙에서는 present
    if label == "present" and tags & (ABSENT_TAGS - {"standing_in_roi"}):
        flags.append("present_with_absent_tag")
    if label == "absent" and tags & PRESENT_TAGS:
        flags.append("absent_with_present_tag")
    unknown = set(finder) - PRESENT_TAGS - ABSENT_TAGS
    if unknown:
        flags.append("unknown_finder_tag")
    if any(not _covered(t, set(finder)) for t in from_name) and status == "ok":
        flags.append("filename_finder_tag_mismatch")
    if name_lighting and name_lighting != lighting:
        flags.append("filename_lighting_mismatch")
    return flags


def review_flags(lighting: str, stats: dict, regions: dict, *, bright_p50: float | None = None) -> list[str]:
    """조명 분류가 사진 특성과 맞지 않아 보이는 경우의 검토 사유. 분류를 바꾸지 않는다.

    bright_p50: bright 원본들의 휘도 중앙값(p50)의 중앙값. 주면 low_light 사진이 이보다 어둡지 않은지도 본다."""
    flags = []
    if lighting == "low_light" and stats["p50"] > LOW_LIGHT_MAX_P50 and stats["dark_ratio"] < LOW_LIGHT_MAX_DARK:
        flags.append("low_light_but_bright_image")  # 자동 노출·게인 보정 가능성
    if lighting == "low_light" and bright_p50 is not None and stats["p50"] >= bright_p50:
        flags.append("low_light_not_darker_than_bright_set")
    if lighting == "bright" and (stats["p50"] < BRIGHT_MIN_P50 or stats["dark_ratio"] > BRIGHT_MAX_DARK):
        flags.append("bright_but_dark_image")
    if lighting == "backlight" and regions["border_minus_center"] < BACKLIGHT_MIN_GAP:
        flags.append("backlight_but_center_not_darker")
    if stats["clip_high_ratio"] > HIGHLIGHT_WARN:
        flags.append("highlight_clipping")
    return flags


def infer_groups(records: list[ImageRecord], times: dict[str, datetime]) -> None:
    """형식·해상도가 같고 촬영 시각 간격이 GROUP_GAP_MIN 이내이면 같은 회차로 추정한다."""
    buckets: dict[tuple, list[ImageRecord]] = defaultdict(list)
    for r in records:
        if r.capture_group_id is None:
            buckets[(r.filename_family, r.width, r.height)].append(r)
    n = 0
    for key in sorted(buckets, key=str):
        items = sorted(buckets[key], key=lambda r: (times[r.image_id], r.source_path))
        prev = None
        for r in items:
            t = times[r.image_id]
            if prev is None or (t - prev).total_seconds() > GROUP_GAP_MIN * 60:
                n += 1
            r.capture_group_id = f"inferred_g{n:02d}"
            r.capture_group_source = "inferred"
            prev = t


def read_contributors(path: Path | None) -> list[dict]:
    """path_glob,contributor_id,capture_group_id. 위에서부터 처음 맞는 행을 쓴다."""
    if path is None:
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if not row.get("path_glob") or not row.get("contributor_id"):
            raise SystemExit(f"{path}: path_glob과 contributor_id가 필요합니다")
    return rows


def find_duplicates(records: list[ImageRecord], references: list[dict]) -> dict:
    ok = [r for r in records if r.decodable]
    by_sha, by_pixel = defaultdict(list), defaultdict(list)
    for r in records:
        by_sha[r.sha256].append(r.image_id)
    for r in ok:
        by_pixel[r.pixel_sha256].append(r.image_id)
    sha_groups = [ids for ids in by_sha.values() if len(ids) > 1]
    pixel_groups = [ids for ids in by_pixel.values() if len(ids) > 1]
    for groups in (sha_groups, pixel_groups):
        for ids in groups:
            for r in ok:
                if r.image_id in ids:
                    r.duplicate_of = sorted(set(r.duplicate_of) | (set(ids) - {r.image_id}))
    pairs = []
    for i, a in enumerate(ok):
        for b in ok[i + 1 :]:
            d = hamming(a.phash, b.phash)
            if d <= PHASH_CANDIDATE:
                pairs.append({"a": a.image_id, "b": b.image_id, "distance": d,
                              "same_folder": Path(a.source_path).parent == Path(b.source_path).parent})
                a.similar_to.append({"image_id": b.image_id, "distance": d})
                b.similar_to.append({"image_id": a.image_id, "distance": d})
    ref_hits = []
    for ref in references:
        for r in ok:
            d = hamming(r.phash, ref["phash"])
            if r.sha256 == ref["sha256"] or r.pixel_sha256 == ref["pixel_sha256"] or d <= PHASH_CANDIDATE:
                ref_hits.append({"image_id": r.image_id, "reference": ref["name"], "distance": d,
                                 "same_file": r.sha256 == ref["sha256"]})
                r.review_flags.append("similar_to_dev_reference")
    pairs.sort(key=lambda p: (p["distance"], p["a"], p["b"]))
    groups = assign_duplicate_groups(records, sha_groups + pixel_groups + [[p["a"], p["b"]] for p in pairs])
    return {"sha256_groups": sha_groups, "pixel_groups": pixel_groups, "phash_candidates": pairs,
            "phash_threshold": PHASH_CANDIDATE, "dev_reference_matches": ref_hits, "groups": groups}


def assign_duplicate_groups(records: list[ImageRecord], links: list[list[str]]) -> dict[str, list[str]]:
    """완전 중복·유사 후보로 이어진 사진을 한 묶음(dup_gNNN)으로 만든다. 혼자인 사진은 묶음 없음.
    묶음은 보정용·평가용 한쪽에만 넣어야 하는 단위다(연결이 이어지면 거리가 먼 사진도 같은 묶음이 된다)."""
    parent = {r.image_id: r.image_id for r in records}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ids in links:
        for other in ids[1:]:
            ra, rb = find(ids[0]), find(other)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    members = defaultdict(list)
    for r in records:
        members[find(r.image_id)].append(r)
    by_id = {}
    multi = sorted((m for m in members.values() if len(m) > 1), key=lambda m: min(r.source_path for r in m))
    for n, m in enumerate(multi, start=1):
        gid = f"dup_g{n:03d}"
        by_id[gid] = sorted(r.image_id for r in m)
        for r in m:
            r.duplicate_group_id = gid
    return by_id


# ---------- 대표 샘플 선정 ----------


# 대표 샘플에서 빼는 검토 사유 (라벨·태그·분류가 서로 맞지 않거나 완전 중복)
SELECTION_EXCLUDE = {"absent_but_standing_in_roi", "present_with_absent_tag", "absent_with_present_tag",
                     "filename_lighting_mismatch", "unknown_finder_tag"}


def select_samples(records: list[ImageRecord], per_cell: int = 2, pinned: dict[str, list[str]] | None = None) -> dict:
    """조명·라벨별 2장. 규칙:
    1) 첫 장: 칸 안에서 휘도 중앙값이 칸 중앙값에 가장 가까운 사진(대표성).
    2) 둘째 장: 다른 팀원 → 다른 촬영 회차 → 다른 해상도 순으로 다른 사진을 우선하고,
       그 안에서 첫 장과 perceptual hash 거리가 가장 먼 사진(구도·자세 다양성).
    3) absent는 사람 검출 참고값이 있으면 '사람 검출 있음'과 '없음'을 한 장씩 고르도록 우선한다
       (빈 좌석·좌석 밖 사람 후보. 최종 확인은 사람이 한다).
    4) Finder 태그가 있으면 둘째 장은 첫 장과 다른 조건 태그를 우선하고, absent 첫 장은 person_outside_roi 태그를 우선한다.
    5) 라벨·태그가 맞지 않는 사진(SELECTION_EXCLUDE)은 다른 사진이 있으면 고르지 않고, 완전 중복은 한 장만 후보로 둔다.
    6) pinned에 이전 선정이 있고 그 사진이 지금도 같은 칸에 있으면 그대로 쓴다(이미 만든 증강 결과 유지).
    동률은 경로 순서로 정해 결과가 재현된다."""
    chosen, notes = {}, {}
    pinned = pinned or {}
    for lighting in LIGHTINGS:
        for label in LABELS:
            key = f"{lighting}/{label}"
            cell = sorted((r for r in records if r.decodable and r.original_lighting == lighting and r.label == label),
                          key=lambda r: r.source_path)
            if not cell:
                chosen[key], notes[key] = [], "원본 사진 없음"
                continue
            cell_ids = {r.image_id for r in cell}
            keep = pinned.get(key) or []
            if keep and all(i in cell_ids for i in keep):
                chosen[key] = list(keep)
                notes[key] = f"이전 선정 유지: {pinned.get('_reasons', {}).get(key, '')}".rstrip(": ")
                continue
            cell = list({r.pixel_sha256: r for r in reversed(cell)}.values())[::-1]  # 완전 중복은 경로가 앞선 한 장만
            clean = [r for r in cell if not (set(r.review_flags) & SELECTION_EXCLUDE)]
            if len(clean) >= min(per_cell, len(cell)):
                cell = clean
            med = float(np.median([r.luma["median"] for r in cell]))
            pool = cell
            first_why = f"칸 휘도 중앙값({med:.1f})에 가장 가까움"
            outside = [r for r in cell if "person_outside_roi" in r.condition_tags]
            if label == "absent" and outside and len(outside) < len(cell):
                pool = outside
                first_why = "person_outside_roi 태그 중 " + first_why
            elif label == "absent" and not any(r.finder_tag_status == "ok" for r in cell):
                with_person = [r for r in cell if r.person_hint and r.person_hint["max_score"] >= HINT_SCORE]
                if with_person and len(with_person) < len(cell):
                    pool = with_person
                    first_why = f"사람 검출 참고값 {HINT_SCORE} 이상(좌석 밖 사람 후보) 중 " + first_why
            first = min(pool, key=lambda r: (abs(r.luma["median"] - med), r.source_path))
            picks = [first]
            reason = [f"{first.image_id}: {first_why}"]
            while len(picks) < min(per_cell, len(cell)):
                rest = [r for r in cell if r not in picks]

                def score(r):
                    diff_contrib = r.contributor_id != "unknown" and all(r.contributor_id != p.contributor_id for p in picks)
                    diff_group = all(r.capture_group_id != p.capture_group_id for p in picks)
                    diff_res = all((r.width, r.height) != (p.width, p.height) for p in picks)
                    hint_diff = False
                    if label == "absent" and r.person_hint is not None and all(p.person_hint is not None for p in picks):
                        hint_diff = all((r.person_hint["max_score"] >= HINT_SCORE) != (p.person_hint["max_score"] >= HINT_SCORE)
                                        for p in picks) and r.person_hint["count"] == 0
                    diff_tags = bool(r.condition_tags) and all(not set(r.condition_tags) & set(p.condition_tags) for p in picks)
                    dist = min(hamming(r.phash, p.phash) for p in picks)
                    return (hint_diff or diff_tags, diff_contrib, diff_group, diff_res, dist, [-ord(c) for c in r.source_path])

                best = max(rest, key=score)
                s = score(best)
                why = []
                if s[0]:
                    why.append(f"첫 장과 다른 조건 태그({','.join(best.condition_tags)})" if best.condition_tags
                               else "사람 검출 없음(빈 좌석 후보)")
                if s[1]:
                    why.append("다른 팀원")
                if s[2]:
                    why.append("다른 촬영 회차(추정 포함)")
                if s[3]:
                    why.append("다른 해상도(다른 웹캠 가능성)")
                why.append(f"첫 장과 pHash 거리 {s[4]}")
                reason.append(f"{best.image_id}: " + ", ".join(why))
                picks.append(best)
            chosen[key] = [p.image_id for p in picks]
            note = "; ".join(reason)
            if len(cell) < per_cell:
                note += f" (원본 {len(cell)}장뿐)"
            notes[key] = note
    return {"samples": chosen, "reasons": notes}


# ---------- 실행 ----------


def scan(photos: Path) -> list[tuple[Path, str, str]]:
    items = []
    for lighting in LIGHTINGS:
        for label in LABELS:
            folder = photos / f"{lighting}_original" / label
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                    items.append((p, lighting, label))
    return items


def load_references(folder: Path) -> list[dict]:
    refs = []
    if not folder.is_dir():
        return refs
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        refs.append({"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "pixel_sha256": pixel_sha256(img), "phash": phash(img)})
    return refs


def person_hints(records: list[ImageRecord], photos: Path, model: Path) -> dict:
    from detector import PersonDetector
    from settings import load_settings

    settings = load_settings()
    detector = PersonDetector.from_file(model, settings, intra_op_threads=1)
    for r in records:
        if not r.decodable:
            continue
        img = cv2.imread(str(photos / r.source_path))
        dets = detector.detect(img)
        r.person_hint = {"count": len(dets), "max_score": round(max((d.score for d in dets), default=0.0), 3)}
    return {"model": model.name, "score_threshold": settings.score_threshold,
            "note": "사람 검출 참고값. 착석 정답이나 좌석 판정이 아니다."}


def audit(photos: Path, *, contributors: Path | None = None, reference: Path | None = DEFAULT_REFERENCE,
          person_model: Path | None = None, pinned: dict | None = None) -> dict:
    rules = read_contributors(contributors)
    records: list[ImageRecord] = []
    times: dict[str, datetime] = {}
    for path, lighting, label in scan(photos):
        rel = path.relative_to(photos).as_posix()
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rec = ImageRecord(image_id=f"img_{sha[:12]}", source_path=rel, original_lighting=lighting, label=label,
                          file_bytes=len(data), sha256=sha, decodable=False)
        if any(r.image_id == rec.image_id for r in records):  # 같은 파일 복사본은 경로로 구분
            rec.image_id = f"img_{sha[:12]}_{len(records)}"
        rec.filename_family = filename_family(path.stem)
        rec.finder_tags, rec.finder_tag_status = read_finder_tags(path)
        rec.filename_tags, rec.filename_lighting = filename_conditions(path.stem)
        rec.condition_tags = list(dict.fromkeys(rec.finder_tags + rec.filename_tags))  # 복수 태그, 순서 유지
        t, source = capture_time(path)
        times[rec.image_id] = t
        rec.capture_time, rec.capture_time_source = t.isoformat(timespec="minutes"), source
        for rule in rules:
            if fnmatch.fnmatch(rel, rule["path_glob"]):
                rec.contributor_id, rec.contributor_source = rule["contributor_id"], "contributors_csv"
                if rule.get("capture_group_id"):
                    rec.capture_group_id, rec.capture_group_source = rule["capture_group_id"], "contributors_csv"
                break
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            rec.error = "디코딩 실패"
            records.append(rec)
            continue
        rec.decodable = True
        rec.height, rec.width = image.shape[:2]
        rec.aspect = aspect_text(rec.width, rec.height)
        rec.pixel_sha256 = pixel_sha256(image)
        rec.phash = phash(image)
        y = luma(image)
        rec.luma = luma_stats(y)
        rec.regions = region_stats(y)
        rec.histogram = histogram(y)
        records.append(rec)

    bright = [r.luma["p50"] for r in records if r.decodable and r.original_lighting == "bright"]
    bright_p50 = float(np.median(bright)) if bright else None
    for r in records:
        if r.decodable:
            r.review_flags = review_flags(r.original_lighting, r.luma, r.regions, bright_p50=bright_p50)

    infer_groups(records, times)
    refs = load_references(reference) if reference else []
    duplicates = find_duplicates(records, refs)
    hint_info = person_hints(records, photos, person_model) if person_model else None
    for r in records:
        r.review_flags += tag_flags(r.label, r.original_lighting, r.finder_tags, r.finder_tag_status,
                                    r.filename_tags, r.filename_lighting)
        if r.person_hint is not None:
            if r.label == "present" and r.person_hint["count"] == 0:
                r.review_flags.append("present_but_no_person_detected")
            if r.label == "absent" and "empty_seat" in r.condition_tags and r.person_hint["max_score"] >= HINT_SCORE:
                r.review_flags.append("empty_seat_but_person_detected")
        if r.duplicate_of:
            r.review_flags.append("exact_duplicate")
        r.review_flags = sorted(set(r.review_flags))
        r.needs_review = bool(r.review_flags) or not r.decodable

    counts = Counter((r.original_lighting, r.label) for r in records)
    by_contrib = Counter((r.contributor_id, r.original_lighting, r.label) for r in records)
    ok = [r for r in records if r.decodable]
    cond_stats = {}
    for lighting in LIGHTINGS:
        for label in (*LABELS, "all"):
            cell = [r for r in ok if r.original_lighting == lighting and (label == "all" or r.label == label)]
            if not cell:
                continue
            cond_stats[f"{lighting}/{label}"] = {
                "n": len(cell),
                **{k: round(float(np.median([r.luma[k] for r in cell])), 2)
                   for k in ("mean", "median", "std", "p5", "p95", "dark_ratio", "bright_ratio")},
                "border_minus_center": round(float(np.median([r.regions["border_minus_center"] for r in cell])), 2),
                "mean_range": [min(r.luma["mean"] for r in cell), max(r.luma["mean"] for r in cell)],
            }
    selection = select_samples(records, pinned=pinned)
    return {
        "photos_root": photos.name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rules": {
            "luma": "OpenCV YCrCb Y 채널",
            "dark_y_max": DARK_Y, "bright_y_min": BRIGHT_Y,
            "low_light_review": f"p50 > {LOW_LIGHT_MAX_P50} 그리고 dark_ratio < {LOW_LIGHT_MAX_DARK}",
            "bright_review": f"p50 < {BRIGHT_MIN_P50} 또는 dark_ratio > {BRIGHT_MAX_DARK}",
            "backlight_review": f"border_minus_center < {BACKLIGHT_MIN_GAP}",
            "highlight_review": f"clip_high_ratio > {HIGHLIGHT_WARN}",
            "low_light_relative_review": "p50 >= bright 원본 p50의 중앙값",
            "bright_set_p50": bright_p50,
            "center_region": "가로·세로 가운데 50%", "group_gap_minutes": GROUP_GAP_MIN,
            "note": "검토 표시는 경험 규칙이며 분류·태그를 자동으로 바꾸지 않는다.",
            "tags": "Finder 태그(_kMDItemUserTags)와 파일 이름의 한글 설명. 복수 태그 유지, 추정하지 않음.",
            "person_hint_review": f"present인데 검출 0명, empty_seat인데 점수 {HINT_SCORE} 이상 (참고 표시)",
        },
        "counts": {
            "total": len(records),
            "decodable": len(ok),
            "by_condition": {f"{lo}/{la}": counts.get((lo, la), 0) for lo in LIGHTINGS for la in LABELS},
            "by_contributor": {f"{c}/{lo}/{la}": n for (c, lo, la), n in sorted(by_contrib.items())},
            "by_resolution": dict(Counter(f"{r.width}x{r.height}" for r in ok)),
            "by_capture_group": dict(sorted(Counter(r.capture_group_id for r in records).items())),
            "needs_review": sum(r.needs_review for r in records),
        },
        "condition_stats": cond_stats,
        "distribution": distribution(records, duplicates["groups"]),
        "duplicates": duplicates,
        "dev_reference": {"folder": reference.name if reference else None, "count": len(refs)},
        "person_hint": hint_info,
        "selection": selection,
        "images": [asdict(r) for r in records],
    }


# 보정 50장(착석 30, 비착석 20) + 평가 200장(착석 100, 비착석 100)
DATASET_NEED = {"present": 30 + 100, "absent": 20 + 100}
SHORT_BELOW = 5  # 조명 × 조건 태그 칸이 이보다 적으면 '부족 후보'
EXPECTED_TAGS = {
    "present": ("normal", "head_down", "side_view", "partial_visible"),
    "absent": ("empty_seat", "person_outside_roi", "object_on_seat", "standing_in_roi"),
}
OBJECT_TAGS = TAG_EQUIVALENT["object_on_seat"]


def _expected_tag(tag: str) -> str:
    return "object_on_seat" if tag in OBJECT_TAGS else ("side_view" if tag in TAG_EQUIVALENT["side_view"] else tag)


def distribution(records: list[ImageRecord], dup_groups: dict[str, list[str]]) -> dict:
    tag_counts = Counter(t for r in records for t in r.condition_tags)
    cross = defaultdict(Counter)  # "lighting/label" → 태그 수
    expected = defaultdict(Counter)
    for r in records:
        for t in r.condition_tags:
            cross[f"{r.original_lighting}/{r.label}"][t] += 1
        for t in {_expected_tag(t) for t in r.condition_tags}:
            expected[f"{r.original_lighting}/{r.label}"][t] += 1
    short = []
    for lighting in LIGHTINGS:
        for label in LABELS:
            key = f"{lighting}/{label}"
            for tag in EXPECTED_TAGS[label]:
                n = expected[key][tag]
                if n < SHORT_BELOW:
                    short.append({"cell": key, "tag": tag, "count": n})
    label_flags = {"absent_but_standing_in_roi", "present_with_absent_tag", "absent_with_present_tag"}
    feas = {}
    for label, need in DATASET_NEED.items():
        items = [r for r in records if r.decodable and r.label == label]
        unique = list({r.sha256: r for r in reversed(items)}.values())  # 같은 파일은 한 장으로
        clean = [r for r in unique if not set(r.review_flags) & label_flags]
        units = {r.duplicate_group_id or r.image_id for r in clean}
        feas[label] = {"need_min": need, "originals": len(items), "unique_files": len(unique),
                       "without_label_conflict": len(clean), "independent_units": len(units),
                       "shortfall": max(0, need - len(clean))}
    return {
        "tag_status": dict(Counter(r.finder_tag_status for r in records)),
        "multi_tag_images": sum(len(r.finder_tags) > 1 for r in records),
        "tags": dict(tag_counts.most_common()),
        "lighting_label_tag": {k: dict(v.most_common()) for k, v in sorted(cross.items())},
        "short_conditions": short,
        "short_rule": f"조명·라벨 칸별 기대 조건 태그가 {SHORT_BELOW}장 미만 (object_on_seat = clothes·bag·doll·fans 포함)",
        "duplicate_groups": {"count": len(dup_groups), "images": sum(len(v) for v in dup_groups.values()),
                             "largest": max((len(v) for v in dup_groups.values()), default=0),
                             "sizes": dict(sorted(Counter(len(v) for v in dup_groups.values()).items()))},
        "by_family": dict(Counter(f"{r.filename_family}/{r.width}x{r.height}" for r in records)),
        "dataset_feasibility": feas,
        "feasibility_note": "실제 분리는 하지 않았다. 묶음(dup_g)·촬영 회차·팀원 단위로 한쪽 split에만 넣어야 하며, "
                            "팀원·회차가 확인되지 않아 회차 분리 가능 여부는 판단할 수 없다.",
    }


MANIFEST_LIGHTING = {"bright": "bright", "low_light": "dim", "backlight": "backlight"}  # dataset.py LIGHTING 값
MANIFEST_LABEL = {"present": "seated", "absent": "empty"}  # dataset.py LABELS 값
MANIFEST_EXTRA = ("image_id", "file_path", "contributor_id", "capture_group_id", "original_lighting", "original_label",
                  "condition_tags", "source_type", "sha256", "duplicate_group_id", "review_required", "review_reason")


def manifest_rows(result: dict) -> list[dict]:
    """dataset.py 매니페스트 열(앞 8개) + 요청 열. consent·split은 비워 둔다(확인·분리 전 초안이라 검사에서 오류가 나는 것이 맞다)."""
    from dataset import COLUMNS

    rows = []
    for r in result["images"]:
        cid = r["contributor_id"] if pa_id(r["contributor_id"]) else "unknown"
        rows.append({
            "image_path": r["source_path"],
            "photographer_id": cid,
            "session_id": r["capture_group_id"] or "unknown",
            "label": MANIFEST_LABEL[r["label"]],
            "lighting": MANIFEST_LIGHTING[r["original_lighting"]],
            "condition": ";".join(r["condition_tags"]),
            "consent": "",
            "split": "",
            "image_id": r["image_id"],
            "file_path": r["source_path"],
            "contributor_id": cid,
            "capture_group_id": r["capture_group_id"] or "unknown",
            "original_lighting": r["original_lighting"],
            "original_label": r["label"],
            "condition_tags": ";".join(r["condition_tags"]),
            "source_type": "real",
            "sha256": r["sha256"],
            "duplicate_group_id": r["duplicate_group_id"] or "",
            "review_required": "yes" if r["needs_review"] else "no",
            "review_reason": ";".join(r["review_flags"]),
        })
        assert list(rows[-1])[: len(COLUMNS)] == list(COLUMNS)
    return rows


def pa_id(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value or ""))


def tag_rows(result: dict) -> list[dict]:
    return [{"image_id": r["image_id"], "file_path": r["source_path"], "finder_tag_status": r["finder_tag_status"],
             "finder_tags": ";".join(r["finder_tags"]), "filename_tags": ";".join(r["filename_tags"]),
             "filename_lighting": r["filename_lighting"] or "", "filename_family": r["filename_family"]}
            for r in result["images"]]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image_id"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    parser.add_argument("--contributors", type=Path, help="path_glob,contributor_id,capture_group_id CSV")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="개발 검증용 사진 폴더(유사도 비교용)")
    parser.add_argument("--person-hint", action="store_true", help="FP32 모델로 사람 검출 참고값 기록")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolox_nano_fp32.onnx")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reselect", action="store_true", help="이전 대표 샘플 선정을 무시하고 다시 고름")
    args = parser.parse_args()
    pinned = None
    if args.output.exists() and not args.reselect:
        prev = json.loads(args.output.read_text(encoding="utf-8")).get("selection", {})
        pinned = {k: v for k, v in prev.get("samples", {}).items() if v}
        pinned["_reasons"] = prev.get("reasons", {})
    result = audit(args.photos, contributors=args.contributors, reference=args.reference,
                   person_model=args.model if args.person_hint else None, pinned=pinned)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    # 사진 폴더 옆에 두는 초안 (test_photos/는 Git 제외). image_path는 이 CSV 기준 상대 경로.
    write_csv(args.photos / "manifest_draft.csv", manifest_rows(result))
    write_csv(args.photos / "finder_tags.csv", tag_rows(result))
    c = result["counts"]
    print(f"전체 {c['total']}장, 디코딩 가능 {c['decodable']}장, 검토 필요 {c['needs_review']}장")
    for k, v in c["by_condition"].items():
        print(f"  {k:22s} {v}")
    d = result["duplicates"]
    print(f"SHA 중복 {len(d['sha256_groups'])}묶음, 픽셀 중복 {len(d['pixel_groups'])}묶음, "
          f"pHash 유사 후보 {len(d['phash_candidates'])}쌍, 개발용 사진과 유사 {len(d['dev_reference_matches'])}건")
    for k, ids in result["selection"]["samples"].items():
        print(f"  샘플 {k:22s} {ids}")
    print(f"저장: {args.output}, {args.photos / 'manifest_draft.csv'}, {args.photos / 'finder_tags.csv'}")


if __name__ == "__main__":
    main()
