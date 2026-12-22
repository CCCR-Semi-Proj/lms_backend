"""보정·평가 데이터 매니페스트 읽기와 검사.

매니페스트는 CSV이며 사진과 함께 data/ 아래(Git 제외)에 둔다. 열 구성은 dataset_manifest.example.csv 참고.

| 열 | 값 |
|---|---|
| image_path | 매니페스트 파일 기준 상대 경로 |
| photographer_id | 촬영자 가명 ID (실명 금지, 영문·숫자·_- 32자 이내) |
| session_id | 촬영 회차 ID. 한 회차는 보정용 또는 평가용 한쪽에만 속한다 |
| label | seated(좌석에 사람 있음) / empty(좌석에 사람 없음, 좌석 밖 사람 포함) |
| lighting | bright / normal / dim / backlight |
| condition | 촬영 조건 메모 (안경, 옆모습, 필기 자세 등. 개인정보 금지) |
| consent | yes만 허용 |
| split | calibration / evaluation |

검사 항목: 필수 열, 값 형식, 사용 동의, 파일 존재와 손상, 같은 파일·같은 픽셀 중복,
촬영 회차가 양쪽 split에 섞였는지, split별 라벨 수량.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

COLUMNS = ("image_path", "photographer_id", "session_id", "label", "lighting", "condition", "consent", "split")
LABELS = ("seated", "empty")
LIGHTING = ("bright", "normal", "dim", "backlight")
SPLITS = ("calibration", "evaluation")
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

# 팀 합의 수량: 보정 50장(착석 30, 비착석 20), 평가 200장(착석 100, 비착석 100). 최소 수량으로 검사한다.
REQUIRED_COUNTS = {
    ("calibration", "seated"): 30,
    ("calibration", "empty"): 20,
    ("evaluation", "seated"): 100,
    ("evaluation", "empty"): 100,
}


# 1차 평가(2026-12-21 사용자 결정): 평가 200장은 목표이며 강제하지 않는다. 보정은 팀 합의 수량을 유지하고,
# 평가는 착석·비착석 각 50장 이상이면 실행한다. 결과는 run_type=first_pass로 정식(formal)과 구분한다.
FIRST_PASS_COUNTS = {
    ("calibration", "seated"): 30,
    ("calibration", "empty"): 20,
    ("evaluation", "seated"): 50,
    ("evaluation", "empty"): 50,
}


def required_counts_for(first_pass: bool) -> dict:
    return FIRST_PASS_COUNTS if first_pass else REQUIRED_COUNTS


class ManifestError(ValueError):
    """매니페스트를 읽을 수 없음."""


@dataclass(frozen=True)
class Sample:
    row: int
    image_path: Path
    photographer_id: str
    session_id: str
    label: str
    lighting: str
    condition: str
    split: str

    @property
    def seated(self) -> bool:
        return self.label == "seated"


@dataclass
class ValidationReport:
    samples: list[Sample]
    errors: list[str] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def split(self, name: str) -> list[Sample]:
        return [s for s in self.samples if s.split == name]

    def summary(self) -> dict:
        lighting = defaultdict(Counter)
        for s in self.samples:
            lighting[s.split][s.lighting] += 1
        return {
            "ok": self.ok,
            "errors": self.errors,
            "counts": self.counts,
            "sessions": {sp: len({s.session_id for s in self.split(sp)}) for sp in SPLITS},
            "photographers": len({s.photographer_id for s in self.samples}),
            "lighting": {sp: dict(lighting[sp]) for sp in SPLITS},
        }


def read_manifest(path: Path) -> tuple[list[Sample], list[str]]:
    """형식만 검사해 Sample 목록과 오류를 돌려준다. 파일 내용은 보지 않는다."""
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"매니페스트가 없습니다: {path.name}")
    base = path.parent
    samples, errors = [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError(f"필수 열이 없습니다: {', '.join(missing)}")
        for i, raw in enumerate(reader, start=2):
            row = {k: (raw.get(k) or "").strip() for k in COLUMNS}
            problems = []
            rel = Path(row["image_path"])
            if not row["image_path"] or rel.is_absolute() or ".." in rel.parts:
                problems.append("image_path는 매니페스트 기준 상대 경로여야 합니다")
            for key in ("photographer_id", "session_id"):
                if not ID_PATTERN.match(row[key]):
                    problems.append(f"{key} 형식이 잘못됐습니다")
            if row["label"] not in LABELS:
                problems.append(f"label은 {'/'.join(LABELS)} 중 하나여야 합니다")
            if row["lighting"] not in LIGHTING:
                problems.append(f"lighting은 {'/'.join(LIGHTING)} 중 하나여야 합니다")
            if row["consent"] != "yes":
                problems.append("사용 동의(consent=yes)가 없습니다")
            if row["split"] not in SPLITS:
                problems.append(f"split은 {'/'.join(SPLITS)} 중 하나여야 합니다")
            if problems:
                errors.extend(f"{i}행: {p}" for p in problems)
                continue
            samples.append(
                Sample(i, base / rel, row["photographer_id"], row["session_id"], row["label"],
                       row["lighting"], row["condition"], row["split"])
            )
    return samples, errors


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(path: Path, *, check_images: bool = True, required_counts=REQUIRED_COUNTS) -> ValidationReport:
    samples, errors = read_manifest(path)
    report = ValidationReport(samples, errors)

    sessions = defaultdict(set)
    for s in samples:
        sessions[s.session_id].add(s.split)
    for session_id, splits in sorted(sessions.items()):
        if len(splits) > 1:
            errors.append(f"촬영 회차 {session_id}가 보정용과 평가용에 함께 들어 있습니다")

    seen_paths = {}
    for s in samples:
        key = s.image_path.resolve()
        if key in seen_paths:
            errors.append(f"{s.row}행: {seen_paths[key]}행과 같은 이미지 경로입니다")
        seen_paths.setdefault(key, s.row)

    if check_images:
        file_hashes, pixel_hashes = {}, {}
        for s in samples:
            if not s.image_path.is_file():
                errors.append(f"{s.row}행: 이미지 파일이 없습니다")
                continue
            image = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                errors.append(f"{s.row}행: 이미지를 읽을 수 없습니다(손상 또는 지원하지 않는 형식)")
                continue
            fh = _file_sha256(s.image_path)
            ph = hashlib.sha256(np.ascontiguousarray(image).tobytes() + str(image.shape).encode()).hexdigest()
            for table, h, what in ((file_hashes, fh, "파일"), (pixel_hashes, ph, "픽셀")):
                if h in table:
                    other = table[h]
                    errors.append(f"{s.row}행: {other.row}행과 {what}이 같은 중복 이미지입니다")
                    if other.split != s.split:
                        errors.append(f"{s.row}행: 같은 이미지가 보정용과 평가용에 함께 들어 있습니다")
                else:
                    table[h] = s

    counts = {sp: {lb: 0 for lb in LABELS} for sp in SPLITS}
    for s in samples:
        counts[s.split][s.label] += 1
    report.counts = counts
    for (sp, lb), need in required_counts.items():
        if counts[sp][lb] < need:
            errors.append(f"{sp} {lb} 수량 부족: {counts[sp][lb]}/{need}")
    return report


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="데이터 매니페스트 검사")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--skip-images", action="store_true", help="이미지 파일 검사 생략")
    parser.add_argument("--first-pass", action="store_true", help="1차 평가 수량 기준(평가 착석·비착석 각 50장 이상)")
    args = parser.parse_args()
    report = validate(args.manifest, check_images=not args.skip_images,
                      required_counts=required_counts_for(args.first_pass))
    print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
    raise SystemExit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
