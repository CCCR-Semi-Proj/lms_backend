"""config.json 읽기와 값 검증."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from preprocess import validate_input_size
from seat import SEAT_METHODS, SeatRoi

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"


class ConfigError(ValueError):
    """설정 파일 형식이나 값이 잘못됨."""


@dataclass(frozen=True)
class Settings:
    status: str
    model_name: str
    input_size: tuple[int, int]
    score_threshold: float
    nms_threshold: float
    seat_roi: SeatRoi
    min_overlap: float
    seat_method: str = "overlap"

    def describe(self) -> dict:
        """결과 파일에 기록할 판정 설정."""
        r = self.seat_roi
        return {
            "status": self.status,
            "input_size": list(self.input_size),
            "score_threshold": self.score_threshold,
            "nms_threshold": self.nms_threshold,
            "seat_roi": [r.x1, r.y1, r.x2, r.y2],
            "min_overlap": self.min_overlap,
            "seat_method": self.seat_method,
        }


def _number(value: object, name: str, low: float, high: float, *, low_inclusive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name}은(는) 숫자여야 합니다.")
    ok_low = value >= low if low_inclusive else value > low
    if not ok_low or value > high:
        raise ConfigError(f"{name} 범위를 벗어났습니다: {value}")
    return float(value)


def parse_settings(data: dict) -> Settings:
    try:
        model, detection, seat = data["model"], data["detection"], data["seat"]
        input_size = validate_input_size(tuple(model["input_size"]))
        roi = SeatRoi(*seat["roi"])
        method = seat.get("method", "overlap")
        if method not in SEAT_METHODS:
            raise ConfigError(f"seat.method는 {', '.join(SEAT_METHODS)} 중 하나여야 합니다: {method}")
        return Settings(
            status=str(data["status"]),
            model_name=str(model["name"]),
            input_size=input_size,
            score_threshold=_number(detection["score_threshold"], "score_threshold", 0.0, 0.999999, low_inclusive=True),
            nms_threshold=_number(detection["nms_threshold"], "nms_threshold", 0.0, 1.0, low_inclusive=False),
            seat_roi=roi,
            min_overlap=_number(seat["min_overlap"], "min_overlap", 0.0, 1.0, low_inclusive=False),
            seat_method=method,
        )
    except ConfigError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"설정 형식이 잘못됐습니다: {exc}") from None


def load_settings(path: Path = DEFAULT_CONFIG) -> Settings:
    with Path(path).open(encoding="utf-8") as f:
        return parse_settings(json.load(f))
