import copy
import json

import pytest

from settings import DEFAULT_CONFIG, ConfigError, load_settings, parse_settings

BASE = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def test_default_config_is_final_detection_setting():
    s = load_settings()
    assert s.status == "final"
    assert (s.score_threshold, s.nms_threshold) == (0.3, 0.45)
    assert s.model_name == "yolox-nano"
    assert s.input_size == (416, 416)


def with_change(path, value):
    data = copy.deepcopy(BASE)
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


@pytest.mark.parametrize(
    "path,value",
    [
        (("detection", "score_threshold"), 1.0),
        (("detection", "score_threshold"), "0.3"),
        (("detection", "nms_threshold"), 0),
        (("detection", "nms_threshold"), True),
        (("seat", "min_overlap"), 0),
        (("seat", "roi"), [0.5, 0, 0.4, 1]),
        (("seat", "roi"), [0, 0, 1]),
        (("seat", "method"), "iou"),
        (("seat", "method"), None),
        (("model", "input_size"), [416, 400]),
        (("detection", "score_threshold"), KeyError),
        (("status",), KeyError),
    ],
)
def test_invalid_values_are_rejected(path, value):
    with pytest.raises(ConfigError):
        parse_settings(with_change(path, value))


def test_seat_method_defaults_to_overlap_and_accepts_center():
    assert load_settings().seat_method == "overlap"
    assert parse_settings(with_change(("seat", "method"), KeyError)).seat_method == "overlap"
    assert parse_settings(with_change(("seat", "method"), "center")).seat_method == "center"
    assert parse_settings(with_change(("seat", "method"), "center")).describe()["seat_method"] == "center"
