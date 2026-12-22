import pytest

from postprocess import Detection
from seat import SeatRoi, decide, overlap_ratio

ROI = SeatRoi(0.25, 0.0, 0.75, 1.0)  # 400x300 이미지에서 x 100~300
W, H = 400, 300


def person(x1, y1, x2, y2, score=0.8):
    return Detection(x1, y1, x2, y2, score)


def run(dets, min_overlap=0.5):
    return decide(dets, ROI, W, H, min_overlap=min_overlap)


def test_person_inside_seat_is_present():
    result = run([person(150, 50, 250, 300, 0.9)])
    assert result.state == "present"
    assert result.confidence == 0.9
    assert (result.persons_in_seat, result.persons_total) == (1, 1)


def test_person_outside_seat_is_absent():
    result = run([person(0, 50, 90, 300)])
    assert result.state == "absent"
    assert result.confidence is None
    assert (result.persons_in_seat, result.persons_total) == (0, 1)


def test_no_person_is_absent():
    result = run([])
    assert result.state == "absent"
    assert (result.persons_in_seat, result.persons_total) == (0, 0)


def test_multiple_people_reports_counts_and_best_score():
    result = run([person(120, 0, 200, 300, 0.6), person(200, 0, 290, 300, 0.85), person(310, 0, 400, 300, 0.95)])
    assert result.state == "present"
    assert result.confidence == 0.85  # 좌석 밖 0.95는 반영하지 않는다
    assert (result.persons_in_seat, result.persons_total) == (2, 3)


def test_partial_overlap_uses_min_overlap_boundary():
    half_inside = person(50, 0, 150, 300)  # 50%가 ROI 안
    assert overlap_ratio(half_inside, ROI.to_pixels(W, H)) == pytest.approx(0.5)
    assert run([half_inside], min_overlap=0.5).state == "present"
    assert run([half_inside], min_overlap=0.51).state == "absent"


def test_zero_area_box_is_ignored():
    assert run([person(150, 50, 150, 300)]).state == "absent"


@pytest.mark.parametrize(
    "coords",
    [(0.5, 0.0, 0.5, 1.0), (0.6, 0.0, 0.4, 1.0), (-0.1, 0.0, 0.5, 1.0), (0.0, 0.0, 1.2, 1.0), ("0", 0, 1, 1), (True, 0, 1, 1)],
)
def test_invalid_roi_is_rejected(coords):
    with pytest.raises(ValueError):
        SeatRoi(*coords)


@pytest.mark.parametrize("min_overlap", [0.0, -0.1, 1.5])
def test_invalid_min_overlap_is_rejected(min_overlap):
    with pytest.raises(ValueError):
        run([], min_overlap=min_overlap)


def test_invalid_image_size_is_rejected():
    with pytest.raises(ValueError):
        decide([], ROI, 0, 300, min_overlap=0.5)


# --- 중심점 방식 ---
def test_center_method_uses_box_center():
    # 박스 x 0~240: 겹침 비율 140/240=0.58(overlap → present), 중심 x=120은 ROI(100~300) 안
    assert run([person(0, 0, 240, 300)], 0.5).state == "present"
    assert decide([person(0, 0, 240, 300)], ROI, W, H, min_overlap=0.5, method="center").state == "present"
    # 박스 x 0~190: 겹침 90/190=0.47(absent), 중심 x=95는 ROI 밖
    assert decide([person(0, 0, 190, 300)], ROI, W, H, min_overlap=0.5, method="center").state == "absent"


def test_center_method_ignores_min_overlap_and_includes_border():
    # 중심 x=100은 ROI 경계
    d = decide([person(50, 0, 150, 300, 0.7)], ROI, W, H, min_overlap=1.0, method="center")
    assert (d.state, d.confidence) == ("present", 0.7)


def test_center_method_person_standing_beside_seat():
    # 좌석 옆에 서서 박스 일부만 ROI에 걸린 경우: overlap 0.6이면 present, 중심점이면 absent
    beside = person(20, 50, 170, 300)  # 겹침 70/150=0.47
    wide = person(0, 0, 230, 300)  # 겹침 130/230=0.565, 중심 x=115
    assert run([beside]).state == "absent"
    assert run([wide]).state == "present"
    assert decide([wide], ROI, W, H, min_overlap=0.5, method="center").state == "present"
    assert decide([wide], ROI, W, H, min_overlap=0.6, method="overlap").state == "absent"


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        decide([], ROI, W, H, min_overlap=0.5, method="iou")
