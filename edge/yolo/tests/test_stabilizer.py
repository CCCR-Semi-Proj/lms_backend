import pytest

from stabilizer import SeatStabilizer, max_added_delay_ms

P, A = "present", "absent"


def run(window, frames):
    s = SeatStabilizer(window)
    return [s.update(f) for f in frames]


def test_window_one_follows_every_frame():
    assert run(1, [P, A, P, A]) == [P, A, P, A]


def test_single_false_frame_does_not_flip_state():
    # 착석 중 한 프레임만 absent, 빈 좌석에서 한 프레임만 present(오탐)
    assert run(3, [P, P, A, P, P]) == [P, P, P, P, P]
    assert run(3, [A, A, P, A, A]) == [A, A, A, A, A]


def test_real_change_follows_after_majority():
    # 실제로 자리를 비우면 window=3에서 두 번째 absent 프레임에 바뀐다 (추가 지연 1주기)
    assert run(3, [P, P, A, A, A]) == [P, P, P, A, A]
    assert run(5, [P, P, P, A, A, A, A]) == [P, P, P, P, P, A, A]


def test_first_frame_after_reset_is_used_as_is():
    s = SeatStabilizer(3)
    assert [s.update(f) for f in [P, P, P]] == [P, P, P]
    s.reset()
    assert s.state is None and s.history == ()
    assert s.update(A) == A


def test_alternating_frames_follow_majority_of_recent_window():
    # 번갈아 나오면 최근 3개 중 과반을 따른다. 처음 한 번의 반대 판정만 무시된다.
    assert run(3, [P, A, P, A, P, A]) == [P, P, P, A, P, A]


def test_history_is_limited_to_window():
    s = SeatStabilizer(3)
    for f in [P, P, P, A, A]:
        s.update(f)
    assert s.history == (P, A, A)


@pytest.mark.parametrize("bad", [0, 2, -1, 1.0, True])
def test_window_must_be_positive_odd_int(bad):
    with pytest.raises(ValueError):
        SeatStabilizer(bad)


@pytest.mark.parametrize("bad", ["error", "camera_stopped", None, ""])
def test_non_decision_states_are_rejected(bad):
    # 오류·카메라 종료는 안정화 대상이 아니다
    with pytest.raises(ValueError):
        SeatStabilizer(3).update(bad)


def test_max_added_delay_stays_far_below_server_away_threshold():
    assert max_added_delay_ms(1, 500) == 0
    assert max_added_delay_ms(3, 500) == 500
    assert max_added_delay_ms(3, 1000) == 1000
    assert max_added_delay_ms(5, 1000) == 2000
    assert max_added_delay_ms(5, 1000) < 10_000
