"""STEP 9: E 방식 시간 판정 정책 (실험). E 공간 판정(seat_estate.decide_e)의 프레임 결과만 입력으로 받는다.

browser/seat_time_policy.js와 같은 계산을 한다(파리티 테스트로 확인). seat_estate.py는 바꾸지 않는다.

기존 E 시간 판정(E-0, seat_estate.update_confirm)의 동작
- raw absent가 연속된 시간(첫 absent 프레임 시각부터, 프레임 간격 최대 1.5초)이 확정 시간(3초) 이상이면 absent 확정.
- uncertain 프레임은 absent 연속을 0으로 되돌리고, 화면 상태를 즉시 'uncertain'으로 바꾼다.
  → 이미 이석이 확정된 뒤에도 유보 1프레임마다 absent → uncertain → absent로 표시가 흔들리고(STEP 8 좌석 옆 로그),
    이석 직전 유보 1프레임이 확인 시간을 처음부터 다시 세게 한다.
- present는 즉시 반영. unavailable은 일시 정지(누적 유지). 3프레임 안정화(E_stab3)는 비교용 기록일 뿐 표시 상태에는 쓰지 않는다
  (두 안정화가 겹쳐 확정이 더 늦어지지는 않음).

개선 정책 (E-1/E-2/E-3, 확정 시간만 다름)
- absent 근거 시간: absent 프레임이 올 때 직전 프레임(absent 또는 uncertain)과의 간격을 더한다(실제 시각 차이, 최대 dt_cap_s).
  첫 absent 프레임은 0초에서 시작. absent·uncertain이 번갈아 나오면 absent 쪽 간격만 쌓여 확정이 늦어지지만 무기한 미뤄지지 않는다.
- uncertain 프레임: absent 근거 시간을 더하지도 지우지도 않는다(일시 정지). 단 유보가 absent_hold_s보다 길게 이어지면
  쌓인 근거를 버린다(오래된 근거로 확정하지 않음). 유보가 아무리 길어도 그 자체로 absent를 확정하지 않는다.
- 화면 상태 유지: 확정 상태가 present일 때 유보가 present_hold_s 미만이면 present 유지(순간 유보), 넘으면 'uncertain'
  (이전 착석 상태를 무기한 유지하지 않음). 확정 absent일 때 유보가 absent_hold_s 미만이면 absent 유지, 넘으면 'uncertain'.
  absent 근거가 쌓이는 중이면 'absent_pending'(남은 시간 유지).
- present 프레임: 즉시 착석(복귀 지연 없음), 근거·유보 시간 초기화.
- unavailable(카메라·추론 오류, 보정 문제) 또는 suspended(탭 비활성 등 추론 중단): 시간을 세지 않고 멈춘다.
  다시 시작한 뒤 첫 간격도 세지 않는다. 프레임 간격이 dt_cap_s(기본 1초 = 주기 500 ms의 2배)를 넘으면 그만큼만 센다.
"""

from __future__ import annotations

from dataclasses import dataclass

from seat_estate import new_confirm_state, update_confirm


@dataclass(frozen=True)
class TimePolicy:
    name: str
    confirm_s: float
    legacy: bool = False          # True: 기존 E 확정(seat_estate.update_confirm)
    present_hold_s: float = 2.0
    absent_hold_s: float = 5.0
    dt_cap_s: float = 1.0


CANDIDATES = (
    TimePolicy("E-0", 3.0, legacy=True, dt_cap_s=1.5),
    TimePolicy("E-1", 1.0),
    TimePolicy("E-2", 1.5),
    TimePolicy("E-3", 2.0),
)


def new_policy_state() -> dict:
    return {"confirmed": None, "output": None, "event": None, "absent_s": 0.0, "absent_active": False,
            "uncertain_s": 0.0, "last_t": None, "last_raw": None, "legacy": None}


def _r6(v: float) -> float:
    return round(v, 6)


def update_policy(st: dict, raw: str, t_s: float, p: TimePolicy, suspended: bool = False) -> dict:
    """raw: present|absent|uncertain|unavailable. output: present|absent|absent_pending|uncertain|unavailable.
    event: None | 'absent_confirmed' | 'present_confirmed'."""
    if suspended:
        raw = "unavailable"
    if p.legacy:
        return _update_legacy(st, raw, t_s, p)
    st["event"] = None
    if raw == "unavailable":
        st["last_t"] = None
        st["output"] = "unavailable"
        return st
    dt = 0.0 if st["last_t"] is None else min(max(0.0, t_s - st["last_t"]), p.dt_cap_s)
    if raw == "present":
        st["absent_s"], st["absent_active"], st["uncertain_s"] = 0.0, False, 0.0
        if st["confirmed"] != "present":
            st["confirmed"], st["event"] = "present", "present_confirmed"
        st["output"] = "present"
    elif raw == "absent":
        st["uncertain_s"] = 0.0
        if not st["absent_active"]:
            st["absent_active"], st["absent_s"] = True, 0.0
        elif st["last_raw"] in ("absent", "uncertain"):
            st["absent_s"] += dt   # 직전 프레임(유보 포함)에서 이 absent 프레임까지 한 간격만 센다
        if st["confirmed"] != "absent" and st["absent_s"] >= p.confirm_s - 1e-9:
            st["confirmed"], st["event"] = "absent", "absent_confirmed"
        st["output"] = "absent" if st["confirmed"] == "absent" else "absent_pending"
    else:  # uncertain
        if st["last_raw"] == "uncertain":
            st["uncertain_s"] += dt
        else:
            st["uncertain_s"] = 0.0
        if st["absent_active"] and st["uncertain_s"] > p.absent_hold_s:
            st["absent_active"], st["absent_s"] = False, 0.0
        hold = p.present_hold_s if st["confirmed"] == "present" else p.absent_hold_s if st["confirmed"] == "absent" else 0.0
        if st["absent_active"] and st["confirmed"] != "absent":
            st["output"] = "absent_pending"
        elif st["confirmed"] and st["uncertain_s"] < hold:
            st["output"] = st["confirmed"]
        else:
            st["output"] = "uncertain"
    st["absent_s"], st["uncertain_s"] = _r6(st["absent_s"]), _r6(st["uncertain_s"])
    st["last_raw"], st["last_t"] = raw, t_s
    return st


def _update_legacy(st: dict, raw: str, t_s: float, p: TimePolicy) -> dict:
    """기존 E 확정을 그대로 감싼다. 표시용 유보 시간만 따로 센다."""
    if st["legacy"] is None:
        st["legacy"] = new_confirm_state()
    lg = update_confirm(st["legacy"], raw, t_s, p.confirm_s, p.dt_cap_s)
    if raw == "uncertain":
        st["uncertain_s"] = _r6(st["uncertain_s"] + (min(max(0.0, t_s - st["last_t"]), p.dt_cap_s)
                                                     if st["last_raw"] == "uncertain" and st["last_t"] is not None else 0.0))
    elif raw != "unavailable":
        st["uncertain_s"] = 0.0
    st["confirmed"] = lg["confirmed"]
    st["event"] = {"absent_confirmed": "absent_confirmed", "present": "present_confirmed"}.get(lg["event"] or "")
    st["output"], st["absent_s"] = lg["output"], lg["absent_run_s"]
    st["absent_active"] = raw == "absent"
    if raw != "unavailable":
        st["last_raw"], st["last_t"] = raw, t_s
    else:
        st["last_t"] = None
    return st


def run_sequence(seq: list[tuple[str, float]] | list[tuple[str, float, bool]], p: TimePolicy) -> list[dict]:
    st, out = new_policy_state(), []
    for item in seq:
        raw, t = item[0], item[1]
        sus = item[2] if len(item) > 2 else False
        s = update_policy(st, raw, t, p, sus)
        out.append({k: s[k] for k in ("output", "confirmed", "event", "absent_s", "uncertain_s")})
    return out
