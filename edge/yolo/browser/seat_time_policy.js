// STEP 9: E 방식 시간 판정 정책 후보 (실험). E 공간 판정(seat_estate.js decideE)의 프레임 결과만 입력으로 받는다.
// seat_time_policy.py와 같은 계산을 한다(파리티 테스트로 확인). 설계·근거는 seat_time_policy.py 문서 문자열 참고.
import { newConfirmState, updateConfirm } from './seat_estate.js';

export const TIME_CANDIDATES = [
  { name: 'E-0', key: 'E0', confirmS: 3.0, legacy: true, presentHoldS: 2.0, absentHoldS: 5.0, dtCapS: 1.5, label: 'E-0 기존 3초' },
  { name: 'E-1', key: 'E1', confirmS: 1.0, legacy: false, presentHoldS: 2.0, absentHoldS: 5.0, dtCapS: 1.0, label: 'E-1 개선 1초' },
  { name: 'E-2', key: 'E2', confirmS: 1.5, legacy: false, presentHoldS: 2.0, absentHoldS: 5.0, dtCapS: 1.0, label: 'E-2 개선 1.5초' },
  { name: 'E-3', key: 'E3', confirmS: 2.0, legacy: false, presentHoldS: 2.0, absentHoldS: 5.0, dtCapS: 1.0, label: 'E-3 개선 2초' },
];

export const newPolicyState = () => ({ confirmed: null, output: null, event: null, absent_s: 0, absent_active: false,
  uncertain_s: 0, last_t: null, last_raw: null, legacy: null });

const r6 = (v) => Math.round(v * 1e6) / 1e6;

export function updatePolicy(st, raw, tS, p, suspended = false) {
  if (suspended) raw = 'unavailable';
  if (p.legacy) return updateLegacy(st, raw, tS, p);
  st.event = null;
  if (raw === 'unavailable') {
    st.last_t = null;
    st.output = 'unavailable';
    return st;
  }
  const dt = st.last_t == null ? 0 : Math.min(Math.max(0, tS - st.last_t), p.dtCapS);
  if (raw === 'present') {
    st.absent_s = 0; st.absent_active = false; st.uncertain_s = 0;
    if (st.confirmed !== 'present') { st.confirmed = 'present'; st.event = 'present_confirmed'; }
    st.output = 'present';
  } else if (raw === 'absent') {
    st.uncertain_s = 0;
    if (!st.absent_active) { st.absent_active = true; st.absent_s = 0; }
    else if (st.last_raw === 'absent' || st.last_raw === 'uncertain') st.absent_s += dt;
    if (st.confirmed !== 'absent' && st.absent_s >= p.confirmS - 1e-9) { st.confirmed = 'absent'; st.event = 'absent_confirmed'; }
    st.output = st.confirmed === 'absent' ? 'absent' : 'absent_pending';
  } else {
    st.uncertain_s = st.last_raw === 'uncertain' ? st.uncertain_s + dt : 0;
    if (st.absent_active && st.uncertain_s > p.absentHoldS) { st.absent_active = false; st.absent_s = 0; }
    const hold = st.confirmed === 'present' ? p.presentHoldS : st.confirmed === 'absent' ? p.absentHoldS : 0;
    if (st.absent_active && st.confirmed !== 'absent') st.output = 'absent_pending';
    else if (st.confirmed && st.uncertain_s < hold) st.output = st.confirmed;
    else st.output = 'uncertain';
  }
  st.absent_s = r6(st.absent_s);
  st.uncertain_s = r6(st.uncertain_s);
  st.last_raw = raw;
  st.last_t = tS;
  return st;
}

function updateLegacy(st, raw, tS, p) {
  if (st.legacy == null) st.legacy = newConfirmState();
  const lg = updateConfirm(st.legacy, raw, tS, p.confirmS, p.dtCapS);
  if (raw === 'uncertain') {
    st.uncertain_s = r6(st.uncertain_s + (st.last_raw === 'uncertain' && st.last_t != null ? Math.min(Math.max(0, tS - st.last_t), p.dtCapS) : 0));
  } else if (raw !== 'unavailable') st.uncertain_s = 0;
  st.confirmed = lg.confirmed;
  st.event = { absent_confirmed: 'absent_confirmed', present: 'present_confirmed' }[lg.event ?? ''] ?? null;
  st.output = lg.output;
  st.absent_s = lg.absent_run_s;
  st.absent_active = raw === 'absent';
  if (raw !== 'unavailable') { st.last_raw = raw; st.last_t = tS; } else st.last_t = null;
  return st;
}
