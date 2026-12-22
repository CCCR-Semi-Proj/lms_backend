// STEP 6·7 실제 웹캠 검증: 같은 추론 결과로 네 판정 방식을 비교하고, 영상 없는 테스트 로그를 남긴다.
//   A = 기존 ROI overlap (config.json 기준)
//   B = A + 고정 면적 ≥ 0.2 (프레임 대비 박스 면적)
//   C = 사용자별 초기 보정 + 상대 면적 ≥ areaRatio (STEP 5·6, 변경 없음)
//   D = STEP 7 자세 범위 보정(좌석 프로필) + 중심 구역·최소 면적·최소 높이 (seat_profile.js)
//   E = STEP 8 자세별 독립 프로필 + 박스별 근거 판정 + 판정 유보 + 시간 기반 이석 확정 (seat_estate.js)
//       E 상태: present | absent | uncertain(판정 유보) | unavailable(판정 불가). uncertain·unavailable은 absent가 아니다.
// 로그에는 숫자·상태만 기록한다. 사진·영상·이미지 텐서·얼굴 특징은 기록하지 않는다.
// 로그는 메모리에만 있고, 사용자가 내보내기를 눌렀을 때만 이 컴퓨터에 파일로 저장된다(서버 전송 없음).
import { roiPixels, overlapRatio, inSeat } from './seat.js';
import { decideCalibrated } from './calibration.js';
import { decideProfile } from './seat_profile.js';
import { SeatStabilizer } from './stabilizer.js';
import { decideE, newConfirmState, updateConfirm, CONFIRM_OPTIONS, E_DEFAULTS } from './seat_estate.js';
import { TIME_CANDIDATES, newPolicyState, updatePolicy } from './seat_time_policy.js';

export const METHODS = ['A', 'B', 'C', 'D', 'E'];
export const METHOD_LABEL = {
  A: 'A 기존 ROI overlap',
  B: 'B ROI overlap + 고정 면적 0.2',
  C: 'C 사용자 보정 + 상대 면적',
  D: 'D 자세 범위 보정 + 공간 판정',
  E: 'E 자세별 프로필 + 판정 유보',
};
export const FIXED_MIN_AREA = 0.2;

// expected: 판정이 이래야 하는 조건(present/absent). null = 전환·복합 조건이라 표시(mark)와 지연 시간으로 본다.
export const CONDITIONS = [
  { id: 'seated_normal', label: '정상 착석', expected: 'present' },
  { id: 'head_down_writing', label: '고개 숙임·필기', expected: 'present' },
  { id: 'lean_side', label: '좌우 기울임', expected: 'present' },
  { id: 'lean_back', label: '의자에 기대기', expected: 'present' },
  { id: 'stand_in_seat', label: '좌석 영역 안에서 일어서기', expected: 'present' },
  { id: 'leave_side', label: '좌우 자리 이탈 (이탈 동작·표시용)', expected: null },
  { id: 'away_side', label: '좌석 왼쪽·오른쪽 밖에 머무름', expected: 'absent' },
  { id: 'away_behind', label: '의자 뒤쪽으로 이동해 머무름', expected: 'absent' },
  { id: 'leave_full', label: '화면에서 완전히 이탈', expected: null },
  { id: 'away_full', label: '화면 밖에 머무름', expected: 'absent' },
  { id: 'empty_clothes_bag', label: '빈 좌석 (옷·가방)', expected: 'absent' },
  { id: 'other_person_user_seated', label: '뒤·옆 다른 사람 (사용자 착석)', expected: 'present' },
  { id: 'other_person_user_away', label: '뒤·옆 다른 사람 (사용자 없음)', expected: 'absent' },
  { id: 'camera_distance_angle', label: '카메라 거리·각도 변경', expected: null },
  { id: 'lighting_change', label: '조명 변화 (착석 유지)', expected: 'present' },
  { id: 'camera_error', label: '카메라 오류 및 복구', expected: null },
  { id: 'free', label: '자유 (조건 미지정)', expected: null },
];

const r = (v, d = 4) => (v == null || !Number.isFinite(v) ? null : Math.round(v * 10 ** d) / 10 ** d);

// B: 기존 판정에 프레임 대비 면적 조건을 더한다. seat_rules.Rule('area≥0.2', min_area=0.2)와 같다(면적은 소수 4자리 반올림 후 비교).
export function decideFixedArea(dets, s, w, h, minArea = FIXED_MIN_AREA) {
  const roiPx = roiPixels(s.roi, w, h);
  const people = dets.filter((d) => d.score > s.scoreThreshold);
  const pass = people.filter((d) => inSeat(d, roiPx, s.minOverlap, s.method) && r(((d.x2 - d.x1) * (d.y2 - d.y1)) / (w * h)) >= minArea);
  return { state: pass.length ? 'present' : 'absent', passed: pass.length };
}

// 가장 큰 사람 박스의 숫자 특징 (로그용)
export function largestFeatures(dets, s, w, h, calib) {
  const people = dets.filter((d) => d.score > s.scoreThreshold);
  if (!people.length) return { persons: 0, confidence: null, area: null, roi_overlap: null, user_roi_overlap: null, relative_area: null };
  const d = people.reduce((a, b) => ((b.x2 - b.x1) * (b.y2 - b.y1) > (a.x2 - a.x1) * (a.y2 - a.y1) ? b : a));
  const area = ((d.x2 - d.x1) * (d.y2 - d.y1)) / (w * h);
  const out = {
    persons: people.length,
    confidence: r(Math.max(...people.map((p) => p.score))),
    area: r(area),
    roi_overlap: r(overlapRatio(d, roiPixels(s.roi, w, h))),
    user_roi_overlap: null,
    relative_area: null,
  };
  if (calib && calib.status === 'ok') {
    out.user_roi_overlap = r(overlapRatio(d, roiPixels(calib.user_roi, w, h)));
    out.relative_area = r(area / calib.area);
  }
  return out;
}

// 판정에 쓰인 박스: 통과한 박스 중 가장 큰 것의 인덱스(점수 기준을 넘은 박스 목록 기준). 없으면 null.
function largestPassing(pass, areas) {
  let best = null;
  pass.forEach((p, i) => { if (p && (best === null || areas[i] > areas[best])) best = i; });
  return best;
}

// 다섯 방식 판정 + 방식별 안정화. 'unknown'(보정 전·실패·해상도/카메라 변경)은 absent가 아니며 안정화에 넣지 않는다.
// ctx: { calib, cfg, blocked (C), profile, profileCfg, profileBlocked (D), eProfile, eCfg, eBlocked, eConfirmS, tS (E) }
// E의 안정화 = 시간 기반 이석 확정(선택 시간). 비교용으로 1/2/3/5초 확정과 기존 3프레임 안정화(E_stab3)도 함께 계산한다.
export class MethodComparator {
  constructor(window = 3) {
    this.resetE();
    this.reset(window);
  }

  // 카메라 오류·재시작·해상도 변경: A~D 안정화는 비우고, E 이석 확정은 비우지 않고 일시 정지(오류 시간은 세지 않음).
  reset(window = this.window) {
    this.window = window;
    this.stab = Object.fromEntries(METHODS.map((m) => [m, new SeatStabilizer(window)]));
    this.pauseE();
    this.last = null;
  }

  // E 보정을 새로 했을 때: 이석 확정 상태를 처음부터
  resetE() {
    this.eConfirm = newConfirmState();
    this.eConfirmAll = Object.fromEntries(CONFIRM_OPTIONS.map((c) => [c, newConfirmState()]));
    // STEP 9: 시간 판정 후보별 독립 상태 (같은 E raw 입력)
    this.ePolicy = Object.fromEntries(TIME_CANDIDATES.map((p) => [p.key, newPolicyState()]));
  }

  pauseE() {
    if (!this.eConfirm) return;
    for (const st of [this.eConfirm, ...Object.values(this.eConfirmAll)]) updateConfirm(st, 'unavailable', 0, 0);
    for (const p of TIME_CANDIDATES) updatePolicy(this.ePolicy[p.key], 'unavailable', 0, p);
  }

  update(dets, s, w, h, calibCtx) {
    const ms = {};
    let t = performance.now();
    const lap = (m) => { const n = performance.now(); ms[m] = n - t; t = n; };
    const people = dets.filter((d) => d.score > s.scoreThreshold);
    const boxes = people.map((d) => ({ box: [d.x1, d.y1, d.x2, d.y2], score: d.score }));
    const areas = people.map((d) => (d.x2 - d.x1) * (d.y2 - d.y1));
    lap('common');
    const roiPx = roiPixels(s.roi, w, h);
    const aPass = people.map((d) => inSeat(d, roiPx, s.minOverlap, s.method));
    const a = aPass.some(Boolean) ? 'present' : 'absent';
    lap('A');
    const b = decideFixedArea(dets, s, w, h).state;
    const bPass = people.map((d, i) => aPass[i] && r(areas[i] / (w * h)) >= FIXED_MIN_AREA);
    lap('B');
    let c, cReason = null, cPass = people.map(() => false);
    if (calibCtx.blocked) {
      c = 'unknown';
      cReason = calibCtx.blocked;
    } else {
      const dc = decideCalibrated(boxes, w, h, calibCtx.calib, calibCtx.cfg);
      c = dc.state;
      cReason = dc.reason ?? null;
      if (dc.boxes.length) cPass = dc.boxes.map((x) => x.pass);
    }
    lap('C');
    let d, dReason = null, dBoxes = [], dChosen = null;
    if (calibCtx.profileBlocked) {
      d = 'unknown';
      dReason = calibCtx.profileBlocked;
    } else {
      const dd = decideProfile(boxes, w, h, calibCtx.profile ?? null, calibCtx.profileCfg);
      d = dd.state;
      dReason = dd.reason ?? null;
      dBoxes = dd.boxes;
      dChosen = dd.chosen;
    }
    lap('D');
    let e = 'unavailable', eReason = null, eBoxes = [], eChosen = null;
    const eCfg = calibCtx.eCfg ?? E_DEFAULTS;
    if (calibCtx.eBlocked) eReason = calibCtx.eBlocked;
    else {
      const de = decideE(boxes, w, h, calibCtx.eProfile ?? null, eCfg);
      e = de.state;
      eReason = de.reason ?? null;
      eBoxes = de.boxes;
      eChosen = de.chosen;
    }
    const tS = calibCtx.tS ?? performance.now() / 1000;
    const confirmS = calibCtx.eConfirmS ?? eCfg.confirmS;
    updateConfirm(this.eConfirm, e, tS, confirmS, eCfg.dtCapS);
    const eAll = {};
    for (const cs of CONFIRM_OPTIONS) eAll[cs] = updateConfirm(this.eConfirmAll[cs], e, tS, cs, eCfg.dtCapS).output;
    // STEP 9 후보: suspended(탭 비활성 등)면 시간을 세지 않는다
    const tp = {};
    for (const p of TIME_CANDIDATES) {
      const t0 = performance.now();
      const st = updatePolicy(this.ePolicy[p.key], e, tS, p, !!calibCtx.suspended);
      tp[p.key] = { output: st.output, confirmed: st.confirmed, event: st.event, absent_s: st.absent_s, uncertain_s: st.uncertain_s,
        confirm_s: p.confirmS, ms: performance.now() - t0 };
    }
    let eStab3 = null;
    if (e === 'present' || e === 'absent') eStab3 = this.stab.E.update(e);
    else if (e === 'unavailable') this.stab.E.reset();
    lap('E');
    const chosen = { A: largestPassing(aPass, areas), B: largestPassing(bPass, areas), C: largestPassing(cPass, areas), D: dChosen, E: eChosen };
    const raw = { A: a, B: b, C: c, D: d, E: e };
    const stabilized = {};
    for (const m of METHODS) {
      if (m === 'E') {
        stabilized.E = this.eConfirm.output;
      } else if (raw[m] === 'unknown') {
        this.stab[m].reset();
        stabilized[m] = null;
      } else {
        stabilized[m] = this.stab[m].update(raw[m]);
      }
    }
    const eInfo = { reason: eReason, boxes: eBoxes, confirm_s: confirmS, absent_run_s: this.eConfirm.absent_run_s, event: this.eConfirm.event,
      confirmed: this.eConfirm.confirmed, by_confirm: eAll, stab3: eStab3, policies: tp, suspended: !!calibCtx.suspended };
    this.last = { raw, stabilized, cReason, dReason, chosen, dBoxes, boxes, ms, e: eInfo };
    return this.last;
  }
}

function stats(a) {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
  return { mean: r(a.reduce((x, y) => x + y, 0) / a.length, 2), p50: r(q(0.5), 2), p95: r(q(0.95), 2), max: r(s[s.length - 1], 2), n: a.length };
}

const FRAME_COLUMNS = [
  't_s', 'condition', 'frame', 'interval_ms', 'model', 'frame_w', 'frame_h',
  'A_raw', 'A_stab', 'B_raw', 'B_stab', 'C_raw', 'C_stab', 'C_reason', 'D_raw', 'D_stab', 'D_reason',
  'chosen_A', 'chosen_B', 'chosen_C', 'chosen_D',
  'persons', 'confidence', 'area', 'roi_overlap', 'user_roi_overlap', 'relative_area',
  'calib_state', 'needs_recalibration', 'drift_reason',
  'profile_state', 'profile_mode', 'D_warning', 'D_warning_reason', 'D_drift_reason', 'D_drift_count', 'D_checks_largest',
  'E_raw', 'E_stab', 'E_reason', 'E_confirm_s', 'E_absent_run_s', 'E_event', 'E_stab3', 'E_conf1', 'E_conf2', 'E_conf3', 'E_conf5', 'chosen_E',
  'E_profile_state', 'E_mode', 'E_used_poses', 'E_verdicts', 'E_warning', 'E_warning_reason', 'E_drift_reason', 'E_drift_count',
  ...TIME_CANDIDATES.flatMap((p) => [`${p.key}_state`, `${p.key}_absent_s`, `${p.key}_uncertain_s`, `${p.key}_event`]), 'suspended', 'policy_ms',
  'boxes',
  'preprocess_ms', 'inference_ms', 'postprocess_ms', 'total_ms', 'A_ms', 'B_ms', 'C_ms', 'D_ms', 'D_drift_ms', 'E_ms', 'E_drift_ms', 'error',
];

// E 박스별 판정 근거 (로그용 짧은 문자열): '#0 match:profile:normal r0.95 s1.02;#1 reject:tiny r0.03 s0.4'
export function eVerdictString(vs) {
  return vs.map((v, i) => `#${i} ${v.verdict}:${v.rule} r${v.rel_area} s${v.shape}`).join(';');
}

// 박스 목록을 숫자 문자열로: 'x1 y1 x2 y2 score;...' (프레임 대비 비율, 소수 4자리). 영상 정보 아님.
export function boxesString(boxes, w, h) {
  return boxes.map((b) => [b.box[0] / w, b.box[1] / h, b.box[2] / w, b.box[3] / h, b.score].map((v) => r(v)).join(' ')).join(';');
}
const checksString = (c) => (c ? Object.entries(c.checks).map(([k, v]) => `${k}=${v ? 1 : 0}`).join(' ') : null);

// 영상 없는 테스트 로그. enabled(명시적 허용)이고 start() 후에만 기록한다.
export class TestLog {
  constructor() {
    this.enabled = false;
    this.clear();
  }

  clear() {
    this.running = false;
    this.startedAt = null;
    this.endedAt = null;
    this.condition = 'free';
    this.frames = [];
    this.events = [];   // 판정 변경, 조건 변경, 오류, 복구, 보정, 표시(mark)
    this.marks = [];
    this.prevStab = null;
    this.prevPolicy = null;
    this.prevStart = null;
    this.heap = [];
    this.meta = {};
    this.unavailable = [];   // { reason, start_s, end_s, duration_s }
    this.openUnavailable = null;
  }

  t(now = performance.now()) {
    return r((now - this.startedAt) / 1000, 3);
  }

  start(meta) {
    if (!this.enabled) throw new Error('테스트 로그 기록을 먼저 허용하세요.');
    const condition = this.condition;
    this.clear();
    this.condition = condition;
    this.running = true;
    this.startedAt = performance.now();
    this.meta = { ...meta, started_wall: new Date().toISOString() };
    this.event('test_start', { condition: this.condition });
  }

  stop() {
    if (!this.running) return;
    if (this.openUnavailable) this.unavailableEnd('test_stop');
    this.event('test_stop', {});
    this.running = false;
    this.endedAt = performance.now();
  }

  setCondition(id) {
    this.condition = id;
    if (this.running) this.event('condition', { condition: id });
  }

  event(type, data) {
    if (!this.running) return;
    this.events.push({ t_s: this.t(), type, condition: this.condition, ...data });
  }

  // 판정할 수 없는 구간(카메라 오류·추론 오류·카메라 정지). 이 구간을 지나는 추론 간격은 정상 주기 통계에서 뺀다.
  unavailableStart(reason) {
    this.prevStart = null;
    if (!this.running || this.openUnavailable) return;
    this.openUnavailable = { reason, start_s: this.t() };
    this.event('unavailable_start', { reason });
  }

  unavailableEnd(how = 'recovered') {
    if (!this.running || !this.openUnavailable) return;
    const u = { ...this.openUnavailable, end_s: this.t(), end: how };
    u.duration_s = r(u.end_s - u.start_s, 3);
    this.unavailable.push(u);
    this.openUnavailable = null;
    this.event('unavailable_end', { reason: u.reason, duration_s: u.duration_s, end: how });
  }

  mark(kind) {
    if (!this.running) return;
    const m = { t_s: this.t(), kind, condition: this.condition };
    this.marks.push(m);
    this.event('mark', { kind });
  }

  // 추론 1회 결과 기록
  frame({ startedAt, model, w, h, cmp, feats, calib, profile = null, eState = null, times, error = null, suspended = false }) {
    if (!this.running) return;
    if (!error && !suspended && this.openUnavailable) this.unavailableEnd('recovered');
    const interval = this.prevStart == null ? null : startedAt - this.prevStart;
    this.prevStart = startedAt;
    const row = {
      t_s: this.t(startedAt), condition: this.condition, frame: this.frames.length + 1, interval_ms: r(interval, 1), model,
      frame_w: w, frame_h: h,
      A_raw: cmp?.raw.A ?? null, A_stab: cmp?.stabilized.A ?? null,
      B_raw: cmp?.raw.B ?? null, B_stab: cmp?.stabilized.B ?? null,
      C_raw: cmp?.raw.C ?? null, C_stab: cmp?.stabilized.C ?? null, C_reason: cmp?.cReason ?? null,
      D_raw: cmp?.raw.D ?? null, D_stab: cmp?.stabilized.D ?? null, D_reason: cmp?.dReason ?? null,
      chosen_A: cmp?.chosen.A ?? null, chosen_B: cmp?.chosen.B ?? null, chosen_C: cmp?.chosen.C ?? null, chosen_D: cmp?.chosen.D ?? null,
      persons: feats?.persons ?? null, confidence: feats?.confidence ?? null, area: feats?.area ?? null,
      roi_overlap: feats?.roi_overlap ?? null, user_roi_overlap: feats?.user_roi_overlap ?? null, relative_area: feats?.relative_area ?? null,
      calib_state: calib.state, needs_recalibration: calib.needsRecalibration, drift_reason: calib.driftReason ?? null,
      profile_state: profile?.state ?? null, profile_mode: profile?.mode ?? null,
      D_warning: profile?.drift?.warning ?? null, D_warning_reason: profile?.drift?.warning_reason ?? null,
      D_drift_reason: profile?.drift?.reason ?? null, D_drift_count: profile?.drift?.count ?? null,
      D_checks_largest: cmp && cmp.dBoxes.length ? checksString(cmp.dBoxes.reduce((a, b) => (b.area > a.area ? b : a))) : null,
      E_raw: cmp?.raw.E ?? null, E_stab: cmp?.stabilized.E ?? null, E_reason: cmp?.e?.reason ?? null,
      E_confirm_s: cmp?.e?.confirm_s ?? null, E_absent_run_s: cmp ? r(cmp.e.absent_run_s, 3) : null, E_event: cmp?.e?.event ?? null,
      E_stab3: cmp?.e?.stab3 ?? null, E_conf1: cmp?.e?.by_confirm[1] ?? null, E_conf2: cmp?.e?.by_confirm[2] ?? null,
      E_conf3: cmp?.e?.by_confirm[3] ?? null, E_conf5: cmp?.e?.by_confirm[5] ?? null, chosen_E: cmp?.chosen.E ?? null,
      E_profile_state: eState?.state ?? null, E_mode: eState?.profile_mode ?? null, E_used_poses: eState?.used?.join(' ') || null,
      E_verdicts: cmp?.e?.boxes.length ? eVerdictString(cmp.e.boxes) : null,
      E_warning: eState?.drift?.warning ?? null, E_warning_reason: eState?.drift?.warning_reason ?? null,
      E_drift_reason: eState?.drift?.reason ?? null, E_drift_count: eState?.drift?.count ?? null,
      ...Object.fromEntries(TIME_CANDIDATES.flatMap((p) => {
        const x = cmp?.e?.policies?.[p.key];
        return [[`${p.key}_state`, x?.output ?? null], [`${p.key}_absent_s`, x ? r(x.absent_s, 3) : null],
          [`${p.key}_uncertain_s`, x ? r(x.uncertain_s, 3) : null], [`${p.key}_event`, x?.event ?? null]];
      })),
      suspended: cmp?.e?.suspended ?? null,
      policy_ms: cmp?.e?.policies ? r(Object.values(cmp.e.policies).reduce((a, x) => a + x.ms, 0), 4) : null,
      boxes: cmp ? boxesString(cmp.boxes, w, h) : null,
      preprocess_ms: r(times?.preprocess, 2), inference_ms: r(times?.inference, 2), postprocess_ms: r(times?.postprocess, 2),
      total_ms: r(times?.total, 2),
      A_ms: r(cmp?.ms.A, 3), B_ms: r(cmp?.ms.B, 3), C_ms: r(cmp?.ms.C, 3), D_ms: r(cmp?.ms.D, 3), D_drift_ms: r(profile?.driftMs, 3),
      E_ms: r(cmp?.ms.E, 3), E_drift_ms: r(eState?.driftMs, 3),
      error,
    };
    this.frames.push(row);
    if (error) this.prevStart = null; // 오류 프레임 다음 간격은 정상 주기 통계에서 뺀다
    if (cmp) {
      for (const m of METHODS) {
        const prev = this.prevStab?.[m] ?? null;
        const cur = cmp.stabilized[m];
        if (prev !== cur) this.event('decision_change', { method: m, from: prev, to: cur, raw: cmp.raw[m] });
      }
      if (cmp.e?.event === 'absent_confirmed') this.event('e_absent_confirmed', { confirm_s: cmp.e.confirm_s });
      for (const p of TIME_CANDIDATES) {
        const x = cmp.e?.policies?.[p.key];
        if (!x) continue;
        const prev = this.prevPolicy?.[p.key] ?? null;
        if (prev !== x.output) this.event('e_policy_change', { candidate: p.name, from: prev, to: x.output, raw: cmp.raw.E });
        if (x.event) this.event('e_policy_event', { candidate: p.name, event: x.event });
      }
      if (cmp.e?.policies) this.prevPolicy = Object.fromEntries(TIME_CANDIDATES.map((p) => [p.key, cmp.e.policies[p.key].output]));
      this.prevStab = { ...cmp.stabilized };
    }
    if (this.frames.length % 20 === 1 && performance.memory) this.heap.push(performance.memory.usedJSHeapSize);
  }

  // 표시(mark) 뒤 안정화 판정이 기대 상태로 처음 바뀐 시간. leave → absent, return → present.
  latencies() {
    const out = [];
    for (const m of this.marks) {
      const target = m.kind === 'leave' ? 'absent' : m.kind === 'return' ? 'present' : null;
      if (!target) continue;
      const next = this.marks.find((x) => x.t_s > m.t_s);
      const rec = { mark_t_s: m.t_s, kind: m.kind, condition: m.condition, expected: target };
      for (const meth of METHODS) {
        const rows = this.frames.filter((f) => f.t_s >= m.t_s && (!next || f.t_s < next.t_s));
        const hitStab = rows.find((f) => f[`${meth}_stab`] === target);
        const hitRaw = rows.find((f) => f[`${meth}_raw`] === target);
        const before = this.frames.filter((f) => f.t_s < m.t_s).pop();
        rec[meth] = {
          state_at_mark: before ? before[`${meth}_stab`] : null,
          raw_latency_s: hitRaw ? r(hitRaw.t_s - m.t_s, 3) : null,
          stabilized_latency_s: hitStab ? r(hitStab.t_s - m.t_s, 3) : null,
        };
      }
      for (const p of TIME_CANDIDATES) {
        const rows = this.frames.filter((f) => f.t_s >= m.t_s && (!next || f.t_s < next.t_s));
        const hit = rows.find((f) => f[`${p.key}_state`] === target);
        const before = this.frames.filter((f) => f.t_s < m.t_s).pop();
        rec[p.name] = { state_at_mark: before ? before[`${p.key}_state`] : null, latency_s: hit ? r(hit.t_s - m.t_s, 3) : null };
      }
      out.push(rec);
    }
    return out;
  }

  // STEP 9 후보별 요약: 표시 상태 비율, 유보·확인 중 구간, 확정 이벤트 수, 상태 전환 수
  policySummary(ok) {
    const out = {};
    for (const p of TIME_CANDIDATES) {
      const k = `${p.key}_state`;
      const runs = { uncertain: [], absent_pending: [], unavailable: [] };
      let cur = null, start = null, changes = 0;
      for (const x of ok) {
        if (x[k] !== cur) {
          if (cur && runs[cur]) runs[cur].push(r(x.t_s - start, 3));
          if (cur != null && x[k] != null) changes++;
          cur = x[k]; start = x.t_s;
        }
      }
      if (ok.length && cur && runs[cur]) runs[cur].push(r(ok[ok.length - 1].t_s - start, 3));
      const n = ok.length || 1;
      out[p.name] = {
        confirm_s: p.confirmS, legacy: p.legacy,
        ratio: Object.fromEntries(['present', 'absent', 'absent_pending', 'uncertain', 'unavailable'].map((s) => [s, r(ok.filter((x) => x[k] === s).length / n, 3)])),
        runs_s: Object.fromEntries(Object.entries(runs).map(([kk, v]) => [kk, { count: v.length, total: r(v.reduce((a, b) => a + b, 0), 3), max: v.length ? Math.max(...v) : 0 }])),
        absent_confirmed: ok.filter((x) => x[`${p.key}_event`] === 'absent_confirmed').length,
        present_confirmed: ok.filter((x) => x[`${p.key}_event`] === 'present_confirmed').length,
        display_changes: changes,
      };
    }
    return out;
  }

  summary() {
    const f = this.frames;
    const end = this.endedAt ?? performance.now();
    const elapsed = this.startedAt == null ? 0 : (end - this.startedAt) / 1000;
    const ok = f.filter((x) => !x.error);
    const total = ok.map((x) => x.total_ms).filter((v) => v != null);
    const tStats = stats(total);
    const busy = total.reduce((a, b) => a + b, 0) / 1000;
    const byCond = {};
    for (const c of CONDITIONS) {
      const rows = ok.filter((x) => x.condition === c.id);
      if (!rows.length) continue;
      const e = { label: c.label, expected: c.expected, frames: rows.length };
      for (const m of METHODS) {
        const raw = rows.map((x) => x[`${m}_raw`]);
        const st = rows.map((x) => x[`${m}_stab`]);
        const reasons = {};
        if (m === 'C' || m === 'D' || m === 'E') for (const x of rows) if (x[`${m}_raw`] === 'unknown' || x[`${m}_raw`] === 'unavailable') { const k = x[`${m}_reason`] ?? '-'; reasons[k] = (reasons[k] || 0) + 1; }
        e[m] = {
          unknown_reasons: reasons,
          raw_present: raw.filter((v) => v === 'present').length,
          raw_absent: raw.filter((v) => v === 'absent').length,
          unknown: raw.filter((v) => v === 'unknown' || v === 'unavailable').length,
          stab_present: st.filter((v) => v === 'present').length,
          stab_absent: st.filter((v) => v === 'absent').length,
        };
        if (m === 'E') {
          Object.assign(e.E, { raw_uncertain: raw.filter((v) => v === 'uncertain').length, stab_uncertain: st.filter((v) => v === 'uncertain').length,
            stab_absent_pending: st.filter((v) => v === 'absent_pending').length,
            stab3: { present: rows.filter((x) => x.E_stab3 === 'present').length, absent: rows.filter((x) => x.E_stab3 === 'absent').length },
            by_confirm: Object.fromEntries(CONFIRM_OPTIONS.map((c) => [c, { present: rows.filter((x) => x[`E_conf${c}`] === 'present').length,
              absent: rows.filter((x) => x[`E_conf${c}`] === 'absent').length, pending: rows.filter((x) => x[`E_conf${c}`] === 'absent_pending').length,
              uncertain: rows.filter((x) => x[`E_conf${c}`] === 'uncertain').length }])),
            policies: Object.fromEntries(TIME_CANDIDATES.map((p) => [p.name, Object.fromEntries(['present', 'absent', 'absent_pending', 'uncertain', 'unavailable']
              .map((v) => [v, rows.filter((x) => x[`${p.key}_state`] === v).length]))])) });
        }
        if (c.expected) {
          const decided = st.filter((v) => v === 'present' || v === 'absent');
          const wrong = decided.filter((v) => v !== c.expected).length;
          e[m].stab_wrong = wrong;
          e[m].stab_wrong_ratio = decided.length ? r(wrong / decided.length, 3) : null;
          e[m].note = c.expected === 'present' ? 'stab_wrong = 착석 누락' : 'stab_wrong = 빈 좌석 오탐';
          if (m === 'E') e[m].note += ' (E: 유보·확인 중·판정 불가는 decided에서 제외, 따로 집계)';
        }
      }
      byCond[c.id] = e;
    }
    const errors = {};
    for (const x of f) if (x.error) errors[x.error] = (errors[x.error] || 0) + 1;
    for (const ev of this.events) if (ev.type === 'camera_error' || ev.type === 'camera_recovered') errors[ev.type] = (errors[ev.type] || 0) + 1;
    return {
      kind: 'webcam_test_log',
      note: '실제 웹캠 테스트 로그. 숫자·상태(박스 좌표 비율 포함)만 기록하며 사진·영상·이미지 텐서·얼굴 특징·신원 정보는 없음.',
      meta: this.meta,
      elapsed_s: r(elapsed, 1),
      inference: {
        count: ok.length,
        error_frames: f.length - ok.length,
        interval_ms: stats(f.map((x) => x.interval_ms).filter((v) => v != null)),
        actual_rate_per_s: elapsed ? r(ok.length / elapsed, 3) : null,
      },
      processing_ms: tStats,
      stages_ms: {
        preprocess: stats(ok.map((x) => x.preprocess_ms).filter((v) => v != null)),
        inference: stats(ok.map((x) => x.inference_ms).filter((v) => v != null)),
        postprocess: stats(ok.map((x) => x.postprocess_ms).filter((v) => v != null)),
      },
      method_ms: Object.fromEntries([...METHODS.map((m) => [m, stats(ok.map((x) => x[`${m}_ms`]).filter((v) => v != null))]),
        ['D_drift', stats(ok.map((x) => x.D_drift_ms).filter((v) => v != null))], ['E_drift', stats(ok.map((x) => x.E_drift_ms).filter((v) => v != null))]]),
      e_states: this.eStateSummary(ok),
      e_policies: this.policySummary(ok),
      policy_ms: stats(ok.map((x) => x.policy_ms).filter((v) => v != null)),
      unavailable: {
        periods: this.unavailable,
        total_s: r(this.unavailable.reduce((a, u) => a + u.duration_s, 0), 3),
        note: '카메라 오류·추론 오류 등 판정 불가 구간. 이 구간을 지나는 추론 간격은 interval_ms 통계에서 제외.',
      },
      unknown_ratio: Object.fromEntries(METHODS.map((m) => [m, ok.length ? r(ok.filter((x) => x[`${m}_raw`] === 'unknown' || x[`${m}_raw`] === 'unavailable').length / ok.length, 3) : null])),
      d_warning_events: this.events.filter((e) => (e.type === 'recalibration_warning' || e.type === 'recalibration_warning_cleared') && e.method !== 'E').length,
      e_warning_events: { raised: this.events.filter((e) => e.type === 'recalibration_warning' && e.method === 'E').length,
        cleared: this.events.filter((e) => e.type === 'recalibration_warning_cleared' && e.method === 'E').length },
      max_fps_from_processing: tStats ? r(1000 / tStats.mean, 1) : null,
      main_thread_busy_ratio_estimate: elapsed ? r(busy / elapsed, 3) : null,
      js_heap_bytes: this.heap.length ? { min: Math.min(...this.heap), max: Math.max(...this.heap), samples: this.heap.length } : null,
      errors,
      by_condition: byCond,
      latency_after_marks: this.latencies(),
      decision_changes: this.events.filter((e) => e.type === 'decision_change').length,
    };
  }

  // E 상태 비율과 구간 길이. 유보(uncertain)가 이석 누락을 가리지 않는지 따로 본다.
  eStateSummary(ok) {
    const runs = { uncertain: [], unavailable: [], absent_pending: [] };
    let cur = null, start = null;
    const close = (t) => { if (cur && runs[cur]) runs[cur].push(r(t - start, 3)); };
    for (const x of ok) {
      const s = x.E_stab;
      if (s !== cur) { close(x.t_s); cur = s; start = x.t_s; }
    }
    if (ok.length) close(ok[ok.length - 1].t_s);
    const n = ok.length || 1;
    const count = (s) => ok.filter((x) => x.E_stab === s).length;
    return {
      ratio: Object.fromEntries(['present', 'absent', 'absent_pending', 'uncertain', 'unavailable'].map((s) => [s, r(count(s) / n, 3)])),
      raw_ratio: Object.fromEntries(['present', 'absent', 'uncertain', 'unavailable'].map((s) => [s, r(ok.filter((x) => x.E_raw === s).length / n, 3)])),
      runs_s: Object.fromEntries(Object.entries(runs).map(([k, v]) => [k, { count: v.length, total: r(v.reduce((a, b) => a + b, 0), 3), max: v.length ? Math.max(...v) : 0 }])),
      absent_confirmed_events: this.events.filter((e) => e.type === 'e_absent_confirmed').length,
      note: '구간 길이는 다음 상태가 시작된 프레임 시각까지. 카메라 오류 구간(프레임 없음)은 unavailable 기간(summary.unavailable)으로 따로 집계.',
    };
  }

  toJSON() {
    return { summary: this.summary(), events: this.events, marks: this.marks, columns: FRAME_COLUMNS, frames: this.frames };
  }

  toCSV() {
    const esc = (v) => (v == null ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
    return [FRAME_COLUMNS.join(','), ...this.frames.map((row) => FRAME_COLUMNS.map((k) => esc(row[k])).join(','))].join('\n');
  }
}

export { FRAME_COLUMNS };
