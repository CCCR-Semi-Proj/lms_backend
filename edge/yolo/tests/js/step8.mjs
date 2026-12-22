// pytest(tests/test_step8.py)가 보낸 가상 박스로 browser/seat_estate.js·webcam_test.js를 계산해 돌려준다.
import { readFileSync } from 'node:fs';
import { calibrateE, decideE, updateConfirm, newConfirmState, updateEDrift, newEDriftState, E_DEFAULTS, CONFIRM_OPTIONS, ECalibrator } from '../../browser/seat_estate.js';
import { MethodComparator, TestLog, FRAME_COLUMNS, largestFeatures } from '../../browser/webcam_test.js';
import { CALIBRATION_DEFAULTS } from '../../browser/calibration.js';
import { PROFILE_DEFAULTS } from '../../browser/seat_profile.js';

let clock = 0;
globalThis.performance = { now: () => clock };
const input = JSON.parse(readFileSync(0, 'utf8'));
const W = 640, H = 480;

const profiles = {}, decisions = {};
for (const [name, c] of Object.entries(input.cases)) {
  profiles[name] = calibrateE(c.frames, E_DEFAULTS, c.requested);
  if (profiles[name].status === 'ok') decisions[name] = input.probes.map((b) => decideE(b, W, H, profiles[name], E_DEFAULTS));
}
const confirm = {};
for (const c of CONFIRM_OPTIONS) {
  const st = newConfirmState();
  confirm[c] = input.confirm.map(([raw, t]) => ({ ...updateConfirm(st, raw, t, c, E_DEFAULTS.dtCapS) }));
}
const dst = newEDriftState();
const drift = input.drift.map((b) => ({ ...updateEDrift(dst, b, W, H, profiles.far, E_DEFAULTS) }));

// 보정 흐름 (ECalibrator): 시계를 직접 움직인다
const f = input.flow;
const feed = (cal, fr, n) => { for (let i = 0; i < n; i++) { clock += 500; cal.frame(fr.boxes, W, H, clock); } };
const wait = (cal) => { clock += cal.waitMs; };
const snap = (cal) => JSON.parse(JSON.stringify({ ...cal.summary(clock), mode: cal.profile?.mode ?? null }));
const c1 = new ECalibrator(E_DEFAULTS);
c1.start('single', [], clock); wait(c1); feed(c1, f.normal, 10);
const c2 = new ECalibrator(E_DEFAULTS);
c2.start('multi', ['head_down', 'lean_back', 'lean_side'], clock);
wait(c2); feed(c2, f.normal, 10);
c2.skip(clock);                                  // 고개 숙임 건너뜀
wait(c2); feed(c2, f.lean_back, 6);
wait(c2); feed(c2, f.bad_side, 6);               // 좌우 기울임: 사람 박스 없음 → 실패
const multiFirst = snap(c2);
c2.retryMissing(clock);
wait(c2); feed(c2, f.head_down, 6);
wait(c2); feed(c2, f.lean_side, 6);
const afterRetry = snap(c2);
const c3 = new ECalibrator(E_DEFAULTS);
c3.start('multi', ['lean_back'], clock); wait(c3); feed(c3, f.twin, 10);
const flow = { single: snap(c1), multi_first: multiFirst, after_retry: afterRetry, normal_fail: snap(c3),
  event_types: [...new Set([...c1.events, ...c2.events, ...c3.events].map((e) => e.type))] };

// 비교기·로그: 보정 전 → 착석 → 의자 뒤(이석 후보) → 카메라 오류 3초(일시 정지) → 이석 후보 계속 → 확정 → 가장자리(유보)
const s = { scoreThreshold: 0.3, nmsThreshold: 0.45, roi: [0.15, 0.1, 0.85, 1.0], minOverlap: 0.5, method: 'overlap' };
const det = (b) => ({ x1: b.box[0], y1: b.box[1], x2: b.box[2], y2: b.box[3], score: b.score });
const ctx = (p, t) => ({ calib: null, cfg: CALIBRATION_DEFAULTS, blocked: null, profile: null, profileCfg: PROFILE_DEFAULTS, profileBlocked: null,
  eProfile: p, eCfg: E_DEFAULTS, eBlocked: null, eConfirmS: 2.5, tS: t });
const log = new TestLog();
log.enabled = true;
log.condition = 'away_behind';
clock = 0;
log.start({ model: 'fp32' });
const lc = new MethodComparator(3);
const comparator = [];
let absentRunAfterError = null;
const step = (t, fr, p) => {
  clock = t * 1000;
  const c = lc.update(fr.boxes.map(det), s, W, H, ctx(p, t));
  comparator.push(JSON.parse(JSON.stringify(c)));
  log.frame({ startedAt: clock, model: 'fp32', w: W, h: H, cmp: c, feats: largestFeatures(fr.boxes.map(det), s, W, H, null),
    calib: { state: 'idle', needsRecalibration: false }, profile: null,
    eState: { state: p ? 'ok' : 'idle', profile_mode: p?.mode ?? null, used: p?.used_poses ?? [], drift: newEDriftState(), driftMs: 0.01 },
    times: { preprocess: 2, inference: 40, postprocess: 1, total: 45 } });
};
const P = profiles.single;
step(0, f.normal, null);
step(0.5, f.normal, P);
step(1.0, f.behind, P);
step(1.5, f.behind, P);
clock = 1600; log.unavailableStart('camera_error: 오류 흉내'); lc.reset();
step(4.6, f.behind, P);
step(5.1, f.behind, P);
absentRunAfterError = lc.last.e.absent_run_s;
step(5.6, f.behind, P);
step(6.1, f.behind, P);
step(6.6, f.behind, P);
step(7.1, f.edge, P);
log.stop();
const summary = log.summary();
process.stdout.write(JSON.stringify({ profiles, decisions, confirm, drift, flow, comparator, summary, columns: FRAME_COLUMNS,
  by_condition: summary.by_condition, absent_run_after_error: absentRunAfterError }));
