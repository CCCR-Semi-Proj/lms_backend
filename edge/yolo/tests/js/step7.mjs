// pytest(tests/test_step7.py)가 보낸 가상 박스로 browser/seat_profile.js·webcam_test.js를 계산해 돌려준다.
import { readFileSync } from 'node:fs';
import { calibrateProfile, decideProfile, updateProfileDrift, newDriftState, PROFILE_DEFAULTS } from '../../browser/seat_profile.js';
import { MethodComparator, TestLog, FRAME_COLUMNS, largestFeatures, boxesString } from '../../browser/webcam_test.js';
import { CALIBRATION_DEFAULTS } from '../../browser/calibration.js';

let clock = 0;
globalThis.performance = { now: () => clock };
const input = JSON.parse(readFileSync(0, 'utf8'));
const W = 640, H = 480;

const profiles = {}, decisions = {};
for (const [name, fr] of Object.entries(input.cases)) {
  profiles[name] = calibrateProfile(fr, PROFILE_DEFAULTS);
  if (profiles[name].status === 'ok') decisions[name] = input.probes.map((b) => decideProfile(b, W, H, profiles[name], PROFILE_DEFAULTS));
}
const st = newDriftState();
const drift = input.drift.map((b) => ({ ...updateProfileDrift(st, b, W, H, profiles.multi, PROFILE_DEFAULTS) }));

// 비교기: D 보정 전 unknown → 착석 → 좌석 밖 → 착석
const s = { scoreThreshold: 0.3, nmsThreshold: 0.45, roi: [0.15, 0.1, 0.85, 1.0], minOverlap: 0.5, method: 'overlap' };
const det = (b) => ({ x1: b.box[0], y1: b.box[1], x2: b.box[2], y2: b.box[3], score: b.score });
const seated = input.probes[0], outside = input.probes[3];
const cmpObj = new MethodComparator(3);
const ctx = (p) => ({ calib: null, cfg: CALIBRATION_DEFAULTS, blocked: null, profile: p, profileCfg: PROFILE_DEFAULTS, profileBlocked: null });
const comparator = [[seated, null], [seated, profiles.multi], [outside, profiles.multi], [seated, profiles.multi]]
  .map(([b, p]) => JSON.parse(JSON.stringify(cmpObj.update(b.map(det), s, W, H, ctx(p)))));

// 로그: 정상 4프레임(500 ms) → 카메라 오류 3초 → 복구 후 2프레임
const log = new TestLog();
log.enabled = true;
log.condition = 'seated_normal';
log.start({ model: 'fp32' });
const lc = new MethodComparator(3);
const frame = (p) => {
  const c = lc.update(seated.map(det), s, W, H, ctx(p));
  log.frame({ startedAt: clock, model: 'fp32', w: W, h: H, cmp: c, feats: largestFeatures(seated.map(det), s, W, H, null),
    calib: { state: 'idle', needsRecalibration: false }, profile: { state: p ? 'ok' : 'idle', mode: p?.mode ?? null, drift: newDriftState(), driftMs: 0.01 },
    times: { preprocess: 2, inference: 40, postprocess: 1, total: 45 } });
};
[null, profiles.multi, profiles.multi, profiles.multi].forEach((p, i) => { clock = i * 500; frame(p); });
clock = 1600; log.unavailableStart('camera_error: 오류 흉내');
clock = 4600; frame(profiles.multi);  // 복구 후 첫 프레임: 구간 종료, 간격 제외
clock = 5100; frame(profiles.multi);
log.stop();
const summary = log.summary();
process.stdout.write(JSON.stringify({
  profiles, decisions, drift, comparator, summary, columns: FRAME_COLUMNS, by_condition: summary.by_condition,
  boxes_string: boxesString([{ box: [320, 120, 480, 360], score: 0.9 }], W, H),
}));
