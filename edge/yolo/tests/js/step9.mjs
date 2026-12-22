// pytest(tests/test_step9.py)가 보낸 가상 E 프레임 판정 시퀀스로 browser/seat_time_policy.js·webcam_test.js를 계산해 돌려준다.
import { readFileSync } from 'node:fs';
import { TIME_CANDIDATES, newPolicyState, updatePolicy } from '../../browser/seat_time_policy.js';
import { MethodComparator, TestLog, FRAME_COLUMNS } from '../../browser/webcam_test.js';
import { calibrateE, E_DEFAULTS } from '../../browser/seat_estate.js';
import { CALIBRATION_DEFAULTS } from '../../browser/calibration.js';
import { PROFILE_DEFAULTS } from '../../browser/seat_profile.js';

let clock = 0;
globalThis.performance = { now: () => clock };
const input = JSON.parse(readFileSync(0, 'utf8'));
const policies = {};
for (const [name, seq] of Object.entries(input.cases)) {
  policies[name] = {};
  for (const p of TIME_CANDIDATES) {
    const st = newPolicyState();
    policies[name][p.name] = seq.map(([raw, t, sus]) => {
      const x = updatePolicy(st, raw, t, p, !!sus);
      return { output: x.output, confirmed: x.confirmed, event: x.event, absent_s: x.absent_s, uncertain_s: x.uncertain_s };
    });
  }
}

// 비교기·로그: 착석 → 좌석 옆(이석 근거) 3프레임 → 탭 비활성 2프레임 → 다시 보임: 이석 1프레임 → 착석
const W = 640, H = 480;
const nb = (cx, cy, w, h) => ({ box: [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], score: 0.9 });
const normal = nb(0.48, 0.515, 0.93, 0.955), side = nb(0.8, 0.5, 0.42, 0.99);
const prof = calibrateE({ normal: Array.from({ length: 10 }, () => ({ size: [W, H], boxes: [normal] })) }, E_DEFAULTS, ['normal']);
const s = { scoreThreshold: 0.3, nmsThreshold: 0.45, roi: [0.15, 0.1, 0.85, 1.0], minOverlap: 0.5, method: 'overlap' };
const det = (b) => ({ x1: b.box[0], y1: b.box[1], x2: b.box[2], y2: b.box[3], score: b.score });
const log = new TestLog();
log.enabled = true;
log.condition = 'away_side';
log.start({ model: 'fp32' });
const cmp = new MethodComparator(3);
const step = (t, b, suspended = false) => {
  clock = t * 1000;
  const c = cmp.update([b].map(det), s, W, H, { calib: null, cfg: CALIBRATION_DEFAULTS, blocked: null, profile: null, profileCfg: PROFILE_DEFAULTS,
    profileBlocked: null, eProfile: prof, eCfg: E_DEFAULTS, eBlocked: null, eConfirmS: 3, tS: t, suspended });
  log.frame({ startedAt: clock, model: 'fp32', w: W, h: H, cmp: c, feats: null, calib: { state: 'idle', needsRecalibration: false },
    eState: null, times: { preprocess: 1, inference: 40, postprocess: 1, total: 43 }, suspended });
};
step(0, normal); step(0.5, side); step(1.0, side); step(1.5, side);
clock = 1700; log.event('page_hidden', {}); log.unavailableStart('page_hidden');
step(2.5, side, true); step(3.0, side, true);
step(3.5, side); step(4.0, normal);
log.stop();
const j = log.toJSON();
process.stdout.write(JSON.stringify({ policies, columns: FRAME_COLUMNS, frames: j.frames, events: j.events, summary: j.summary }));
