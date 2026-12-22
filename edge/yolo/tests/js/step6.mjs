// pytest(tests/test_step6.py)가 보낸 가상 박스로 browser/calibration.js·webcam_test.js를 계산해 돌려준다.
import { readFileSync } from 'node:fs';
import { calibrate, updateDrift, CALIBRATION_DEFAULTS } from '../../browser/calibration.js';
import { decideFixedArea, MethodComparator, TestLog, FRAME_COLUMNS, largestFeatures } from '../../browser/webcam_test.js';

globalThis.performance ??= { now: () => Date.now() };
const input = JSON.parse(readFileSync(0, 'utf8'));
const det = (b) => ({ x1: b.box[0], y1: b.box[1], x2: b.box[2], y2: b.box[3], score: b.score });

const drift = input.drift.map((c) => {
  const cal = calibrate(c.frames, CALIBRATION_DEFAULTS);
  return c.seq.map((boxes) => [updateDrift(cal, boxes, 640, 480, CALIBRATION_DEFAULTS), cal.drift_count, cal.drift_reason]);
});
const s = input.settings;
const fixed = input.fixed.map((boxes) => decideFixedArea(boxes.map(det), s, 640, 480).state);

// 비교기: 보정 전 C는 unknown이고 안정화에 들어가지 않는다
const cal = calibrate(input.drift[0].frames, CALIBRATION_DEFAULTS);
const cmp = new MethodComparator(3);
const seq = input.fixed.slice(0, 6).map((boxes, i) => {
  const ctx = i < 3 ? { calib: null, cfg: CALIBRATION_DEFAULTS, blocked: null } : { calib: cal, cfg: CALIBRATION_DEFAULTS, blocked: i === 5 ? '카메라 변경 - 재보정 필요' : null };
  return JSON.parse(JSON.stringify(cmp.update(boxes.map(det), s, 640, 480, ctx)));
});

// 테스트 로그: 허용 전 시작 불가, 기록 열에 영상 관련 항목 없음, 표시 뒤 지연 계산
let clock = 0;
globalThis.performance.now = () => clock;
const log = new TestLog();
let refused = false;
try { log.start({}); } catch { refused = true; }
log.enabled = true;
log.condition = 'seated_normal';
log.start({ model: 'fp32' });
const states = ['present', 'present', 'present', 'absent', 'absent', 'absent', 'absent', 'present'];
const lc = new MethodComparator(3);
states.forEach((st, i) => {
  clock = i * 500;
  if (i === 3) { log.setCondition('leave_full'); log.mark('leave'); }
  const boxes = st === 'present' ? [{ x1: 200, y1: 100, x2: 440, y2: 480, score: 0.9 }] : [];
  const c = lc.update(boxes, s, 640, 480, { calib: cal, cfg: CALIBRATION_DEFAULTS, blocked: null });
  log.frame({ startedAt: clock, model: 'fp32', w: 640, h: 480, cmp: c, feats: largestFeatures(boxes, s, 640, 480, cal),
    calib: { state: 'ok', needsRecalibration: false }, times: { preprocess: 2, inference: 40, postprocess: 1, total: 45 } });
});
clock = 4000;
log.frame({ startedAt: clock, model: 'fp32', w: 640, h: 480, cmp: null, feats: null, calib: { state: 'ok', needsRecalibration: false }, times: null, error: 'inference_error' });
log.stop();
const summary = log.summary();
process.stdout.write(JSON.stringify({
  drift, fixed, seq, refused, columns: FRAME_COLUMNS, csv_header: log.toCSV().split('\n')[0], csv_rows: log.toCSV().split('\n').length - 1,
  summary, json_keys: Object.keys(log.toJSON()),
}));
