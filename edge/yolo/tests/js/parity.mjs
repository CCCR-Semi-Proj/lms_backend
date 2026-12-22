// pytest(tests/test_js_parity.py)가 보낸 사례를 browser/*.js로 계산해 돌려준다.
import { readFileSync } from 'node:fs';
import { decide, overlapRatio, centerInRoi, roiPixels, settingsFromConfig } from '../../browser/seat.js';
import { SeatStabilizer, maxAddedDelayMs } from '../../browser/stabilizer.js';

const input = JSON.parse(readFileSync(0, 'utf8'));
const seat = input.seat.map((c) => {
  const roiPx = roiPixels(c.roi, c.w, c.h);
  return {
    decision: decide(c.dets, c.roi, c.w, c.h, c.min_overlap, c.method),
    overlaps: c.dets.map((d) => overlapRatio(d, roiPx)),
    centers: c.dets.map((d) => centerInRoi(d, roiPx)),
  };
});
const stabilizer = input.stabilizer.map((c) => {
  const s = new SeatStabilizer(c.window);
  return {
    states: c.frames.map((f) => (f === 'reset' ? (s.reset(), null) : s.update(f))),
    delay: maxAddedDelayMs(c.window, c.interval_ms),
  };
});
const configs = input.configs.map((c) => {
  try {
    const s = settingsFromConfig(c);
    return { ok: true, method: s.method };
  } catch {
    return { ok: false };
  }
});
process.stdout.write(JSON.stringify({ seat, stabilizer, configs }));
