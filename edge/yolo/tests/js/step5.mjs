// pytest(tests/test_step5.py)가 보낸 가상 영상·박스로 browser/adaptive.js, calibration.js를 계산해 돌려준다.
import { readFileSync } from 'node:fs';
import { lightingFeatures, classify, claheY, claheRgba } from '../../browser/adaptive.js';
import { calibrate, decideCalibrated, CALIBRATION_DEFAULTS } from '../../browser/calibration.js';

const input = JSON.parse(readFileSync(0, 'utf8'));
const images = input.images.map((c) => {
  const rgba = Uint8ClampedArray.from(c.rgba);
  const f = lightingFeatures(rgba, c.w, c.h);
  return {
    features: f, class: classify(f)[0],
    clahe_y: Array.from(claheY(Uint8Array.from(c.y), c.w, c.h, 2.0, 8)),
    clahe_rgba: Array.from(claheRgba(rgba, c.w, c.h, 2.0, 8)),
  };
});
const calib = input.calibration.map((c) => {
  const cfg = { ...CALIBRATION_DEFAULTS, areaRatio: c.area_ratio };
  const r = calibrate(c.frames, cfg);
  return { calib: r, decisions: c.tests.map((t) => decideCalibrated(t.boxes, t.size[0], t.size[1], r, cfg).state) };
});
process.stdout.write(JSON.stringify({ images, calib }));
