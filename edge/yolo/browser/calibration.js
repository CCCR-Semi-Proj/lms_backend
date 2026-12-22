// 사용자별 좌석 초기 보정 (실험 모드 전용). seat_calibration.py와 같은 계산을 한다.
// 박스 좌표·면적만 메모리에 두며 영상은 저장하지 않는다.

export const CALIBRATION_DEFAULTS = {
  conf: 0.3, minFrames: 3, minValid: 0.8, multiPersonMax: 0.2, maxAreaCv: 0.25, maxCenterStd: 0.08,
  darkP50: 15.0, roiMargin: 0.15, areaRatio: 0.5, minOverlap: 0.5, driftLow: 0.5, driftHigh: 2.0, driftFrames: 20,
  minorRelArea: 0.3, shiftTol: 1.33,
};

const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const pstdev = (a) => {
  const m = a.reduce((x, y) => x + y, 0) / a.length;
  return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length);
};
const r4 = (v) => Math.round(v * 1e4) / 1e4;
const size = (b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]);

// frames: [{ size: [w, h], boxes: [{ box: [x1,y1,x2,y2], score }], lighting: { p50 } }]
export function calibrate(frames, cfg = CALIBRATION_DEFAULTS) {
  const n = frames.length;
  const fail = (reason, extra = {}) => ({ status: 'failed', reason, frames: n, valid: 0, multi: 0, ...extra });
  if (n < cfg.minFrames) return fail(`프레임 부족 (${n}/${cfg.minFrames})`);
  const sizes = new Set(frames.map((f) => f.size.join('x')));
  if (sizes.size > 1) return fail('보정 중 해상도가 바뀜');
  const [w, h] = frames[0].size;
  const dark = frames.filter((f) => f.lighting && f.lighting.p50 < cfg.darkP50).length;
  if (dark > n * (1 - cfg.minValid)) return fail('영상이 너무 어두움', { frame_size: [w, h] });
  const picked = [];
  let multi = 0;
  for (const f of frames) {
    let people = f.boxes.filter((b) => b.score > cfg.conf).sort((a, b) => size(b) - size(a));
    if (people.length) people = people.filter((b) => size(b) >= size(people[0]) * cfg.minorRelArea);
    if (people.length > 1) multi++;
    else if (people.length === 1) picked.push(people[0].box);
  }
  const base = { frames: n, valid: picked.length, multi, frame_size: [w, h] };
  if (multi > n * cfg.multiPersonMax) return { status: 'failed', reason: '여러 사람이 검출됨', ...base };
  if (!picked.length || picked.length < n * cfg.minValid) return { status: 'failed', reason: '정상 착석(사람 1명) 프레임 부족', ...base };
  const areas = picked.map((b) => ((b[2] - b[0]) * (b[3] - b[1])) / (w * h));
  const heights = picked.map((b) => (b[3] - b[1]) / h);
  const cxs = picked.map((b) => (b[0] + b[2]) / 2 / w);
  const cys = picked.map((b) => (b[1] + b[3]) / 2 / h);
  const area = median(areas);
  const cv = area > 0 ? pstdev(areas) / area : Infinity;
  const cstd = Math.max(pstdev(cxs), pstdev(cys));
  const stats = { center: [r4(median(cxs)), r4(median(cys))], area: r4(area), height: r4(median(heights)), area_cv: r4(cv), center_std: r4(cstd) };
  if (cv > cfg.maxAreaCv || cstd > cfg.maxCenterStd) {
    return { status: 'failed', reason: '박스 위치·크기 변동이 커서 정상 착석을 확인할 수 없음', ...base, ...stats };
  }
  const x1 = median(picked.map((b) => b[0])) / w, y1 = median(picked.map((b) => b[1])) / h;
  const x2 = median(picked.map((b) => b[2])) / w, y2 = median(picked.map((b) => b[3])) / h;
  const mx = (x2 - x1) * cfg.roiMargin, my = (y2 - y1) * cfg.roiMargin;
  const roi = [r4(Math.max(0, x1 - mx)), r4(Math.max(0, y1 - my)), r4(Math.min(1, x2 + mx)), r4(Math.min(1, y2 + my))];
  return { status: 'ok', reason: '보정 완료', ...base, ...stats, user_roi: roi, drift_count: 0, drift_reason: null };
}

export function boxCheck(box, score, w, h, calib, cfg = CALIBRATION_DEFAULTS) {
  const [x1, y1, x2, y2] = box;
  const [rx1, ry1, rx2, ry2] = [calib.user_roi[0] * w, calib.user_roi[1] * h, calib.user_roi[2] * w, calib.user_roi[3] * h];
  const area = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const inter = Math.max(0, Math.min(x2, rx2) - Math.max(x1, rx1)) * Math.max(0, Math.min(y2, ry2) - Math.max(y1, ry1));
  const overlap = area ? inter / area : 0;
  const rel = area / (w * h) / calib.area;
  const why = [];
  if (score <= cfg.conf) why.push('score');
  if (overlap < cfg.minOverlap) why.push('user_roi');
  if (rel < cfg.areaRatio) why.push('relative_area');
  return { overlap: r4(overlap), relative_area: r4(rel), pass: !why.length, why };
}

export function decideCalibrated(boxes, w, h, calib, cfg = CALIBRATION_DEFAULTS) {
  if (!calib || calib.status !== 'ok') return { state: 'unknown', reason: calib ? calib.reason : '보정 전', boxes: [] };
  if (calib.frame_size[0] !== w || calib.frame_size[1] !== h) {
    return { state: 'unknown', reason: '해상도 변경 - 재보정 필요', boxes: [], needs_recalibration: true };
  }
  const checks = boxes.map((b) => boxCheck(b.box, b.score, w, h, calib, cfg));
  return { state: checks.some((c) => c.pass) ? 'present' : 'absent', boxes: checks };
}

// true = 재보정 권고. seat_calibration.update_drift와 같은 규칙:
// size  = 중심이 사용자 ROI 안인데 면적 비가 [driftLow, driftHigh] 밖 (거리 변경 추정)
// shift = 면적·높이 비가 기준과 비슷한데 중심이 사용자 ROI 밖 (각도·위치 변경 추정)
// 사람이 없는 프레임(자리 이탈)은 카운트를 0으로 되돌린다.
export function updateDrift(calib, boxes, w, h, cfg = CALIBRATION_DEFAULTS) {
  const people = boxes.filter((b) => b.score > cfg.conf);
  if (!people.length) {
    calib.drift_count = 0;
    calib.drift_reason = null;
    return false;
  }
  const [x1, y1, x2, y2] = people.reduce((a, b) => (size(b) > size(a) ? b : a)).box;
  const ratio = ((x2 - x1) * (y2 - y1)) / (w * h) / calib.area;
  const hratio = calib.height ? (y2 - y1) / h / calib.height : 1;
  const cx = (x1 + x2) / 2 / w, cy = (y1 + y2) / 2 / h;
  const [rx1, ry1, rx2, ry2] = calib.user_roi;
  const inside = rx1 <= cx && cx <= rx2 && ry1 <= cy && cy <= ry2;
  const t = cfg.shiftTol;
  const similar = 1 / t <= ratio && ratio <= t && 1 / t <= hratio && hratio <= t;
  let reason = null;
  if (inside && (ratio < cfg.driftLow || ratio > cfg.driftHigh)) reason = 'size';
  else if (!inside && similar) reason = 'shift';
  calib.drift_count = reason && reason === calib.drift_reason ? calib.drift_count + 1 : reason ? 1 : 0;
  calib.drift_reason = reason;
  return calib.drift_count >= cfg.driftFrames;
}
