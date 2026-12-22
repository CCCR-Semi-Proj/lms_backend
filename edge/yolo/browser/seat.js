// Python preprocess.py / postprocess.py / seat.py와 같은 규칙의 브라우저 구현 (검증용).
// 입력은 BGR 순서, 0~255 값 그대로, 왼쪽 위 정렬 레터박스, 나머지는 114로 채운다.

export const PAD_VALUE = 114;
export const STRIDES = [8, 16, 32];
export const NUM_OUTPUTS = 85;
export const PERSON_CLASS_ID = 0;

// RGBA 픽셀(ImageData.data)을 cv2.resize(INTER_LINEAR)와 같은 좌표 규칙으로 늘이거나 줄여 BGR 텐서로 만든다.
// OpenCV는 uint8 보간에 고정소수점 연산을 써서 일부 픽셀이 ±1 다를 수 있다.
export function preprocess(rgba, imageW, imageH, inputH, inputW) {
  const ratio = Math.min(inputH / imageH, inputW / imageW);
  const resizedW = Math.trunc(imageW * ratio);
  const resizedH = Math.trunc(imageH * ratio);
  if (resizedW < 1 || resizedH < 1) throw new Error('이미지 비율이 너무 극단적입니다.');
  const plane = inputH * inputW;
  const tensor = new Float32Array(3 * plane).fill(PAD_VALUE);
  const scaleX = imageW / resizedW;
  const scaleY = imageH / resizedH;

  const xs = new Array(resizedW);
  for (let dx = 0; dx < resizedW; dx++) xs[dx] = srcCoord(dx, scaleX, imageW);
  for (let dy = 0; dy < resizedH; dy++) {
    const [sy, fy] = srcCoord(dy, scaleY, imageH);
    const sy1 = Math.min(sy + 1, imageH - 1);
    for (let dx = 0; dx < resizedW; dx++) {
      const [sx, fx] = xs[dx];
      const sx1 = Math.min(sx + 1, imageW - 1);
      const i00 = (sy * imageW + sx) * 4, i01 = (sy * imageW + sx1) * 4;
      const i10 = (sy1 * imageW + sx) * 4, i11 = (sy1 * imageW + sx1) * 4;
      const o = dy * inputW + dx;
      // RGBA → B, G, R 평면
      for (let c = 0; c < 3; c++) {
        const ch = 2 - c;
        const top = rgba[i00 + ch] * (1 - fx) + rgba[i01 + ch] * fx;
        const bottom = rgba[i10 + ch] * (1 - fx) + rgba[i11 + ch] * fx;
        tensor[c * plane + o] = Math.min(255, Math.max(0, Math.round(top * (1 - fy) + bottom * fy)));
      }
    }
  }
  return { tensor, letterbox: { ratio, imageH, imageW, inputH, inputW } };
}

function srcCoord(d, scale, size) {
  let f = (d + 0.5) * scale - 0.5;
  let s = Math.floor(f);
  f -= s;
  if (s < 0) { s = 0; f = 0; }
  if (s >= size - 1) { s = size - 1; f = 0; }
  return [s, f];
}

function anchors(inputH, inputW) {
  const grid = [];
  for (const stride of STRIDES) {
    const h = inputH / stride, w = inputW / stride;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) grid.push([x, y, stride]);
  }
  return grid;
}

export function personDetections(raw, letterbox, scoreThreshold, nmsThreshold) {
  const grid = anchors(letterbox.inputH, letterbox.inputW);
  if (raw.length !== grid.length * NUM_OUTPUTS) throw new Error(`출력 길이가 올바르지 않습니다: ${raw.length}`);
  const boxes = [], scores = [];
  for (let i = 0; i < grid.length; i++) {
    const o = i * NUM_OUTPUTS;
    for (let k = 0; k < NUM_OUTPUTS; k++) if (!Number.isFinite(raw[o + k])) throw new Error('출력에 NaN 또는 무한대가 있습니다.');
    const score = raw[o + 4] * raw[o + 5 + PERSON_CLASS_ID];
    if (!(score > scoreThreshold)) continue;
    const [gx, gy, s] = grid[i];
    const cx = (raw[o] + gx) * s, cy = (raw[o + 1] + gy) * s;
    const w = Math.exp(raw[o + 2]) * s, h = Math.exp(raw[o + 3]) * s;
    const r = letterbox.ratio;
    boxes.push([(cx - w / 2) / r, (cy - h / 2) / r, (cx + w / 2) / r, (cy + h / 2) / r]);
    scores.push(score);
  }
  return nms(boxes, scores, nmsThreshold).map((i) => {
    const [x1, y1, x2, y2] = boxes[i];
    const cx = (v, m) => Math.min(Math.max(v, 0), m);
    return { x1: cx(x1, letterbox.imageW), y1: cx(y1, letterbox.imageH), x2: cx(x2, letterbox.imageW), y2: cx(y2, letterbox.imageH), score: scores[i] };
  });
}

// 공식 YOLOX nms와 같은 식(좌표 +1 면적), 점수 내림차순(같으면 뒤 인덱스 우선, numpy stable argsort 역순과 같음)
export function nms(boxes, scores, iouThreshold) {
  let order = scores.map((s, i) => i).sort((a, b) => scores[a] - scores[b] || a - b).reverse();
  const area = (b) => (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
  const keep = [];
  while (order.length) {
    const i = order[0];
    keep.push(i);
    order = order.slice(1).filter((j) => {
      const w = Math.max(0, Math.min(boxes[i][2], boxes[j][2]) - Math.max(boxes[i][0], boxes[j][0]) + 1);
      const h = Math.max(0, Math.min(boxes[i][3], boxes[j][3]) - Math.max(boxes[i][1], boxes[j][1]) + 1);
      const inter = w * h;
      return inter / (area(boxes[i]) + area(boxes[j]) - inter) <= iouThreshold;
    });
  }
  return keep;
}

export const SEAT_METHODS = ['overlap', 'center'];

export function roiPixels(roi, imageW, imageH) {
  return [roi[0] * imageW, roi[1] * imageH, roi[2] * imageW, roi[3] * imageH];
}

// 사람 박스 면적 대비 ROI와 겹친 면적 비율 (seat.py overlap_ratio)
export function overlapRatio(d, roiPx) {
  const area = Math.max(0, d.x2 - d.x1) * Math.max(0, d.y2 - d.y1);
  if (area <= 0) return 0;
  const iw = Math.max(0, Math.min(d.x2, roiPx[2]) - Math.max(d.x1, roiPx[0]));
  const ih = Math.max(0, Math.min(d.y2, roiPx[3]) - Math.max(d.y1, roiPx[1]));
  return (iw * ih) / area;
}

// 박스 중심점이 ROI 안(경계 포함)에 있는지 (seat.py center_in_roi)
export function centerInRoi(d, roiPx) {
  const cx = (d.x1 + d.x2) / 2, cy = (d.y1 + d.y2) / 2;
  return roiPx[0] <= cx && cx <= roiPx[2] && roiPx[1] <= cy && cy <= roiPx[3];
}

export function inSeat(d, roiPx, minOverlap, method = 'overlap') {
  if (method === 'overlap') return overlapRatio(d, roiPx) >= minOverlap;
  if (method === 'center') return Math.max(0, d.x2 - d.x1) * Math.max(0, d.y2 - d.y1) > 0 && centerInRoi(d, roiPx);
  throw new Error(`알 수 없는 판정 방식입니다: ${method}`);
}

// seat.py decide와 같은 규칙
export function decide(dets, roi, imageW, imageH, minOverlap, method = 'overlap') {
  if (!(minOverlap > 0 && minOverlap <= 1)) throw new Error('min_overlap은 0 초과 1 이하여야 합니다.');
  if (!SEAT_METHODS.includes(method)) throw new Error(`알 수 없는 판정 방식입니다: ${method}`);
  const roiPx = roiPixels(roi, imageW, imageH);
  const inside = dets.filter((d) => inSeat(d, roiPx, minOverlap, method));
  return {
    state: inside.length ? 'present' : 'absent',
    confidence: inside.length ? Math.max(...inside.map((d) => d.score)) : null,
    persons_in_seat: inside.length,
    persons_total: dets.length,
  };
}

// config.json → 판정 설정. settings.py parse_settings와 같은 범위 검사를 한다.
export function settingsFromConfig(cfg) {
  return validateSettings({
    scoreThreshold: cfg.detection.score_threshold,
    nmsThreshold: cfg.detection.nms_threshold,
    roi: [...cfg.seat.roi],
    minOverlap: cfg.seat.min_overlap,
    method: cfg.seat.method ?? 'overlap',
  });
}

export function validateSettings(s) {
  const num = (v) => typeof v === 'number' && Number.isFinite(v);
  if (!num(s.scoreThreshold) || s.scoreThreshold < 0 || s.scoreThreshold >= 1) throw new Error('confidence 임계값은 0 이상 1 미만이어야 합니다.');
  if (!num(s.nmsThreshold) || s.nmsThreshold <= 0 || s.nmsThreshold > 1) throw new Error('NMS 임계값은 0 초과 1 이하여야 합니다.');
  if (!Array.isArray(s.roi) || s.roi.length !== 4 || !s.roi.every((v) => num(v) && v >= 0 && v <= 1)) throw new Error('좌석 ROI는 0~1 비율 네 개여야 합니다.');
  if (s.roi[0] >= s.roi[2] || s.roi[1] >= s.roi[3]) throw new Error('좌석 ROI는 x1 < x2, y1 < y2여야 합니다.');
  if (!num(s.minOverlap) || s.minOverlap <= 0 || s.minOverlap > 1) throw new Error('최소 겹침 비율은 0 초과 1 이하여야 합니다.');
  if (!SEAT_METHODS.includes(s.method)) throw new Error(`알 수 없는 판정 방식입니다: ${s.method}`);
  return s;
}
