// 조명 분석과 밝기 복원 전처리 (실험 모드 전용). adaptive_preprocess.py와 같은 기준을 쓴다.
// 영상은 메모리에서만 처리하며 저장하거나 전송하지 않는다. OpenCV.js 없이 순수 JS로 구현한다.

export const ANALYSIS_WIDTH = 160;
export const BRIGHT_Y = 230;
export const DARK_Y = 40;
export const LIGHTING_RULE = { dimP50: 60, backlightBrightRatio: 0.15, margin: 0.15 };

// OpenCV YCrCb의 Y (8비트, 반올림)
const luma = (r, g, b) => Math.round(0.299 * r + 0.587 * g + 0.114 * b);

function percentile(sorted, q) {
  // numpy.percentile 기본(linear)
  const pos = (sorted.length - 1) * (q / 100);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// RGBA 프레임을 너비 160으로 면적 평균 축소한 뒤 Y를 구한다(정수배 축소일 때 cv2.INTER_AREA와 같음).
export function smallLuma(rgba, w, h, width = ANALYSIS_WIDTH) {
  const sh = Math.max(1, Math.round((h * width) / w));
  const out = new Float32Array(width * sh);
  for (let j = 0; j < sh; j++) {
    const y0 = Math.floor((j * h) / sh), y1 = Math.max(y0 + 1, Math.floor(((j + 1) * h) / sh));
    for (let i = 0; i < width; i++) {
      const x0 = Math.floor((i * w) / width), x1 = Math.max(x0 + 1, Math.floor(((i + 1) * w) / width));
      let r = 0, g = 0, b = 0;
      for (let y = y0; y < y1; y++) {
        let p = (y * w + x0) * 4;
        for (let x = x0; x < x1; x++, p += 4) { r += rgba[p]; g += rgba[p + 1]; b += rgba[p + 2]; }
      }
      const n = (y1 - y0) * (x1 - x0);
      out[j * width + i] = luma(Math.round(r / n), Math.round(g / n), Math.round(b / n));
    }
  }
  return { y: out, w: width, h: sh };
}

export function lightingFeatures(rgba, w, h, roi = [0.15, 0.1, 0.85, 1.0]) {
  const { y, w: sw, h: sh } = smallLuma(rgba, w, h);
  const sorted = Float32Array.from(y).sort();
  let sum = 0, bright = 0, dark = 0, inS = 0, inN = 0;
  const rx1 = Math.trunc(roi[0] * sw), ry1 = Math.trunc(roi[1] * sh), rx2 = Math.trunc(roi[2] * sw), ry2 = Math.trunc(roi[3] * sh);
  for (let j = 0; j < sh; j++) {
    for (let i = 0; i < sw; i++) {
      const v = y[j * sw + i];
      sum += v;
      if (v >= BRIGHT_Y) bright++;
      if (v <= DARK_Y) dark++;
      if (i >= rx1 && i < rx2 && j >= ry1 && j < ry2) { inS += v; inN++; }
    }
  }
  const n = y.length;
  const outN = n - inN;
  const r2 = (v) => Math.round(v * 100) / 100;
  return {
    mean: r2(sum / n),
    p5: percentile(sorted, 5),
    p50: percentile(sorted, 50),
    p95: percentile(sorted, 95),
    bright_ratio: Math.round((bright / n) * 1e4) / 1e4,
    dark_ratio: Math.round((dark / n) * 1e4) / 1e4,
    roi_mean: inN ? r2(inS / inN) : null,
    outside_mean: outN ? r2((sum - inS) / outN) : null,
  };
}

export function classify(f, rule = LIGHTING_RULE) {
  const near = (v, t) => Math.abs(v - t) <= Math.abs(t) * rule.margin;
  if (near(f.p50, rule.dimP50)) return ['uncertain', 'p50가 dim 기준 근처'];
  if (f.p50 < rule.dimP50) return ['dim', 'p50 낮음'];
  if (near(f.bright_ratio, rule.backlightBrightRatio)) return ['uncertain', '밝은 픽셀 비율이 기준 근처'];
  if (f.bright_ratio >= rule.backlightBrightRatio) return ['backlight', '밝은 픽셀(Y≥230) 비율 높음'];
  return ['normal', 'dim·하이라이트 조건 아님'];
}

// ---- CLAHE (OpenCV createCLAHE와 같은 계산: 타일 히스토그램 자르기·재분배, 양선형 보간) ----

function tileLuts(Y, w, h, tilesX, tilesY, clipLimit) {
  const tw = Math.floor(w / tilesX), th = Math.floor(h / tilesY);
  const area = tw * th;
  const clip = Math.max(Math.trunc((clipLimit * area) / 256), 1);
  const scale = 255 / area;
  const luts = new Uint8Array(tilesX * tilesY * 256);
  const hist = new Int32Array(256);
  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      hist.fill(0);
      for (let y = ty * th; y < (ty + 1) * th; y++) {
        let p = y * w + tx * tw;
        for (let x = 0; x < tw; x++) hist[Y[p++]]++;
      }
      let clipped = 0;
      for (let i = 0; i < 256; i++) if (hist[i] > clip) { clipped += hist[i] - clip; hist[i] = clip; }
      const batch = Math.trunc(clipped / 256);
      let residual = clipped - batch * 256;
      for (let i = 0; i < 256; i++) hist[i] += batch;
      if (residual) {
        const step = Math.max(Math.trunc(256 / residual), 1);
        for (let i = 0; i < 256 && residual > 0; i += step, residual--) hist[i]++;
      }
      const base = (ty * tilesX + tx) * 256;
      let s = 0;
      for (let i = 0; i < 256; i++) {
        s += hist[i];
        luts[base + i] = Math.min(255, Math.max(0, Math.round(s * scale)));
      }
    }
  }
  return { luts, tw, th };
}

// Y 평면에 CLAHE. 크기가 타일 수로 나누어떨어지지 않으면 오른쪽·아래를 반사(reflect101)로 채워 계산한다(OpenCV 방식).
export function claheY(Y, w, h, clipLimit = 2.0, tiles = 8) {
  let src = Y, pw = w, ph = h;
  if (w % tiles || h % tiles) {
    // OpenCV와 같게: 한쪽만 나누어떨어지지 않아도 양쪽 모두 (tiles - 나머지)만큼 채운다(나머지 0이면 타일 하나만큼)
    pw = w + tiles - (w % tiles);
    ph = h + tiles - (h % tiles);
    src = new Uint8Array(pw * ph);
    const refl = (v, n) => (v < n ? v : 2 * n - 2 - v);
    for (let y = 0; y < ph; y++) {
      const sy = refl(y, h);
      for (let x = 0; x < pw; x++) src[y * pw + x] = Y[sy * w + refl(x, w)];
    }
  }
  const { luts, tw, th } = tileLuts(src, pw, ph, tiles, tiles, clipLimit);
  const out = new Uint8Array(w * h);
  const invW = 1 / tw, invH = 1 / th;
  for (let y = 0; y < h; y++) {
    const tyf = y * invH - 0.5;
    let ty1 = Math.floor(tyf), ty2 = ty1 + 1;
    const ya = tyf - ty1;
    ty1 = Math.max(ty1, 0); ty2 = Math.min(ty2, tiles - 1);
    for (let x = 0; x < w; x++) {
      const txf = x * invW - 0.5;
      let tx1 = Math.floor(txf), tx2 = tx1 + 1;
      const xa = txf - tx1;
      tx1 = Math.max(tx1, 0); tx2 = Math.min(tx2, tiles - 1);
      const v = Y[y * w + x];
      const a = luts[(ty1 * tiles + tx1) * 256 + v], b = luts[(ty1 * tiles + tx2) * 256 + v];
      const c = luts[(ty2 * tiles + tx1) * 256 + v], d = luts[(ty2 * tiles + tx2) * 256 + v];
      const r = (a * (1 - xa) + b * xa) * (1 - ya) + (c * (1 - xa) + d * xa) * ya;
      out[y * w + x] = Math.min(255, Math.max(0, Math.round(r)));
    }
  }
  return out;
}

// RGBA 프레임에 Y 채널 CLAHE를 적용한 새 RGBA를 돌려준다. 색차(Cr/Cb)는 유지(각 채널에 Y 변화량을 더함).
export function claheRgba(rgba, w, h, clipLimit = 2.0, tiles = 8) {
  const Y = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < Y.length; i++, p += 4) Y[i] = luma(rgba[p], rgba[p + 1], rgba[p + 2]);
  const Y2 = claheY(Y, w, h, clipLimit, tiles);
  const out = new Uint8ClampedArray(rgba.length);
  for (let i = 0, p = 0; i < Y.length; i++, p += 4) {
    const dy = Y2[i] - Y[i];
    out[p] = rgba[p] + dy; out[p + 1] = rgba[p + 1] + dy; out[p + 2] = rgba[p + 2] + dy; out[p + 3] = 255;
  }
  return out;
}

// 정책: 조명 분류별 전처리. uncertain·normal·오류는 원본.
export const POLICIES = {
  none: {},
  clahe_all: { '*': 'clahe' },
  adaptive: { dim: 'clahe', backlight: 'clahe' },
};

export function choose(policy, lighting) {
  const p = POLICIES[policy] || {};
  return p['*'] || p[lighting] || 'none';
}

// 조명 분류 전환을 안정화한다: 같은 새 분류가 연속 `hold`번 나와야 바꾼다.
export class LightingTracker {
  constructor(hold = 3) { this.hold = hold; this.current = null; this.candidate = null; this.count = 0; }
  update(label) {
    if (this.current === null) { this.current = label; return { label, changed: true }; }
    if (label === this.current) { this.candidate = null; this.count = 0; return { label, changed: false }; }
    if (label === this.candidate) this.count++; else { this.candidate = label; this.count = 1; }
    if (this.count >= this.hold) { this.current = label; this.candidate = null; this.count = 0; return { label, changed: true }; }
    return { label: this.current, changed: false, pending: this.candidate, pendingCount: this.count };
  }
}
