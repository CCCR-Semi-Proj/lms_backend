// 브라우저 WASM 정식 평가 (evaluate.py와 같은 기준, 프레임별 판정, 안정화 없음).
// 매니페스트와 사진은 사용자가 고른 로컬 파일에서 읽는다. 서버로 보내거나 저장하지 않는다.
// 결과(JSON)에는 지표와 행 번호별 판정만 담고 사진은 담지 않는다.
import * as ort from '/browser/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs';
import { preprocess, personDetections, decide, settingsFromConfig } from './seat.js';
import { lightingFeatures, classify, claheRgba, choose } from './adaptive.js';

const params = new URLSearchParams(location.search);
ort.env.wasm.numThreads = Number(params.get('threads') || 1);
ort.env.wasm.wasmPaths = '/browser/node_modules/onnxruntime-web/dist/';

export const COLUMNS = ['image_path', 'photographer_id', 'session_id', 'label', 'lighting', 'condition', 'consent', 'split'];
const REQUIRED = { seated: 100, empty: 100 }; // dataset.py REQUIRED_COUNTS의 evaluation 값
const FIRST_PASS = { seated: 50, empty: 50 }; // dataset.py FIRST_PASS_COUNTS의 evaluation 값
export const MODELS = {
  fp32: '/models/yolox_nano_fp32.onnx',
  int8: '/models/yolox_nano_int8.onnx',
  int8_firstpass: '/models/yolox_nano_int8_firstpass.onnx',
  int8_step4_candidate: '/models/yolox_nano_int8_step4_candidate.onnx',
  int8_step4_qoperator: '/models/step4/e9_qoperator_fp32stem_d20.onnx',
  int8_step4_fp32stem_d2: '/models/step4/e5_minmax_fp32stem_d2.onnx',
  int8_step4_floatsilu: '/models/step4/e10_fp32stem_d20_floatsilu.onnx',
  int8_webcam5_tmp: '/models/yolox_nano_int8_webcam5_tmp.onnx',
  int8_tmp: '/models/yolox_nano_int8_tmp.onnx',
};

// RFC 4180 CSV (따옴표 안 쉼표·줄바꿈 처리)
export function parseCsv(text) {
  const rows = [];
  let row = [], field = '', quoted = false;
  text = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; } else if (c === '"') quoted = false; else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ',') { row.push(field); field = ''; } else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); rows.push(row); row = []; field = '';
    } else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows.filter((r) => r.some((v) => v.trim()));
}

// evaluation split 행만 고른다. 형식 오류가 있으면 실행하지 않는다.
// 회차 분리·중복 사진 등 전체 검사는 Python dataset.py가 맡는다.
export function evaluationRows(text) {
  const [header, ...body] = parseCsv(text);
  const missing = COLUMNS.filter((c) => !(header || []).map((h) => h.trim()).includes(c));
  if (missing.length) throw new Error(`필수 열이 없습니다: ${missing.join(', ')}`);
  const idx = Object.fromEntries(header.map((h, i) => [h.trim(), i]));
  const errors = [], rows = [], seen = new Set();
  body.forEach((r, i) => {
    const row = Object.fromEntries(COLUMNS.map((c) => [c, (r[idx[c]] || '').trim()]));
    const line = i + 2;
    if (row.split !== 'evaluation') return;
    const path = row.image_path.replace(/\\/g, '/');
    if (!path || path.startsWith('/') || path.split('/').includes('..')) errors.push(`${line}행: image_path는 상대 경로여야 합니다`);
    if (!['seated', 'empty'].includes(row.label)) errors.push(`${line}행: label 오류`);
    if (row.consent !== 'yes') errors.push(`${line}행: 사용 동의 없음`);
    if (seen.has(path)) errors.push(`${line}행: 같은 사진 경로 중복`);
    seen.add(path);
    rows.push({ row: line, path, label: row.label, lighting: row.lighting, session_id: row.session_id,
      tags: row.condition.split(';').filter(Boolean) });
  });
  return { rows, errors };
}

const ratio = (n, d) => (d === 0 ? null : Math.round((n / d) * 1e4) / 1e4);
// evaluate.py confusion()과 같은 항목·계산
export function confusion(pairs) {
  const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
  for (const [y, p] of pairs) c[y ? (p ? 'tp' : 'fn') : (p ? 'fp' : 'tn')]++;
  const tpr = ratio(c.tp, c.tp + c.fn), tnr = ratio(c.tn, c.tn + c.fp);
  return {
    ...c, missed_seated: c.fn, precision: ratio(c.tp, c.tp + c.fp), recall: ratio(c.tp, c.tp + c.fn),
    f1: ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn), accuracy: ratio(c.tp + c.tn, pairs.length),
    balanced_accuracy: tpr === null || tnr === null ? null : Math.round(((tpr + tnr) / 2) * 1e4) / 1e4,
    present_to_absent_rate: ratio(c.fn, c.tp + c.fn), absent_to_present_rate: ratio(c.fp, c.fp + c.tn),
    count: pairs.length,
  };
}

// numpy.percentile(linear)과 같은 방식
function percentile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}
export function statsMs(values) {
  const s = [...values].sort((a, b) => a - b);
  const r = (v) => Math.round(v * 1000) / 1000;
  return { mean: r(s.reduce((a, b) => a + b, 0) / s.length), p50: r(percentile(s, 0.5)), p95: r(percentile(s, 0.95)), min: r(s[0]), max: r(s[s.length - 1]) };
}

async function sha256(buffer) {
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
  return [...d].map((b) => b.toString(16).padStart(2, '0')).join('');
}

async function decode(file) {
  const bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const canvas = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = canvas.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const out = { data: ctx.getImageData(0, 0, bmp.width, bmp.height).data, w: bmp.width, h: bmp.height };
  bmp.close();
  return out;
}

function environment() {
  return {
    userAgent: navigator.userAgent,
    ort: ort.env.versions,
    backend: 'wasm',
    numThreads: ort.env.wasm.numThreads,
    crossOriginIsolated: self.crossOriginIsolated,
    hardwareConcurrency: navigator.hardwareConcurrency,
  };
}

// files: [{ path: '매니페스트 기준 상대 경로', file: Blob }]
// policy: 영상 전처리 정책(STEP 5 실험, adaptive.js). none이면 기존과 같다.
export async function evaluate({ manifestText, manifestBytes, files, models, warmup = 5, firstPass = false, policy = 'none', onProgress = () => {} }) {
  const config = await (await fetch('/config.json')).json();
  const s = settingsFromConfig(config);
  const [ih, iw] = config.model.input_size;
  const { rows, errors } = evaluationRows(manifestText);
  const byPath = new Map(files.map((f) => [f.path, f.file]));
  const missing = rows.filter((r) => !byPath.has(r.path)).map((r) => `${r.row}행: 사진 파일을 찾지 못했습니다`);
  if (errors.length || missing.length) throw new Error([...errors, ...missing].slice(0, 20).join('\n'));
  if (!rows.length) throw new Error('evaluation split 행이 없습니다.');
  const counts = { seated: rows.filter((r) => r.label === 'seated').length, empty: rows.filter((r) => r.label === 'empty').length };
  const need = firstPass ? FIRST_PASS : REQUIRED;
  const countsOk = counts.seated >= need.seated && counts.empty >= need.empty;
  const tmp = models.some((m) => m.includes('tmp'));

  const results = [], details = {};
  for (const name of models) {
    onProgress(`${name} 로딩`);
    const f0 = performance.now();
    const res = await fetch(MODELS[name]);
    if (!res.ok) throw new Error(`${name} 모델이 없습니다 (${res.status})`);
    const bytes = await res.arrayBuffer();
    const fetchMs = performance.now() - f0;
    const digest = await sha256(bytes);
    const t0 = performance.now();
    const session = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    const loadMs = performance.now() - t0;
    const input = session.inputNames[0], output = session.outputNames[0];

    // 워밍업: 첫 사진으로 반복 (측정에서 제외)
    const first = await decode(byPath.get(rows[0].path));
    const { tensor: wt } = preprocess(first.data, first.w, first.h, ih, iw);
    const warmupMs = [];
    for (let i = 0; i < warmup; i++) {
      const w0 = performance.now();
      await session.run({ [input]: new ort.Tensor('float32', wt, [1, 3, ih, iw]) });
      warmupMs.push(Math.round((performance.now() - w0) * 10) / 10);
    }

    const pairs = [], byLighting = {}, byCondition = {}, timing = { lighting: [], image_preprocess: [], preprocess: [], inference: [], postprocess: [], total: [] }, perImage = [];
    let unreadable = 0;
    for (const [k, r] of rows.entries()) {
      if (k % 10 === 0) onProgress(`${name} ${k}/${rows.length}`);
      let img;
      try {
        img = await decode(byPath.get(r.path)); // 디코딩은 시간 측정에서 제외 (benchmark.py와 같음)
      } catch {
        unreadable++;
        continue;
      }
      const a0 = performance.now();
      let lighting = 'none', method = 'none', pixels = img.data;
      if (policy !== 'none') {
        try {
          lighting = classify(lightingFeatures(img.data, img.w, img.h))[0];
        } catch { lighting = 'error'; }
        method = choose(policy, lighting);
      }
      const a1 = performance.now();
      if (method === 'clahe') pixels = claheRgba(img.data, img.w, img.h, 2.0, 8);
      const a = performance.now();
      const { tensor, letterbox } = preprocess(pixels, img.w, img.h, ih, iw);
      const b = performance.now();
      const raw = (await session.run({ [input]: new ort.Tensor('float32', tensor, [1, 3, ih, iw]) }))[output].data;
      const c = performance.now();
      const dets = personDetections(raw, letterbox, s.scoreThreshold, s.nmsThreshold);
      const d = decide(dets, s.roi, img.w, img.h, s.minOverlap, s.method);
      const e = performance.now();
      timing.lighting.push(a1 - a0); timing.image_preprocess.push(a - a1);
      timing.preprocess.push(b - a); timing.inference.push(c - b); timing.postprocess.push(e - c); timing.total.push(e - a0);
      const pair = [r.label === 'seated', d.state === 'present'];
      pairs.push(pair);
      (byLighting[r.lighting] ??= []).push(pair);
      for (const t of r.tags.length ? r.tags : ['(none)']) (byCondition[t] ??= []).push(pair);
      perImage.push({ row: r.row, session_id: r.session_id, label: r.label, lighting: r.lighting, predicted: d.state,
        confidence: d.confidence, persons_total: d.persons_total, correct: pair[0] === pair[1], lighting_class: lighting, applied: method });
    }
    await session.release();
    const total = statsMs(timing.total);
    results.push({
      model: MODELS[name].replace(/^\//, ''),
      sha256: digest,
      bytes: bytes.byteLength,
      load_ms: Math.round(loadMs * 10) / 10,
      fetch_ms: Math.round(fetchMs * 10) / 10,
      warmup_ms: warmupMs,
      unreadable_images: unreadable,
      metrics: confusion(pairs),
      by_lighting: Object.fromEntries(Object.keys(byLighting).sort().map((k) => [k, confusion(byLighting[k])])),
      by_condition: Object.fromEntries(Object.keys(byCondition).sort().map((k) => [k, confusion(byCondition[k])])),
      temporary_model: name.includes('tmp'),
      timing_ms: Object.fromEntries(Object.entries(timing).map(([k, v]) => [k, statsMs(v)])),
      fps: Math.round((1000 / total.mean) * 100) / 100,
      policy,
      js_heap_bytes: performance.memory?.usedJSHeapSize ?? null,
    });
    details[name] = perImage;
  }

  const formal = countsOk && !tmp && !firstPass;
  // 영상 전처리 실험은 이미 본 평가 사진으로 하는 개선 비교라 정식·1차 결과로 기록하지 않는다
  const runType = policy !== 'none' ? 'improvement_comparison' : formal ? 'formal' : (firstPass && countsOk ? 'first_pass' : 'trial');
  return {
    run_type: runType,
    note: {
      formal: 'dataset.py 검사를 통과한 매니페스트(같은 sha256)인지 함께 확인해야 정식 결과로 씁니다.',
      first_pass: '1차 평가 결과입니다. 최종 모델·설정 결정에 단독으로 쓰지 않습니다.',
      trial: '임시 실행 결과입니다. 최종 성능으로 기록하지 않습니다.',
      improvement_comparison: '영상 전처리 실험(STEP 5) 개선 비교입니다. 독립 최종 평가가 아닙니다.',
    }[runType],
    runtime: 'onnxruntime-web-wasm',
    decision_basis: 'frame',
    created_at: new Date().toISOString(),
    environment: environment(),
    manifest: { sha256: manifestBytes ? await sha256(manifestBytes) : null, evaluation_counts: counts, counts_ok: countsOk },
    settings: {
      status: config.status, input_size: config.model.input_size, score_threshold: s.scoreThreshold, nms_threshold: s.nmsThreshold,
      seat_roi: s.roi, min_overlap: s.minOverlap, seat_method: s.method, threads: ort.env.wasm.numThreads, warmup,
      timing: 'performance.now, 사진 디코딩 제외, 조명 분석+영상 전처리+텐서 전처리+추론+후처리',
      policy,
    },
    models: results,
    details,
  };
}

// ---- 페이지 ----
const $ = (id) => document.getElementById(id);
if ($('run')) {
  let last;
  for (const [name, url] of Object.entries(MODELS)) {
    const box = $(`m-${name}`);
    if (!box) continue; // 페이지에 체크박스가 없는 실험 모델은 window.__evaluate로만 쓴다
    const ok = (await fetch(url, { method: 'HEAD' })).ok;
    box.disabled = !ok;
    if (!ok) { box.checked = false; box.parentElement.title = '모델 파일 없음'; box.parentElement.style.opacity = 0.5; }
  }
  $('env').textContent = JSON.stringify(environment());
  $('run').onclick = async () => {
    const manifest = $('manifest').files[0];
    const picked = [...$('images').files];
    const models = Object.keys(MODELS).filter((n) => $(`m-${n}`)?.checked);
    if (!manifest || !picked.length || !models.length) { $('progress').textContent = '매니페스트, 사진 폴더, 모델을 고르세요.'; return; }
    // 고른 폴더 이름(첫 경로 조각)을 빼면 매니페스트 기준 상대 경로가 된다
    const files = picked.map((f) => ({ path: f.webkitRelativePath.split('/').slice(1).join('/'), file: f }));
    $('run').disabled = true;
    $('save').disabled = true;
    try {
      const bytes = await manifest.arrayBuffer();
      last = await evaluate({
        manifestText: new TextDecoder().decode(bytes), manifestBytes: bytes, files, models,
        warmup: Number($('warmup').value), firstPass: $('first-pass')?.checked ?? false, policy: $('policy')?.value ?? 'none', onProgress: (t) => { $('progress').textContent = t; },
      });
      const { details, ...summary } = last;
      $('progress').textContent = '완료';
      $('result').textContent = JSON.stringify(summary, null, 2);
      $('save').disabled = false;
    } catch (e) {
      $('progress').textContent = `오류: ${e.message}`;
    } finally {
      $('run').disabled = false;
    }
  };
  // 사용자가 누를 때만 결과 JSON(지표·행 번호별 판정, 사진 없음)을 내려받는다
  $('save').onclick = () => {
    const blob = new Blob([JSON.stringify(last, null, 2) + '\n'], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `browser_evaluation_${last.run_type}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  window.__evaluate = evaluate;
}
