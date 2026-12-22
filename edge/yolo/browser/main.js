// ONNX Runtime Web(WASM) 호환성 확인 페이지. 영상·이미지는 저장하거나 서버로 보내지 않는다.
import * as ort from '/browser/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs';
import {
  preprocess, personDetections, decide, settingsFromConfig, validateSettings, roiPixels, overlapRatio, centerInRoi, inSeat,
} from './seat.js';
import { SeatStabilizer, maxAddedDelayMs } from './stabilizer.js';
import { Experiment, syntheticStream } from './experiment.js';
import { MethodComparator, TestLog, CONDITIONS, METHODS, METHOD_LABEL, largestFeatures, FIXED_MIN_AREA } from './webcam_test.js';
import { TIME_CANDIDATES } from './seat_time_policy.js';
import { POSES, POSE_LABEL } from './seat_profile.js';

const params = new URLSearchParams(location.search);
ort.env.wasm.numThreads = Number(params.get('threads') || 1);
ort.env.wasm.wasmPaths = '/browser/node_modules/onnxruntime-web/dist/';
const INTERVAL_MS = Math.max(100, Number(params.get('interval') || 1000));
const SERVER_AWAY_MS = 10000; // 서버 자리 비움 기준 (비교 표시용)

const MODELS = {
  fp32: '/models/yolox_nano_fp32.onnx',
  int8_firstpass: '/models/yolox_nano_int8_firstpass.onnx',
  int8_step4_candidate: '/models/yolox_nano_int8_step4_candidate.onnx',
  int8_webcam5_tmp: '/models/yolox_nano_int8_webcam5_tmp.onnx',
  int8_tmp: '/models/yolox_nano_int8_tmp.onnx',
};
const $ = (id) => document.getElementById(id);
const out = $('result');
const status = $('status');
const log = (obj) => { out.textContent = JSON.stringify(obj, null, 2); };

let config, baseline, current;
const sessions = {};
const stabilizer = { s: new SeatStabilizer(3) };
const experiment = new Experiment(); // STEP 5 실험 모드 (기본 꺼짐)
const comparator = new MethodComparator(3); // STEP 6·7·8: 같은 추론 결과(모델 1회 실행)로 A/B/C/D/E 판정
const testLog = new TestLog();              // STEP 6: 영상 없는 테스트 로그 (명시적 허용 시에만)
const camera = { deviceId: '', width: 640, height: 480, reconnect: { tries: 0, timer: null, since: null } };

async function loadConfig() {
  if (!config) {
    config = await (await fetch('/config.json')).json();
    baseline = settingsFromConfig(config);
  }
  return config;
}

async function session(name) {
  if (!sessions[name]) {
    const t0 = performance.now();
    try {
      sessions[name] = { s: await ort.InferenceSession.create(MODELS[name], { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }) };
      sessions[name].loadMs = performance.now() - t0;
    } catch (e) {
      sessions[name] = { error: String((e && e.message) || e) };
    }
  }
  if (sessions[name].error) throw new Error(`${name} 로딩 실패: ${sessions[name].error}`);
  return sessions[name].s;
}

async function run(name, tensor, h, w) {
  const s = await session(name);
  const result = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', tensor, [1, 3, h, w]) });
  return result[s.outputNames[0]].data;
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

async function pixels(url) {
  const blob = await (await fetch(url)).blob();
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const canvas = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = canvas.getContext('2d', { colorSpace: 'srgb' });
  ctx.drawImage(bmp, 0, 0);
  return { data: ctx.getImageData(0, 0, bmp.width, bmp.height).data, w: bmp.width, h: bmp.height };
}

async function f32(url) {
  return new Float32Array(await (await fetch(url)).arrayBuffer());
}

function diff(a, b) {
  let m = 0, n = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
    if (d > 0) n++;
  }
  return { max_abs_diff: m, differing: n, total: a.length };
}

function boxesDiff(a, b) {
  if (a.length !== b.length) return { match: false, browser: a.length, python: b.length };
  let coord = 0, score = 0;
  for (let i = 0; i < a.length; i++) {
    for (const k of ['x1', 'y1', 'x2', 'y2']) coord = Math.max(coord, Math.abs(a[i][k] - b[i][k]));
    score = Math.max(score, Math.abs(a[i].score - b[i].score));
  }
  return { match: coord <= 1 && score <= 1e-3, count: a.length, max_coord_diff: coord, max_score_diff: score };
}

const round = (v, n = 4) => (v == null ? null : Math.round(v * 10 ** n) / 10 ** n);
const top = (dets) => {
  if (!dets.length) return null;
  const d = dets.reduce((a, b) => (b.score > a.score ? b : a));
  return { box: [d.x1, d.y1, d.x2, d.y2].map((v) => round(v, 1)), confidence: round(d.score) };
};
// 낮은 임계값으로 한 번 검출한 뒤 설정별 임계값으로 거른다 (NMS 결과는 임계값을 먼저 적용한 것과 같다)
const judge = (dets, s, w, h) => decide(dets.filter((d) => d.score > s.scoreThreshold), s.roi, w, h, s.minOverlap, s.method);

// Python이 만든 기준값(runs/browser_inputs/reference.json)과 비교한다. config.json 설정만 쓴다.
// runtime: 같은 Python 전처리 텐서를 WASM에 넣어 런타임 차이만 본다.
// browser: 브라우저 전처리 텐서로 전체 경로(전처리 + 런타임) 차이를 본다.
async function compare() {
  const cfg = await loadConfig();
  const [ih, iw] = cfg.model.input_size;
  const s = baseline;
  const ref = await (await fetch('/runs/browser_inputs/reference.json')).json();
  const report = { environment: environment(), compare_score_threshold: ref.compare_score_threshold, settings: s, models: {} };
  for (const name of ref.models) {
    const entry = { images: [] };
    try {
      await session(name);
      entry.load = 'ok';
      entry.load_ms = Math.round(sessions[name].loadMs);
    } catch (e) {
      entry.load = String(e.message);
      report.models[name] = entry;
      continue;
    }
    for (const img of ref.images) {
      const r = img.models[name];
      const { data, w, h } = await pixels(`/runs/browser_inputs/${img.png}`);
      const { tensor, letterbox } = preprocess(data, w, h, ih, iw);
      const pyTensor = await f32(`/runs/browser_inputs/${img.tensor}`);
      const pyRaw = await f32(`/runs/browser_inputs/${r.raw}`);
      let rawPy, rawJs;
      try {
        rawPy = await run(name, pyTensor, ih, iw);
        rawJs = await run(name, tensor, ih, iw);
      } catch (e) {
        entry.images.push({ image: img.png, error: String(e.message) });
        continue;
      }
      const detPy = personDetections(rawPy, letterbox, s.scoreThreshold, s.nmsThreshold);
      const detJs = personDetections(rawJs, letterbox, s.scoreThreshold, s.nmsThreshold);
      const decPy = decide(detPy, s.roi, w, h, s.minOverlap, s.method);
      const decJs = decide(detJs, s.roi, w, h, s.minOverlap, s.method);
      entry.images.push({
        image: img.png,
        python: { decision: r.decision.state, persons: r.decision.persons_total, top: top(r.detections) },
        runtime: {
          output_vs_python_cpu: diff(rawPy, pyRaw),
          candidates_vs_python: boxesDiff(personDetections(rawPy, letterbox, ref.compare_score_threshold, s.nmsThreshold), r.candidates),
          detections_vs_python: boxesDiff(detPy, r.detections),
          decision: decPy.state,
          persons: decPy.persons_total,
          top: top(detPy),
          decision_match: decPy.state === r.decision.state,
        },
        browser: {
          preprocess_vs_python: diff(tensor, pyTensor),
          decision: decJs.state,
          persons: decJs.persons_total,
          top: top(detJs),
          decision_match: decJs.state === r.decision.state,
        },
      });
    }
    report.models[name] = entry;
  }
  window.__results = report;
  log(report);
  return report;
}

// ---- 판정 설정 패널 ----
function showSettings(s) {
  $('conf').value = s.scoreThreshold;
  ['rx1', 'ry1', 'rx2', 'ry2'].forEach((id, i) => { $(id).value = s.roi[i]; });
  $('overlap').value = s.minOverlap;
  $('method').value = s.method;
  $('overlap').disabled = s.method === 'center';
}

function readSettings() {
  return validateSettings({
    scoreThreshold: Number($('conf').value),
    nmsThreshold: baseline.nmsThreshold,
    roi: ['rx1', 'ry1', 'rx2', 'ry2'].map((id) => Number($(id).value)),
    minOverlap: Number($('overlap').value),
    method: $('method').value,
  });
}

function describe(s) {
  const how = s.method === 'center' ? '중심점' : `겹침 ≥ ${s.minOverlap}`;
  return `conf > ${s.scoreThreshold} · ROI [${s.roi.join(', ')}] · ${how}`;
}

function resetStabilizer(reason) {
  stabilizer.s = new SeatStabilizer(Number($('window').value));
  stabilizer.reason = reason;
  updateSettingsNote();
}

function updateSettingsNote() {
  if (!current) return;
  const w = stabilizer.s.window;
  const same = describe(current) === describe(baseline);
  $('settings-note').textContent =
    `초기 설정(config.json): ${describe(baseline)}\n현재 설정: ${describe(current)} ${same ? '(초기 설정과 같음)' : '(변경됨)'}\n` +
    `안정화: 최근 ${w}프레임 다수결, 상태 변화 반영 추가 지연 최대 ${maxAddedDelayMs(w, INTERVAL_MS)}ms ` +
    `(서버 자리 비움 ${SERVER_AWAY_MS / 1000}초 기준에 더해짐) · 마지막 기록 초기화: ${stabilizer.reason}`;
}

function applySettings() {
  try {
    current = readSettings();
    $('settings-error').textContent = '';
    showSettings(current);
    resetStabilizer('설정 변경');
  } catch (e) {
    $('settings-error').textContent = `${e.message} 이전 설정을 유지합니다.`;
  }
}

function restoreSettings() {
  current = { ...baseline, roi: [...baseline.roi] };
  $('window').value = '3';
  $('settings-error').textContent = '';
  showSettings(current);
  resetStabilizer('초기 설정 복원');
}

async function initSettings() {
  await loadConfig();
  restoreSettings();
  for (const id of ['conf', 'rx1', 'ry1', 'rx2', 'ry2', 'overlap', 'method', 'window']) $(id).addEventListener('change', applySettings);
  $('margin').addEventListener('change', () => {
    const m = Number($('margin').value);
    if (!m) return;
    $('rx1').value = m;
    $('rx2').value = round(1 - m, 6);
    $('margin').value = '';
    applySettings();
  });
  $('restore').onclick = restoreSettings;
  $('model').addEventListener('change', () => resetStabilizer('모델 변경'));
}

// ---- 웹캠: interval마다 한 프레임을 추론해 화면에만 그린다 ----
let stream, timer, busy = false;

// STEP 7 검증 모드: 모든 사람 박스에 번호·confidence·면적·중심점과, 그 박스를 판정에 쓴 방식(A/B/C/D)을 표시한다.
function drawDetailed(ctx, fw, fh, cmp, s) {
  ctx.clearRect(0, 0, fw, fh);
  const roiPx = roiPixels(s.roi, fw, fh);
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#1e66f5';
  ctx.strokeRect(roiPx[0], roiPx[1], roiPx[2] - roiPx[0], roiPx[3] - roiPx[1]);
  ctx.font = '15px system-ui';
  cmp.boxes.forEach((b, i) => {
    const [x1, y1, x2, y2] = b.box;
    const used = METHODS.filter((m) => cmp.chosen[m] === i);
    ctx.strokeStyle = ctx.fillStyle = used.length ? '#40a02b' : '#d20f39';
    ctx.lineWidth = used.includes('D') ? 4 : 2;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 5, 0, 2 * Math.PI);
    ctx.fill();
    const area = ((x2 - x1) * (y2 - y1)) / (fw * fh);
    const text = `#${i} ${b.score.toFixed(2)} 면적 ${area.toFixed(2)} 중심 (${(cx / fw).toFixed(2)}, ${(cy / fh).toFixed(2)})${used.length ? ` · 사용 ${used.join('')}` : ''}`;
    const ty = Math.max(18, y1 + 18 + (i % 3) * 18);
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(x1 + 2, ty - 15, ctx.measureText(text).width + 6, 19);
    ctx.fillStyle = used.length ? '#a6e3a1' : '#f38ba8';
    ctx.fillText(text, x1 + 5, ty);
  });
}

function draw(ctx, fw, fh, dets, s) {
  ctx.clearRect(0, 0, fw, fh);
  const roiPx = roiPixels(s.roi, fw, fh);
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#1e66f5';
  ctx.strokeRect(roiPx[0], roiPx[1], roiPx[2] - roiPx[0], roiPx[3] - roiPx[1]);
  ctx.font = '16px system-ui';
  for (const d of dets) {
    const inside = inSeat(d, roiPx, s.minOverlap, s.method);
    ctx.strokeStyle = ctx.fillStyle = inside ? '#40a02b' : '#d20f39';
    ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
    const extra = s.method === 'center' ? `중심 ${centerInRoi(d, roiPx) ? '안' : '밖'}` : `겹침 ${overlapRatio(d, roiPx).toFixed(2)}`;
    ctx.fillText(`${d.score.toFixed(2)} / ${extra}`, d.x1 + 4, Math.max(18, d.y1 + 18));
    if (s.method === 'center') {
      ctx.beginPath();
      ctx.arc((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, 6, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

const label = (state) => (state === 'present' ? '착석(present)' : state === 'absent' ? '자리 비움(absent)' : '-');

async function openStream() {
  if (params.get('source') === 'synthetic') return syntheticStream(camera.width, camera.height);
  const video = { width: camera.width, height: camera.height };
  if (camera.deviceId) video.deviceId = { exact: camera.deviceId };
  return navigator.mediaDevices.getUserMedia({ video, audio: false });
}

async function listCameras() {
  const sel = $('cam-device');
  if (!navigator.mediaDevices?.enumerateDevices || params.get('source') === 'synthetic') return;
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const cur = sel.value;
  sel.innerHTML = '<option value="">기본 카메라</option>' +
    devs.map((d, i) => `<option value="${d.deviceId}">${d.label ? d.label.replace(/[<>&]/g, '') : `카메라 ${i + 1}`}</option>`).join('');
  sel.value = devs.some((d) => d.deviceId === cur) ? cur : camera.deviceId;
}

// 카메라 오류·연결 끊김: absent가 아니라 '카메라 오류' 상태. 검증 모드에서 자동 재연결을 켜면 3초마다 다시 연다.
function onCameraLost(reason) {
  stopCamera(true);
  comparator.reset();
  if (camera.reconnect.since == null) camera.reconnect.since = performance.now();
  testLog.event('camera_error', { reason });
  testLog.unavailableStart(`camera_error: ${reason}`);
  status.textContent = `카메라 오류: ${reason} (판정 없음 · absent 아님)`;
  showCompare(null, `카메라 오류: ${reason}`);
  if (experiment.enabled && $('cam-reconnect').checked && camera.reconnect.tries < 20) {
    camera.reconnect.tries++;
    status.textContent += ` · ${camera.reconnect.tries}번째 재연결 시도 3초 후`;
    camera.reconnect.timer = setTimeout(() => startCamera({ reconnecting: true }), 3000);
  }
}

async function startCamera(opts = {}) {
  clearTimeout(camera.reconnect.timer);
  stopCamera(true);
  if (!opts.reconnecting) camera.reconnect = { tries: 0, timer: null, since: null };
  const cfg = await loadConfig();
  const [ih, iw] = cfg.model.input_size;
  const video = $('video');
  const overlay = $('overlay');
  try {
    // ?source=synthetic: 카메라 없이 연속 실행 확인용 가상 영상(사람 없음)
    stream = await openStream();
  } catch (e) {
    // 권한 거부·장치 없음은 판정이 아니므로 안정화에 넣지 않는다
    if (opts.reconnecting) return onCameraLost(e.name);
    status.textContent = `카메라 오류: ${e.name} (판정 없음)`;
    log({ camera: 'error', reason: e.name });
    testLog.event('camera_error', { reason: e.name });
    testLog.unavailableStart(`camera_error: ${e.name}`);
    return;
  }
  const track = stream.getVideoTracks()[0];
  const deviceId = params.get('source') === 'synthetic' ? 'synthetic' : (track.getSettings().deviceId || '');
  if (camera.reconnect.since != null) {
    testLog.event('camera_recovered', { after_s: Math.round((performance.now() - camera.reconnect.since) / 100) / 10, tries: camera.reconnect.tries });
    camera.reconnect = { tries: 0, timer: null, since: null };
  }
  resetStabilizer('카메라 시작');
  comparator.reset();
  experiment.restart('카메라 시작', deviceId);
  testLog.event('camera_start', { requested: `${camera.width}x${camera.height}`, device_changed: experiment.blocked() != null || experiment.profileBlocked() != null });
  testLog.prevStart = null;
  flushProfileEvents();
  video.srcObject = stream;
  await video.play();
  listCameras().catch(() => {});
  let fw = 0, fh = 0, grab, gctx;
  const octx = overlay.getContext('2d');
  const resize = () => {
    fw = video.videoWidth; fh = video.videoHeight;
    overlay.width = fw; overlay.height = fh;
    grab = new OffscreenCanvas(fw, fh);
    gctx = grab.getContext('2d', { willReadFrequently: true });
  };
  resize();
  const times = [];
  let frames = 0;
  track.addEventListener('ended', () => onCameraLost('카메라 연결 끊김'));

  timer = setInterval(async () => {
    if (busy || !video.videoWidth) return;
    busy = true;
    const name = $('model').value;
    const s = current;
    const stab = stabilizer.s;
    const startedAt = performance.now();
    if (video.videoWidth !== fw || video.videoHeight !== fh) {
      testLog.event('resolution_change', { from: `${fw}x${fh}`, to: `${video.videoWidth}x${video.videoHeight}` });
      resize();
      resetStabilizer('해상도 변경');
      comparator.reset();
      testLog.prevStart = null; // 해상도 변경 대기 간격은 정상 주기 통계에서 뺀다
    }
    try {
      gctx.drawImage(video, 0, 0);
      const { data } = gctx.getImageData(0, 0, fw, fh);
      const ex = experiment.enabled ? experiment.beforeFrame(data, fw, fh) : null;
      const pixels = ex ? ex.pixels : data;
      const t0 = performance.now();
      const { tensor, letterbox } = preprocess(pixels, fw, fh, ih, iw);
      const t1 = performance.now();
      const raw = await run(name, tensor, ih, iw);
      const t2 = performance.now();
      const all = personDetections(raw, letterbox, Math.min(s.scoreThreshold, baseline.scoreThreshold), s.nmsThreshold);
      const frame = judge(all, s, fw, fh);
      const base = judge(all, baseline, fw, fh);
      const t3 = performance.now();
      if (stab !== stabilizer.s || !stream) return; // 처리 중 설정·모델 변경이나 카메라 정지가 있으면 버린다
      if (ex) {
        experiment.afterFrame(all, fw, fh, { t0: ex.t0, preprocess: t1 - t0, inference: t2 - t1, postprocess: t3 - t2 });
        const pctx = $('processed').getContext('2d');
        if ($('processed').width !== fw) { $('processed').width = fw; $('processed').height = fh; }
        pctx.putImageData(new ImageData(pixels instanceof Uint8ClampedArray ? pixels : new Uint8ClampedArray(pixels), fw, fh), 0, 0);
        // STEP 6: 같은 검출 결과로 A/B/C 판정 (모델 1회 실행). A·B는 config.json 기준 ROI.
        const calibCtx = { calib: experiment.calib, cfg: experiment.cfg, blocked: experiment.calibState === 'ok' ? experiment.blocked() : null,
          profile: experiment.profileState === 'ok' || experiment.profileState === 'failed' ? experiment.profile : null,
          profileCfg: experiment.profileCfg, profileBlocked: experiment.profileBlocked(),
          eProfile: experiment.eProfile(), eCfg: experiment.eCfg, eBlocked: experiment.eBlocked(),
          eConfirmS: Number($('e-confirm').value) || experiment.eCfg.confirmS, tS: startedAt / 1000, suspended: document.hidden };
        if (experiment.calibState !== 'ok' && experiment.calibState !== 'failed') calibCtx.calib = null;
        const cmp = comparator.update(all, baseline, fw, fh, calibCtx);
        const feats = largestFeatures(all, baseline, fw, fh, experiment.calibState === 'ok' ? experiment.calib : null);
        const prof = experiment.profileSummary();
        const eSum = experiment.eCal.summary(performance.now());
        const eState = { state: eSum.state, profile_mode: experiment.eCal.profile?.mode ?? null, used: eSum.used,
          drift: { ...experiment.eDrift }, driftMs: experiment.eDriftMs };
        flushProfileEvents();
        testLog.frame({
          startedAt, model: name, w: fw, h: fh, cmp, feats, profile: prof, eState, suspended: document.hidden,
          calib: { state: experiment.calibState, needsRecalibration: experiment.needsRecalibration, driftReason: experiment.calib?.drift_reason },
          times: { preprocess: t1 - t0, inference: t2 - t1, postprocess: t3 - t2, total: performance.now() - startedAt },
        });
        showCompare(cmp, null, feats);
        showDetails(cmp, prof, feats);
      }
      const stable = stab.update(frame.state);
      frames++;
      times.push(t3 - t0);
      if (times.length > 20) times.shift();
      const avg = times.reduce((a, b) => a + b, 0) / times.length;
      if (ex && $('exp-detail').checked) drawDetailed(octx, fw, fh, comparator.last, baseline);
      else draw(octx, fw, fh, all.filter((d) => d.score > s.scoreThreshold), s);
      if (ex) experiment.drawOverlay(octx, fw, fh);

      status.textContent =
        `안정화 판정: ${label(stable)} · 프레임 판정: ${label(frame.state)} · 초기 설정 기준 프레임 판정: ${label(base.state)}\n` +
        `모델 ${name} · confidence ${frame.confidence == null ? '-' : frame.confidence.toFixed(2)} · ` +
        `사람 ${frame.persons_total}명(좌석 안 ${frame.persons_in_seat}) · 처리 ${avg.toFixed(0)}ms (가능 FPS ${(1000 / avg).toFixed(1)}) · ` +
        `추론 주기 ${INTERVAL_MS}ms`;
      status.dataset.changed = frame.state !== base.state ? 'yes' : 'no';
      window.__camera = {
        model: name, frame: [fw, fh], frames, settings: s, baseline,
        frame_decision: frame, baseline_frame_decision: base.state,
        stabilized: stable, window: stab.window, history: [...stab.history],
        last_ms: { preprocess: round(t1 - t0, 1), inference: round(t2 - t1, 1), postprocess: round(t3 - t2, 1) },
        avg_total_ms: round(avg, 1), environment: environment(),
        experiment: experiment.enabled ? experiment.summary() : null,
        compare: experiment.enabled ? comparator.last : null,
      };
      if (experiment.enabled) showExperiment(experiment.summary());
      log(window.__camera);
    } catch (e) {
      // 추론 오류는 판정이 아니다. 안정화 기록을 비우고 오류를 그대로 보여 준다.
      resetStabilizer('추론 오류');
      comparator.reset();
      testLog.unavailableStart('inference_error');
      testLog.frame({ startedAt, model: name, w: fw, h: fh, cmp: null, feats: null,
        calib: { state: experiment.calibState, needsRecalibration: experiment.needsRecalibration }, times: null, error: 'inference_error' });
      testLog.event('inference_error', { message: String(e.message).slice(0, 200) });
      status.textContent = `추론 오류: ${e.message} (판정 없음)`;
      showCompare(null, `추론 오류 (판정 없음 · absent 아님)`);
      log({ camera: 'ok', inference: 'error', reason: String(e.message) });
    } finally {
      busy = false;
    }
  }, INTERVAL_MS);
}

function stopCamera(keepReconnect = false) {
  clearInterval(timer);
  if (stream && !keepReconnect) testLog.unavailableStart('camera_stopped');
  if (!keepReconnect) clearTimeout(camera.reconnect.timer);
  stream?.getTracks().forEach((t) => t.stop());
  stream = undefined;
  $('video').srcObject = null;
  const overlay = $('overlay');
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
  if (current) resetStabilizer('카메라 정지');
}

// ---- STEP 5 실험 모드 UI ----
const STATE_KO = { idle: '보정 전', waiting: '자동 노출 안정화 대기', collecting: '정상 착석 프레임 수집 중', ok: '보정 완료', failed: '보정 실패' };
const KO = { present: '착석', absent: '자리 비움', unknown: '판정 불가', uncertain: '판정 유보', unavailable: '판정 불가', absent_pending: '이석 확인 중' };

// STEP 6: 세 방식 결과를 크게 표시 (멀리서도 보이게)
function showCompare(cmp, error, feats) {
  const box = $('cmp');
  if (!box) return;
  if (!cmp) {
    box.innerHTML = METHODS.map((m) => `<div class="cmp-cell err"><b>${METHOD_LABEL[m]}</b><span>${error ?? '-'}</span></div>`).join('');
    return;
  }
  box.innerHTML = METHODS.map((m) => {
    const st = cmp.stabilized[m], raw = cmp.raw[m];
    const cls = st ?? raw;
    const why = m === 'C' ? cmp.cReason : m === 'D' ? cmp.dReason : m === 'E' ? cmp.e.reason : null;
    const note = (raw === 'unknown' || raw === 'unavailable' || raw === 'uncertain') && why ? ` (${why})` : '';
    let warn = m === 'D' && experiment.profileDrift.warning ? `<em>재보정 권고: ${experiment.profileDrift.warning_reason} (판정은 계속)</em>` : '';
    let extra = '';
    if (m === 'E') {
      if (experiment.eDrift.warning) warn = `<em>재보정 권고: ${experiment.eDrift.warning_reason} (판정과 별개)</em>`;
      const mode = experiment.eCal.profile?.status === 'ok' ? (experiment.eCal.profile.mode === 'multi' ? 'Multi' : 'Single') : '-';
      extra = `<small>${mode} · 이석 확정 ${cmp.e.confirm_s}초` +
        (st === 'absent_pending' ? ` · 이석 후보 ${cmp.e.absent_run_s.toFixed(1)}/${cmp.e.confirm_s}초` : '') + '</small>';
    }
    return `<div class="cmp-cell ${cls}"><b>${METHOD_LABEL[m]}</b><span>${KO[st] ?? KO[raw]}</span>` +
      `<small>raw ${KO[raw]}${note}</small>${extra}${warn}</div>`;
  }).join('');
  showPolicies(cmp);
  if (feats) {
    $('cmp-feats').textContent = `사람 ${feats.persons} · confidence ${feats.confidence ?? '-'} · 최대 박스 면적 ${feats.area ?? '-'} · ` +
      `기준 ROI 겹침 ${feats.roi_overlap ?? '-'} · 사용자 ROI 겹침 ${feats.user_roi_overlap ?? '-'} · 기준 대비 면적 ${feats.relative_area ?? '-'}`;
  }
}
// STEP 9: E 시간 판정 후보 (같은 E 프레임 판정 입력, 후보마다 독립 상태)
function showPolicies(cmp) {
  const el = $('e-policies');
  if (!el || !cmp?.e?.policies) return;
  el.innerHTML = '<table><tr><th>E 시간 판정 후보</th><th>표시 상태</th><th>확정 상태</th><th>이석 근거 / 확정 대기</th><th>판정 유보 경과</th></tr>' +
    TIME_CANDIDATES.map((p) => {
      const x = cmp.e.policies[p.key];
      return `<tr class="${x.output}"><td>${p.label}</td><td><b>${KO[x.output] ?? '-'}</b></td><td>${KO[x.confirmed] ?? '-'}</td>` +
        `<td>${x.output === 'absent_pending' || x.absent_s > 0 ? `${x.absent_s.toFixed(1)} / ${p.confirmS}초` : `- / ${p.confirmS}초`}</td>` +
        `<td>${x.uncertain_s > 0 || x.output === 'uncertain' ? `${x.uncertain_s.toFixed(1)}초` : '-'}</td></tr>`;
    }).join('') + `</table><small>raw E ${KO[cmp.raw.E] ?? '-'}${cmp.e.suspended ? ' · 탭 비활성: 시간 정지' : ''}</small>`;
}

// STEP 7: 방식별 판정 조건 통과·실패, 사용 박스, 처리 시간, D 보정 기준과 경고
const ok = (v) => (v == null ? '-' : v ? '✓' : '✗');
function showDetails(cmp, prof, feats) {
  const el = $('cmp-detail');
  if (!el || !cmp) return;
  const areas = cmp.boxes.map((b) => ((b.box[2] - b.box[0]) * (b.box[3] - b.box[1])));
  const big = areas.length ? areas.indexOf(Math.max(...areas)) : null;
  const rows = [];
  // A·B·C 조건은 가장 큰 박스 기준으로 보여 준다(판정은 '어느 박스든 통과하면 present')
  const roiOv = feats?.roi_overlap, area = feats?.area;
  rows.push(['A', cmp.chosen.A, `기준 ROI 겹침 ${roiOv ?? '-'} ≥ ${baseline.minOverlap} ${ok(roiOv == null ? null : roiOv >= baseline.minOverlap)}`, cmp.ms.A]);
  rows.push(['B', cmp.chosen.B, `겹침 ${ok(roiOv == null ? null : roiOv >= baseline.minOverlap)} · 면적 ${area ?? '-'} ≥ ${FIXED_MIN_AREA} ${ok(area == null ? null : area >= FIXED_MIN_AREA)}`, cmp.ms.B]);
  const cR = experiment.cfg.areaRatio;
  rows.push(['C', cmp.chosen.C, cmp.raw.C === 'unknown' ? `판정 불가: ${cmp.cReason ?? ''}` :
    `사용자 ROI 겹침 ${feats?.user_roi_overlap ?? '-'} ${ok(feats?.user_roi_overlap == null ? null : feats.user_roi_overlap >= experiment.cfg.minOverlap)} · 상대 면적 ${feats?.relative_area ?? '-'} ≥ ${cR} ${ok(feats?.relative_area == null ? null : feats.relative_area >= cR)}`, cmp.ms.C]);
  let dText;
  if (cmp.raw.D === 'unknown') dText = `판정 불가: ${cmp.dReason ?? ''}`;
  else if (!cmp.dBoxes.length) dText = '사람 박스 없음';
  else {
    const i = cmp.chosen.D ?? big;
    const c = cmp.dBoxes[i];
    const p = experiment.profile;
    dText = `${cmp.chosen.D == null ? `가장 큰 박스 #${i}` : `박스 #${i}`}: 중심 (${c.cx}, ${c.cy}) 구역 x[${p.zone.cx.join('~')}] y[${p.zone.cy.join('~')}] ${ok(c.checks.center)} · ` +
      `면적 ${c.area} ≥ ${p.area_lo} ${ok(c.checks.area)} · 높이 ${c.height} ≥ ${p.height_lo} ${ok(experiment.profileCfg.useHeight ? c.checks.height : null)} · ` +
      `좌석 영역 겹침 ${c.region_overlap} ${experiment.profileCfg.useRegion ? ok(c.checks.region) : '(판정 미사용)'} · 하단 ${c.bottom} (보조 지표, 미사용)`;
  }
  rows.push(['D', cmp.chosen.D, dText, cmp.ms.D]);
  let eText;
  if (cmp.raw.E === 'unavailable') eText = `판정 불가: ${cmp.e.reason ?? ''}`;
  else if (!cmp.e.boxes.length) eText = '사람 박스 없음 → 이석 후보';
  else {
    const V = { match: '착석 근거', reject: '이석 근거', ambiguous: '근거 부족', ignored: '점수 미달' };
    eText = cmp.e.boxes.map((v, i) => `#${i} ${V[v.verdict]}(${v.rule})${v.matches.length ? ` 일치 자세 ${v.matches.map((x) => POSE_LABEL[x]).join('·')}` : ''} ` +
      `· 중심 (${v.cx}, ${v.cy}) · 정상 대비 면적 ${v.rel_area} · 종횡비 ${v.aspect} (정상 대비 ${v.shape})`).join('<br>');
  }
  eText += `<br>상태 ${KO[cmp.stabilized.E] ?? '-'} · 이석 후보 지속 ${cmp.e.absent_run_s.toFixed(1)}초 / 확정 ${cmp.e.confirm_s}초 · ` +
    `비교: 1초 ${KO[cmp.e.by_confirm[1]] ?? '-'} · 2초 ${KO[cmp.e.by_confirm[2]] ?? '-'} · 3초 ${KO[cmp.e.by_confirm[3]] ?? '-'} · 5초 ${KO[cmp.e.by_confirm[5]] ?? '-'} · 3프레임 안정화 ${KO[cmp.e.stab3] ?? '-'}`;
  rows.push(['E', cmp.chosen.E, eText, cmp.ms.E]);
  const fmt = (v) => (v == null ? '-' : v.toFixed(3));
  let html = `<table><tr><th>방식</th><th>판정 raw</th><th>사용 박스</th><th>조건 통과(✓)·실패(✗)</th><th>판정 계산 ms</th></tr>` +
    rows.map(([m, ch, t, ms]) => `<tr><td>${m}</td><td>${KO[cmp.raw[m]]}</td><td>${ch == null ? '-' : `#${ch}`}</td><td>${t}</td><td>${fmt(ms)}</td></tr>`).join('') +
    `</table>`;
  const p = experiment.profile;
  if (p && p.status === 'ok') {
    const dr = prof.drift;
    html += `<div>D 보정 기준 (${p.mode === 'multi' ? '다중 자세' : '단일 자세'} · 사용 자세 ${p.used_poses.map((x) => POSE_LABEL[x]).join(', ')}): ` +
      `중심 범위 x[${p.ranges.cx.join('~')}] y[${p.ranges.cy.join('~')}] · 면적 범위 [${p.ranges.area.join('~')}] → 최소 ${p.area_lo} · ` +
      `높이 범위 [${p.ranges.height.join('~')}] → 최소 ${p.height_lo} · 하단 범위 [${p.ranges.bottom.join('~')}] · 좌석 영역 [${p.region.join(', ')}]` +
      `${p.warnings.length ? `<br>⚠ ${p.warnings.join(' / ')}` : ''}</div>` +
      `<div>D 재보정 경고: ${dr.warning ? `켜짐 (${dr.warning_reason})` : '없음'} · 현재 위치 변화 후보 ${dr.reason ?? '없음'} ${dr.count}프레임 ` +
      `(size_large ${experiment.profileCfg.driftFrames} / shift ${experiment.profileCfg.shiftFrames}프레임 연속 시 경고) · 정상 범위 연속 ${dr.ok_streak}/${experiment.profileCfg.clearFrames} (해제 기준) · ` +
      `경고 계산 ${prof.driftMs == null ? '-' : prof.driftMs.toFixed(3)}ms</div>`;
  }
  const ep = experiment.eCal.profile;
  if (ep && ep.status === 'ok') {
    const dr = experiment.eDrift;
    const pf = (p) => `x[${p.cx_lo}~${p.cx_hi}] y[${p.cy_lo}~${p.cy_hi}] 면적 ${p.area} 종횡비 ${p.aspect}`;
    html += `<div>E 보정 기준 (${ep.mode === 'multi' ? 'E-Multi' : 'E-Single'} · 요청 ${ep.requested_poses.map((x) => POSE_LABEL[x]).join(', ')} · ` +
      `반영 ${ep.used_poses.map((x) => POSE_LABEL[x]).join(', ')}${ep.missing_poses.length ? ` · <b>누락 ${ep.missing_poses.map((x) => `${POSE_LABEL[x]}(${ep.poses[x].reason})`).join(', ')}</b>` : ''}): ` +
      ep.used_poses.map((x) => `${POSE_LABEL[x]} ${pf(ep.poses[x].profile)}`).join(' / ') +
      `${ep.warnings.length ? `<br>⚠ ${ep.warnings.join(' / ')}` : ''}</div>` +
      `<div>E 재보정 경고(판정과 별개): ${dr.warning ? `켜짐 (${dr.warning_reason})` : '없음'} · 현재 후보 ${dr.reason ?? '없음'} ${dr.count}프레임 ` +
      `(size_large ${experiment.eCfg.driftFrames} / shift ${experiment.eCfg.shiftFrames}프레임 연속 시 경고) · 판정 근거 있는 정상 범위 연속 ${dr.ok_streak}/${experiment.eCfg.clearFrames} (해제 기준) · ` +
      `경고 계산 ${experiment.eDriftMs == null ? '-' : experiment.eDriftMs.toFixed(3)}ms</div>`;
  }
  el.innerHTML = html;
}

function flushProfileEvents() {
  while (experiment.profileEvents.length) {
    const e = experiment.profileEvents.shift();
    const { type, ...data } = e;
    if (type === 'profile_result' && experiment.profile) {
      const p = experiment.profile;
      Object.assign(data, { poses: p.poses, ranges: p.ranges ?? null, zone: p.zone ?? null, area_lo: p.area_lo ?? null,
        height_lo: p.height_lo ?? null, region: p.region ?? null, region_full_frame: p.region_full_frame ?? null, warnings: p.warnings ?? [] });
    }
    testLog.event(type, data);
  }
  while (experiment.eCal.events.length) {
    const { type, ...data } = experiment.eCal.events.shift();
    if (type === 'e_profile_result' && data.status === 'ok') comparator.resetE();
    testLog.event(type, data);
  }
}

// STEP 8 E 보정 진행·자세별 결과 표시
const PRES_KO = { ok: '반영', failed: '실패', skipped: '건너뜀', not_requested: '요청 안 함' };
function eProgress(p) {
  if (!p) return;
  const total = p.plan.length || 1;
  const frac = p.state === 'collecting' ? (p.step + p.collected / Math.max(1, p.target)) / total : p.state === 'waiting' ? p.step / total : p.state === 'ok' ? 1 : 0;
  $('e-progress').value = Math.round(frac * 100);
  let t = PSTATE_KO[p.state];
  if (p.state === 'waiting' || p.state === 'collecting') {
    t += ` · ${p.step + 1}/${p.plan.length} 자세: ${p.pose_label}` +
      (p.state === 'collecting' ? ` ${p.collected}/${p.target}프레임` : ` (${Math.ceil(p.wait_left_ms / 1000)}초 안에 자세를 잡으세요)`);
  }
  const ep = experiment.eCal.profile;
  if (ep && (p.state === 'ok' || p.state === 'failed')) t += ` · ${ep.reason}` + (p.duration_ms != null ? ` · 소요 ${(p.duration_ms / 1000).toFixed(1)}초` : '') + (p.retries ? ` · 재시도 ${p.retries}회` : '');
  if (p.blocked) t += ` · ${p.blocked}`;
  $('e-progress-text').textContent = t;
  const res = Object.entries(p.pose_results);
  $('e-poses-result').innerHTML = res.length
    ? '자세별 결과: ' + res.map(([k, v]) => `${POSE_LABEL[k]} <b>${PRES_KO[v.status] ?? v.status}</b>${v.status === 'ok' ? '' : ` (${v.reason})`}${v.warning ? ` ⚠ ${v.warning}` : ''}`).join(' · ') +
      (ep && ep.status === 'ok' ? `<br>실제 적용 자세: ${ep.used_poses.map((x) => POSE_LABEL[x]).join(', ')}${ep.missing_poses.length ? ` · 누락: ${ep.missing_poses.map((x) => POSE_LABEL[x]).join(', ')} → '누락 자세만 다시 수집'으로 재시도할 수 있습니다` : ''}` : '')
    : '';
  $('e-start').textContent = p.state === 'failed' ? 'E 보정 다시 시도' : p.state === 'ok' ? 'E 다시 보정 (재보정)' : 'E 보정 시작';
  $('e-skip').disabled = !(p.state === 'waiting' || p.state === 'collecting') || p.pose === 'normal';
  $('e-retry').disabled = !(p.state === 'ok' && p.missing.length);
  if (p.state === 'collecting' && lastEBeep !== `${p.retries}:${p.step}`) { lastEBeep = `${p.retries}:${p.step}`; beep(150, 990); }
}
let lastEBeep = null;

const PSTATE_KO = { idle: '보정 전', waiting: '자세 준비', collecting: '수집 중', ok: '보정 완료', failed: '보정 실패' };
function profileProgress(p) {
  const total = p.plan.length || 1;
  const frac = p.state === 'collecting' ? (p.step + p.collected / Math.max(1, p.target)) / total : p.state === 'waiting' ? p.step / total : p.state === 'ok' ? 1 : 0;
  $('profile-progress').value = Math.round(frac * 100);
  let t = PSTATE_KO[p.state];
  if (p.state === 'waiting' || p.state === 'collecting') {
    t += ` · ${p.step + 1}/${p.plan.length} 자세: ${p.pose_label}` + (p.state === 'collecting' ? ` ${p.collected}/${p.target}프레임` : ' (3초 안에 자세를 잡으세요)');
  }
  if (p.result && (p.state === 'ok' || p.state === 'failed')) {
    t += ` · ${p.result.reason}`;
    const poses = p.state === 'failed' ? [] : Object.entries(p.result.poses || {}).map(([k, v]) => `${POSE_LABEL[k]} ${v.used ? '사용' : `제외(${v.reason ?? '-'})`} ${v.valid}/${v.frames}`);
    if (poses.length) t += ` · ${poses.join(' · ')}`;
  }
  if (p.blocked) t += ` · ${p.blocked}`;
  $('profile-progress-text').textContent = t;
  $('profile-start').textContent = p.state === 'failed' ? 'D 보정 다시 시도' : p.state === 'ok' ? 'D 다시 보정 (재보정)' : 'D 자세 범위 보정 시작';
  $('profile-skip').disabled = !(p.state === 'waiting' || p.state === 'collecting') || p.pose === 'normal';
  if (p.state === 'collecting' && lastPoseBeep !== `${p.step}`) { lastPoseBeep = `${p.step}`; beep(150, 990); }
}
let lastPoseBeep = null;

function showExperiment(x) {
  const c = x.calibration, k = x.calibrated, t = x.timing_ms, f = x.lighting.features;
  const ms = (v) => (v ? `${v.mean}/${v.p50}/${v.p95}` : '-');
  calibProgress(c);
  profileProgress(x.profile);
  eProgress(x.e);
  $('exp-status').textContent =
    `조명: 프레임 분류 ${x.lighting.frame_class ?? '-'} (${x.lighting.why ?? '-'}) · 적용 분류 ${x.lighting.applied_class ?? '-'}` +
    `${x.lighting.pending ? ` (전환 대기 ${x.lighting.pending})` : ''}` +
    (f ? ` · Y 평균 ${f.mean} p50 ${f.p50} 밝은 픽셀 ${(f.bright_ratio * 100).toFixed(1)}%` : '') + '\n' +
    `영상 전처리: ${x.image_preprocess.method}${x.image_preprocess.method === 'clahe' ? ' (clip 2.0, tile 8)' : ''} · 정책 ${x.policy}\n` +
    `초기 보정: ${STATE_KO[c.state]}${c.state === 'collecting' ? ` ${c.collected}/${c.target_frames}프레임` : ''}` +
    (c.result ? ` · ${c.result.reason}${c.result.user_roi ? ` · 사용자 ROI [${c.result.user_roi.join(', ')}]` : ''}` : '') +
    (c.blocked ? ` · ${c.blocked}` : '') +
    (c.drift_reason ? ` · 위치 변화 감지 ${c.drift_reason} ${c.drift_count}/${experiment.cfg.driftFrames}` : '') +
    (c.needs_recalibration ? ' · 재보정 필요' : '') + '\n' +
    (k ? `기준 면적 ${k.reference_area ?? '-'} · 현재 최대 면적 ${k.current_largest_area ?? '-'} (기준 대비 ${k.relative ?? '-'}, 최소 ${c.area_ratio}) · ` +
      `보정 판정 raw ${k.raw ?? '-'} / 안정화 ${k.stabilized ?? '-'}${k.reason ? ` (${k.reason})` : ''}\n` : '') +
    `처리 시간 평균/p50/p95 ms — 조명 ${ms(t.lighting)} · 영상 전처리 ${ms(t.image_preprocess)} · 텐서 ${ms(t.preprocess)} · ` +
    `추론 ${ms(t.inference)} · 후처리 ${ms(t.postprocess)} · 보정 판정 ${ms(t.calibration)} · 전체 ${ms(t.total)} · 오류 ${x.errors}`;
}
function applyExperiment() {
  experiment.enabled = $('exp-on').checked;
  experiment.policy = $('exp-policy').value;
  experiment.cfg.areaRatio = Number($('exp-ratio').value) || 0.5;
  experiment.reanalyzeEvery = Math.max(1, Number($('exp-every').value) || 10);
  $('exp-panel').hidden = !experiment.enabled;
}
for (const id of ['exp-on', 'exp-policy', 'exp-ratio', 'exp-every']) $(id).addEventListener('change', applyExperiment);
// STEP 7 D 자세 범위 보정
$('profile-poses').innerHTML = POSES.map((p) => `<label><input type="checkbox" value="${p}" ${p === 'normal' ? 'checked disabled' : ''}> ${POSE_LABEL[p]}</label>`).join('');
$('profile-start').onclick = () => {
  applyExperiment();
  const poses = [...$('profile-poses').querySelectorAll('input:checked')].map((i) => i.value);
  experiment.startProfile(poses);
  comparator.stab.D.reset();
  lastPoseBeep = null;
  flushProfileEvents();
};
$('profile-skip').onclick = () => { experiment.skipPose(); flushProfileEvents(); };
// STEP 8 E 보정
$('e-poses').innerHTML = POSES.slice(1).map((p) => `<label><input type="checkbox" value="${p}" checked> ${POSE_LABEL[p]}</label>`).join('');
const eModeChange = () => { for (const i of $('e-poses').querySelectorAll('input')) i.disabled = $('e-mode').value !== 'multi'; };
$('e-mode').addEventListener('change', eModeChange);
eModeChange();
$('e-start').onclick = () => {
  applyExperiment();
  const poses = [...$('e-poses').querySelectorAll('input:checked')].map((i) => i.value);
  experiment.startE($('e-mode').value, poses);
  comparator.resetE();
  lastEBeep = null;
  flushProfileEvents();
};
$('e-skip').onclick = () => { experiment.eCal.skip(performance.now()); flushProfileEvents(); };
$('e-retry').onclick = () => { experiment.eCal.retryMissing(performance.now()); lastEBeep = null; flushProfileEvents(); };
$('e-confirm').addEventListener('change', () => testLog.event('e_confirm_change', { confirm_s: Number($('e-confirm').value) }));
$('exp-calibrate').onclick = () => {
  applyExperiment();
  experiment.startCalibration();
  comparator.stab.C.reset();
  testLog.event('calibration_start', {});
};
let lastCalib = null;
function calibProgress(c) {
  const pct = c.state === 'collecting' ? Math.round((c.collected / c.target_frames) * 100) : c.state === 'ok' ? 100 : 0;
  $('calib-progress').value = pct;
  $('calib-progress-text').textContent = `${STATE_KO[c.state]}${c.state === 'collecting' ? ` ${c.collected}/${c.target_frames}` : ''}` +
    (c.result && (c.state === 'ok' || c.state === 'failed') ? ` · ${c.result.reason}` : '') + (c.blocked ? ` · ${c.blocked}` : '') +
    (c.needs_recalibration ? ' · 재보정 필요' : '');
  $('exp-calibrate').textContent = c.state === 'failed' ? '보정 다시 시도' : c.state === 'ok' ? '다시 보정 (재보정)' : '초기 좌석 보정 시작 (바르게 앉은 상태)';
  const key = `${c.state}|${c.result?.reason ?? ''}|${c.needs_recalibration}|${c.blocked ?? ''}`;
  if (key !== lastCalib) {
    lastCalib = key;
    testLog.event('calibration_state', { state: c.state, reason: c.result?.reason ?? null, needs_recalibration: c.needs_recalibration, blocked: c.blocked,
      area: c.result?.area ?? null, user_roi: c.result?.user_roi ?? null });
  }
}

// ---- STEP 6 카메라·로그 컨트롤 ----
$('cam-device').addEventListener('change', () => {
  camera.deviceId = $('cam-device').value;
  testLog.event('camera_change', {});
  if (stream) startCamera();
});
$('cam-res').addEventListener('change', async () => {
  const [w, h] = $('cam-res').value.split('x').map(Number);
  camera.width = w; camera.height = h;
  const track = stream?.getVideoTracks()[0];
  testLog.event('resolution_request', { to: `${w}x${h}` });
  if (!track) return;
  if (params.get('source') === 'synthetic') return startCamera();
  try {
    await track.applyConstraints({ width: w, height: h }); // 실행 중 해상도 변경 (실제 크기는 카메라가 정함)
  } catch (e) {
    testLog.event('resolution_error', { reason: e.name });
    startCamera();
  }
});
$('cam-fail').onclick = () => onCameraLost('오류 흉내(트랙 중지)');

$('log-cond').innerHTML = CONDITIONS.map((c) => `<option value="${c.id}">${c.label}${c.expected ? ` (기대: ${c.expected})` : ''}</option>`).join('');
$('log-cond').value = 'free';
const logButtons = () => {
  const on = testLog.enabled;
  $('log-start').disabled = !on || testLog.running;
  $('log-stop').disabled = !testLog.running;
  for (const id of ['mark-leave', 'mark-return']) $(id).disabled = !testLog.running;
  for (const id of ['log-csv', 'log-json']) $(id).disabled = !testLog.frames.length && !testLog.events.length;
};
$('log-allow').addEventListener('change', () => {
  testLog.enabled = $('log-allow').checked;
  if (!testLog.enabled) { testLog.stop(); }
  logButtons();
});
$('log-cond').addEventListener('change', () => testLog.setCondition($('log-cond').value));
$('log-start').onclick = () => {
  if (!$('exp-on').checked) { $('exp-on').checked = true; applyExperiment(); }
  testLog.condition = $('log-cond').value;
  testLog.start({
    model: $('model').value, interval_ms: INTERVAL_MS, wasm_threads: ort.env.wasm.numThreads,
    source: params.get('source') === 'synthetic' ? 'synthetic(가상 영상, 사람 없음)' : 'webcam',
    image_preprocess_policy: experiment.policy, stabilizer_window: comparator.window,
    area_ratio: experiment.cfg.areaRatio, fixed_min_area: 0.2, baseline_roi: baseline.roi, min_overlap: baseline.minOverlap,
    profile_config: experiment.profileCfg, profile_frames: experiment.profileFrames, profile_state: experiment.profileState,
    profile_requested_plan: experiment.profilePlan, profile_poses_detail: experiment.profile?.poses ?? null,
    profile: experiment.profile && experiment.profile.status === 'ok' ? { mode: experiment.profile.mode, ranges: experiment.profile.ranges,
      zone: experiment.profile.zone, area_lo: experiment.profile.area_lo, height_lo: experiment.profile.height_lo, region: experiment.profile.region,
      used_poses: experiment.profile.used_poses, warnings: experiment.profile.warnings } : null,
    e_config: experiment.eCfg, e_confirm_s: Number($('e-confirm').value), e_state: experiment.eCal.state,
    e_profile: experiment.eCal.profile ? { status: experiment.eCal.profile.status, reason: experiment.eCal.profile.reason, mode: experiment.eCal.profile.mode,
      requested_poses: experiment.eCal.profile.requested_poses, used_poses: experiment.eCal.profile.used_poses, missing_poses: experiment.eCal.profile.missing_poses,
      poses: experiment.eCal.profile.poses, warnings: experiment.eCal.profile.warnings, retries: experiment.eCal.retries, duration_ms: experiment.eCal.durationMs } : null,
    user_agent: navigator.userAgent, hardware_concurrency: navigator.hardwareConcurrency,
  });
  if ($('model').value !== 'fp32') $('log-msg').textContent = '주의: STEP 6·7 기준 모델은 FP32입니다.';
  logButtons();
};
$('log-stop').onclick = () => { testLog.stop(); showLogSummary(); logButtons(); };
function beep(ms = 250, hz = 880) {
  try {
    const ac = new AudioContext();
    const o = ac.createOscillator();
    o.frequency.value = hz;
    o.connect(ac.destination);
    o.start();
    setTimeout(() => { o.stop(); ac.close(); }, ms);
  } catch { /* 소리 없이 진행 */ }
}
function scheduleMark(kind) {
  const delay = Math.max(0, Number($('mark-delay').value) || 0);
  let left = delay;
  const tick = () => {
    if (left <= 0) {
      testLog.mark(kind);
      beep(400, 1320);
      $('log-msg').textContent = `${kind === 'leave' ? '이탈' : '복귀'} 시점 표시됨 (t=${testLog.t()}s)`;
      return;
    }
    $('log-msg').textContent = `${kind === 'leave' ? '이탈' : '복귀'} 표시까지 ${left}초 (삐 소리에 맞춰 움직이세요)`;
    beep(120, 660);
    left--;
    setTimeout(tick, 1000);
  };
  tick();
}
$('mark-leave').onclick = () => scheduleMark('leave');
$('mark-return').onclick = () => scheduleMark('return');
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const stamp = () => new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
$('log-csv').onclick = () => download(`webcam_test_${stamp()}.csv`, testLog.toCSV(), 'text/csv');
$('log-json').onclick = () => download(`webcam_test_${stamp()}.json`, JSON.stringify(testLog.toJSON(), null, 1), 'application/json');
function showLogSummary() {
  const x = testLog.summary();
  $('log-summary').textContent = JSON.stringify(x, null, 1);
}
setInterval(() => {
  if (!testLog.running) return;
  const n = testLog.frames.length;
  $('log-live').textContent = `기록 중 · ${testLog.t()}초 · 추론 ${n}회 · 판정 변경 ${testLog.events.filter((e) => e.type === 'decision_change').length}건 · 조건 ${$('log-cond').selectedOptions[0].textContent}`;
  logButtons();
}, 1000);
window.__testLog = testLog;
logButtons();
window.__experiment = () => experiment.summary();

// STEP 9: 탭이 보이지 않으면(브라우저 비활성) 추론이 늦어지거나 멈출 수 있다 → 판정 불가 구간으로 기록하고 시간 판정을 멈춘다
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { testLog.event('page_hidden', {}); testLog.unavailableStart('page_hidden'); }
  else testLog.event('page_visible', {});
});
$('compare').onclick = () => compare().catch((e) => log({ error: String(e.message) }));
$('start').onclick = startCamera;
$('stop').onclick = () => { stopCamera(); status.textContent = '정지 (판정 없음)'; };
window.addEventListener('pagehide', () => stopCamera());
window.__compare = compare;
window.__settings = () => ({ baseline, current, window: stabilizer.s.window, reason: stabilizer.reason });
initSettings().then(() => log({ ready: true, environment: environment() }));
