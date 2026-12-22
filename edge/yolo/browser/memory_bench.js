// STEP 11-1 브라우저 메모리 측정 페이지 (memory_bench.mjs가 Chrome DevTools Protocol로 단계별 호출).
// 사진은 127.0.0.1 측정 서버에서 번호로만 읽고, 어디로도 보내거나 저장하지 않는다.
// WASM 메모리를 읽기 위해 ORT를 불러오기 전에 WebAssembly 인스턴스·Memory 생성을 가로챈다.
const wasmMemories = new Set();
const grab = (instance) => {
  for (const v of Object.values(instance?.exports ?? {})) if (v instanceof WebAssembly.Memory) wasmMemories.add(v);
};
const origInstantiate = WebAssembly.instantiate;
WebAssembly.instantiate = async function (...args) {
  const r = await origInstantiate.apply(WebAssembly, args);
  grab(r.instance ?? r);
  return r;
};
const origStreaming = WebAssembly.instantiateStreaming;
if (origStreaming) {
  WebAssembly.instantiateStreaming = async function (...args) {
    const r = await origStreaming.apply(WebAssembly, args);
    grab(r.instance);
    return r;
  };
}
const OrigMemory = WebAssembly.Memory;
WebAssembly.Memory = new Proxy(OrigMemory, {
  construct(target, args) {
    const m = Reflect.construct(target, args);
    wasmMemories.add(m);
    return m;
  },
});

const params = new URLSearchParams(location.search);
let ort, seat, settings, session, input, output, imageCount, ih, iw;

function mem() {
  const pm = performance.memory;
  return {
    js_heap_used: pm ? pm.usedJSHeapSize : null,
    js_heap_total: pm ? pm.totalJSHeapSize : null,
    wasm_memory: [...wasmMemories].reduce((s, m) => s + m.buffer.byteLength, 0),
    wasm_memory_objects: wasmMemories.size,
  };
}

async function decode(i) {
  const blob = await (await fetch(`/photo/${i}`)).blob();
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const canvas = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = canvas.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const out = { data: ctx.getImageData(0, 0, bmp.width, bmp.height).data, w: bmp.width, h: bmp.height };
  bmp.close();
  return out;
}

// evaluate.js와 같은 처리: 전처리 → 추론 → 후처리·좌석 판정 (디코딩은 시간 측정 제외)
async function frame(i) {
  const img = await decode(i % imageCount);
  const a = performance.now();
  const { tensor, letterbox } = seat.preprocess(img.data, img.w, img.h, ih, iw);
  const b = performance.now();
  const raw = (await session.run({ [input]: new ort.Tensor('float32', tensor, [1, 3, ih, iw]) }))[output].data;
  const c = performance.now();
  const dets = seat.personDetections(raw, letterbox, settings.scoreThreshold, settings.nmsThreshold);
  seat.decide(dets, settings.roi, img.w, img.h, settings.minOverlap, settings.method);
  const e = performance.now();
  return { preprocess: b - a, inference: c - b, postprocess: e - c, total: e - a };
}

function stats(xs) {
  const s = [...xs].sort((x, y) => x - y);
  const q = (p) => s[Math.min(s.length - 1, Math.max(0, Math.ceil(p * s.length) - 1))];
  const r = (v) => Math.round(v * 10) / 10;
  return { mean: r(s.reduce((a, b) => a + b, 0) / s.length), p50: r(q(0.5)), p95: r(q(0.95)), max: r(s[s.length - 1]), n: s.length };
}

function summarize(rows, samples) {
  const keys = ['preprocess', 'inference', 'postprocess', 'total'];
  const pick = (k) => samples.map((m) => m[k]).filter((v) => v != null);
  const memStat = (k) => { const v = pick(k); return v.length ? { mean: Math.round(v.reduce((a, b) => a + b, 0) / v.length), max: Math.max(...v) } : null; };
  return {
    timing_ms: Object.fromEntries(keys.map((k) => [k, stats(rows.map((r) => r[k]))])),
    memory: { js_heap_used: memStat('js_heap_used'), js_heap_total: memStat('js_heap_total'), wasm_memory: memStat('wasm_memory') },
  };
}

window.bench = {
  async init() {
    ort = await import('/browser/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs');
    seat = await import('/browser/seat.js');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = '/browser/node_modules/onnxruntime-web/dist/';
    const cfg = await (await fetch('/config.json')).json();
    settings = seat.settingsFromConfig(cfg);
    [ih, iw] = cfg.model.input_size;
    imageCount = (await (await fetch('/photos.json')).json()).count;
    return { ort: ort.env.versions?.web ?? null, imageCount, crossOriginIsolated, userAgent: navigator.userAgent, mem: mem() };
  },
  async load(modelPath) {
    const bytes = new Uint8Array(await (await fetch(modelPath)).arrayBuffer());
    const t0 = performance.now();
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    const loadMs = performance.now() - t0;
    input = session.inputNames[0];
    output = session.outputNames[0];
    return { bytes: bytes.byteLength, load_ms: Math.round(loadMs * 10) / 10, mem: mem() };
  },
  async warmup(n) {
    for (let i = 0; i < n; i++) await frame(i);
    return { mem: mem() };
  },
  // 최대 처리량: 평가 사진 전체를 쉬지 않고 연속 처리
  async throughput() {
    const rows = [], samples = [];
    const t0 = performance.now();
    for (let i = 0; i < imageCount; i++) {
      rows.push(await frame(i));
      samples.push(mem());
    }
    const s = summarize(rows, samples);
    return { ...s, frames: rows.length, elapsed_s: (performance.now() - t0) / 1000, max_fps: Math.round(10000 / s.timing_ms.total.mean) / 10, mem: mem() };
  },
  // 운영 주기: periodMs마다 1프레임 (LMS와 같은 1,000 ms)
  async interval(n, periodMs) {
    const rows = [], samples = [];
    const start = performance.now();
    for (let k = 0; k < n; k++) {
      const due = start + k * periodMs;
      const wait = due - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      rows.push(await frame(k));
      samples.push(mem());
    }
    const elapsed = (performance.now() - start) / 1000;
    const s = summarize(rows, samples);
    return { ...s, frames: rows.length, elapsed_s: elapsed, actual_fps: Math.round((rows.length / elapsed) * 100) / 100, mem: mem() };
  },
  async release() {
    await session.release();
    session = null;
    return { mem: mem() };
  },
};
document.title = 'ready';
