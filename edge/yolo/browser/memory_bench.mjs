#!/usr/bin/env node
// STEP 11-1: 브라우저(ONNX Runtime Web WASM, 1스레드)에서 FP32와 INT8의 메모리·지연을 비교한다.
//
// - 모델마다, 반복마다 새 Chrome 프로세스와 빈 임시 프로필을 쓴다(다른 모델 세션·메모리가 남지 않음).
// - 같은 평가 사진, 같은 전처리·후처리·좌석 판정(seat.js), 같은 예열 횟수, 같은 주기.
// - 측정 구분
//   * JS Heap: performance.memory (--enable-precise-memory-info). JS 객체만 포함, 전체 메모리 아님.
//   * WASM 메모리: ORT WASM 인스턴스의 WebAssembly.Memory 크기 (선형 메모리, 늘어나기만 함).
//   * 렌더러 프로세스: 페이지를 그리는 renderer 프로세스의 RSS(ps)와 phys_footprint(macOS footprint).
//     JS Heap과 WASM 메모리는 이 프로세스 안에 들어 있으므로 더하지 않는다.
//   * 브라우저 전체: 이 Chrome 인스턴스의 모든 프로세스 RSS 합(공유 페이지가 중복 집계될 수 있어 참고값).
//   * CPU: CDP SystemInfo.getProcessInfo의 renderer cpuTime 증가량 / 경과 시간 (100% = 코어 1개).
// - 사진은 127.0.0.1 측정 서버에서만 제공하고 결과 JSON에는 사진·경로를 넣지 않는다.
//
// 사용법 (edge/yolo 폴더):
//   uv run python -c "..."  # memory_bench 이미지 목록 생성 (README 참고)
//   node browser/memory_bench.mjs --images-file <목록.json> --runs 3 --output runs/step11_1/memory_browser.json
import { spawn, execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync, statSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => (v.startsWith('--') ? [...a, [v.slice(2), all[i + 1]]] : a), []));
const CHROME = args.chrome ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const RUNS = Number(args.runs ?? 3);
const WARMUP = Number(args.warmup ?? 10);
const INTERVAL_FRAMES = Number(args['interval-frames'] ?? 60);
const PERIOD_MS = Number(args.period ?? 1000);
const MODELS = (args.models ?? 'models/yolox_nano_fp32.onnx,models/yolox_nano_int8_firstpass.onnx').split(',');
const OUTPUT = resolve(ROOT, args.output ?? 'runs/step11_1/memory_browser.json');
const images = JSON.parse(readFileSync(args['images-file'], 'utf8'));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const MIME = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream' };

// 127.0.0.1 전용 정적 서버: 페이지·ORT·모델·config·사진(번호)만 제공
const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://x');
  let file = null;
  const p = decodeURIComponent(url.pathname);
  if (p === '/photos.json') return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ count: images.length }));
  if (p.startsWith('/photo/')) file = images[Number(p.slice(7))];
  else if (p === '/config.json') file = join(ROOT, 'config.json');
  else if (/^\/models\/[\w.]+\.onnx$/.test(p)) file = join(ROOT, p);
  else if (/^\/browser\/[\w.\-/@]+$/.test(p) && !p.includes('..')) file = join(ROOT, p);
  if (!file || !existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { 'Content-Type': MIME[extname(file)] ?? 'application/octet-stream', 'Cache-Control': 'no-store' }).end(readFileSync(file));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

function procs(rootPid) {
  const out = execFileSync('ps', ['-A', '-o', 'pid=,ppid=,rss=,command='], { encoding: 'utf8' });
  return out.split('\n').filter(Boolean).map((l) => {
    const m = l.trim().match(/^(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/);
    return { pid: +m[1], ppid: +m[2], rssKb: +m[3], type: (m[4].match(/--type=([\w-]+)/) ?? [, 'browser'])[1] };
  }).filter((p) => p.pid === rootPid || p.ppid === rootPid);
}
function footprintBytes(pid) {
  try {
    const t = execFileSync('footprint', [String(pid)], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
    const m = t.match(/Footprint:\s*([\d.]+)\s*(KB|MB|GB)/);
    return m ? Math.round(+m[1] * { KB: 1024, MB: 1024 ** 2, GB: 1024 ** 3 }[m[2]]) : null;
  } catch { return null; }
}

async function cdpConnect(port) {
  const ver = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  const ws = new WebSocket(ver.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.id && pending.has(msg.id)) { const { ok, fail } = pending.get(msg.id); pending.delete(msg.id); msg.error ? fail(new Error(msg.error.message)) : ok(msg.result); }
  };
  const send = (method, params = {}, sessionId) => new Promise((ok, fail) => { const i = ++id; pending.set(i, { ok, fail }); ws.send(JSON.stringify({ id: i, method, params, sessionId })); });
  return { ws, send, browserVersion: ver.Browser };
}

async function runOne(model, run) {
  const profile = mkdtempSync(join(tmpdir(), 'ort-mem-'));
  const chrome = spawn(CHROME, ['--headless=new', `--user-data-dir=${profile}`, '--remote-debugging-port=0', '--no-first-run', '--no-default-browser-check',
    '--disable-extensions', '--enable-precise-memory-info', '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows', '--disable-features=SpareRendererForSitePerProcess', 'about:blank'], { stdio: 'ignore' });
  try {
    let port;
    for (let i = 0; i < 100 && !port; i++) { await sleep(100); try { port = readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {} }
    const { ws, send, browserVersion } = await cdpConnect(port);
    const page = (await send('Target.getTargets')).targetInfos.find((t) => t.type === 'page');
    const { sessionId } = await send('Target.attachToTarget', { targetId: page.targetId, flatten: true });
    const ev = async (expr) => {
      const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }, sessionId);
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
      return r.result.value;
    };
    await send('Page.navigate', { url: `${BASE}/browser/memory_bench.html` }, sessionId);
    for (let i = 0; i < 100 && (await ev('document.title')) !== 'ready'; i++) await sleep(100);

    const cpu = async () => (await send('SystemInfo.getProcessInfo')).processInfo;
    const renderer = () => {
      const ps = procs(chrome.pid).filter((p) => p.type === 'renderer');
      return ps.sort((a, b) => b.rssKb - a.rssKb)[0];
    };
    const snapshot = async (label, pageMem) => {
      await send('HeapProfiler.collectGarbage', {}, sessionId).catch(() => {});
      const all = procs(chrome.pid);
      const r = renderer();
      return { label, page: pageMem ?? (await ev('({js_heap_used: performance.memory.usedJSHeapSize})')), renderer_rss: r.rssKb * 1024,
        renderer_footprint: footprintBytes(r.pid), browser_all_rss: all.reduce((s, p) => s + p.rssKb, 0) * 1024,
        processes: all.map((p) => p.type) };
    };
    // 측정 구간 동안 렌더러 RSS 표본(200 ms)과 CPU 시간
    const measure = async (expr) => {
      const r = renderer();
      const samples = [];
      let on = true;
      const poll = (async () => { while (on) { samples.push(renderer().rssKb * 1024); await sleep(200); } })();
      const c0 = (await cpu()).find((p) => p.id === r.pid)?.cpuTime;
      const t0 = Date.now();
      const out = await ev(expr);
      const wall = (Date.now() - t0) / 1000;
      const c1 = (await cpu()).find((p) => p.id === r.pid)?.cpuTime;
      on = false; await poll;
      return { ...out, renderer_rss: { mean: Math.round(samples.reduce((a, b) => a + b, 0) / samples.length), max: Math.max(...samples), samples: samples.length },
        renderer_cpu_percent: c0 != null && c1 != null ? Math.round((1000 * (c1 - c0)) / wall) / 10 : null };
    };

    const init = await ev('bench.init()');
    await sleep(1000);
    const before = await snapshot('before_load');
    const load = await ev(`bench.load('/${model}')`);
    await sleep(500);
    const loaded = await snapshot('after_load', load.mem);
    const warm = await ev(`bench.warmup(${WARMUP})`);
    const warmed = await snapshot('after_warmup', warm.mem);
    const throughput = await measure('bench.throughput()');
    const interval = await measure(`bench.interval(${INTERVAL_FRAMES}, ${PERIOD_MS})`);
    const released = await ev('bench.release()');
    const after = await snapshot('after_release', released.mem);
    ws.close();
    return { run, model, browser: browserVersion, ort: init.ort, user_agent: init.userAgent, cross_origin_isolated: init.crossOriginIsolated,
      load_ms: load.load_ms, bytes: load.bytes, snapshots: [before, loaded, warmed, after], throughput, interval };
  } finally {
    chrome.kill('SIGKILL');
    await sleep(500);
    rmSync(profile, { recursive: true, force: true });
  }
}

const MiB = 1024 * 1024;
const mb = (v) => (v == null ? null : Math.round((v / MiB) * 10) / 10);
const med = (xs) => { const s = xs.filter((x) => x != null).sort((a, b) => a - b); return s.length ? { median: s[Math.floor((s.length - 1) / 2)], min: s[0], max: s[s.length - 1] } : null; };

const results = Object.fromEntries(MODELS.map((m) => [m, []]));
for (let r = 1; r <= RUNS; r++) {
  for (const model of r % 2 ? MODELS : [...MODELS].reverse()) {
    const res = await runOne(model, r);
    results[model].push(res);
    console.error(`run ${r} ${model}: infer ${res.throughput.timing_ms.inference.mean} ms, renderer max ${mb(res.interval.renderer_rss.max)} MiB, wasm ${mb(res.interval.memory.wasm_memory?.max)} MiB`);
  }
}
server.close();

const summary = MODELS.map((model) => {
  const rs = results[model];
  const snap = (label, key) => med(rs.map((x) => mb(x.snapshots.find((s) => s.label === label)?.[key])));
  const pageSnap = (label, key) => med(rs.map((x) => mb(x.snapshots.find((s) => s.label === label)?.page?.[key])));
  return {
    model,
    file_bytes: statSync(join(ROOT, model)).size,
    sha256: createHash('sha256').update(readFileSync(join(ROOT, model))).digest('hex'),
    session_load_ms: med(rs.map((x) => x.load_ms)),
    mib: {
      renderer_rss_before_load: snap('before_load', 'renderer_rss'),
      renderer_rss_after_load: snap('after_load', 'renderer_rss'),
      renderer_rss_after_warmup: snap('after_warmup', 'renderer_rss'),
      renderer_rss_interval_mean: med(rs.map((x) => mb(x.interval.renderer_rss.mean))),
      renderer_rss_interval_max: med(rs.map((x) => mb(x.interval.renderer_rss.max))),
      renderer_rss_throughput_max: med(rs.map((x) => mb(x.throughput.renderer_rss.max))),
      renderer_rss_increase_load: med(rs.map((x) => mb(x.snapshots[1].renderer_rss - x.snapshots[0].renderer_rss))),
      renderer_rss_increase_to_interval_max: med(rs.map((x) => mb(x.interval.renderer_rss.max - x.snapshots[0].renderer_rss))),
      renderer_footprint_before_load: snap('before_load', 'renderer_footprint'),
      renderer_footprint_after_load: snap('after_load', 'renderer_footprint'),
      renderer_footprint_after_warmup: snap('after_warmup', 'renderer_footprint'),
      wasm_before_load: pageSnap('before_load', 'wasm_memory'),
      wasm_after_load: pageSnap('after_load', 'wasm_memory'),
      wasm_interval_max: med(rs.map((x) => mb(x.interval.memory.wasm_memory?.max))),
      js_heap_before_load: pageSnap('before_load', 'js_heap_used'),
      js_heap_after_load: pageSnap('after_load', 'js_heap_used'),
      js_heap_interval_mean: med(rs.map((x) => mb(x.interval.memory.js_heap_used?.mean))),
      js_heap_interval_max: med(rs.map((x) => mb(x.interval.memory.js_heap_used?.max))),
      browser_all_rss_before_load: snap('before_load', 'browser_all_rss'),
      browser_all_rss_after_warmup: snap('after_warmup', 'browser_all_rss'),
    },
    latency_ms_throughput: {
      inference_mean: med(rs.map((x) => x.throughput.timing_ms.inference.mean)),
      inference_p50: med(rs.map((x) => x.throughput.timing_ms.inference.p50)),
      inference_p95: med(rs.map((x) => x.throughput.timing_ms.inference.p95)),
      total_mean: med(rs.map((x) => x.throughput.timing_ms.total.mean)),
      total_p50: med(rs.map((x) => x.throughput.timing_ms.total.p50)),
      total_p95: med(rs.map((x) => x.throughput.timing_ms.total.p95)),
    },
    latency_ms_interval: {
      inference_mean: med(rs.map((x) => x.interval.timing_ms.inference.mean)),
      inference_p95: med(rs.map((x) => x.interval.timing_ms.inference.p95)),
      total_mean: med(rs.map((x) => x.interval.timing_ms.total.mean)),
      total_p95: med(rs.map((x) => x.interval.timing_ms.total.p95)),
    },
    max_fps: med(rs.map((x) => x.throughput.max_fps)),
    actual_fps_interval: med(rs.map((x) => x.interval.actual_fps)),
    renderer_cpu_percent_throughput: med(rs.map((x) => x.throughput.renderer_cpu_percent)),
    renderer_cpu_percent_interval: med(rs.map((x) => x.interval.renderer_cpu_percent)),
  };
});

const first = results[MODELS[0]][0];
const output = {
  run_type: 'step11_1_memory',
  runtime: 'onnxruntime-web-wasm',
  environment: { browser: first.browser, user_agent: first.user_agent, ort_web: first.ort, threads: 1, simd: 'ort-wasm-simd-threaded.wasm',
    cross_origin_isolated: first.cross_origin_isolated, headless: 'chrome --headless=new', measured_at: new Date().toISOString(),
    cpu: execFileSync('sysctl', ['-n', 'machdep.cpu.brand_string'], { encoding: 'utf8' }).trim(), os: execFileSync('sw_vers', ['-productVersion'], { encoding: 'utf8' }).trim() },
  conditions: { images: images.length, split: 'evaluation', runs_per_model: RUNS, warmup: WARMUP, interval_frames: INTERVAL_FRAMES, period_ms: PERIOD_MS,
    isolation: '모델·반복마다 새 Chrome 프로세스와 빈 임시 프로필, 반복마다 모델 순서 교대',
    phases: '모델 로딩 전(ORT JS 로드 후, WASM 미초기화) → 세션 생성 후 → 예열 후 → 연속 처리(최대 FPS) → 1,000 ms 주기 처리(실제 FPS) → 세션 해제',
    note: '세션 생성 증가량에는 ORT WASM 런타임 초기화가 함께 들어 있다(두 모델 같음). JS Heap·WASM 메모리는 렌더러 프로세스 메모리 안에 포함되므로 더하지 않는다.' },
  models: summary,
  runs: results,
};
mkdirSync(dirname(OUTPUT), { recursive: true });
writeFileSync(OUTPUT, JSON.stringify(output, null, 2));
console.log(JSON.stringify(summary, null, 1));
