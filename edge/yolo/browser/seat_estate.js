// STEP 8 E 방식: 자세별 독립 프로필 + 박스별 근거 판정 + 판정 유보(uncertain) + 시간 기반 이석 확정 (실험 모드 전용).
// seat_estate.py와 같은 계산을 한다(파리티 테스트로 확인). 박스 좌표 숫자만 쓰며 영상은 저장·전송하지 않는다.
// 설계 근거와 한계는 seat_estate.py 문서 문자열 참고. A/B/C/D 코드는 바꾸지 않는다.
import { POSES, POSE_LABEL, pickTarget } from './seat_profile.js';

export const E_STATES = ['present', 'absent', 'uncertain', 'unavailable'];
export const E_DEFAULTS = {
  conf: 0.3, minFrames: 3, minValid: 0.8, poseMinValid: 0.5, minorRelArea: 0.3, ambiguousMax: 0.2,
  maxAreaCv: 0.25, maxCenterStd: 0.08, linkOverlap: 0.3, sameAsNormal: 0.1,
  tx: 0.12, ty: 0.15, sizeLo: 0.6, sizeHi: 1.8, whLo: 0.75, whHi: 1.35, shapeTol: 1.4, shapeFreeArea: 0.8,
  largeArea: 0.5, shrunkArea: 0.25, shrunkTy: 0.25, shrunkShapeLo: 0.75, shrunkShapeHi: 1.33,
  tinyArea: 0.25, narrowArea: 0.6, narrowShape: 0.65, outsideExtra: 0.1, edge: 0.01, edgeHeight: 0.85,
  driftHigh: 1.5, driftFrames: 20, shiftFrames: 60, clearFrames: 6,
  confirmS: 3.0, dtCapS: 1.5, gated: true,
};
export const CONFIRM_OPTIONS = [1, 2, 3, 5];

const r4 = (v) => Math.round(v * 1e4) / 1e4;
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const pstdev = (a) => {
  const m = a.reduce((x, y) => x + y, 0) / a.length;
  return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length);
};
const inR = (v, lo, hi) => lo <= v && v <= hi;

export function features(box, w, h) {
  const x1 = box[0] / w, y1 = box[1] / h, x2 = box[2] / w, y2 = box[3] / h;
  const bw = Math.max(0, x2 - x1), bh = Math.max(0, y2 - y1);
  return { cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, w: bw, h: bh, area: bw * bh, aspect: bh > 0 ? bw / bh : 0, top: y1, bottom: y2, x1, x2 };
}

function overlap(a, b) {
  const ar = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  if (ar <= 0) return 0;
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return (iw * ih) / ar;
}

function profileOf(boxes) {
  const fs = boxes.map((b) => features(b, 1, 1));
  const med = (k) => r4(median(fs.map((f) => f[k])));
  return {
    frames_used: fs.length, cx: med('cx'), cy: med('cy'), w: med('w'), h: med('h'), area: med('area'),
    aspect: med('aspect'), top: med('top'), bottom: med('bottom'),
    cx_lo: r4(Math.min(...fs.map((f) => f.cx))), cx_hi: r4(Math.max(...fs.map((f) => f.cx))),
    cy_lo: r4(Math.min(...fs.map((f) => f.cy))), cy_hi: r4(Math.max(...fs.map((f) => f.cy))),
  };
}

// 자세별 독립 프로필. requested: 사용자가 고른 자세. 실패·건너뜀은 이유와 함께 남긴다(조용히 빠지지 않음).
export function calibrateE(framesByPose, cfg = E_DEFAULTS, requested = null) {
  requested = [...(requested ?? POSES.filter((p) => p in framesByPose))];
  if (!requested.includes('normal')) requested.unshift('normal');
  const poses = Object.fromEntries(POSES.map((p) => [p, { requested: requested.includes(p), status: 'not_requested', reason: null }]));
  const out = { status: 'failed', mode: null, frame_size: null, poses, requested_poses: requested, used_poses: [], missing_poses: [], warnings: [] };
  const sizes = new Set(Object.values(framesByPose).flat().map((f) => `${f.size[0]}x${f.size[1]}`));
  if (sizes.size > 1) { out.reason = '보정 중 해상도가 바뀜'; return out; }
  if (!sizes.size) {
    out.reason = '정상 착석 프레임 없음';
    Object.assign(poses.normal, { status: 'failed', reason: out.reason });
    return out;
  }
  const [w, h] = [...sizes][0].split('x').map(Number);
  out.frame_size = [w, h];

  const collect = (frames, ref) => {
    const picked = [];
    let amb = 0, unlinked = 0;
    for (const f of frames) {
      const t = pickTarget(f.boxes, cfg.conf, cfg.minorRelArea);
      if (t.state === 'ambiguous') { amb++; continue; }
      if (!t.box) continue;
      const nb = [t.box[0] / w, t.box[1] / h, t.box[2] / w, t.box[3] / h];
      if (ref && overlap(nb, ref) < cfg.linkOverlap) { unlinked++; continue; }
      picked.push(nb);
    }
    return { picked, amb, unlinked };
  };

  const normal = framesByPose.normal || [];
  const n = normal.length;
  const got = collect(normal, null);
  const rec = poses.normal;
  Object.assign(rec, { frames: n, valid: got.picked.length, ambiguous: got.amb });
  let reason = null;
  if (n < (cfg.gated ? cfg.minFrames : 1)) reason = `정상 착석 프레임 부족 (${n}/${cfg.minFrames})`;
  else if (cfg.gated && got.amb > n * cfg.ambiguousMax) reason = '비슷한 크기의 사람이 여러 명 검출되어 보정 대상을 정할 수 없음';
  else if (!got.picked.length || (cfg.gated && got.picked.length < n * cfg.minValid)) reason = '정상 착석(대상 1명) 프레임 부족';
  else {
    const areas = got.picked.map((b) => (b[2] - b[0]) * (b[3] - b[1]));
    const m = median(areas);
    const cv = m > 0 ? pstdev(areas) / m : Infinity;
    const cstd = Math.max(pstdev(got.picked.map((b) => (b[0] + b[2]) / 2)), pstdev(got.picked.map((b) => (b[1] + b[3]) / 2)));
    Object.assign(rec, { area_cv: r4(cv), center_std: r4(cstd) });
    if (cfg.gated && (cv > cfg.maxAreaCv || cstd > cfg.maxCenterStd)) reason = '정상 착석 중 박스 위치·크기 변동이 큼 (자세를 유지한 채 다시 시도)';
  }
  if (reason) {
    Object.assign(rec, { status: 'failed', reason });
    out.reason = reason;
    out.missing_poses = [...requested];
    return out;
  }
  const ref = [0, 1, 2, 3].map((i) => median(got.picked.map((b) => b[i])));
  Object.assign(rec, { status: 'ok', reason: '반영', profile: profileOf(got.picked), ref_box: ref.map(r4) });
  const nprof = rec.profile;

  for (const pose of POSES.slice(1)) {
    const pr = poses[pose];
    if (!requested.includes(pose)) continue;
    const frames = framesByPose[pose] || [];
    if (!frames.length) { Object.assign(pr, { status: 'skipped', reason: '수집하지 않음(건너뜀)' }); continue; }
    const g = collect(frames, ref);
    Object.assign(pr, { frames: frames.length, valid: g.picked.length, ambiguous: g.amb, unlinked: g.unlinked });
    if (frames.length < (cfg.gated ? cfg.minFrames : 1)) Object.assign(pr, { status: 'failed', reason: '프레임 부족' });
    else if (cfg.gated && g.amb > frames.length * cfg.ambiguousMax) Object.assign(pr, { status: 'failed', reason: '비슷한 크기의 사람이 여러 명' });
    else if (!g.picked.length || (cfg.gated && g.picked.length < frames.length * cfg.poseMinValid)) {
      Object.assign(pr, { status: 'failed', reason: g.unlinked ? '정상 착석 위치와 이어지는 대상 박스를 충분히 찾지 못함' : '대상 박스를 충분히 찾지 못함' });
    } else {
      const p = profileOf(g.picked);
      Object.assign(pr, { status: 'ok', reason: '반영', profile: p });
      const same = Math.abs(p.area / nprof.area - 1) < cfg.sameAsNormal && Math.abs(p.cx - nprof.cx) < cfg.sameAsNormal / 2
        && Math.abs(p.cy - nprof.cy) < cfg.sameAsNormal / 2;
      if (same) {
        pr.warning = '정상 착석과 거의 같음 (이 자세를 실제로 취했는지 확인)';
        out.warnings.push(`${pose}: ${pr.warning}`);
      }
    }
  }
  const used = POSES.filter((p) => poses[p].status === 'ok');
  const missing = requested.filter((p) => poses[p].status !== 'ok');
  Object.assign(out, {
    status: 'ok', reason: missing.length ? `보정 완료 (누락 자세: ${missing.join(', ')})` : '보정 완료',
    mode: used.length > 1 ? 'multi' : 'single', used_poses: used, missing_poses: missing,
  });
  return out;
}

// 박스 하나의 판정 근거. verdict: match | reject | ambiguous | ignored
export function boxVerdict(box, score, w, h, prof, cfg = E_DEFAULTS) {
  const f = features(box, w, h);
  const N = prof.poses.normal.profile;
  const relArea = N.area ? f.area / N.area : 0;
  const shape = N.aspect ? f.aspect / N.aspect : 0;
  const out = {};
  for (const k of ['cx', 'cy', 'w', 'h', 'area', 'aspect', 'top', 'bottom']) out[k] = r4(f[k]);
  Object.assign(out, { rel_area: r4(relArea), rel_w: N.w ? r4(f.w / N.w) : null, rel_h: N.h ? r4(f.h / N.h) : null, shape: r4(shape), matches: [] });
  if (score <= cfg.conf) return Object.assign(out, { verdict: 'ignored', rule: 'score' });
  for (const pose of POSES) {
    const pr = prof.poses[pose];
    if (pr.status !== 'ok') continue;
    const p = pr.profile;
    const center = inR(f.cx, p.cx_lo - cfg.tx, p.cx_hi + cfg.tx) && inR(f.cy, p.cy_lo - cfg.ty, p.cy_hi + cfg.ty);
    const ra = p.area ? f.area / p.area : 0;
    const size = inR(ra, cfg.sizeLo, cfg.sizeHi)
      || (p.w > 0 && p.h > 0 && inR(f.w / p.w, cfg.whLo, cfg.whHi) && inR(f.h / p.h, cfg.whLo, cfg.whHi));
    const sh = p.aspect ? f.aspect / p.aspect : 0;
    const shapeOk = relArea >= cfg.shapeFreeArea || inR(sh, 1 / cfg.shapeTol, cfg.shapeTol);
    if (center && size && shapeOk) out.matches.push(pose);
  }
  const seatX = inR(f.cx, N.cx_lo - cfg.tx, N.cx_hi + cfg.tx);
  if (out.matches.length) return Object.assign(out, { verdict: 'match', rule: `profile:${out.matches[0]}` });
  if (seatX && relArea >= cfg.largeArea) return Object.assign(out, { verdict: 'match', rule: 'large_in_seat' });
  if (seatX && inR(f.cy, N.cy_lo - cfg.shrunkTy, N.cy_hi + cfg.shrunkTy) && inR(shape, cfg.shrunkShapeLo, cfg.shrunkShapeHi) && relArea >= cfg.shrunkArea) {
    return Object.assign(out, { verdict: 'match', rule: 'shrunk_proportional' });
  }
  if (relArea < cfg.tinyArea) return Object.assign(out, { verdict: 'reject', rule: 'tiny' });
  if (inR(f.cx, N.cx_lo - cfg.tx - cfg.outsideExtra, N.cx_hi + cfg.tx + cfg.outsideExtra) && relArea < cfg.narrowArea && shape < cfg.narrowShape) {
    return Object.assign(out, { verdict: 'reject', rule: 'narrow_small' });
  }
  const ok = POSES.filter((p) => prof.poses[p].status === 'ok').map((p) => prof.poses[p].profile);
  const lo = Math.min(...ok.map((p) => p.cx_lo)) - cfg.tx - cfg.outsideExtra;
  const hi = Math.max(...ok.map((p) => p.cx_hi)) + cfg.tx + cfg.outsideExtra;
  if (!inR(f.cx, lo, hi)) {
    const edge = f.x1 <= cfg.edge || f.x2 >= 1 - cfg.edge;
    if (edge && f.h < N.h * cfg.edgeHeight) return Object.assign(out, { verdict: 'ambiguous', rule: 'edge_partial' });
    return Object.assign(out, { verdict: 'reject', rule: 'outside' });
  }
  return Object.assign(out, { verdict: 'ambiguous', rule: 'no_match' });
}

// 프레임 판정: 박스마다 독립 평가. match 하나라도 → present, 없고 ambiguous → uncertain, 그 밖 → absent.
export function decideE(boxes, w, h, prof, cfg = E_DEFAULTS) {
  if (!prof || prof.status !== 'ok') return { state: 'unavailable', reason: prof?.reason || '보정 전', boxes: [], chosen: null };
  if (prof.frame_size[0] !== w || prof.frame_size[1] !== h) {
    return { state: 'unavailable', reason: '해상도 변경 - 재보정 필요', boxes: [], chosen: null, needs_recalibration: true };
  }
  const vs = boxes.map((b) => boxVerdict(b.box, b.score, w, h, prof, cfg));
  const matched = vs.map((v, i) => (v.verdict === 'match' ? i : -1)).filter((i) => i >= 0);
  if (matched.length) {
    const chosen = matched.reduce((a, b) => (vs[b].area > vs[a].area ? b : a));
    return { state: 'present', reason: vs[chosen].rule, boxes: vs, chosen };
  }
  const amb = vs.filter((v) => v.verdict === 'ambiguous');
  if (amb.length) return { state: 'uncertain', reason: amb[0].rule, boxes: vs, chosen: null };
  const rules = [...new Set(vs.filter((v) => v.verdict === 'reject').map((v) => v.rule))].sort();
  return { state: 'absent', reason: rules.length ? rules.join(',') : 'no_person', boxes: vs, chosen: null };
}

// ---------- 시간 기반 이석 확정 ----------
export const newConfirmState = () => ({ confirmed: null, absent_run_s: 0, last_t: null, last_raw: null, output: null, event: null });

export function updateConfirm(st, raw, tS, confirmS, dtCapS = 1.5) {
  st.event = null;
  if (raw === 'unavailable') {
    st.last_t = null;            // 일시 정지: 오류 시간은 세지 않고, 이전 absent 누적은 유지
    st.output = 'unavailable';
    return st;
  }
  if (raw === 'absent') {
    if (st.last_raw === 'absent') {
      if (st.last_t != null) st.absent_run_s += Math.min(Math.max(0, tS - st.last_t), dtCapS);
    } else st.absent_run_s = 0;
    if (st.confirmed !== 'absent' && st.absent_run_s >= confirmS - 1e-9) { st.confirmed = 'absent'; st.event = 'absent_confirmed'; }
    st.output = st.confirmed === 'absent' ? 'absent' : 'absent_pending';
  } else if (raw === 'present') {
    st.absent_run_s = 0;
    if (st.confirmed !== 'present') { st.confirmed = 'present'; st.event = 'present'; }
    st.output = 'present';
  } else {
    st.absent_run_s = 0;         // 유보는 연속을 끊는다(이석으로 세지 않음)
    st.output = 'uncertain';
  }
  st.last_raw = raw;
  st.last_t = tS;
  st.absent_run_s = Math.round(st.absent_run_s * 1e6) / 1e6;
  return st;
}

// ---------- 재보정 경고 (판정과 분리) ----------
export const newEDriftState = () => ({ count: 0, reason: null, warning: false, warning_reason: null, ok_streak: 0, last_event: null });

export function updateEDrift(st, boxes, w, h, prof, cfg = E_DEFAULTS) {
  st.last_event = null;
  const people = boxes.filter((b) => b.score > cfg.conf);
  if (!people.length) { st.count = 0; st.reason = null; st.ok_streak = 0; return st; }
  const ar = (b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]);
  const target = people.reduce((a, b) => (ar(b) > ar(a) ? b : a));
  const f = features(target.box, w, h);
  const N = prof.poses.normal.profile;
  const rel = f.area / N.area;
  const shape = N.aspect ? f.aspect / N.aspect : 0;
  const seatX = inR(f.cx, N.cx_lo - cfg.tx, N.cx_hi + cfg.tx);
  const maxArea = Math.max(...POSES.filter((p) => prof.poses[p].status === 'ok').map((p) => prof.poses[p].profile.area));
  const edge = f.x1 <= cfg.edge || f.x2 >= 1 - cfg.edge;
  let reason = null;
  if (seatX && f.area > maxArea * cfg.driftHigh) reason = 'size_large';
  else if (!seatX && inR(rel, cfg.sizeLo, cfg.sizeHi) && inR(shape, 1 / cfg.shapeTol, cfg.shapeTol) && !edge) reason = 'shift';
  st.count = reason && reason === st.reason ? st.count + 1 : reason ? 1 : 0;
  st.reason = reason;
  const matched = people.some((b) => boxVerdict(b.box, b.score, w, h, prof, cfg).verdict === 'match');
  st.ok_streak = matched && reason == null ? st.ok_streak + 1 : 0;
  const need = reason === 'size_large' ? cfg.driftFrames : cfg.shiftFrames;
  if (reason && !st.warning && st.count >= need) { st.warning = true; st.warning_reason = reason; st.last_event = 'warn'; }
  else if (st.warning && st.ok_streak >= cfg.clearFrames) { st.warning = false; st.warning_reason = null; st.last_event = 'clear'; }
  return st;
}

// ---------- E 보정 진행 (브라우저 전용 상태 기계) ----------
// mode 'single': 정상 착석만. 'multi': 정상 + 고른 자세. 자세마다 waitMs 대기 후 프레임을 모으고, 모은 직후 그 자세의 결과(반영/실패 이유)를
// 바로 알려 준다. 끝난 뒤 누락 자세만 다시 수집(retryMissing)할 수 있다. 자세를 조용히 빼지 않고 requested/used/missing을 모두 남긴다.
export class ECalibrator {
  constructor(cfg = E_DEFAULTS, { normalFrames = 10, extraFrames = 6, waitMs = 3000 } = {}) {
    this.cfg = cfg;
    this.normalFrames = normalFrames;
    this.extraFrames = extraFrames;
    this.waitMs = waitMs;
    this.events = [];
    this.reset();
  }

  reset() {
    this.state = 'idle';            // idle | waiting | collecting | ok | failed
    this.mode = 'single';
    this.requested = ['normal'];
    this.plan = [];
    this.step = 0;
    this.frames = {};               // 자세별 수집 프레임(숫자 박스만). 누락 자세 재수집 때 다시 쓴다.
    this.poseResults = {};          // 자세별 즉시 결과
    this.profile = null;
    this.deviceId = null;
    this.retries = 0;
    this.startedAt = null;
    this.durationMs = null;
  }

  start(mode, poses, now, deviceId = null) {
    this.reset();
    this.mode = mode;
    this.requested = mode === 'single' ? ['normal'] : ['normal', ...POSES.slice(1).filter((p) => poses.includes(p))];
    this.plan = [...this.requested];
    this.deviceId = deviceId;
    this.state = 'waiting';
    this.waitUntil = now + this.waitMs;
    this.startedAt = now;
    this.events.push({ type: 'e_profile_start', mode, plan: this.plan });
  }

  // 누락 자세만 다시 수집 (정상 착석과 이미 반영된 자세는 유지)
  retryMissing(now) {
    if (this.state !== 'ok' || !this.profile?.missing_poses.length) return false;
    this.plan = [...this.profile.missing_poses];
    for (const p of this.plan) delete this.frames[p];
    this.step = 0;
    this.retries++;
    this.state = 'waiting';
    this.waitUntil = now + this.waitMs;
    this.startedAt = now;
    this.events.push({ type: 'e_profile_retry', plan: this.plan, retries: this.retries });
    return true;
  }

  target() { return this.plan[this.step] === 'normal' ? this.normalFrames : this.extraFrames; }

  skip(now) {
    const pose = this.plan[this.step];
    if (!pose || pose === 'normal' || (this.state !== 'waiting' && this.state !== 'collecting')) return false;
    this.frames[pose] = [];
    this.poseResults[pose] = { status: 'skipped', reason: '사용자가 건너뜀' };
    this.events.push({ type: 'e_pose_result', pose, status: 'skipped', reason: '사용자가 건너뜀' });
    this.next(now);
    return true;
  }

  next(now) {
    const pose = this.plan[this.step];
    if (pose && (this.frames[pose] || []).length) {
      const subset = pose === 'normal' ? { normal: this.frames.normal } : { normal: this.frames.normal, [pose]: this.frames[pose] };
      const res = calibrateE(subset, this.cfg, pose === 'normal' ? ['normal'] : ['normal', pose]);
      const pr = res.poses[pose];
      this.poseResults[pose] = { status: pr.status, reason: pr.reason, warning: pr.warning ?? null, valid: pr.valid, frames: pr.frames };
      this.events.push({ type: 'e_pose_result', pose, status: pr.status, reason: pr.reason, warning: pr.warning ?? null, valid: pr.valid, frames: pr.frames });
      if (pose === 'normal' && pr.status !== 'ok') return this.finish(now);
    }
    this.step++;
    if (this.step >= this.plan.length) return this.finish(now);
    this.state = 'waiting';
    this.waitUntil = now + this.waitMs;
  }

  finish(now) {
    this.profile = calibrateE(this.frames, this.cfg, this.requested);
    this.profile.device_id = this.deviceId;
    this.profile.retries = this.retries;
    this.state = this.profile.status;
    this.durationMs = this.startedAt == null ? null : now - this.startedAt;
    this.events.push({
      type: 'e_profile_result', status: this.profile.status, reason: this.profile.reason, mode: this.profile.mode,
      requested_poses: this.profile.requested_poses, used_poses: this.profile.used_poses, missing_poses: this.profile.missing_poses,
      poses: this.profile.poses, warnings: this.profile.warnings, retries: this.retries, duration_ms: this.durationMs,
    });
  }

  frame(boxes, w, h, now) {
    if (this.state === 'waiting' && now >= this.waitUntil) this.state = 'collecting';
    if (this.state !== 'collecting') return;
    const pose = this.plan[this.step];
    (this.frames[pose] ||= []).push({ size: [w, h], boxes });
    if (this.frames[pose].length >= this.target()) this.next(now);
  }

  abort(reason) {
    if (this.state === 'waiting' || this.state === 'collecting') {
      const hadProfile = this.profile;
      this.state = hadProfile ? hadProfile.status : 'idle';
      this.events.push({ type: 'e_profile_aborted', reason });
    }
  }

  blocked(deviceId) {
    if (this.state !== 'ok') return null;
    if (this.profile.device_id && deviceId && this.profile.device_id !== deviceId) return '카메라 변경 - 재보정 필요';
    return null;
  }

  summary(now) {
    const pose = this.plan[this.step];
    return {
      state: this.state, mode: this.mode, plan: this.plan, step: this.step, pose: pose ?? null, pose_label: pose ? POSE_LABEL[pose] : null,
      collected: pose ? (this.frames[pose]?.length ?? 0) : 0, target: pose ? this.target() : 0,
      wait_left_ms: this.state === 'waiting' ? Math.max(0, this.waitUntil - now) : 0,
      pose_results: this.poseResults, retries: this.retries, duration_ms: this.durationMs,
      requested: this.profile?.requested_poses ?? this.requested, used: this.profile?.used_poses ?? [], missing: this.profile?.missing_poses ?? [],
    };
  }
}
