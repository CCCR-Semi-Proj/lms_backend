// STEP 5 실험 모드: 조명 분석 → 영상 전처리 → (기존 추론) → 사용자별 좌석 초기 보정 판정.
// 실험 모드를 끄면 기존 페이지 동작과 같다. 영상은 메모리에서만 쓰고 저장·전송하지 않는다.
import { lightingFeatures, classify, claheRgba, choose, LightingTracker } from './adaptive.js';
import { calibrate, decideCalibrated, updateDrift, CALIBRATION_DEFAULTS } from './calibration.js';
import { SeatStabilizer } from './stabilizer.js';
import { calibrateProfile, updateProfileDrift, newDriftState, PROFILE_DEFAULTS, POSES, POSE_LABEL } from './seat_profile.js';
import { ECalibrator, E_DEFAULTS, newEDriftState, updateEDrift } from './seat_estate.js';

const round = (v, d = 1) => (v == null ? null : Math.round(v * 10 ** d) / 10 ** d);

function stats(a) {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
  return { mean: round(a.reduce((x, y) => x + y, 0) / a.length, 2), p50: round(q(0.5), 2), p95: round(q(0.95), 2), n: a.length };
}

export class Experiment {
  constructor() {
    this.enabled = false;
    this.policy = 'none';          // STEP 6: 추가 영상 전처리는 기본 비활성화
    this.reanalyzeEvery = 10;        // 프레임 (500 ms 간격이면 5초)
    this.exposureWaitMs = 2000;      // 카메라 자동 노출 안정화 대기
    this.calibFrames = 10;
    this.cfg = { ...CALIBRATION_DEFAULTS, minFrames: 10 };
    this.deviceId = null;
    // STEP 7 D 방식 (자세 범위 보정)
    this.profileCfg = { ...PROFILE_DEFAULTS, minFrames: 3 };
    this.profileFrames = { normal: 10, extra: 6 };
    this.poseWaitMs = 3000;          // 자세를 바꿀 시간
    this.resetProfile();
    // STEP 8 E 방식 (자세별 독립 프로필 + 판정 유보 + 시간 기반 이석 확정)
    this.eCfg = { ...E_DEFAULTS };
    this.eCal = new ECalibrator(this.eCfg, { normalFrames: 10, extraFrames: 6, waitMs: 3000 });
    this.eDrift = newEDriftState();
    this.eDriftMs = null;
    this.reset('초기화');
  }

  // E 보정 시작. mode: 'single' | 'multi'
  startE(mode, poses) {
    this.eCal.start(mode, poses, performance.now(), this.deviceId);
    this.eDrift = newEDriftState();
  }

  eProfile() { return this.eCal.state === 'ok' || this.eCal.state === 'failed' ? this.eCal.profile : null; }
  eBlocked() { return this.eCal.blocked(this.deviceId); }

  eFrame(boxes, w, h) {
    const before = this.eCal.state;
    this.eCal.frame(boxes, w, h, performance.now());
    if (before !== 'ok' && this.eCal.state === 'ok') this.eDrift = newEDriftState();
    this.eDriftMs = null;
    const p = this.eCal.profile;
    if (this.eCal.state === 'ok' && !this.eBlocked() && p.frame_size[0] === w && p.frame_size[1] === h) {
      const t0 = performance.now();
      const st = updateEDrift(this.eDrift, boxes, w, h, p, this.eCfg);
      this.eDriftMs = performance.now() - t0;
      if (st.last_event === 'warn') this.eCal.events.push({ type: 'recalibration_warning', method: 'E', reason: st.warning_reason, count: st.count });
      if (st.last_event === 'clear') this.eCal.events.push({ type: 'recalibration_warning_cleared', method: 'E', reason: `판정 근거 있는 정상 범위 ${this.eCfg.clearFrames}프레임 연속` });
    }
  }

  resetProfile() {
    this.profileState = 'idle';      // idle | waiting | collecting | ok | failed
    this.profile = null;
    this.profilePlan = [];
    this.profileStep = 0;
    this.profileCollected = {};
    this.profileDrift = newDriftState();
    this.profileDriftMs = null;
    this.profileEvents = [];         // main.js가 꺼내 로그에 남긴다
  }

  // poses: 수집할 자세 목록(normal은 항상 처음). 자세마다 poseWaitMs 대기 후 프레임을 모은다.
  startProfile(poses) {
    const plan = ['normal', ...POSES.slice(1).filter((p) => poses.includes(p))];
    this.resetProfile();
    this.profilePlan = plan;
    this.profileState = 'waiting';
    this.profileWaitUntil = performance.now() + Math.max(this.exposureWaitMs, this.poseWaitMs);
    this.profileEvents.push({ type: 'profile_start', plan });
  }

  // 현재 자세 수집을 건너뛴다(normal은 건너뛸 수 없음).
  skipPose() {
    const pose = this.profilePlan[this.profileStep];
    if (!pose || pose === 'normal' || (this.profileState !== 'waiting' && this.profileState !== 'collecting')) return false;
    this.profileCollected[pose] = [];
    this.profileEvents.push({ type: 'profile_pose_skipped', pose });
    this.nextPose();
    return true;
  }

  nextPose() {
    // 정상 착석이 실패하면 나머지 자세를 모으지 않고 바로 실패를 알린다(사용자 부담 줄이기)
    if (this.profilePlan[this.profileStep] === 'normal') {
      const check = calibrateProfile({ normal: this.profileCollected.normal || [] }, this.profileCfg);
      if (check.status !== 'ok') return this.finishProfile();
    }
    this.profileStep++;
    if (this.profileStep >= this.profilePlan.length) return this.finishProfile();
    this.profileState = 'waiting';
    this.profileWaitUntil = performance.now() + this.poseWaitMs;
    this.profileEvents.push({ type: 'profile_pose_next', pose: this.profilePlan[this.profileStep] });
  }

  finishProfile() {
    const frames = Object.fromEntries(Object.entries(this.profileCollected).filter(([, v]) => v.length));
    this.profile = calibrateProfile(frames, this.profileCfg);
    this.profile.device_id = this.deviceId;
    this.profileState = this.profile.status;
    this.profileCollected = {};
    this.profileDrift = newDriftState();
    this.profileEvents.push({ type: 'profile_result', status: this.profile.status, reason: this.profile.reason, mode: this.profile.mode });
  }

  // D 판정을 막아야 하는 이유 (null이면 판정 가능). 보정 전·실패·해상도 변경은 decideProfile이 이유를 준다.
  profileBlocked() {
    if (this.profileState !== 'ok') return null;
    if (this.profile.device_id && this.deviceId && this.profile.device_id !== this.deviceId) return '카메라 변경 - 재보정 필요';
    return null;
  }

  profileTarget() {
    const pose = this.profilePlan[this.profileStep];
    return pose === 'normal' ? this.profileFrames.normal : this.profileFrames.extra;
  }

  // D 보정 수집과 재보정 경고. boxes: 점수 기준을 넘은 박스
  profileFrame(boxes, w, h) {
    const now = performance.now();
    if (this.profileState === 'waiting' && now >= this.profileWaitUntil) this.profileState = 'collecting';
    if (this.profileState === 'collecting') {
      const pose = this.profilePlan[this.profileStep];
      (this.profileCollected[pose] ||= []).push({ size: [w, h], boxes });
      if (this.profileCollected[pose].length >= this.profileTarget()) this.nextPose();
    }
    this.profileDriftMs = null;
    if (this.profileState === 'ok' && !this.profileBlocked() && this.profile.frame_size[0] === w && this.profile.frame_size[1] === h) {
      const t0 = performance.now();
      const st = updateProfileDrift(this.profileDrift, boxes, w, h, this.profile, this.profileCfg);
      this.profileDriftMs = performance.now() - t0;
      if (st.last_event === 'warn') this.profileEvents.push({ type: 'recalibration_warning', method: 'D', reason: st.warning_reason, count: st.count });
      if (st.last_event === 'clear') this.profileEvents.push({ type: 'recalibration_warning_cleared', method: 'D', reason: `정상 범위 복귀 ${this.profileCfg.clearFrames}프레임 연속` });
    }
  }

  profileSummary() {
    const pose = this.profilePlan[this.profileStep];
    return {
      state: this.profileState, plan: this.profilePlan, step: this.profileStep, pose: pose ?? null, pose_label: pose ? POSE_LABEL[pose] : null,
      collected: pose ? (this.profileCollected[pose]?.length ?? 0) : 0, target: pose ? this.profileTarget() : 0,
      blocked: this.profileBlocked(), drift: { ...this.profileDrift }, driftMs: this.profileDriftMs,
      mode: this.profile?.mode ?? null, result: this.profile,
    };
  }

  // 카메라 재시작: 조명·시간 기록만 비우고 보정 결과는 유지한다(카메라·해상도 변경 시 재보정 필요 여부를 확인하기 위함).
  restart(reason, deviceId) {
    const keep = { calib: this.calib, calibState: this.calibState === 'ok' || this.calibState === 'failed' ? this.calibState : 'idle' };
    // D 보정 결과도 유지한다. 수집 중이었다면 중단(처음부터 다시).
    if (this.profileState !== 'ok' && this.profileState !== 'failed' && this.profileState !== 'idle') {
      this.resetProfile();
      this.profileEvents.push({ type: 'profile_aborted', reason });
    }
    this.eCal.abort(reason);       // E: 수집 중이면 중단(보정 결과는 유지)
    this.reset(reason);
    this.deviceId = deviceId ?? null;
    if (keep.calib) {
      this.calib = keep.calib;
      this.calibState = keep.calibState;
    }
  }

  // C 판정을 막아야 하는 이유 (null이면 판정 가능)
  blocked() {
    if (this.calibState !== 'ok') return null; // 보정 전·실패는 decideCalibrated가 이유를 준다
    if (this.calib.device_id && this.deviceId && this.calib.device_id !== this.deviceId) return '카메라 변경 - 재보정 필요';
    return null;
  }

  reset(reason) {
    this.tracker = new LightingTracker(3);
    this.frameNo = 0;
    this.startedAt = performance.now();
    this.features = null;
    this.rawLighting = null;
    this.method = 'none';
    this.calibState = 'idle';        // idle | waiting | collecting | ok | failed
    this.calib = null;
    this.collected = [];
    this.needsRecalibration = false;
    this.calibStab = new SeatStabilizer(3);
    this.lastDecision = null;
    this.errors = 0;
    this.reason = reason;
    this.timing = { lighting: [], image_preprocess: [], preprocess: [], inference: [], postprocess: [], calibration: [], total: [] };
  }

  startCalibration() {
    this.calibState = 'waiting';
    this.calibWaitUntil = performance.now() + this.exposureWaitMs;
    this.collected = [];
    this.calib = null;
    this.needsRecalibration = false;
    this.calibStab = new SeatStabilizer(3);
  }

  // 조명 분석(주기적)과 영상 전처리. 오류는 원본으로 되돌린다.
  beforeFrame(rgba, w, h) {
    const t0 = performance.now();
    this.frameNo++;
    let lightingMs = 0;
    const warm = performance.now() - this.startedAt >= this.exposureWaitMs;
    try {
      if (warm && (this.features === null || this.frameNo % this.reanalyzeEvery === 0)) {
        this.features = lightingFeatures(rgba, w, h);
        this.rawLighting = classify(this.features);
        this.lightingState = this.tracker.update(this.rawLighting[0]);
      }
      lightingMs = performance.now() - t0;
      this.method = warm && this.tracker.current ? choose(this.policy, this.tracker.current) : 'none';
    } catch (e) {
      this.errors++;
      this.method = 'none';
      this.rawLighting = ['error', String(e.message)];
    }
    const t1 = performance.now();
    let pixels = rgba;
    if (this.method === 'clahe') {
      try {
        pixels = claheRgba(rgba, w, h, 2.0, 8);
      } catch (e) {
        this.errors++;
        this.method = 'none';
        pixels = rgba;
      }
    }
    const t2 = performance.now();
    this.timing.lighting.push(lightingMs);
    this.timing.image_preprocess.push(t2 - t1);
    return { pixels, t0 };
  }

  // dets: personDetections 결과(점수 기준 전), conf: 현재 판정 conf
  afterFrame(dets, w, h, times) {
    const t0 = performance.now();
    const boxes = dets.filter((d) => d.score > this.cfg.conf).map((d) => ({ box: [d.x1, d.y1, d.x2, d.y2], score: d.score }));
    if (this.calibState === 'waiting' && performance.now() >= this.calibWaitUntil) this.calibState = 'collecting';
    if (this.calibState === 'collecting') {
      this.collected.push({ size: [w, h], boxes, lighting: this.features ? { p50: this.features.p50 } : null });
      if (this.collected.length >= this.calibFrames) {
        this.calib = calibrate(this.collected, this.cfg);
        this.calib.device_id = this.deviceId;
        this.calibState = this.calib.status;
        this.collected = [];
      }
    }
    this.profileFrame(boxes, w, h);
    this.eFrame(boxes, w, h);
    let decision = null, stable = null;
    const block = this.blocked();
    if (block) this.needsRecalibration = true;
    if (this.calibState === 'ok' && !block) {
      decision = decideCalibrated(boxes, w, h, this.calib, this.cfg);
      if (decision.needs_recalibration || updateDrift(this.calib, boxes, w, h, this.cfg)) this.needsRecalibration = true;
      if (decision.state === 'unknown') this.calibStab.reset(); else stable = this.calibStab.update(decision.state);
    }
    const largest = boxes.length ? Math.max(...boxes.map((b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]))) / (w * h) : null;
    this.lastDecision = { decision, stable, largestArea: largest };
    const t1 = performance.now();
    this.timing.calibration.push(t1 - t0);
    for (const k of ['preprocess', 'inference', 'postprocess']) this.timing[k].push(times[k]);
    this.timing.total.push(t1 - times.t0);
    for (const v of Object.values(this.timing)) if (v.length > 600) v.shift();
    return this.lastDecision;
  }

  drawOverlay(ctx, w, h) {
    ctx.save();
    if (this.calib && this.calib.status === 'ok') {
      const [x1, y1, x2, y2] = this.calib.user_roi;
      ctx.setLineDash([10, 6]);
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#fe640b'; // C 사용자 ROI
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
    }
    if (this.profile && this.profile.status === 'ok') {
      const z = this.profile.zone;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#8839ef'; // D 중심 구역 (박스 중심점이 이 안에 있어야 함)
      ctx.strokeRect(z.cx[0] * w, z.cy[0] * h, (z.cx[1] - z.cx[0]) * w, (z.cy[1] - z.cy[0]) * h);
      const [x1, y1, x2, y2] = this.profile.region;
      ctx.setLineDash([2, 6]);
      ctx.lineWidth = 1;
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h); // D 좌석 영역(참고)
    }
    const ep = this.eCal.profile;
    if (ep && ep.status === 'ok') {
      // E 정상 착석 중심 범위 ± tx/ty (자세 일치 중심 조건, 참고 표시)
      const n = ep.poses.normal.profile, c = this.eCfg;
      ctx.setLineDash([]);
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#04a5e5';
      ctx.strokeRect((n.cx_lo - c.tx) * w, (n.cy_lo - c.ty) * h, (n.cx_hi - n.cx_lo + 2 * c.tx) * w, (n.cy_hi - n.cy_lo + 2 * c.ty) * h);
    }
    ctx.restore();
  }

  summary() {
    const f = this.features;
    const d = this.lastDecision;
    return {
      policy: this.policy,
      lighting: {
        frame_class: this.rawLighting?.[0] ?? null, why: this.rawLighting?.[1] ?? null,
        applied_class: this.tracker.current, pending: this.lightingState?.pending ?? null,
        features: f && { mean: f.mean, p50: f.p50, p95: f.p95, bright_ratio: f.bright_ratio, dark_ratio: f.dark_ratio, roi_mean: f.roi_mean, outside_mean: f.outside_mean },
        reanalyze_every_frames: this.reanalyzeEvery,
      },
      image_preprocess: this.method === 'clahe' ? { method: 'clahe', clip: 2.0, tile: 8 } : { method: 'none' },
      calibration: {
        state: this.calibState, collected: this.collected.length, target_frames: this.calibFrames,
        needs_recalibration: this.needsRecalibration, blocked: this.blocked(),
        drift_reason: this.calib?.drift_reason ?? null, drift_count: this.calib?.drift_count ?? 0,
        result: this.calib, area_ratio: this.cfg.areaRatio,
      },
      calibrated: d && {
        reference_area: this.calib?.area ?? null, current_largest_area: round(d.largestArea, 4),
        relative: this.calib?.area && d.largestArea ? round(d.largestArea / this.calib.area, 3) : null,
        raw: d.decision?.state ?? null, stabilized: d.stable, reason: d.decision?.reason ?? null,
      },
      profile: this.profileSummary(),
      e: { ...this.eCal.summary(performance.now()), drift: { ...this.eDrift }, driftMs: this.eDriftMs, blocked: this.eBlocked() },
      errors: this.errors,
      frames: this.frameNo,
      timing_ms: Object.fromEntries(Object.entries(this.timing).map(([k, v]) => [k, stats(v)])),
      js_heap_bytes: performance.memory?.usedJSHeapSize ?? null,
      reset_reason: this.reason,
    };
  }
}

// 카메라 없이 연속 실행을 확인하기 위한 가상 영상(사람 없음). 밝기가 주기적으로 바뀌어 조명 전환을 흉내 낸다.
export function syntheticStream(w = 640, h = 480, periodMs = 20000) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  const start = performance.now();
  let raf;
  const draw = () => {
    const t = performance.now() - start;
    const phase = Math.floor(t / periodMs) % 3; // 0 어두움, 1 보통, 2 창문 역광
    const base = [25, 120, 90][phase];
    ctx.fillStyle = `rgb(${base},${base},${base})`;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 40; i++) { // 약한 무늬
      const v = base + ((i * 37) % 30) - 15;
      ctx.fillStyle = `rgb(${v},${v + 3},${v})`;
      ctx.fillRect((i * 53) % w, (i * 97) % h, 40, 30);
    }
    if (phase === 2) { ctx.fillStyle = '#fafafa'; ctx.fillRect(0, 0, w, h / 3); }
    raf = requestAnimationFrame(draw);
  };
  draw();
  const stream = c.captureStream(15);
  stream.getVideoTracks()[0].addEventListener('ended', () => cancelAnimationFrame(raf));
  return stream;
}
