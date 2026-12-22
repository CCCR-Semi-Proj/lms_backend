// STEP 7 D 방식: 자세 범위 초기 보정(좌석 프로필) + 공간 판정 + 재보정 경고 (실험 모드 전용).
// seat_profile.py와 같은 계산을 한다(파리티 테스트로 확인). 박스 좌표만 쓰며 영상은 저장하지 않는다.
// 설계와 한계는 seat_profile.py 문서 문자열 참고.

export const POSES = ['normal', 'head_down', 'lean_back', 'lean_side'];
export const POSE_LABEL = { normal: '정상 착석', head_down: '고개 숙임·필기', lean_back: '의자에 기대기', lean_side: '자연스러운 좌우 기울임' };

export const PROFILE_DEFAULTS = {
  conf: 0.3, minFrames: 3, minValid: 0.8, poseMinValid: 0.5, minorRelArea: 0.3, ambiguousMax: 0.2,
  maxAreaCv: 0.25, maxCenterStd: 0.08, linkOverlap: 0.3,
  centerMargin: 0.12, centerYMargin: 0.1, areaFactor: 0.7, heightFactor: 0.7,
  singleCenterMargin: 0.1, singleAreaFactor: 0.4, singleHeightFactor: 0.5,
  regionMargin: 0.1, useHeight: true, useRegion: false, minOverlap: 0.5,
  fullFrameCover: 0.95, wideZone: 0.8,
  driftHigh: 1.5, driftFrames: 20, shiftFrames: 60, clearFrames: 6, gated: true,
};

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
const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);

function overlap(b, region) {
  const a = area(b);
  if (a <= 0) return 0;
  const iw = Math.max(0, Math.min(b[2], region[2]) - Math.max(b[0], region[0]));
  const ih = Math.max(0, Math.min(b[3], region[3]) - Math.max(b[1], region[1]));
  return (iw * ih) / a;
}

const norm = (b, w, h) => [b[0] / w, b[1] / h, b[2] / w, b[3] / h];

// 프레임에서 보정 대상 박스. state: one | none | ambiguous
export function pickTarget(boxes, conf, minorRelArea) {
  const people = boxes.filter((b) => b.score > conf).sort((a, b) => area(b.box) - area(a.box));
  if (!people.length) return { box: null, state: 'none' };
  const big = people.filter((b) => area(b.box) >= area(people[0].box) * minorRelArea);
  if (big.length > 1) return { box: null, state: 'ambiguous' };
  return { box: [...people[0].box], state: 'one' };
}

// framesByPose: { pose: [{ size: [w, h], boxes: [{ box, score }] }] }. normal 필수.
export function calibrateProfile(framesByPose, cfg = PROFILE_DEFAULTS) {
  const normal = framesByPose.normal || [];
  const poses = {};
  const fail = (reason, frameSize = null) => ({ status: 'failed', reason, mode: null, poses, frame_size: frameSize });
  if (normal.length < (cfg.gated ? cfg.minFrames : 1)) return fail(`정상 착석 프레임 부족 (${normal.length}/${cfg.minFrames})`);
  const sizes = new Set(Object.values(framesByPose).flatMap((fs) => (fs || []).map((f) => f.size.join('x'))));
  if (sizes.size > 1) return fail('보정 중 해상도가 바뀜');
  const [w, h] = normal[0].size;

  const collect = (frames, ref) => {
    const picked = [];
    let ambiguous = 0, unlinked = 0;
    for (const f of frames) {
      const { box, state } = pickTarget(f.boxes, cfg.conf, cfg.minorRelArea);
      if (state === 'ambiguous') { ambiguous++; continue; }
      if (!box) continue;
      const nb = norm(box, w, h);
      if (ref && overlap(nb, ref) < cfg.linkOverlap) { unlinked++; continue; }
      picked.push(nb);
    }
    return { picked, ambiguous, unlinked };
  };

  const n = normal.length;
  const { picked, ambiguous } = collect(normal, null);
  const rec = { frames: n, valid: picked.length, ambiguous, unlinked: 0, used: false };
  poses.normal = rec;
  if (cfg.gated && ambiguous > n * cfg.ambiguousMax) {
    rec.reason = '비슷한 크기의 사람이 여러 명 검출되어 보정 대상을 정할 수 없음';
    return fail(rec.reason, [w, h]);
  }
  if (!picked.length || (cfg.gated && picked.length < n * cfg.minValid)) {
    rec.reason = '정상 착석(대상 1명) 프레임 부족';
    return fail(rec.reason, [w, h]);
  }
  const areas = picked.map(area);
  const medArea = median(areas);
  const cv = medArea > 0 ? pstdev(areas) / medArea : Infinity;
  const cstd = Math.max(pstdev(picked.map((b) => (b[0] + b[2]) / 2)), pstdev(picked.map((b) => (b[1] + b[3]) / 2)));
  rec.area_cv = r4(cv);
  rec.center_std = r4(cstd);
  if (cfg.gated && (cv > cfg.maxAreaCv || cstd > cfg.maxCenterStd)) {
    rec.reason = '정상 착석 중 박스 위치·크기 변동이 큼 (자세를 유지한 채 다시 시도)';
    return fail(rec.reason, [w, h]);
  }
  const ref = [0, 1, 2, 3].map((i) => median(picked.map((b) => b[i])));
  Object.assign(rec, { used: true, reason: '사용', box: ref.map(r4), area: r4(medArea) });
  const all = { normal: picked };

  for (const pose of POSES.slice(1)) {
    const frames = framesByPose[pose] || [];
    if (!frames.length) continue;
    const got = collect(frames, ref);
    const pr = { frames: frames.length, valid: got.picked.length, ambiguous: got.ambiguous, unlinked: got.unlinked, used: false };
    poses[pose] = pr;
    if (frames.length < (cfg.gated ? cfg.minFrames : 1)) pr.reason = '프레임 부족 (이 자세 제외)';
    else if (cfg.gated && got.ambiguous > frames.length * cfg.ambiguousMax) pr.reason = '비슷한 크기의 사람이 여러 명 (이 자세 제외)';
    else if (!got.picked.length || (cfg.gated && got.picked.length < frames.length * cfg.poseMinValid)) pr.reason = '대상 박스를 충분히 찾지 못함 (이 자세 제외)';
    else {
      const mb = [0, 1, 2, 3].map((i) => median(got.picked.map((b) => b[i])));
      Object.assign(pr, { used: true, reason: '사용', box: mb.map(r4), area: r4(median(got.picked.map(area))) });
      all[pose] = got.picked;
    }
  }

  const used = Object.keys(all);
  const mode = used.length > 1 ? 'multi' : 'single';
  const margin = mode === 'multi' ? cfg.centerMargin : cfg.singleCenterMargin;
  const aF = mode === 'multi' ? cfg.areaFactor : cfg.singleAreaFactor;
  const hF = mode === 'multi' ? cfg.heightFactor : cfg.singleHeightFactor;
  const every = used.flatMap((p) => all[p]);
  const cxs = every.map((b) => (b[0] + b[2]) / 2), cys = every.map((b) => (b[1] + b[3]) / 2);
  const ars = every.map(area), hts = every.map((b) => b[3] - b[1]), bottoms = every.map((b) => b[3]);
  const pb = used.map((p) => poses[p].box);
  const rx1 = Math.min(...pb.map((b) => b[0])), ry1 = Math.min(...pb.map((b) => b[1]));
  const rx2 = Math.max(...pb.map((b) => b[2])), ry2 = Math.max(...pb.map((b) => b[3]));
  const mx = (rx2 - rx1) * cfg.regionMargin, my = (ry2 - ry1) * cfg.regionMargin;
  const region = [r4(Math.max(0, rx1 - mx)), r4(Math.max(0, ry1 - my)), r4(Math.min(1, rx2 + mx)), r4(Math.min(1, ry2 + my))];
  const min = (a) => Math.min(...a), max = (a) => Math.max(...a);
  const zone = {
    cx: [r4(Math.max(0, min(cxs) - margin)), r4(Math.min(1, max(cxs) + margin))],
    cy: [r4(Math.max(0, min(cys) - cfg.centerYMargin)), r4(Math.min(1, max(cys) + cfg.centerYMargin))],
  };
  const warnings = [];
  const full = area(region) >= cfg.fullFrameCover;
  if (full) warnings.push('좌석 영역이 화면 전체에 가까움: 영역 겹침은 위치 구분에 쓸 수 없음 (중심 구역·면적으로 판정)');
  if (zone.cx[1] - zone.cx[0] >= cfg.wideZone) warnings.push('좌석 중심 구역이 넓음: 좌우 이탈 구분이 약해질 수 있음');
  return {
    status: 'ok', reason: '보정 완료', mode, frame_size: [w, h], poses, used_poses: used,
    reference_box: ref.map(r4), reference_area: r4(medArea),
    ranges: {
      cx: [r4(min(cxs)), r4(max(cxs))], cy: [r4(min(cys)), r4(max(cys))], area: [r4(min(ars)), r4(max(ars))],
      height: [r4(min(hts)), r4(max(hts))], bottom: [r4(min(bottoms)), r4(max(bottoms))],
    },
    zone, area_lo: r4(min(ars) * aF), height_lo: r4(min(hts) * hF), region, region_full_frame: full, warnings,
  };
}

export function boxChecks(box, score, w, h, profile, cfg = PROFILE_DEFAULTS) {
  const b = norm(box, w, h);
  const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
  const a = area(b), height = b[3] - b[1];
  const z = profile.zone;
  const checks = {
    score: score > cfg.conf,
    center: z.cx[0] <= cx && cx <= z.cx[1] && z.cy[0] <= cy && cy <= z.cy[1],
    area: a >= profile.area_lo,
    height: !cfg.useHeight || height >= profile.height_lo,
    region: !cfg.useRegion || overlap(b, profile.region) >= cfg.minOverlap,
  };
  return {
    cx: r4(cx), cy: r4(cy), area: r4(a), height: r4(height), bottom: r4(b[3]), region_overlap: r4(overlap(b, profile.region)),
    checks, pass: Object.values(checks).every(Boolean),
  };
}

// D 판정. state: present | absent | unknown. chosen = 통과한 박스 중 가장 큰 박스의 인덱스
export function decideProfile(boxes, w, h, profile, cfg = PROFILE_DEFAULTS) {
  if (!profile || profile.status !== 'ok') return { state: 'unknown', reason: profile ? profile.reason : '보정 전', boxes: [], chosen: null };
  if (profile.frame_size[0] !== w || profile.frame_size[1] !== h) {
    return { state: 'unknown', reason: '해상도 변경 - 재보정 필요', boxes: [], chosen: null, needs_recalibration: true };
  }
  const checks = boxes.map((b) => boxChecks(b.box, b.score, w, h, profile, cfg));
  let chosen = null;
  checks.forEach((c, i) => { if (c.pass && (chosen === null || c.area > checks[chosen].area)) chosen = i; });
  return { state: chosen === null ? 'absent' : 'present', boxes: checks, chosen };
}

export const newDriftState = () => ({ count: 0, reason: null, warning: false, warning_reason: null, ok_streak: 0, last_event: null });

// D 재보정 경고 갱신. last_event: null | 'warn' | 'clear'
export function updateProfileDrift(state, boxes, w, h, profile, cfg = PROFILE_DEFAULTS) {
  state.last_event = null;
  const people = boxes.filter((b) => b.score > cfg.conf);
  if (!people.length) {
    state.count = 0; state.reason = null; state.ok_streak = 0;
    return state;
  }
  const target = people.reduce((a, b) => (area(b.box) > area(a.box) ? b : a));
  const c = boxChecks(target.box, target.score, w, h, profile, cfg);
  const [lo, hi] = profile.ranges.area;
  let reason = null;
  if (c.checks.center && c.area > hi * cfg.driftHigh) reason = 'size_large';
  else if (!c.checks.center && lo * 0.75 <= c.area && c.area <= hi * 1.33 && c.checks.height) reason = 'shift';
  state.count = reason && reason === state.reason ? state.count + 1 : reason ? 1 : 0;
  state.reason = reason;
  const passing = people.some((b) => boxChecks(b.box, b.score, w, h, profile, cfg).pass);
  state.ok_streak = passing && reason === null ? state.ok_streak + 1 : 0;
  const need = reason === 'size_large' ? cfg.driftFrames : cfg.shiftFrames;
  if (reason && !state.warning && state.count >= need) {
    state.warning = true; state.warning_reason = reason; state.last_event = 'warn';
  } else if (state.warning && state.ok_streak >= cfg.clearFrames) {
    state.warning = false; state.warning_reason = null; state.last_event = 'clear';
  }
  return state;
}
