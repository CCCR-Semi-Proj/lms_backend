// 사진 검수·증강 비교 페이지. 데이터는 로컬 서버의 JSON만 읽고, 사진은 image_id로 요청한다.
// 사진 이름 등 데이터는 모두 textContent로 넣는다(innerHTML 미사용).

const LIGHT = { bright: '밝은 환경', low_light: '어두운 환경', backlight: '역광' };
const LABEL = { present: '착석(present)', absent: '부재(absent)' };
const LEVEL = { weak: '약', medium: '중', strong: '강' };
const FLAG = {
  low_light_but_bright_image: '저조도 특성 약함 (p50·암부 비율 기준, 자동 노출 가능성)',
  low_light_not_darker_than_bright_set: 'bright 원본보다 어둡지 않음',
  bright_but_dark_image: '밝은 환경 특성 약함',
  backlight_but_center_not_darker: '역광 특성 약함 (중앙이 가장자리보다 어둡지 않음)',
  highlight_clipping: '밝은 영역 포화 많음',
  exact_duplicate: '완전 중복',
  similar_to_dev_reference: '개발용 사진 5장과 유사',
  absent_but_standing_in_roi: 'absent인데 좌석 영역 안에 서 있음 (판정 규칙 확인)',
  present_with_absent_tag: 'present인데 부재 태그',
  absent_with_present_tag: 'absent인데 착석 태그',
  unknown_finder_tag: '목록에 없는 Finder 태그',
  filename_finder_tag_mismatch: '파일 이름 설명과 Finder 태그가 다름',
  filename_lighting_mismatch: '파일 이름 조명과 폴더 분류가 다름',
  finder_tag_none: 'Finder 태그 없음',
  finder_tag_error: 'Finder 태그 읽기 실패',
  finder_tag_unavailable: 'Finder 태그 확인 불가(macOS 아님)',
  present_but_no_person_detected: 'present인데 사람 검출 없음 (참고)',
  empty_seat_but_person_detected: 'empty_seat인데 사람 검출 (참고)',
};

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const kid of kids) if (kid != null) e.append(kid);
  return e;
};
const fmt = (v, d = 1) => (v == null ? '-' : Number(v).toFixed(d));
const pct = (v) => (v == null ? '-' : `${(v * 100).toFixed(1)}%`);

let audit = null;
let records = null;

async function getJson(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) return null;
  return r.json();
}

function table(head, rows) {
  const t = el('table');
  t.append(el('tr', {}, ...head.map((h) => el('th', { text: h }))));
  for (const row of rows) t.append(el('tr', {}, ...row.map((c) => el('td', { text: String(c) }))));
  return t;
}

// ---------- 전체 검수 ----------

function renderCounts() {
  const c = audit.counts;
  const rows = [];
  for (const lo of Object.keys(LIGHT)) {
    const p = c.by_condition[`${lo}/present`] ?? 0;
    const a = c.by_condition[`${lo}/absent`] ?? 0;
    rows.push([LIGHT[lo], p, a, p + a]);
  }
  rows.push(['합계', rows.reduce((s, r) => s + r[1], 0), rows.reduce((s, r) => s + r[2], 0), c.total]);
  const box = $('counts');
  box.replaceChildren(
    table(['조명', 'present', 'absent', '합계'], rows),
    el('p', { class: 'note', text: `디코딩 가능 ${c.decodable}/${c.total}장 · 해상도 ${Object.entries(c.by_resolution).map(([k, v]) => `${k} ${v}장`).join(', ')} · 검토 필요 ${c.needs_review}장` }),
    el('h3', { text: '팀원·촬영 회차별' }),
    table(['팀원/조명/착석', '장수'], Object.entries(c.by_contributor)),
    el('p', { class: 'note', text: '팀원 정보가 사진에 없어 unknown으로 표시합니다. 촬영 회차는 파일 이름 형식·해상도·촬영 시각으로 추정한 값(inferred)이며, contributors.csv로 지정할 수 있습니다.' }),
    table(['촬영 회차', '장수'], Object.entries(c.by_capture_group)),
  );
}

function renderCondStats() {
  const rows = Object.entries(audit.condition_stats).map(([k, s]) => {
    const [lo, la] = k.split('/');
    return [`${LIGHT[lo]} / ${la === 'all' ? '전체' : la}`, s.n, fmt(s.mean), fmt(s.median), fmt(s.std), fmt(s.p5), fmt(s.p95), pct(s.dark_ratio), pct(s.bright_ratio), fmt(s.border_minus_center), `${fmt(s.mean_range[0])}~${fmt(s.mean_range[1])}`];
  });
  $('cond-stats').replaceChildren(
    table(['조건', 'n', '평균', '중앙값', '표준편차', 'P5', 'P95', `암부(≤${audit.rules.dark_y_max})`, `밝은 영역(≥${audit.rules.bright_y_min})`, '가장자리−중앙', '평균 범위'], rows),
  );
}

function renderDistribution() {
  const d = audit.distribution;
  if (!d) return;
  const tagNames = Object.keys(d.tags);
  const cells = Object.keys(d.lighting_label_tag);
  const feas = Object.entries(d.dataset_feasibility).map(([k, v]) => [k, v.need_min, v.originals, v.unique_files ?? '-', v.without_label_conflict, v.independent_units, v.shortfall]);
  $('distribution').replaceChildren(
    el('p', { class: 'note', text: `Finder 태그 상태: ${Object.entries(d.tag_status).map(([k, v]) => `${k} ${v}장`).join(', ')} · 복수 태그 ${d.multi_tag_images}장 · 파일 이름 형식: ${Object.entries(d.by_family).map(([k, v]) => `${k} ${v}장`).join(', ')}` }),
    el('h3', { text: '조명·착석 × 조건 태그' }),
    table(['조명/착석', ...tagNames], cells.map((c) => [c, ...tagNames.map((t) => d.lighting_label_tag[c][t] ?? 0)])),
    el('h3', { text: '부족한 촬영 조건' }),
    el('p', { class: 'note', text: d.short_rule }),
    table(['조명/착석', '조건', '장수'], d.short_conditions.map((x) => [x.cell, x.tag, x.count])),
    el('h3', { text: '보정 50장 + 평가 200장 구성 가능성 (분리하지 않음)' }),
    table(['착석', '필요 최소', '원본', '같은 파일 제외', '라벨 충돌 제외', '독립 묶음 수', '부족'], feas),
    el('p', { class: 'note', text: `${d.feasibility_note} 유사 묶음 ${d.duplicate_groups.count}개(${d.duplicate_groups.images}장, 최대 ${d.duplicate_groups.largest}장).` }),
  );
}

function pathOf(id) {
  const r = audit.images.find((x) => x.image_id === id);
  return r ? r.source_path.normalize('NFC') : id;
}

function renderDups() {
  const d = audit.duplicates;
  const pairs = d.phash_candidates.map((p) => [p.distance, pathOf(p.a), pathOf(p.b), p.same_folder ? '같은 폴더' : '다른 폴더']);
  $('dups').replaceChildren(
    el('p', { text: `파일(SHA-256) 중복 ${d.sha256_groups.length}묶음 · 픽셀 완전 중복 ${d.pixel_groups.length}묶음 · 개발용 사진 ${audit.dev_reference.count}장과 유사 ${d.dev_reference_matches.length}건 · pHash 거리 ${d.phash_threshold} 이하 유사 후보 ${pairs.length}쌍 (자동 삭제 없음)` }),
    d.sha256_groups.length ? table(['같은 파일 (SHA-256)'], d.sha256_groups.map((g) => [g.map(pathOf).join('  =  ')])) : null,
    pairs.length ? el('details', {}, el('summary', { text: `유사 후보 ${pairs.length}쌍 보기` }), table(['pHash 거리', '사진 A', '사진 B', '위치'], pairs)) : null,
  );
}

function fillSelect(sel, values, labels = {}) {
  sel.replaceChildren(el('option', { value: '', text: '전체' }), ...values.map((v) => el('option', { value: v, text: labels[v] ?? v })));
  sel.addEventListener('change', renderCards);
}

function luma3x3(grid) {
  const g = el('div', { class: 'grid3', title: '3x3 영역 평균 휘도' });
  for (const row of grid) for (const v of row) {
    const c = el('div', { text: Math.round(v) });
    c.style.background = `rgb(${v},${v},${v})`;
    c.style.color = v > 128 ? '#000' : '#fff';
    g.append(c);
  }
  return g;
}

function card(r) {
  const flags = r.review_flags.map((f) => el('span', { class: 'chip warn', text: FLAG[f] ?? f }));
  const chips = el('div', { class: 'chips' },
    el('span', { class: 'chip', text: LIGHT[r.original_lighting] }),
    el('span', { class: 'chip', text: LABEL[r.label] }),
    el('span', { class: 'chip', text: `팀원 ${r.contributor_id}` }),
    el('span', { class: 'chip', text: `${r.capture_group_id} (${r.capture_group_source === 'inferred' ? '추정' : '지정'})` }),
    el('span', { class: 'chip', text: `${r.width}x${r.height} ${r.aspect}` }),
    ...(r.condition_tags ?? []).map((t) => el('span', { class: 'chip tag', text: `#${t}${(r.finder_tags ?? []).includes(t) ? '' : ' (파일 이름)'}` })),
    r.duplicate_group_id ? el('span', { class: 'chip', text: r.duplicate_group_id }) : null,
    r.needs_review ? null : el('span', { class: 'chip ok', text: '검토 표시 없음' }),
  );
  const body = el('div', { class: 'body' }, el('div', { class: 'path', text: r.source_path.normalize('NFC') }), chips);
  if (!r.decodable) {
    body.append(el('div', { class: 'chip warn', text: r.error ?? '디코딩 실패' }));
    return el('div', { class: 'card review' }, body);
  }
  if (flags.length) body.append(el('div', { class: 'chips' }, ...flags));
  const L = r.luma;
  const kv = el('div', { class: 'kv' });
  for (const [k, v] of [['평균', fmt(L.mean)], ['중앙값', fmt(L.median)], ['표준편차', fmt(L.std)], ['P5/P25', `${fmt(L.p5, 0)}/${fmt(L.p25, 0)}`],
    ['P50/P75', `${fmt(L.p50, 0)}/${fmt(L.p75, 0)}`], ['P95', fmt(L.p95, 0)], ['암부', pct(L.dark_ratio)], ['밝은 영역', pct(L.bright_ratio)],
    ['중앙', fmt(r.regions.center_mean)], ['가장자리', fmt(r.regions.border_mean)], ['위 1/3', fmt(r.regions.top_mean)], ['포화(255)', pct(L.clip_high_ratio)]]) {
    kv.append(el('span', { text: k }), el('span', { text: v }));
  }
  body.append(kv, luma3x3(r.regions.grid3x3_mean));
  if (r.similar_to.length) {
    body.append(el('div', { class: 'note', text: `유사 후보: ${r.similar_to.map((s) => `${pathOf(s.image_id)} (거리 ${s.distance})`).join(', ')}` }));
  }
  if (r.person_hint) body.append(el('div', { class: 'note', text: `사람 검출 참고값: ${r.person_hint.count}명, 최고 ${r.person_hint.max_score}` }));
  body.append(el('div', { class: 'note', text: `촬영 시각 ${r.capture_time} (${r.capture_time_source === 'filename' ? '파일 이름' : '파일 생성 시각, 복사 시각일 수 있음'}) · ${r.image_id}` }));
  const img = el('img', { src: `/img/original/${r.image_id}`, loading: 'lazy', alt: r.source_path.normalize('NFC') });
  const link = el('a', { href: `/img/original/${r.image_id}`, target: '_blank', rel: 'noopener' }, img);
  return el('div', { class: `card${r.needs_review ? ' review' : ''}` }, link, body);
}

function renderCards() {
  const f = {
    c: $('f-contrib').value, g: $('f-group').value, t: $('f-tag').value, l: $('f-light').value, b: $('f-label').value,
    review: $('f-review').checked, similar: $('f-similar').checked,
  };
  const list = audit.images.filter((r) => (!f.c || r.contributor_id === f.c) && (!f.g || r.capture_group_id === f.g)
    && (!f.t || (r.condition_tags ?? []).includes(f.t))
    && (!f.l || r.original_lighting === f.l) && (!f.b || r.label === f.b) && (!f.review || r.needs_review)
    && (!f.similar || r.similar_to.length || r.duplicate_of.length));
  $('f-count').textContent = `${list.length}장 표시`;
  $('cards').replaceChildren(...list.map(card));
}

// ---------- 대표 샘플 비교 ----------

function drawHist(canvas, hist, base) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 240;
  const h = canvas.clientHeight || 70;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const series = base ? [[base, 'rgba(120,120,128,0.55)'], [hist, 'rgba(25,95,200,0.85)']] : [[hist, 'rgba(120,120,128,0.8)']];
  const max = Math.max(...series.flatMap(([s]) => s.slice(1, 255)), 1); // 0·255 막대는 축척에서 제외
  for (const [s, color] of series) {
    ctx.fillStyle = color;
    for (let i = 0; i < 256; i++) {
      const v = Math.min(s[i] / max, 1) * (h - 2);
      ctx.fillRect((i / 256) * w, h - v, Math.max(w / 256, 1), v);
    }
  }
}

function statsBlock(s, before) {
  const kv = el('div', { class: 'kv' });
  const delta = (k, d = 1) => (before ? ` (${s[k] - before[k] >= 0 ? '+' : ''}${(s[k] - before[k]).toFixed(d)})` : '');
  for (const [k, v] of [['평균', `${fmt(s.mean)}${delta('mean')}`], ['중앙값', `${fmt(s.median)}${delta('median')}`],
    ['P5', fmt(s.p5, 0)], ['P95', fmt(s.p95, 0)], ['표준편차', fmt(s.std)], ['암부', pct(s.dark_ratio)],
    ['0 잘림', pct(s.clip_low_ratio)], ['255 잘림', pct(s.clip_high_ratio)]]) {
    kv.append(el('span', { text: k }), el('span', { text: v }));
  }
  return kv;
}

function metricsBlock(m) {
  const kv = el('div', { class: 'kv' });
  const b = m.before;
  const a = m.after;
  for (const [k, v] of [['밝은 영역 유지', `${(m.highlight_retention * 100).toFixed(1)}%`], ['밝은−어두운 대비', `${fmt(a.tonal_contrast)} (${m.contrast_change >= 0 ? '+' : ''}${fmt(m.contrast_change)})`],
    ['어두운 영역 평균', `${fmt(b.shadow_mean)}→${fmt(a.shadow_mean)}`], ['가장자리−중앙', `${fmt(b.border_minus_center)}→${fmt(a.border_minus_center)}`],
    ['암부 눌림', pct(m.crushed_ratio)], ['암부 계조 수', `${b.shadow_levels}→${a.shadow_levels}`]]) {
    kv.append(el('span', { text: k }), el('span', { text: v }));
  }
  return kv;
}

function tile(title, imgUrl, stats, hist, baseHist, baseStats, params, warnings, metrics) {
  const t = el('div', { class: 'tile' });
  if (imgUrl) t.append(el('a', { href: imgUrl, target: '_blank', rel: 'noopener' }, el('img', { src: imgUrl, loading: 'lazy', alt: title })));
  t.append(el('div', { class: 'title', text: title }));
  if (params) t.append(el('div', { class: 'params', text: JSON.stringify(params) }));
  if (stats) t.append(statsBlock(stats, baseStats));
  if (metrics) t.append(metricsBlock(metrics));
  if (warnings?.length) t.append(el('div', { class: 'chips' }, ...warnings.map((w) => el('span', { class: 'chip warn', text: w }))));
  if (hist) {
    const c = el('canvas');
    t.append(c);
    requestAnimationFrame(() => drawHist(c, hist, baseHist));
  }
  return t;
}

function renderSamples() {
  const box = $('sample-rows');
  box.replaceChildren();
  $('sample-note').textContent = records
    ? `증강 기록 ${records.generated_at} · OpenCV ${records.opencv} · ${records.output_format}. 히스토그램: 회색 = 원본, 파랑 = 증강 (0·255 막대는 축척에서 제외). ${records.usage_rule}`
    : '증강 기록(test_photos/augmentation_records.json)이 없습니다. photo_augment.py를 먼저 실행하세요.';
  const byId = Object.fromEntries((records?.records ?? []).map((r) => [r.image_id, r]));
  for (const [cell, ids] of Object.entries(audit.selection.samples)) {
    const [lo, la] = cell.split('/');
    box.append(el('h2', { text: `${LIGHT[lo]} · ${LABEL[la]}` }));
    box.append(el('p', { class: 'note', text: `선정 근거: ${audit.selection.reasons[cell]}` }));
    if (!ids.length) {
      box.append(el('div', { class: 'empty', text: `${LIGHT[lo]} ${la} 원본 사진이 없어 선정·증강하지 않았습니다.` }));
      continue;
    }
    for (const id of ids) {
      const orig = audit.images.find((r) => r.image_id === id);
      const rec = byId[id];
      box.append(el('h3', { text: `${orig.source_path.normalize('NFC')} · ${orig.capture_group_id} · 팀원 ${orig.contributor_id}${orig.person_hint ? ` · 사람 검출 참고 ${orig.person_hint.count}명` : ''}` }));
      const row = el('div', { class: 'row' });
      row.append(tile('원본', `/img/original/${id}`, orig.luma, orig.histogram, null, null, null, null));
      const derived = (records?.records ?? []).filter((r) => r.parent_image_id === id);
      if (lo === 'bright') {
        row.append(el('div', { class: 'empty', text: '밝은 환경은 원본을 기준 이미지로만 씁니다 (증강 없음).' }));
      } else if (!derived.length) {
        row.append(el('div', { class: 'empty', text: '증강 결과 없음' }));
      } else {
        const methods = [...new Set(derived.map((r) => r.augmentation_method))];
        for (const m of methods) {
          for (const lv of ['weak', 'medium', 'strong']) {
            const r = derived.find((x) => x.augmentation_method === m && x.augmentation_level === lv);
            if (!r) continue;
            row.append(tile(`${m} · ${LEVEL[lv]}`, `/img/augmented/${r.image_id}`, r.luma_stats, r.histogram, orig.histogram, rec?.luma_stats ?? orig.luma, r.augmentation_params, r.warnings, r.metrics));
          }
        }
      }
      box.append(row);
    }
  }
}

// ---------- 시작 ----------

// ---------- 실패 사례 (STEP 4: 모델별 박스, 기존 판정과 후보 규칙 비교) ----------

const EVIDENCE = {
  no_box_above_conf: '임계값을 넘는 사람 박스 없음',
  boxes_failed_roi: '사람 박스가 ROI 기준을 통과하지 못함',
  excluded_by_candidate_rule: 'ROI는 통과했지만 후보 규칙(면적 등)에서 제외',
  box_passed_on_empty: '빈 좌석인데 박스가 판정 기준을 통과',
  int8_only_error: '같은 입력에서 FP32는 정답, 이 INT8만 오답',
};
const CAUSE = {
  person_detection_failure: '사람 검출 실패',
  roi_judgment: 'ROI 판정 오류',
  person_outside_seat: '좌석 밖 사람을 좌석 안으로 판정',
  object_misrecognition: '물건 등 오인식',
  quantization_degradation: '양자화 성능 저하',
};
const WHY = { score: '점수', roi: 'ROI', area: '면적', height: '높이', roi_area: 'ROI 대비 면적', dist: '기준점 거리', core: '핵심 영역', not_target: '대상 아님' };
const MODEL_COLORS = ['#22c55e', '#ef4444', '#a855f7', '#eab308', '#06b6d4'];
const SHORT = (m) => m.replace('yolox_nano_', '').replace('.onnx', '');
let failures = null;
const shownModels = new Set();

function svgEl(tag, attrs) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

function overlay(f, models, { big = false } = {}) {
  const wrap = el('div', { class: big ? 'overlay big' : 'overlay' });
  wrap.append(el('img', { src: `/img/original/${f.image_id}`, loading: 'lazy', alt: (f.file_path ?? '').normalize('NFC') }));
  const [w, h] = f.image_size;
  const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: 'none' });
  const sw = Math.max(w / 300, 2);
  const [rx1, ry1, rx2, ry2] = f.roi_px;
  svg.append(svgEl('rect', { x: rx1, y: ry1, width: rx2 - rx1, height: ry2 - ry1, fill: 'none', stroke: '#3b82f6', 'stroke-width': sw, 'stroke-dasharray': `${w / 80},${w / 120}` }));
  if (f.core_px) {
    const [cx1, cy1, cx2, cy2] = f.core_px;
    svg.append(svgEl('rect', { x: cx1, y: cy1, width: cx2 - cx1, height: cy2 - cy1, fill: 'none', stroke: '#93c5fd', 'stroke-width': sw / 2, 'stroke-dasharray': `${w / 200},${w / 200}` }));
  }
  if (f.ref_px) svg.append(svgEl('circle', { cx: f.ref_px[0], cy: f.ref_px[1], r: w / 120, fill: '#3b82f6' }));
  const all = Object.keys(f.models);
  for (const model of models) {
    const color = MODEL_COLORS[all.indexOf(model) % MODEL_COLORS.length];
    for (const b of f.models[model]?.boxes ?? []) {
      const [x1, y1, x2, y2] = b.box;
      svg.append(svgEl('rect', { x: x1, y: y1, width: x2 - x1, height: y2 - y1, fill: 'none', stroke: color, 'stroke-width': sw, 'stroke-dasharray': b.candidate?.pass ? '' : `${w / 60},${w / 90}` }));
      const t = svgEl('text', { x: x1 + 4, y: y1 + w / 40, fill: color, 'font-size': w / 45, 'font-weight': 700, stroke: '#000', 'stroke-width': w / 900 });
      t.textContent = `${SHORT(model)} ${b.score.toFixed(2)}`;
      svg.append(t);
    }
  }
  wrap.append(svg);
  return wrap;
}

function zoom(f) {
  const models = [...shownModels].filter((m) => f.models[m]);
  const box = el('div', { class: 'zoom', title: '닫기 (클릭 또는 Esc)' }, overlay(f, models, { big: true }));
  box.addEventListener('click', () => box.remove());
  document.body.append(box);
}
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') document.querySelector('.zoom')?.remove(); });

const decisionText = (d) => `${d.present ? 'present' : 'absent'}${d.correct ? '' : ' ✗'}`;

function modelBlock(name, r, color) {
  const head = el('div', { class: 'mhead' },
    el('span', { class: 'swatch', style: `background:${color}` }),
    el('b', { text: SHORT(name) }),
    el('span', { text: ` 최고 점수 ${r.confidence == null ? '-' : r.confidence.toFixed(2)}` }));
  const dec = el('div', { class: 'res' },
    el('span', { text: '기존' }), el('span', { class: r.baseline.correct ? '' : 'bad', text: decisionText(r.baseline) }),
    el('span', { text: '후보' }), el('span', { class: r.candidate.correct ? '' : 'bad', text: decisionText(r.candidate) }));
  const rows = r.boxes.map((b) => [
    b.score.toFixed(2), pct(b.area_frame), pct(b.height_frame), b.overlap.toFixed(2), b.center_dist.toFixed(2),
    b.baseline.pass ? '통과' : b.baseline.why.map((w) => WHY[w] ?? w).join('·'),
    b.candidate.pass ? '통과' : b.candidate.why.map((w) => WHY[w] ?? w).join('·'),
  ]);
  const boxes = rows.length ? table(['점수', '면적', '높이', 'overlap', '거리', '기존', '후보'], rows) : el('div', { class: 'note', text: '임계값을 넘는 사람 박스 없음' });
  const ev = (which) => {
    const x = r[which];
    if (x.correct) return null;
    return el('div', { class: 'why' },
      el('div', { text: `${which === 'baseline' ? '기존' : '후보'} 판정 근거(확정): ${x.evidence.map((e) => EVIDENCE[e] ?? e).join(', ')}` }),
      el('div', { class: 'note', text: `원인 추정: ${x.causes.map((c) => CAUSE[c] ?? c).join(', ')}` }));
  };
  return el('div', { class: 'mblock' }, head, dec, boxes, ...[ev('baseline'), ev('candidate')].filter(Boolean));
}

function failCard(f) {
  const all = Object.keys(f.models);
  const models = all.filter((m) => shownModels.has(m));
  const img = overlay(f, models);
  img.addEventListener('click', () => zoom(f));
  img.title = '클릭하면 크게 봅니다';
  const body = el('div', { class: 'body' }, el('div', { class: 'path', text: (f.file_path ?? '').normalize('NFC') }));
  body.append(el('div', { class: 'chips' },
    el('span', { class: 'chip', text: `정답 ${f.label === 'seated' ? 'present' : 'absent'}` }),
    el('span', { class: 'chip', text: f.lighting }),
    ...f.condition_tags.map((t) => el('span', { class: 'chip tag', text: `#${t}` }))));
  for (const m of models) body.append(modelBlock(m, f.models[m], MODEL_COLORS[all.indexOf(m) % MODEL_COLORS.length]));
  body.append(el('div', { class: 'note', text: `행 ${f.row} · ${f.image_id}` }));
  return el('div', { class: 'card review' }, img, body);
}

function renderFailures() {
  if (!failures || failures.version !== 2) {
    $('fail-summary').replaceChildren(el('p', { class: 'note', text: '실패 사례 파일(runs/step4/failures.json)이 없습니다. failure_analysis.py --candidate-rule로 먼저 만드세요.' }));
    return;
  }
  const models = Object.keys(failures.summary);
  const sumRows = [];
  for (const m of models) {
    for (const which of ['baseline', 'candidate']) {
      const ev = failures.summary[m][`${which}_evidence`], ca = failures.summary[m][`${which}_causes`];
      sumRows.push([SHORT(m), which === 'baseline' ? `기존 (${failures.baseline_rule})` : `후보 (${failures.candidate_rule})`,
        ...Object.keys(CAUSE).map((c) => ca[c] ?? 0), ev.int8_only_error ?? 0]);
    }
  }
  $('fail-summary').replaceChildren(
    table(['모델', '판정 규칙', ...Object.values(CAUSE).map((c) => `${c} (추정)`), 'INT8만 오답 (확정)'], sumRows),
    el('p', { class: 'note', text: `한 모델·규칙이라도 틀린 사진 ${failures.count}장. 개선 비교 평가(같은 평가 사진 재사용)입니다. 박스: 실선 = 후보 규칙 통과, 점선 = 제외. 파란 점선 = ROI, 옅은 파란 점선 = 좌석 핵심 영역, 파란 점 = 좌석 기준점.` }),
  );
  if (!$('ff-models').childElementCount) {
    models.forEach((m, i) => {
      if (i < 2 || m.includes('candidate')) shownModels.add(m);
      const cb = el('input', { type: 'checkbox' });
      cb.checked = shownModels.has(m);
      cb.addEventListener('change', () => { cb.checked ? shownModels.add(m) : shownModels.delete(m); renderFailCards(); });
      $('ff-models').append(el('label', { class: 'mlabel' }, cb, el('span', { class: 'swatch', style: `background:${MODEL_COLORS[i % MODEL_COLORS.length]}` }), document.createTextNode(SHORT(m))));
    });
    const fill = (id, values, labels = {}) => {
      $(id).replaceChildren(...values.map((v) => el('option', { value: v, text: labels[v] ?? v })));
      $(id).addEventListener('change', renderFailCards);
    };
    fill('ff-model', models, Object.fromEntries(models.map((m) => [m, SHORT(m)])));
    fill('ff-rule', ['baseline', 'candidate', 'changed'], { baseline: '기존 판정이 틀린 사진', candidate: '후보 규칙이 틀린 사진', changed: '기존과 후보 판정이 다른 사진' });
    fill('ff-cause', ['', ...Object.keys(CAUSE)], { '': '전체', ...CAUSE });
    fill('ff-light', ['', 'bright', 'dim', 'backlight'], { '': '전체' });
    fill('ff-label', ['', 'seated', 'empty'], { '': '전체', seated: 'present', empty: 'absent' });
  }
  renderFailCards();
}

function renderFailCards() {
  const model = $('ff-model').value, rule = $('ff-rule').value, c = $('ff-cause').value, l = $('ff-light').value, b = $('ff-label').value;
  const list = failures.failures.filter((f) => {
    const r = f.models[model];
    if (!r) return false;
    const hit = rule === 'changed' ? r.baseline.present !== r.candidate.present : !r[rule].correct;
    const causes = rule === 'changed' ? [...r.baseline.causes, ...r.candidate.causes] : r[rule].causes;
    return hit && (!c || causes.includes(c)) && (!l || f.lighting === l) && (!b || f.label === b);
  });
  $('ff-count').textContent = `${list.length}장`;
  $('fail-cards').replaceChildren(...list.map(failCard));
}

function selectTab(name) {
  for (const t of ['audit', 'samples', 'failures']) {
    $(t).hidden = t !== name;
    $(`tab-${t}`).setAttribute('aria-selected', String(t === name));
  }
}

async function main() {
  $('tab-audit').addEventListener('click', () => selectTab('audit'));
  $('tab-samples').addEventListener('click', () => selectTab('samples'));
  $('tab-failures').addEventListener('click', () => selectTab('failures'));
  audit = await getJson('/api/audit.json');
  if (!audit) {
    $('error').textContent = '검수 결과(runs/photo_audit/audit.json)가 없습니다. photo_audit.py를 먼저 실행하세요.';
    return;
  }
  records = await getJson('/api/augmentation.json');
  const uniq = (k) => [...new Set(audit.images.map((r) => r[k]))].sort();
  fillSelect($('f-contrib'), uniq('contributor_id'));
  fillSelect($('f-group'), uniq('capture_group_id'));
  fillSelect($('f-tag'), [...new Set(audit.images.flatMap((r) => r.condition_tags ?? []))].sort());
  fillSelect($('f-light'), Object.keys(LIGHT), LIGHT);
  fillSelect($('f-label'), Object.keys(LABEL), LABEL);
  $('f-review').addEventListener('change', renderCards);
  $('f-similar').addEventListener('change', renderCards);
  renderCounts();
  renderCondStats();
  renderDistribution();
  renderDups();
  renderCards();
  renderSamples();
  failures = await getJson('/api/failures.json');
  renderFailures();
  window.__review = { audit, records, failures };
}

main().catch((e) => { $('error').textContent = `오류: ${e.message}`; });
