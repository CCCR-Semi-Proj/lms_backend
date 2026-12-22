"""STEP 8 E 방식: 자세별 독립 프로필 + 박스별 근거 판정 + 판정 유보(uncertain) + 시간 기반 이석 확정 (실험용).

운영 설정·LMS에는 연결하지 않는다. browser/seat_estate.js와 같은 계산을 한다(파리티 테스트로 확인).
A/B/C/D(seat_rules·seat_calibration·seat_profile)는 바꾸지 않는다.

왜 E인가 (STEP 7 로그 분석 요약, README STEP 8 참고)
- D Multi는 모든 자세의 범위를 하나로 합쳐 [중심 구역 ∧ 면적 ≥ 하한 ∧ 높이 ≥ 하한]을 요구한다. 기대기를 보정하지 않으면
  기대기(면적 0.31~0.38, 정상의 약 35%)는 면적·높이 하한에서 떨어지고, 하한을 낮추면 의자 뒤에 선 사람(면적 0.16~0.47)도 통과한다.
- 같은 로그에서 기대기 박스는 정상 착석과 비슷한 가로/세로 비(약 0.9)를 유지했고, 의자 뒤에 선 사람은 좁고 긴 박스(0.31~0.56)였다.
  면적만으로는 겹치지만 '중심 + 면적 + 종횡비' 조합으로는 이 로그에서 분리되었다(한 사람·한 카메라 설치의 관찰값).

E 판정 (박스마다 독립 평가, 가장 큰 박스만으로 결정하지 않음)
- match(착석 근거):
  * 자세 프로필 일치: 그 자세의 중심 범위 ± (tx, ty) 안 ∧ 크기 일치(면적 비 [size_lo, size_hi] 또는 너비·높이 비 모두 [wh_lo, wh_hi])
    ∧ 모양 일치(종횡비 비 [1/shape_tol, shape_tol], 단 '정상 착석' 대비 면적 비 ≥ shape_free_area인 큰 박스는 모양을 보지 않음
      — 작은 자세 프로필(기대기 등) 기준으로 면제하면 의자 뒤에 선 좁은 박스가 모양 검사 없이 통과하므로 정상 기준으로만 면제)
  * large_in_seat: 중심 x가 정상 착석 범위 ± tx 안 ∧ 면적 ≥ 정상 × large_area (좌석 안에서 일어서기 포함, 종횡비 무관)
  * shrunk_proportional: 중심 x가 정상 범위 ± tx, 중심 y가 정상 범위 ± shrunk_ty 안 ∧ 종횡비가 정상과 비슷 ∧ 면적 ≥ 정상 × shrunk_area
    (기대기처럼 비율을 유지한 채 작아진 박스. 정상 착석만 보정해도 적용)
- reject(이석 근거):
  * tiny: 면적 < 정상 × tiny_area (빈 의자·물체 오검출, 멀리 있는 사람)
  * narrow_small: 중심 x가 좌석 근처인데 면적 < 정상 × narrow_area ∧ 종횡비 < 정상 × narrow_shape (의자 뒤·뒤쪽에 선 사람)
  * outside: 중심 x가 모든 프로필 중심 범위 ± (tx + outside_extra) 밖
- 그 밖은 ambiguous(근거 부족). 화면 가장자리에 걸려 잘린 박스(높이 < 정상 × edge_height)도 위치 밖이어도 ambiguous로 둔다.
- 프레임 상태: match가 하나라도 있으면 present, 없고 ambiguous가 있으면 uncertain, 둘 다 없으면 absent(박스 없음 포함).
  보정 전·실패·해상도/카메라 변경은 unavailable. 종횡비는 이 조합의 보조 지표일 뿐, 서 있는 자세 자체를 이석으로 보지 않는다.

이석 확정(시간 기반): raw absent가 confirm_s초 연속 유지되어야 확정. 경과 시간은 실제 시각 차이로 세며
프레임 사이가 dt_cap_s보다 길면 dt_cap_s만 더한다. unavailable(카메라·추론 오류) 시간은 세지 않고(일시 정지),
uncertain은 연속을 끊는다. 오래 이어진 uncertain을 absent로 바꾸지 않는다. present는 바로 반영한다.

재보정 경고(E, 판정과 분리): shift(정상 착석과 크기·모양이 같은 박스가 좌석 범위 밖, 잘리지 않음, shift_frames 연속),
size_large(좌석 범위 안에서 보정 최대 면적 × drift_high 초과, drift_frames 연속). 기대기·기울임·작은 박스·사람 없음은 세지 않는다.
판정 근거(match)가 clear_frames 연속이면 해제. 정상 박스가 이미 화면의 약 90%인 환경에서는 size_large가 생길 수 없다(한계).

임계값은 STEP 7 로그(한 사용자·한 설치)와 기존 사진을 본 뒤 설계했다. 같은 데이터로 평가하면 독립 평가가 아니다.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from seat_profile import POSES, pick_target

STATES = ("present", "absent", "uncertain", "unavailable")


@dataclass(frozen=True)
class EConfig:
    conf: float = 0.3
    min_frames: int = 3
    min_valid: float = 0.8
    pose_min_valid: float = 0.5
    minor_rel_area: float = 0.3
    ambiguous_max: float = 0.2
    max_area_cv: float = 0.25
    max_center_std: float = 0.08
    link_overlap: float = 0.3
    same_as_normal: float = 0.1      # 추가 자세 박스가 정상과 이만큼도 다르지 않으면 '자세를 취했는지 확인' 경고
    tx: float = 0.12
    ty: float = 0.15
    size_lo: float = 0.6
    size_hi: float = 1.8
    wh_lo: float = 0.75
    wh_hi: float = 1.35
    shape_tol: float = 1.4
    shape_free_area: float = 0.8
    large_area: float = 0.5
    shrunk_area: float = 0.25
    shrunk_ty: float = 0.25
    shrunk_shape_lo: float = 0.75
    shrunk_shape_hi: float = 1.33
    tiny_area: float = 0.25
    narrow_area: float = 0.6
    narrow_shape: float = 0.65
    outside_extra: float = 0.1
    edge: float = 0.01
    edge_height: float = 0.85
    drift_high: float = 1.5
    drift_frames: int = 20
    shift_frames: int = 60
    clear_frames: int = 6
    confirm_s: float = 3.0
    dt_cap_s: float = 1.5
    gated: bool = True


def _r(v: float, d: int = 4) -> float:
    return round(v, d)


def features(box: list[float], w: int, h: int) -> dict:
    x1, y1, x2, y2 = box[0] / w, box[1] / h, box[2] / w, box[3] / h
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return {"cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2, "w": bw, "h": bh, "area": bw * bh,
            "aspect": bw / bh if bh > 0 else 0.0, "top": y1, "bottom": y2, "x1": x1, "x2": x2}


def _overlap(a: list[float], b: list[float]) -> float:
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    if area <= 0:
        return 0.0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / area


def _profile(boxes: list[list[float]]) -> dict:
    fs = [features(b, 1, 1) for b in boxes]
    med = lambda k: _r(statistics.median(f[k] for f in fs))  # noqa: E731
    return {"frames_used": len(fs), "cx": med("cx"), "cy": med("cy"), "w": med("w"), "h": med("h"), "area": med("area"),
            "aspect": med("aspect"), "top": med("top"), "bottom": med("bottom"),
            "cx_lo": _r(min(f["cx"] for f in fs)), "cx_hi": _r(max(f["cx"] for f in fs)),
            "cy_lo": _r(min(f["cy"] for f in fs)), "cy_hi": _r(max(f["cy"] for f in fs))}


def calibrate_e(frames_by_pose: dict[str, list[dict]], cfg: EConfig = EConfig(), requested: list[str] | None = None) -> dict:
    """자세별 독립 프로필. requested: 사용자가 고른 자세(빈 목록으로 온 자세는 건너뜀). 실패·건너뜀은 이유와 함께 남긴다."""
    requested = list(requested or [p for p in POSES if p in frames_by_pose])
    if "normal" not in requested:
        requested.insert(0, "normal")
    poses = {p: {"requested": p in requested, "status": "not_requested", "reason": None} for p in POSES}
    out = {"status": "failed", "mode": None, "frame_size": None, "poses": poses, "requested_poses": requested,
           "used_poses": [], "missing_poses": [], "warnings": []}
    sizes = {tuple(f["size"]) for fs in frames_by_pose.values() for f in fs}
    if len(sizes) > 1:
        out["reason"] = "보정 중 해상도가 바뀜"
        return out
    if not sizes:
        out["reason"] = "정상 착석 프레임 없음"
        poses["normal"].update(status="failed", reason=out["reason"])
        return out
    w, h = next(iter(sizes))
    out["frame_size"] = [w, h]

    def collect(frames, ref):
        picked, amb, unlinked = [], 0, 0
        for f in frames:
            box, st = pick_target(f["boxes"], cfg.conf, cfg.minor_rel_area)
            if st == "ambiguous":
                amb += 1
                continue
            if box is None:
                continue
            nb = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
            if ref is not None and _overlap(nb, ref) < cfg.link_overlap:
                unlinked += 1
                continue
            picked.append(nb)
        return picked, amb, unlinked

    normal = frames_by_pose.get("normal") or []
    n = len(normal)
    picked, amb, _ = collect(normal, None)
    rec = poses["normal"]
    rec.update(frames=n, valid=len(picked), ambiguous=amb)
    reason = None
    if n < (cfg.min_frames if cfg.gated else 1):
        reason = f"정상 착석 프레임 부족 ({n}/{cfg.min_frames})"
    elif cfg.gated and amb > n * cfg.ambiguous_max:
        reason = "비슷한 크기의 사람이 여러 명 검출되어 보정 대상을 정할 수 없음"
    elif not picked or (cfg.gated and len(picked) < n * cfg.min_valid):
        reason = "정상 착석(대상 1명) 프레임 부족"
    else:
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in picked]
        m = statistics.median(areas)
        cv = statistics.pstdev(areas) / m if m > 0 else float("inf")
        cstd = max(statistics.pstdev([(b[0] + b[2]) / 2 for b in picked]), statistics.pstdev([(b[1] + b[3]) / 2 for b in picked]))
        rec.update(area_cv=_r(cv), center_std=_r(cstd))
        if cfg.gated and (cv > cfg.max_area_cv or cstd > cfg.max_center_std):
            reason = "정상 착석 중 박스 위치·크기 변동이 큼 (자세를 유지한 채 다시 시도)"
    if reason:
        rec.update(status="failed", reason=reason)
        out["reason"] = reason
        out["missing_poses"] = [p for p in requested]
        return out
    ref = [statistics.median(b[i] for b in picked) for i in range(4)]
    rec.update(status="ok", reason="반영", profile=_profile(picked), ref_box=[_r(v) for v in ref])
    nprof = rec["profile"]

    for pose in POSES[1:]:
        r = poses[pose]
        if pose not in requested:
            continue
        frames = frames_by_pose.get(pose) or []
        if not frames:
            r.update(status="skipped", reason="수집하지 않음(건너뜀)")
            continue
        got, amb, unl = collect(frames, ref)
        r.update(frames=len(frames), valid=len(got), ambiguous=amb, unlinked=unl)
        if len(frames) < (cfg.min_frames if cfg.gated else 1):
            r.update(status="failed", reason="프레임 부족")
        elif cfg.gated and amb > len(frames) * cfg.ambiguous_max:
            r.update(status="failed", reason="비슷한 크기의 사람이 여러 명")
        elif not got or (cfg.gated and len(got) < len(frames) * cfg.pose_min_valid):
            r.update(status="failed", reason="정상 착석 위치와 이어지는 대상 박스를 충분히 찾지 못함" if unl else "대상 박스를 충분히 찾지 못함")
        else:
            p = _profile(got)
            r.update(status="ok", reason="반영", profile=p)
            same = (abs(p["area"] / nprof["area"] - 1) < cfg.same_as_normal and abs(p["cx"] - nprof["cx"]) < cfg.same_as_normal / 2
                    and abs(p["cy"] - nprof["cy"]) < cfg.same_as_normal / 2)
            if same:
                r["warning"] = "정상 착석과 거의 같음 (이 자세를 실제로 취했는지 확인)"
                out["warnings"].append(f"{pose}: {r['warning']}")
    used = [p for p in POSES if poses[p]["status"] == "ok"]
    missing = [p for p in requested if poses[p]["status"] != "ok"]
    out.update(status="ok", reason="보정 완료" if not missing else f"보정 완료 (누락 자세: {', '.join(missing)})",
               mode="multi" if len(used) > 1 else "single", used_poses=used, missing_poses=missing)
    return out


def _in(v: float, lo: float, hi: float) -> bool:
    return lo <= v <= hi


def box_verdict(box: list[float], score: float, w: int, h: int, prof: dict, cfg: EConfig = EConfig()) -> dict:
    """박스 하나의 판정 근거. verdict: match | reject | ambiguous | ignored(점수 미달)."""
    f = features(box, w, h)
    N = prof["poses"]["normal"]["profile"]
    rel_area = f["area"] / N["area"] if N["area"] else 0.0
    shape = f["aspect"] / N["aspect"] if N["aspect"] else 0.0
    out = {k: _r(f[k]) for k in ("cx", "cy", "w", "h", "area", "aspect", "top", "bottom")}
    out.update(rel_area=_r(rel_area), rel_w=_r(f["w"] / N["w"]) if N["w"] else None, rel_h=_r(f["h"] / N["h"]) if N["h"] else None,
               shape=_r(shape), matches=[])
    if score <= cfg.conf:
        out.update(verdict="ignored", rule="score")
        return out
    for pose in POSES:
        pr = prof["poses"][pose]
        if pr["status"] != "ok":
            continue
        p = pr["profile"]
        center = _in(f["cx"], p["cx_lo"] - cfg.tx, p["cx_hi"] + cfg.tx) and _in(f["cy"], p["cy_lo"] - cfg.ty, p["cy_hi"] + cfg.ty)
        ra = f["area"] / p["area"] if p["area"] else 0.0
        size = _in(ra, cfg.size_lo, cfg.size_hi) or (
            p["w"] > 0 and p["h"] > 0 and _in(f["w"] / p["w"], cfg.wh_lo, cfg.wh_hi) and _in(f["h"] / p["h"], cfg.wh_lo, cfg.wh_hi))
        sh = f["aspect"] / p["aspect"] if p["aspect"] else 0.0
        shape_ok = rel_area >= cfg.shape_free_area or _in(sh, 1 / cfg.shape_tol, cfg.shape_tol)
        if center and size and shape_ok:
            out["matches"].append(pose)
    seat_x = _in(f["cx"], N["cx_lo"] - cfg.tx, N["cx_hi"] + cfg.tx)
    if out["matches"]:
        out.update(verdict="match", rule=f"profile:{out['matches'][0]}")
    elif seat_x and rel_area >= cfg.large_area:
        out.update(verdict="match", rule="large_in_seat")
    elif (seat_x and _in(f["cy"], N["cy_lo"] - cfg.shrunk_ty, N["cy_hi"] + cfg.shrunk_ty)
          and _in(shape, cfg.shrunk_shape_lo, cfg.shrunk_shape_hi) and rel_area >= cfg.shrunk_area):
        out.update(verdict="match", rule="shrunk_proportional")
    elif rel_area < cfg.tiny_area:
        out.update(verdict="reject", rule="tiny")
    elif (_in(f["cx"], N["cx_lo"] - cfg.tx - cfg.outside_extra, N["cx_hi"] + cfg.tx + cfg.outside_extra)
          and rel_area < cfg.narrow_area and shape < cfg.narrow_shape):
        out.update(verdict="reject", rule="narrow_small")
    else:
        ok = [prof["poses"][p]["profile"] for p in POSES if prof["poses"][p]["status"] == "ok"]
        lo = min(p["cx_lo"] for p in ok) - cfg.tx - cfg.outside_extra
        hi = max(p["cx_hi"] for p in ok) + cfg.tx + cfg.outside_extra
        if not _in(f["cx"], lo, hi):
            edge = f["x1"] <= cfg.edge or f["x2"] >= 1 - cfg.edge
            if edge and f["h"] < N["h"] * cfg.edge_height:
                out.update(verdict="ambiguous", rule="edge_partial")
            else:
                out.update(verdict="reject", rule="outside")
        else:
            out.update(verdict="ambiguous", rule="no_match")
    return out


def decide_e(boxes: list[dict], w: int, h: int, prof: dict | None, cfg: EConfig = EConfig()) -> dict:
    if not prof or prof.get("status") != "ok":
        return {"state": "unavailable", "reason": (prof or {}).get("reason") or "보정 전", "boxes": [], "chosen": None}
    if list(prof["frame_size"]) != [w, h]:
        return {"state": "unavailable", "reason": "해상도 변경 - 재보정 필요", "boxes": [], "chosen": None, "needs_recalibration": True}
    vs = [box_verdict(b["box"], b["score"], w, h, prof, cfg) for b in boxes]
    matched = [i for i, v in enumerate(vs) if v["verdict"] == "match"]
    if matched:
        chosen = max(matched, key=lambda i: vs[i]["area"])
        return {"state": "present", "reason": vs[chosen]["rule"], "boxes": vs, "chosen": chosen}
    amb = [v for v in vs if v["verdict"] == "ambiguous"]
    if amb:
        return {"state": "uncertain", "reason": amb[0]["rule"], "boxes": vs, "chosen": None}
    rules = sorted({v["rule"] for v in vs if v["verdict"] == "reject"})
    return {"state": "absent", "reason": ",".join(rules) if rules else "no_person", "boxes": vs, "chosen": None}


# ---------- 시간 기반 이석 확정 ----------

def new_confirm_state() -> dict:
    return {"confirmed": None, "absent_run_s": 0.0, "last_t": None, "last_raw": None, "output": None, "event": None}


def update_confirm(st: dict, raw: str, t_s: float, confirm_s: float, dt_cap_s: float = 1.5) -> dict:
    """raw: present|absent|uncertain|unavailable. output: present|absent|absent_pending|uncertain|unavailable.
    event: None|'absent_confirmed'|'present'. 경과 시간은 실제 시각 차이(최대 dt_cap_s)로 센다."""
    st["event"] = None
    if raw == "unavailable":
        st["last_t"] = None          # 일시 정지: 오류 시간은 세지 않고, 이전 absent 누적은 유지
        st["output"] = "unavailable"
        return st
    if raw == "absent":
        if st["last_raw"] == "absent":
            if st["last_t"] is not None:
                st["absent_run_s"] += min(max(0.0, t_s - st["last_t"]), dt_cap_s)
        else:
            st["absent_run_s"] = 0.0
        if st["confirmed"] != "absent" and st["absent_run_s"] >= confirm_s - 1e-9:
            st["confirmed"], st["event"] = "absent", "absent_confirmed"
        st["output"] = "absent" if st["confirmed"] == "absent" else "absent_pending"
    elif raw == "present":
        st["absent_run_s"] = 0.0
        if st["confirmed"] != "present":
            st["confirmed"], st["event"] = "present", "present"
        st["output"] = "present"
    else:
        st["absent_run_s"] = 0.0     # 유보는 연속을 끊는다(이석으로 세지 않음)
        st["output"] = "uncertain"
    st["last_raw"], st["last_t"] = raw, t_s
    st["absent_run_s"] = round(st["absent_run_s"], 6)
    return st


# ---------- 재보정 경고 ----------

def new_e_drift_state() -> dict:
    return {"count": 0, "reason": None, "warning": False, "warning_reason": None, "ok_streak": 0, "last_event": None}


def update_e_drift(st: dict, boxes: list[dict], w: int, h: int, prof: dict, cfg: EConfig = EConfig()) -> dict:
    st["last_event"] = None
    people = [b for b in boxes if b["score"] > cfg.conf]
    if not people:
        st["count"], st["reason"], st["ok_streak"] = 0, None, 0
        return st
    target = max(people, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
    f = features(target["box"], w, h)
    N = prof["poses"]["normal"]["profile"]
    rel = f["area"] / N["area"]
    shape = f["aspect"] / N["aspect"] if N["aspect"] else 0.0
    seat_x = _in(f["cx"], N["cx_lo"] - cfg.tx, N["cx_hi"] + cfg.tx)
    max_area = max(prof["poses"][p]["profile"]["area"] for p in POSES if prof["poses"][p]["status"] == "ok")
    edge = f["x1"] <= cfg.edge or f["x2"] >= 1 - cfg.edge
    reason = None
    if seat_x and f["area"] > max_area * cfg.drift_high:
        reason = "size_large"
    elif not seat_x and _in(rel, cfg.size_lo, cfg.size_hi) and _in(shape, 1 / cfg.shape_tol, cfg.shape_tol) and not edge:
        reason = "shift"
    st["count"] = st["count"] + 1 if reason and reason == st["reason"] else (1 if reason else 0)
    st["reason"] = reason
    matched = any(box_verdict(b["box"], b["score"], w, h, prof, cfg)["verdict"] == "match" for b in people)
    st["ok_streak"] = st["ok_streak"] + 1 if matched and reason is None else 0
    need = cfg.drift_frames if reason == "size_large" else cfg.shift_frames
    if reason and not st["warning"] and st["count"] >= need:
        st["warning"], st["warning_reason"], st["last_event"] = True, reason, "warn"
    elif st["warning"] and st["ok_streak"] >= cfg.clear_frames:
        st["warning"], st["warning_reason"], st["last_event"] = False, None, "clear"
    return st
