"""STEP 7 D 방식: 자세 범위 초기 보정(좌석 프로필) + 공간 판정 + 재보정 경고 (실험용).

운영 설정·LMS에는 연결하지 않는다. browser/seat_profile.js와 같은 계산을 한다(파리티 테스트로 확인).

왜 C를 바꾸지 않고 D를 따로 두는가
- C는 정상 착석 한 자세의 박스 면적 하나를 기준으로 상대 면적 ≥ 0.5를 요구한다.
  카메라가 가까워 사람 박스가 화면의 약 87%를 차지하는 환경(STEP 6 웹캠)에서는
  의자에 기대기만 해도 면적이 기준의 약 41%로 줄어 이석으로 판정된다.
- C의 사용자 ROI는 기준 박스에 15% 여유를 더한 것이라, 박스가 화면에 가까우면 [0, 0, 1, 1]이 되어
  위치 구분 능력이 없어진다.
- C의 재보정 경고는 면적 비가 0.5~2 밖이면 생기므로 기대기만으로 켜지고, 한 번 켜지면 해제되지 않는다.

D 방식 (좌석 프로필)
- 보정: 자세(pose)별로 프레임을 모은다. normal(정상 착석)은 필수, head_down·lean_back·lean_side는 선택.
  * single 모드: normal만 사용한다. 자세 변화 범위를 모르므로 면적·높이 하한을 낮게 둔다(정상 면적의 40%, 높이의 50%).
  * multi 모드 : 실제로 취한 자세들의 박스 범위를 재고, 최소 면적·높이의 70%를 하한으로 둔다.
  * 여유값(중심 구역 좌우 0.12·single 0.1, 위아래 0.1, 면적 계수)은 STEP 7 개발 사진(41장)에서 고른 값이다(seat_step7.py).
- 보정 대상 선택: 각 프레임에서 가장 큰 사람 박스. 그보다 훨씬 작은 박스(가장 큰 박스 면적의 minor_rel_area 미만)는
  배경 인물로 보고 무시한다. 비슷한 크기의 사람이 둘 이상이면 그 프레임은 '대상 불명확'으로 빼고,
  그런 프레임이 많으면 보정 실패(임의로 고르지 않음). 추가 자세의 대상은 normal 기준 박스와 겹쳐야 한다.
- 프로필: 박스 중심 범위(+좌우·위아래 여유) = 좌석 중심 구역, 최소 면적·최소 높이(× 계수), 좌석 영역(자세별 박스 합집합 + 여유),
  하단 좌표 범위(보조 지표, 판정에는 쓰지 않음).
- 판정: 점수 > conf 인 박스 중 하나라도 [중심이 구역 안] 그리고 [면적 ≥ area_lo] 그리고 [높이 ≥ height_lo]
  (그리고 use_region이면 좌석 영역 겹침 ≥ 0.5)를 만족하면 present. 보정 전·실패·해상도 변경이면 unknown.
  카메라·좌석 기준은 고정이며, 사용자를 따라 구역이 움직이지 않는다(자동 갱신 없음).

재보정 경고 (D 전용, 표시만 하며 판정은 계속한다)
- size_large: 중심은 구역 안인데 면적이 보정된 최대 면적 × drift_high 초과 → 카메라가 가까워진 것으로 추정
- shift     : 크기는 보정 범위와 비슷한데 중심이 구역 밖 → 카메라 각도·좌석 위치 변경 추정
- 작은 박스(기대기, 의자 뒤 이동, 이탈)와 사람 없음은 경고 카운트에 넣지 않는다.
- 같은 이유가 연속(size_large drift_frames, shift shift_frames)이면 경고. 판정 조건을 모두 통과하는 프레임이
  clear_frames 연속이면 해제.
- 한계: 카메라를 멀리 옮긴 경우는 '의자 뒤로 이동'과 박스만으로 구분할 수 없어 경고하지 않는다(D는 absent로 판정).
  좌석 옆에 오래 서 있는 것은 shift와 구분이 어려워 shift는 더 긴 연속(30초)을 요구한다.
- 해상도·카메라 장치 변경은 경고가 아니라 판정 불가(unknown, 재보정 필요)다.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

POSES = ("normal", "head_down", "lean_back", "lean_side")
POSE_LABEL = {"normal": "정상 착석", "head_down": "고개 숙임·필기", "lean_back": "의자에 기대기", "lean_side": "자연스러운 좌우 기울임"}


@dataclass(frozen=True)
class ProfileConfig:
    conf: float = 0.3
    min_frames: int = 3             # 자세별 최소 수집 프레임 (웹캠은 normal 10장, 추가 자세 6장)
    min_valid: float = 0.8          # normal: 대상 1명 프레임 비율
    pose_min_valid: float = 0.5     # 추가 자세: 대상 프레임 비율 (못 채우면 그 자세만 제외)
    minor_rel_area: float = 0.3     # 가장 큰 박스 면적의 이 비율 미만인 박스는 배경 인물·작은 오검출로 무시
    ambiguous_max: float = 0.2      # 비슷한 크기의 사람이 2명 이상인 프레임 비율 상한
    max_area_cv: float = 0.25       # normal 자세 안정성 (gated)
    max_center_std: float = 0.08
    link_overlap: float = 0.3       # 추가 자세 대상 박스가 normal 기준 박스와 겹쳐야 하는 비율(자기 면적 대비)
    center_margin: float = 0.12     # 중심 구역 좌우 여유 (프레임 비율). STEP 7 개발 사진 선택값
    center_y_margin: float = 0.1    # 중심 구역 위아래 여유 (두 모드 공통, 개발 사진 선택값). 일어서기·고개 숙임으로 위아래 이동이 큼
    area_factor: float = 0.7        # area_lo = 보정 최소 면적 × area_factor
    height_factor: float = 0.7
    single_center_margin: float = 0.1    # single 모드 좌우 여유 (개발 사진 선택값)
    single_area_factor: float = 0.4
    single_height_factor: float = 0.5
    region_margin: float = 0.1
    use_height: bool = True
    use_region: bool = False
    min_overlap: float = 0.5
    full_frame_cover: float = 0.95   # 좌석 영역이 화면의 이 비율 이상이면 '전체 화면'으로 표시
    wide_zone: float = 0.8           # 중심 구역 너비가 이 이상이면 좌우 이탈 구분이 약하다고 표시
    drift_high: float = 1.5
    drift_frames: int = 20           # 500 ms → 10초
    shift_frames: int = 60           # 500 ms → 30초
    clear_frames: int = 6            # 500 ms → 3초
    gated: bool = True               # False면 안정성·다인 검사를 건너뛴 참고용 보정(정지 사진 비교 전용)


def _r(v: float, d: int = 4) -> float:
    return round(v, d)


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap(b: list[float], region: list[float]) -> float:
    """b 면적 대비 region과 겹친 면적 (같은 좌표계)."""
    a = _area(b)
    if a <= 0:
        return 0.0
    iw = max(0.0, min(b[2], region[2]) - max(b[0], region[0]))
    ih = max(0.0, min(b[3], region[3]) - max(b[1], region[1]))
    return iw * ih / a


def pick_target(boxes: list[dict], conf: float, minor_rel_area: float) -> tuple[list[float] | None, str]:
    """프레임에서 보정 대상 박스. (box, 상태) 상태: one | none | ambiguous."""
    people = sorted((b for b in boxes if b["score"] > conf), key=lambda b: _area(b["box"]), reverse=True)
    if not people:
        return None, "none"
    big = [b for b in people if _area(b["box"]) >= _area(people[0]["box"]) * minor_rel_area]
    if len(big) > 1:
        return None, "ambiguous"
    return list(people[0]["box"]), "one"


def _norm(b: list[float], w: int, h: int) -> list[float]:
    return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]


def calibrate_profile(frames_by_pose: dict[str, list[dict]], cfg: ProfileConfig = ProfileConfig()) -> dict:
    """frames_by_pose: {pose: [{"size": [w, h], "boxes": [{"box": [x1,y1,x2,y2], "score": s}]}]}. normal 필수."""
    normal = frames_by_pose.get("normal") or []
    poses_out: dict[str, dict] = {}
    fail = {"status": "failed", "mode": None, "poses": poses_out, "frame_size": None}
    if len(normal) < (cfg.min_frames if cfg.gated else 1):
        return {**fail, "reason": f"정상 착석 프레임 부족 ({len(normal)}/{cfg.min_frames})"}
    sizes = {tuple(f["size"]) for fs in frames_by_pose.values() for f in fs}
    if len(sizes) > 1:
        return {**fail, "reason": "보정 중 해상도가 바뀜"}
    w, h = next(iter(sizes))
    fail["frame_size"] = [w, h]

    def collect(frames: list[dict], ref: list[float] | None) -> tuple[list[list[float]], int, int]:
        picked, ambiguous, unlinked = [], 0, 0
        for f in frames:
            box, state = pick_target(f["boxes"], cfg.conf, cfg.minor_rel_area)
            if state == "ambiguous":
                ambiguous += 1
                continue
            if box is None:
                continue
            nb = _norm(box, w, h)
            if ref is not None and _overlap(nb, ref) < cfg.link_overlap:
                unlinked += 1
                continue
            picked.append(nb)
        return picked, ambiguous, unlinked

    # normal 자세
    picked, ambiguous, _ = collect(normal, None)
    n = len(normal)
    rec = {"frames": n, "valid": len(picked), "ambiguous": ambiguous, "unlinked": 0, "used": False}
    poses_out["normal"] = rec
    if cfg.gated and ambiguous > n * cfg.ambiguous_max:
        rec["reason"] = "비슷한 크기의 사람이 여러 명 검출되어 보정 대상을 정할 수 없음"
        return {**fail, "reason": rec["reason"]}
    if not picked or (cfg.gated and len(picked) < n * cfg.min_valid):
        rec["reason"] = "정상 착석(대상 1명) 프레임 부족"
        return {**fail, "reason": rec["reason"]}
    areas = [_area(b) for b in picked]
    med_area = statistics.median(areas)
    cv = statistics.pstdev(areas) / med_area if med_area > 0 else float("inf")
    cstd = max(statistics.pstdev([(b[0] + b[2]) / 2 for b in picked]), statistics.pstdev([(b[1] + b[3]) / 2 for b in picked]))
    rec.update(area_cv=_r(cv), center_std=_r(cstd))
    if cfg.gated and (cv > cfg.max_area_cv or cstd > cfg.max_center_std):
        rec["reason"] = "정상 착석 중 박스 위치·크기 변동이 큼 (자세를 유지한 채 다시 시도)"
        return {**fail, "reason": rec["reason"]}
    ref = [statistics.median(b[i] for b in picked) for i in range(4)]
    rec.update(used=True, reason="사용", box=[_r(v) for v in ref], area=_r(med_area))
    all_boxes = {"normal": picked}

    # 추가 자세 (선택)
    for pose in POSES[1:]:
        frames = frames_by_pose.get(pose) or []
        if not frames:
            continue
        got, amb, unl = collect(frames, ref)
        r = {"frames": len(frames), "valid": len(got), "ambiguous": amb, "unlinked": unl, "used": False}
        poses_out[pose] = r
        if len(frames) < (cfg.min_frames if cfg.gated else 1):
            r["reason"] = "프레임 부족 (이 자세 제외)"
        elif cfg.gated and amb > len(frames) * cfg.ambiguous_max:
            r["reason"] = "비슷한 크기의 사람이 여러 명 (이 자세 제외)"
        elif not got or (cfg.gated and len(got) < len(frames) * cfg.pose_min_valid):
            r["reason"] = "대상 박스를 충분히 찾지 못함 (이 자세 제외)"
        else:
            mb = [statistics.median(b[i] for b in got) for i in range(4)]
            r.update(used=True, reason="사용", box=[_r(v) for v in mb], area=_r(statistics.median(_area(b) for b in got)))
            all_boxes[pose] = got

    mode = "multi" if len(all_boxes) > 1 else "single"
    margin = cfg.center_margin if mode == "multi" else cfg.single_center_margin
    a_factor = cfg.area_factor if mode == "multi" else cfg.single_area_factor
    h_factor = cfg.height_factor if mode == "multi" else cfg.single_height_factor
    every = [b for bs in all_boxes.values() for b in bs]
    cxs = [(b[0] + b[2]) / 2 for b in every]
    cys = [(b[1] + b[3]) / 2 for b in every]
    ars = [_area(b) for b in every]
    hts = [b[3] - b[1] for b in every]
    bottoms = [b[3] for b in every]
    pose_boxes = [poses_out[p]["box"] for p in all_boxes]
    rx1, ry1 = min(b[0] for b in pose_boxes), min(b[1] for b in pose_boxes)
    rx2, ry2 = max(b[2] for b in pose_boxes), max(b[3] for b in pose_boxes)
    mx, my = (rx2 - rx1) * cfg.region_margin, (ry2 - ry1) * cfg.region_margin
    region = [_r(max(0.0, rx1 - mx)), _r(max(0.0, ry1 - my)), _r(min(1.0, rx2 + mx)), _r(min(1.0, ry2 + my))]
    zone = {"cx": [_r(max(0.0, min(cxs) - margin)), _r(min(1.0, max(cxs) + margin))],
            "cy": [_r(max(0.0, min(cys) - cfg.center_y_margin)), _r(min(1.0, max(cys) + cfg.center_y_margin))]}
    warnings = []
    if _area(region) >= cfg.full_frame_cover:
        warnings.append("좌석 영역이 화면 전체에 가까움: 영역 겹침은 위치 구분에 쓸 수 없음 (중심 구역·면적으로 판정)")
    if zone["cx"][1] - zone["cx"][0] >= cfg.wide_zone:
        warnings.append("좌석 중심 구역이 넓음: 좌우 이탈 구분이 약해질 수 있음")
    return {
        "status": "ok", "reason": "보정 완료", "mode": mode, "frame_size": [w, h], "poses": poses_out,
        "used_poses": list(all_boxes), "reference_box": [_r(v) for v in ref], "reference_area": _r(med_area),
        "ranges": {"cx": [_r(min(cxs)), _r(max(cxs))], "cy": [_r(min(cys)), _r(max(cys))],
                   "area": [_r(min(ars)), _r(max(ars))], "height": [_r(min(hts)), _r(max(hts))],
                   "bottom": [_r(min(bottoms)), _r(max(bottoms))]},
        "zone": zone, "area_lo": _r(min(ars) * a_factor), "height_lo": _r(min(hts) * h_factor),
        "region": region, "region_full_frame": _area(region) >= cfg.full_frame_cover, "warnings": warnings,
    }


def box_checks(box: list[float], score: float, w: int, h: int, profile: dict, cfg: ProfileConfig = ProfileConfig()) -> dict:
    b = _norm(box, w, h)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    area, height = _area(b), b[3] - b[1]
    z = profile["zone"]
    c = {
        "score": score > cfg.conf,
        "center": z["cx"][0] <= cx <= z["cx"][1] and z["cy"][0] <= cy <= z["cy"][1],
        "area": area >= profile["area_lo"],
        "height": (not cfg.use_height) or height >= profile["height_lo"],
        "region": (not cfg.use_region) or _overlap(b, profile["region"]) >= cfg.min_overlap,
    }
    return {"cx": _r(cx), "cy": _r(cy), "area": _r(area), "height": _r(height), "bottom": _r(b[3]),
            "region_overlap": _r(_overlap(b, profile["region"])), "checks": c, "pass": all(c.values())}


def decide_profile(boxes: list[dict], w: int, h: int, profile: dict | None, cfg: ProfileConfig = ProfileConfig()) -> dict:
    """D 판정. state: present | absent | unknown. chosen = 통과한 박스 중 가장 큰 박스의 인덱스."""
    if not profile or profile.get("status") != "ok":
        return {"state": "unknown", "reason": profile["reason"] if profile else "보정 전", "boxes": [], "chosen": None}
    if list(profile["frame_size"]) != [w, h]:
        return {"state": "unknown", "reason": "해상도 변경 - 재보정 필요", "boxes": [], "chosen": None, "needs_recalibration": True}
    checks = [box_checks(b["box"], b["score"], w, h, profile, cfg) for b in boxes]
    passing = [i for i, c in enumerate(checks) if c["pass"]]
    chosen = max(passing, key=lambda i: checks[i]["area"]) if passing else None
    return {"state": "present" if passing else "absent", "boxes": checks, "chosen": chosen}


def new_drift_state() -> dict:
    return {"count": 0, "reason": None, "warning": False, "warning_reason": None, "ok_streak": 0, "last_event": None}


def update_profile_drift(state: dict, boxes: list[dict], w: int, h: int, profile: dict, cfg: ProfileConfig = ProfileConfig()) -> dict:
    """D 재보정 경고 상태를 갱신하고 state를 돌려준다. last_event: None | 'warn' | 'clear'."""
    state["last_event"] = None
    people = [b for b in boxes if b["score"] > cfg.conf]
    if not people:
        state["count"], state["reason"], state["ok_streak"] = 0, None, 0
        return state
    target = max(people, key=lambda b: _area(b["box"]))
    c = box_checks(target["box"], target["score"], w, h, profile, cfg)
    lo, hi = profile["ranges"]["area"]
    reason = None
    if c["checks"]["center"] and c["area"] > hi * cfg.drift_high:
        reason = "size_large"
    elif not c["checks"]["center"] and lo * 0.75 <= c["area"] <= hi * 1.33 and c["checks"]["height"]:
        reason = "shift"
    state["count"] = state["count"] + 1 if reason and reason == state["reason"] else (1 if reason else 0)
    state["reason"] = reason
    passing = any(box_checks(b["box"], b["score"], w, h, profile, cfg)["pass"] for b in people)
    state["ok_streak"] = state["ok_streak"] + 1 if passing and reason is None else 0
    need = cfg.drift_frames if reason == "size_large" else cfg.shift_frames
    if reason and not state["warning"] and state["count"] >= need:
        state["warning"], state["warning_reason"], state["last_event"] = True, reason, "warn"
    elif state["warning"] and state["ok_streak"] >= cfg.clear_frames:
        state["warning"], state["warning_reason"], state["last_event"] = False, None, "clear"
    return state
