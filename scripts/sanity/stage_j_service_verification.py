"""Stage J — 실 서비스 검증 (14건 영상 overlay + 자동 cross-check + 적합성 판정).

목적:
1. 5/24 14건 영상에 StreamPipeline 시뮬레이션 (session_start metadata 시뮬레이션 +
   binary frame 영역 push_frame 직접 호출)으로 실 서비스 흐름 재현
2. direction / analysis_side / 자세 분류 / IC 개수를 자동 검출 후 본인 라벨링과 cross-check
3. overlay video 생성 (landmark + IC 마커 + 자막 + mismatch 경고)
4. 영상별 PASS / CONDITIONAL / FAIL 판정
5. 종합 summary.json 저장 (단계 4 markdown 보고서 자산)

출력:
- scripts/stage_j_verification/<stem>_result.json (commit 대상)
- scripts/stage_j_verification/<stem>_overlay.mp4 (.gitignore 영역)
- scripts/stage_j_verification/summary.json (commit 대상)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from choborunner_ai.config import AppConfig
from choborunner_ai.metrics import trunk_lean as trunk_lean_mod
from choborunner_ai.overlay import POSE_CONNECTIONS, _pl_to_array33
from choborunner_ai.stream_pipeline import StreamPipeline
from choborunner_ai.video_preprocessor import get_video_meta, iter_frames

# Stage J v2 — FULL 모델 사용 (v1_lite 결과의 측정값 잔존 noise 영역 개선 시도)
FULL_MODEL_PATH = _REPO_ROOT / "assets/models/pose_landmarker_full.task"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("stage_j_service_verification")

OUTPUT_DIR = _REPO_ROOT / "scripts/stage_j_verification"

# 정상 러닝 cadence (170 SPM = 2.83 step/sec, side leg 기준 1.42 IC/sec). IC 개수 합리성 ±30%.
EXPECTED_IC_PER_SEC = 1.42
IC_COUNT_TOLERANCE = 0.30

# 측정값 합리적 범위 (적합성 판정)
TRUNK_LEAN_REASONABLE = 30.0  # |trunk_lean| ≤ 30°
TRUNK_LEAN_FAIL = 50.0  # |trunk_lean| > 50° → FAIL
KF_REASONABLE = (5.0, 80.0)  # 5° ≤ KF ≤ 80°
FSP_REASONABLE = 30.0  # |fsp_deg| ≤ 30°

# overlay 색상 (BGR)
COLOR_LEFT = (0, 0, 255)  # 빨강
COLOR_RIGHT = (255, 0, 0)  # 파랑
COLOR_IC_MARKER = (0, 0, 255)  # 빨강 (heel-strike 강조)
COLOR_TEXT = (255, 255, 255)  # 흰색
COLOR_TEXT_OUTLINE = (0, 0, 0)  # 검은색 outline
COLOR_WARNING = (0, 0, 255)  # 빨강 (mismatch 경고)
COLOR_OK = (0, 255, 0)  # 초록 (cross-check OK)

# 14건 영상 라벨링 dict (단계 1 J-1 매핑 확정)
VIDEOS = [
    # 가로 r2l 10건 (camera=좌측 / analysis_side=left / direction=right_to_left)
    {"stem": "baseline_taeyoung_01",     "path": "data/test_v1/baseline/taeyoung_side/baseline_taeyoung_01.MOV",      "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "normal",          "portrait": False},
    {"stem": "baseline_mom_01",          "path": "data/test_v1/baseline/mom_side/baseline_mom_01.MOV",                 "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "normal",          "portrait": False},
    {"stem": "baseline_dad_01",          "path": "data/test_v1/baseline/dad_side/baseline_dad_01.MOV",                 "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "normal",          "portrait": False},
    {"stem": "baseline_long_01_steady",  "path": "data/recalibration_v1/baseline/baseline_long_01_steady.mp4",         "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "normal",          "portrait": False},
    {"stem": "fsp_forefoot_01",          "path": "data/recalibration_v1/fsp/fsp_forefoot_01.MOV",                      "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "forefoot",        "portrait": False},
    {"stem": "fsp_heel_01",              "path": "data/recalibration_v1/fsp/fsp_heel_01.MOV",                          "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "heel",            "portrait": False},
    {"stem": "fsp_midfoot_02",           "path": "data/recalibration_v1/fsp/fsp_midfoot_02.MOV",                       "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "midfoot",         "portrait": False},
    {"stem": "knee_overstride_02",       "path": "data/recalibration_v1/knee/knee_overstride_02.MOV",                  "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "knee_overstride", "portrait": False},
    {"stem": "trunk_forward_excess_01",  "path": "data/recalibration_v1/trunk/trunk_forward_excess_01.MOV",            "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "forward_excess",  "portrait": False},
    {"stem": "trunk_upright_01",         "path": "data/recalibration_v1/trunk/trunk_upright_01.MOV",                   "camera": "left",  "analysis_side": "left",  "direction": "right_to_left", "label": "upright",         "portrait": False},
    # 세로 portrait 4건 (camera=우측 / analysis_side=right / direction=l2r —
    # Stage J v1_lite 자동 검출 결과 기반 정정 라벨링. docs 2조합 우측 카메라
    # 정합 (우측 → right + l2r). v1_lite는 본인 라벨링 (left+l2r) 으로 분석한
    # 결과라 mismatch 시그널 catch 박혔으며, 본 v2 batch 에서 정정 라벨링으로 재실행.)
    {"stem": "baseline_jaemin_01",       "path": "data/recalibration_v1/baseline/jaemin_side/baseline_jaemin_01.mp4",  "camera": "right", "analysis_side": "right", "direction": "left_to_right", "label": "normal",          "portrait": True},
    {"stem": "fsp_midfoot_01_trim",      "path": "data/recalibration_v1/fsp/fsp_midfoot_01_trim.mp4",                  "camera": "right", "analysis_side": "right", "direction": "left_to_right", "label": "midfoot",         "portrait": True},
    {"stem": "trunk_forward_01",         "path": "data/recalibration_v1/trunk/trunk_forward_01.mp4",                   "camera": "right", "analysis_side": "right", "direction": "left_to_right", "label": "forward",         "portrait": True},
    {"stem": "trunk_forward_02",         "path": "data/recalibration_v1/trunk/trunk_forward_02.mp4",                   "camera": "right", "analysis_side": "right", "direction": "left_to_right", "label": "forward",         "portrait": True},
]


# ============================================================
# J-2-2. StreamPipeline 시뮬레이션 (실 서비스 정합)
# ============================================================


def run_stream_simulation(
    video_path: Path, analysis_side: str, direction: str, cfg: AppConfig
) -> dict:
    """영상 frame 단위로 StreamPipeline.push_frame 호출 → frame별 결과 + 최종 누적.

    session_start metadata 시뮬레이션은 StreamPipeline(cfg, analysis_side, direction)
    생성자 인자로 직접 전달 (server/routes/stream.py 의 _await_session_start →
    StreamSession(cfg, ...) 흐름과 동등).

    Returns:
        {
            "frame_results": [{frame_index, capture_ts_ms, ic_detected, ...}, ...],
            "final": AnalysisResultMessage dict (status/metrics/analysis_side/...),
            "landmarks_series": list[PoseLandmarks | None],
            "ic_results": [ICResult, ...],
            "synced_fps": int,
            "video_meta": {width, height, fps, frame_count, rotation_degrees},
            "elapsed_sec": float,
        }
    """
    meta = get_video_meta(video_path)
    fps_safe = meta.fps if meta.fps > 1e-6 else 30.0

    # debug_mode=True → PoseLandmarks.landmarks_full (33점 raw) 채움 (overlay 영역)
    # model_path → FULL 모델 (Stage J v2 정정 — v1_lite 결과의 측정값 noise 개선 시도)
    cfg.mediapipe_pose = cfg.mediapipe_pose.model_copy(
        update={"debug_mode": True, "model_path": FULL_MODEL_PATH}
    )

    stream = StreamPipeline(cfg, analysis_side=analysis_side, direction=direction)
    frame_results = []
    t_start = time.perf_counter()
    try:
        for idx, frame in enumerate(iter_frames(video_path)):
            ts_ms = int(idx * 1000.0 / fps_safe)
            msg = stream.push_frame(frame, ts_ms, frame_quality_flags=[])
            frame_results.append(
                {
                    "frame_index": getattr(msg, "frame_index", idx),
                    "capture_ts_ms": ts_ms,
                }
            )
        # 영상 종료 → finalize
        final_msg = stream.finalize()
        # StreamPipeline 내부 누적 결과 catch (overlay + cross-check 영역)
        landmarks_series = list(stream._landmarks_series)
        # finalize 호출 후 _accumulate 결과의 ic_results 영역은 stream 내부 미보관 →
        # 다시 compute (단순 catch — Pipeline._accumulate 안에서 호출한 함수와 동일)
        from choborunner_ai.metrics.ic_detector import compute_ic_indices
        ic_results = compute_ic_indices(
            landmarks_series, analysis_side, stream._cfg.ic
        )
    finally:
        stream.close()
    elapsed_sec = time.perf_counter() - t_start

    return {
        "frame_results": frame_results,
        "final": final_msg.model_dump() if hasattr(final_msg, "model_dump") else dict(final_msg),
        "landmarks_series": landmarks_series,
        "ic_results": ic_results,
        "synced_fps": stream._cfg.ic.fps,
        "video_meta": {
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "frame_count": meta.frame_count,
            "rotation_degrees": meta.rotation_degrees,
        },
        "elapsed_sec": elapsed_sec,
    }


# ============================================================
# J-2-3. 자동 검출 함수 3건
# ============================================================


def detect_direction(
    landmarks_series: list,
    ic_frame_indices: list[int],
    analysis_side: str,
) -> dict:
    """direction 자동 검출 — hip.x regression + IC 시점 toe.x progression ensemble.

    v1_lite (단순 mean toe.x diff) 신뢰도 60% 영역에서 v2 정정.

    1. **hip.x regression**: hip 중심 x 평균 좌표 시계열 linear regression 기울기 부호
       (frame-level 안정성 ↑, stance 진동 noise 영역 ↓)
    2. **IC 시점 toe.x progression**: IC frame 들 분석측 toe.x 시퀀스 마지막 − 첫 영역
       (stance-to-stance 진행 영역 catch)
    3. **ensemble voting**: 두 결과 일치 시 정합 catch, 불일치 시 hip_regression 우선
       (더 안정적 — IC frame stance 영역 영향 ↓)

    fallback: hip frame < 5 시 X 영역 (direction='?').
    """
    # 1. hip.x regression
    hip_xs = []
    for pl in landmarks_series:
        if pl is None or pl.hip is None:
            continue
        hx = (pl.hip.left.x + pl.hip.right.x) / 2.0
        if math.isfinite(hx):
            hip_xs.append(hx)
    if len(hip_xs) < 5:
        return {
            "direction": "?",
            "method": "insufficient_data",
            "hip_slope": None,
            "ic_progression_sign": 0,
            "ic_count": len(ic_frame_indices),
        }
    slope, _intercept = statistics.linear_regression(range(len(hip_xs)), hip_xs)
    hip_direction = "left_to_right" if slope > 0 else "right_to_left"

    # 2. IC 시점 toe.x progression
    toe_attr = "left" if analysis_side == "left" else "right"
    ic_toe_xs = []
    for idx in ic_frame_indices:
        if idx >= len(landmarks_series):
            continue
        pl = landmarks_series[idx]
        if pl is None or pl.foot_index is None:
            continue
        toe_pt = getattr(pl.foot_index, toe_attr)
        if toe_pt is None or not math.isfinite(toe_pt.x):
            continue
        ic_toe_xs.append(toe_pt.x)
    if len(ic_toe_xs) < 2:
        return {
            "direction": hip_direction,
            "method": "hip_regression",
            "hip_slope": slope,
            "ic_progression_sign": 0,
            "ic_count": len(ic_toe_xs),
        }
    ic_progression = ic_toe_xs[-1] - ic_toe_xs[0]
    ic_direction = "left_to_right" if ic_progression > 0 else "right_to_left"

    # 3. ensemble voting
    if hip_direction == ic_direction:
        method = "ensemble_agree"
    else:
        method = "ensemble_disagree_hip_priority"
    return {
        "direction": hip_direction,
        "method": method,
        "hip_slope": slope,
        "ic_progression_sign": 1 if ic_progression > 0 else -1,
        "ic_count": len(ic_toe_xs),
    }


def detect_analysis_side(landmarks_series: list) -> dict:
    """hip + knee + ankle + heel + foot_index 5 landmark visibility 평균 비교.

    더 큰 측 (left vs right) 이 analysis_side. 측면 단일 카메라에서 카메라 쪽 다리가
    self-occlusion 회피로 visibility 더 높음 (docs/2-3-5 §3-1 Phase 9 anchor 알고리즘).
    """
    left_vis = []
    right_vis = []
    for pl in landmarks_series:
        if pl is None:
            continue
        for attr in ("hip", "knee", "ankle", "heel", "foot_index"):
            pair = getattr(pl, attr)
            if pair.left is not None and math.isfinite(pair.left.visibility):
                left_vis.append(pair.left.visibility)
            if pair.right is not None and math.isfinite(pair.right.visibility):
                right_vis.append(pair.right.visibility)
    left_mean = statistics.mean(left_vis) if left_vis else 0.0
    right_mean = statistics.mean(right_vis) if right_vis else 0.0
    detected = "left" if left_mean >= right_mean else "right"
    return {
        "analysis_side": detected,
        "left_vis_mean": left_mean,
        "right_vis_mean": right_mean,
        "diff": left_mean - right_mean,
    }


def classify_metrics(final_metrics: dict | None, cfg: AppConfig) -> dict:
    """final.metrics 의 trunk_lean_deg + initial_knee_flexion_deg + foot_strike_pattern
    영역을 docs/2-3-4 §5-5 / §6-6 / §7-6 임계값으로 자동 분류.

    final_metrics 가 None (status=failed) → 모두 None.
    """
    if final_metrics is None:
        return {"trunk": None, "kf": None, "fsp": None}
    trunk_deg = final_metrics.get("trunk_lean_deg")
    kf_deg = final_metrics.get("initial_knee_flexion_deg")
    fsp_pattern = final_metrics.get("foot_strike_pattern")

    # trunk_lean 분류 — Stage J v2 강화: §4-2 매핑 정합 (upright_below 추가 영역 catch)
    trunk_cls = None
    if trunk_deg is not None and math.isfinite(trunk_deg):
        # docs/2-3-4 §7-6 분류 + upright_below (theta < -5°, 본인 §4-2 영역 catch)
        if trunk_deg < -5.0:
            trunk_cls = "upright_below"
        elif trunk_deg <= 5.0:
            trunk_cls = "near_vertical"
        elif trunk_deg <= 10.0:
            trunk_cls = "forward_lean"
        else:
            trunk_cls = "forward_above"

    kf_cls = None
    if kf_deg is not None and math.isfinite(kf_deg):
        # docs/2-3-4 §6-6: <15° below / 15~25° typical / ≥25° above
        if kf_deg < 15.0:
            kf_cls = "below_typical"
        elif kf_deg < 25.0:
            kf_cls = "typical"
        else:
            kf_cls = "above_typical"

    # foot_strike_pattern 은 응답 schema 영역에서 이미 RFS/MFS/FFS Upper 라벨
    fsp_cls = fsp_pattern.upper() if isinstance(fsp_pattern, str) else None

    return {
        "trunk": trunk_cls,
        "kf": kf_cls,
        "fsp": fsp_cls,
        "trunk_deg": trunk_deg,
        "kf_deg": kf_deg,
        "fsp_pattern": fsp_pattern,
    }


# ============================================================
# J-2-4. cross-check
# ============================================================


def cross_check(
    video_info: dict, stream_result: dict, auto_dir: dict, auto_side: dict, auto_cls: dict
) -> dict:
    """영상별 cross-check — 본인 라벨링 vs 자동 검출 비교."""
    duration_sec = (
        stream_result["video_meta"]["frame_count"] / stream_result["video_meta"]["fps"]
        if stream_result["video_meta"]["fps"] > 0 else 0.0
    )
    expected_ic = duration_sec * EXPECTED_IC_PER_SEC
    actual_ic = len(stream_result["ic_results"])
    ic_lo = expected_ic * (1 - IC_COUNT_TOLERANCE)
    ic_hi = expected_ic * (1 + IC_COUNT_TOLERANCE)
    ic_count_reasonable = (actual_ic >= ic_lo) and (actual_ic <= ic_hi)

    direction_match = auto_dir["direction"] == video_info["direction"]
    side_match = auto_side["analysis_side"] == video_info["analysis_side"]

    # 자세 분류 정합 — Stage J v2 강화: 3 metric (trunk/kf/fsp) 영역 모두 catch
    # expected_metric_cls = {"trunk": str|None, "kf": str|None, "fsp": str|None}
    # metric 영역 None 은 다양 허용 (해당 metric cross-check 무관).
    expected_cls_dict = _label_to_expected_classification(video_info["label"])
    classification_details = {}
    classification_all_match = None
    if expected_cls_dict is not None:
        classification_all_match = True  # 전체 metric 매칭 영역
        for metric_name in ("trunk", "kf", "fsp"):
            expected = expected_cls_dict.get(metric_name)
            if expected is None:
                # 다양 허용 영역 — cross-check 무관
                classification_details[metric_name] = {
                    "expected": None, "actual": auto_cls.get(metric_name), "match": None,
                }
                continue
            actual = auto_cls.get(metric_name)
            match = actual == expected
            classification_details[metric_name] = {
                "expected": expected, "actual": actual, "match": match,
            }
            if not match:
                classification_all_match = False

    mismatches = []
    if not direction_match:
        mismatches.append(
            f"direction: user={video_info['direction']} vs auto={auto_dir['direction']}"
        )
    if not side_match:
        mismatches.append(
            f"analysis_side: user={video_info['analysis_side']} vs auto={auto_side['analysis_side']}"
        )
    if classification_all_match is False:
        for metric_name, d in classification_details.items():
            if d["match"] is False:
                mismatches.append(
                    f"classification ({metric_name}): label={d['expected']} vs auto={d['actual']}"
                )
    if not ic_count_reasonable:
        mismatches.append(
            f"ic_count: actual={actual_ic} vs expected={expected_ic:.1f} ±{IC_COUNT_TOLERANCE*100:.0f}%"
        )

    return {
        "direction_match": direction_match,
        "analysis_side_match": side_match,
        "classification_match": classification_all_match,
        "classification_details": classification_details,
        "ic_count_reasonable": ic_count_reasonable,
        "expected_ic": expected_ic,
        "actual_ic": actual_ic,
        "duration_sec": duration_sec,
        "mismatches": mismatches,
    }


def _label_to_expected_classification(label: str) -> dict | None:
    """본인 라벨 → 3 metric expected 분류 매핑 (Stage J v2 강화 — 명세 §4-2 8건).

    각 라벨이 3 metric (trunk_lean / kf / fsp) 영역에서 어떤 분류가 expected인지
    명시. metric 영역 None 은 "다양 허용" (해당 metric 영역 cross-check 무관).

    Returns:
        {"trunk": str|None, "kf": str|None, "fsp": str|None} 또는 None (라벨 미정의).

    trunk_lean 분류 catch (docs/2-3-4 §7-6):
    - near_vertical: |theta| ≤ 5°
    - forward_lean: 5° < theta ≤ 10°
    - forward_above: theta > 10°
    - upright_below: theta < -5° (강한 후방 catch — 본 영역은 본인 명세 §4-2 영역 catch)

    kf 분류 catch (docs/2-3-4 §6-6):
    - below_typical: kf < 15°
    - typical: 15° ≤ kf < 25°
    - above_typical: kf ≥ 25°

    fsp 분류 catch (docs/2-3-4 §5-5):
    - RFS (rearfoot): fsp_deg ≥ +5°
    - MFS (midfoot): -5° < fsp_deg < +5°
    - FFS (forefoot): fsp_deg ≤ -5°
    """
    mapping = {
        "normal":          {"trunk": "near_vertical",  "kf": "typical",        "fsp": None},
        "forefoot":        {"trunk": None,             "kf": None,             "fsp": "FFS"},
        "heel":            {"trunk": None,             "kf": None,             "fsp": "RFS"},
        "midfoot":         {"trunk": None,             "kf": None,             "fsp": "MFS"},
        "knee_overstride": {"trunk": None,             "kf": "above_typical",  "fsp": None},
        "forward":         {"trunk": "forward_lean",   "kf": None,             "fsp": None},
        "forward_excess":  {"trunk": "forward_above",  "kf": None,             "fsp": None},
        "upright":         {"trunk": "upright_below",  "kf": None,             "fsp": None},
    }
    return mapping.get(label)


# ============================================================
# J-2-5. overlay video 생성
# ============================================================


def _put_text_outlined(frame, text, org, font_scale=0.7, color=COLOR_TEXT, thickness=2):
    """검은 outline + 흰 텍스트 (가독성)."""
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, COLOR_TEXT_OUTLINE, thickness + 2)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)


def _draw_skeleton(frame, pl, w, h):
    """MediaPipe 33점 + POSE_CONNECTIONS skeleton (좌우 색 구분)."""
    arr33 = _pl_to_array33(pl)  # (33, 4) [x, y, z, vis]
    # 33점 좌표 + visibility
    points = []
    for i in range(33):
        x, y, _z, vis = arr33[i]
        if vis > 0.4 and 0 < x < 1 and 0 < y < 1:
            px = int(x * w)
            py = int(y * h)
            points.append((px, py, vis))
        else:
            points.append(None)
    # connections — 좌측 (홀수 idx 다수)은 빨강, 우측은 파랑 단순 분기
    for a, b in POSE_CONNECTIONS:
        pa, pb = points[a], points[b]
        if pa is None or pb is None:
            continue
        # 좌측 idx (11/13/15/17/19/21/23/25/27/29/31) vs 우측
        is_left = a in (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31) or b in (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)
        color = COLOR_LEFT if is_left else COLOR_RIGHT
        cv2.line(frame, (pa[0], pa[1]), (pb[0], pb[1]), color, 2)
    # keypoint 점
    for i, p in enumerate(points):
        if p is None:
            continue
        color = COLOR_LEFT if i in (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31) else COLOR_RIGHT
        cv2.circle(frame, (p[0], p[1]), 4, color, -1)


def generate_overlay_video(
    video_path: Path,
    video_info: dict,
    stream_result: dict,
    auto_dir: dict,
    auto_side: dict,
    auto_cls: dict,
    cross_check_result: dict,
    fitness: str,
    output_path: Path,
) -> dict:
    """영상 위에 landmark + IC 마커 + 자막 박은 mp4 생성. cv2.VideoWriter mp4v codec."""
    landmarks_series = stream_result["landmarks_series"]
    ic_results = stream_result["ic_results"]
    ic_frame_set = {r.frame_index: r for r in ic_results}
    # per-IC FSP 분류 lookup
    # final.metric_details 영역 있으면 catch — 없으면 단순 영역
    final_metrics = stream_result["final"].get("metrics")
    fps = stream_result["synced_fps"]
    meta = stream_result["video_meta"]

    # 영상 표시 크기 (회전 정정 후) — meta.width/height 정합
    w, h = meta["width"], meta["height"]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        return {"created": False, "reason": "VideoWriter open 실패"}

    ic_marker_persistence = 3  # IC frame ± frames 동안 빨간 원 잔존
    per_ic_subtitle_persistence = 10  # per-IC 자막 잔존

    last_ic_idx = -1
    last_ic_persist = 0
    per_ic_subtitle = ""
    per_ic_subtitle_remaining = 0

    frames_written = 0
    for idx, frame in enumerate(iter_frames(video_path)):
        if idx >= len(landmarks_series):
            break
        pl = landmarks_series[idx]

        # ── skeleton ──
        if pl is not None:
            _draw_skeleton(frame, pl, w, h)

        # ── IC 마커 (heel-strike — 분석측 발 부위 빨간 원, ±3 frame 잔존) ──
        if idx in ic_frame_set:
            last_ic_idx = idx
            last_ic_persist = ic_marker_persistence
            # per-IC FSP 자막
            ic_no = next(
                (i for i, r in enumerate(ic_results) if r.frame_index == idx), 0
            )
            per_ic_subtitle = f"IC #{ic_no + 1}: frame {idx}"
            per_ic_subtitle_remaining = per_ic_subtitle_persistence
        if last_ic_persist > 0 and pl is not None:
            side_attr = pl.heel.left if video_info["analysis_side"] == "left" else pl.heel.right
            if side_attr is not None:
                px = int(side_attr.x * w)
                py = int(side_attr.y * h)
                cv2.circle(frame, (px, py), 12, COLOR_IC_MARKER, 3)
            last_ic_persist -= 1

        # ── 상단 자막 (frame 측정값 + 누적 정보) ──
        scale = max(0.5, min(1.0, h / 1080.0 * 0.7))
        line_h = int(28 * scale * 1.2)
        y = int(28 * scale)
        # frame 측정값
        if pl is not None:
            vis_avg = statistics.mean(
                [pl.heel.left.visibility, pl.heel.right.visibility,
                 pl.foot_index.left.visibility, pl.foot_index.right.visibility]
            )
            _put_text_outlined(frame, f"vis: {vis_avg:.2f}", (10, y), scale)
            y += line_h
        # final 누적 정보
        status = stream_result["final"].get("status", "?")
        _put_text_outlined(frame, f"status: {status}", (10, y), scale)
        y += line_h
        side_color = COLOR_OK if cross_check_result["analysis_side_match"] else COLOR_WARNING
        _put_text_outlined(
            frame,
            f"side: user={video_info['analysis_side']} | auto={auto_side['analysis_side']}",
            (10, y), scale, side_color,
        )
        y += line_h
        dir_color = COLOR_OK if cross_check_result["direction_match"] else COLOR_WARNING
        _put_text_outlined(
            frame,
            f"dir : user={video_info['direction']} | auto={auto_dir['direction']}",
            (10, y), scale, dir_color,
        )
        y += line_h
        _put_text_outlined(
            frame,
            f"IC count: {cross_check_result['actual_ic']} / expected ~{cross_check_result['expected_ic']:.0f}",
            (10, y), scale,
        )
        y += line_h
        if final_metrics is not None:
            tl = final_metrics.get("trunk_lean_deg")
            kf = final_metrics.get("initial_knee_flexion_deg")
            fp = final_metrics.get("foot_strike_pattern")
            if tl is not None:
                _put_text_outlined(frame, f"trunk_lean: {tl:+.2f} deg", (10, y), scale)
                y += line_h
            if kf is not None:
                _put_text_outlined(frame, f"KF: {kf:.2f} deg", (10, y), scale)
                y += line_h
            if fp is not None:
                _put_text_outlined(frame, f"FSP: {fp}", (10, y), scale)
                y += line_h

        # ── 상단 우측 (mismatch 경고) ──
        if cross_check_result["mismatches"]:
            warn = "⚠️ mismatch"
            _put_text_outlined(frame, warn, (w - int(180 * scale), int(28 * scale)),
                               scale, COLOR_WARNING)

        # ── 하단 좌측 (per-IC subtitle) ──
        if per_ic_subtitle_remaining > 0:
            _put_text_outlined(frame, per_ic_subtitle, (10, h - 30), scale, COLOR_IC_MARKER)
            per_ic_subtitle_remaining -= 1

        # ── 하단 우측 (적합성 판정) ──
        fitness_color = (
            COLOR_OK if fitness == "PASS"
            else COLOR_WARNING if fitness == "FAIL"
            else COLOR_TEXT
        )
        _put_text_outlined(
            frame, f"fitness: {fitness}", (w - int(280 * scale), h - 30),
            scale, fitness_color,
        )

        writer.write(frame)
        frames_written += 1

    writer.release()
    size_mb = output_path.stat().st_size / (1024 * 1024) if output_path.is_file() else 0.0
    return {"created": True, "frames_written": frames_written, "size_mb": size_mb}


# ============================================================
# J-2-6. 적합성 판정
# ============================================================


def assess_service_fitness(stream_result: dict, cross_check_result: dict) -> str:
    """PASS / CONDITIONAL / FAIL 판정.

    FAIL: 측정값 비정상 (|trunk_lean| > 50°) 또는 IC 개수 0 또는 actual_ic 가
          expected 의 50% 미만/150% 초과 (큰 영역 outlier).
    CONDITIONAL: 일부 cross-check mismatch (자동 검출 부정확) 이나 측정값 합리적.
    PASS: 모든 cross-check 정합 + 측정값 합리적 범위.
    """
    final_metrics = stream_result["final"].get("metrics")
    expected_ic = cross_check_result["expected_ic"]
    actual_ic = cross_check_result["actual_ic"]

    # FAIL 조건
    if actual_ic == 0:
        return "FAIL"
    if expected_ic > 0 and (actual_ic < expected_ic * 0.5 or actual_ic > expected_ic * 1.5):
        return "FAIL"
    if final_metrics is not None:
        tl = final_metrics.get("trunk_lean_deg")
        if tl is not None and abs(tl) > TRUNK_LEAN_FAIL:
            return "FAIL"
        kf = final_metrics.get("initial_knee_flexion_deg")
        if kf is not None and (kf < KF_REASONABLE[0] / 2 or kf > KF_REASONABLE[1] * 1.5):
            return "FAIL"

    # PASS 조건 — 모든 cross-check 정합 + 측정값 합리적
    all_match = (
        cross_check_result["direction_match"]
        and cross_check_result["analysis_side_match"]
        and cross_check_result["ic_count_reasonable"]
        and cross_check_result["classification_match"] in (True, None)  # None=라벨 매핑 X
    )
    measurements_reasonable = True
    if final_metrics is not None:
        tl = final_metrics.get("trunk_lean_deg")
        if tl is not None and abs(tl) > TRUNK_LEAN_REASONABLE:
            measurements_reasonable = False
        kf = final_metrics.get("initial_knee_flexion_deg")
        if kf is not None and (kf < KF_REASONABLE[0] or kf > KF_REASONABLE[1]):
            measurements_reasonable = False

    if all_match and measurements_reasonable:
        return "PASS"
    return "CONDITIONAL"


# ============================================================
# J-2-7. 영상별 main + batch runner
# ============================================================


def process_video(video_info: dict, cfg: AppConfig, output_dir: Path) -> dict:
    """영상 1건 처리 (pipeline + 자동 검출 + cross-check + overlay + 판정)."""
    video_path = _REPO_ROOT / video_info["path"]
    if not video_path.is_file():
        return {"stem": video_info["stem"], "error": f"영상 미존재: {video_path}"}

    logger.info("== %s [%s | %s | %s] ==",
                video_info["stem"], video_info["label"],
                video_info["direction"], video_info["analysis_side"])

    # 1. StreamPipeline 시뮬레이션
    stream_result = run_stream_simulation(
        video_path, video_info["analysis_side"], video_info["direction"], cfg
    )

    # 2. 자동 검출 3건 (Stage J v2: detect_direction ensemble — IC frame indices 인자 추가)
    ic_frame_indices = [r.frame_index for r in stream_result["ic_results"]]
    auto_dir = detect_direction(
        stream_result["landmarks_series"], ic_frame_indices, video_info["analysis_side"]
    )
    auto_side = detect_analysis_side(stream_result["landmarks_series"])
    auto_cls = classify_metrics(stream_result["final"].get("metrics"), cfg)

    # 3. cross-check
    cc = cross_check(video_info, stream_result, auto_dir, auto_side, auto_cls)

    # 4. 적합성 판정
    fitness = assess_service_fitness(stream_result, cc)

    # 5. overlay video 생성
    overlay_path = output_dir / f"{video_info['stem']}_overlay.mp4"
    overlay_info = generate_overlay_video(
        video_path, video_info, stream_result, auto_dir, auto_side, auto_cls, cc,
        fitness, overlay_path,
    )

    # 6. JSON 보고서 저장
    result = {
        "stem": video_info["stem"],
        "video_info": video_info,
        "video_meta": stream_result["video_meta"],
        "synced_fps": stream_result["synced_fps"],
        "elapsed_sec": stream_result["elapsed_sec"],
        "final": stream_result["final"],
        "ic_count": len(stream_result["ic_results"]),
        "ic_frames": [r.frame_index for r in stream_result["ic_results"]],
        "auto_detected": {
            "direction": auto_dir,
            "analysis_side": auto_side,
            "classification": auto_cls,
        },
        "cross_check": cc,
        "fitness": fitness,
        "overlay": {**overlay_info, "path": str(overlay_path.relative_to(_REPO_ROOT))},
    }
    json_path = output_dir / f"{video_info['stem']}_result.json"
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    logger.info(
        "  %s: fitness=%s, IC=%d, auto_dir=%s, auto_side=%s, overlay %.1fMB",
        video_info["stem"], fitness, len(stream_result["ic_results"]),
        auto_dir["direction"], auto_side["analysis_side"], overlay_info.get("size_mb", 0.0),
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage J — 영상별 실 서비스 검증 batch")
    p.add_argument(
        "--videos", nargs="*", default=None,
        help="처리할 영상 stem list (default: 14건 전체)",
    )
    p.add_argument(
        "--output_dir", type=Path, default=OUTPUT_DIR,
        help=f"출력 디렉토리 (default: {OUTPUT_DIR.relative_to(_REPO_ROOT)})",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    targets = VIDEOS
    if args.videos:
        targets = [v for v in VIDEOS if v["stem"] in args.videos]
        if not targets:
            logger.error("일치하는 영상 stem 없음: %s", args.videos)
            return 1

    cfg = AppConfig()
    if not cfg.mediapipe_pose.model_path.is_file():
        logger.error("pose model 부재: %s", cfg.mediapipe_pose.model_path)
        return 1

    summary = {"videos": [], "total_count": len(targets)}
    fitness_count = {"PASS": 0, "CONDITIONAL": 0, "FAIL": 0, "ERROR": 0}

    t_start = time.perf_counter()
    for i, v in enumerate(targets, 1):
        logger.info("[%d/%d] %s 시작", i, len(targets), v["stem"])
        try:
            r = process_video(v, cfg, args.output_dir)
            if "error" in r:
                fitness_count["ERROR"] += 1
                summary["videos"].append({"stem": v["stem"], "error": r["error"]})
                continue
            fitness_count[r["fitness"]] = fitness_count.get(r["fitness"], 0) + 1
            summary["videos"].append({
                "stem": r["stem"],
                "label": v["label"],
                "direction_user": v["direction"],
                "direction_auto": r["auto_detected"]["direction"]["direction"],
                "side_user": v["analysis_side"],
                "side_auto": r["auto_detected"]["analysis_side"]["analysis_side"],
                "ic_count": r["ic_count"],
                "expected_ic": r["cross_check"]["expected_ic"],
                "fitness": r["fitness"],
                "mismatches": r["cross_check"]["mismatches"],
                "overlay_mb": r["overlay"].get("size_mb", 0.0),
            })
        except Exception as e:
            logger.exception("[%d/%d] %s 처리 실패: %s", i, len(targets), v["stem"], e)
            fitness_count["ERROR"] += 1
            summary["videos"].append({"stem": v["stem"], "error": str(e)})

    summary["fitness_count"] = fitness_count
    summary["elapsed_sec"] = time.perf_counter() - t_start
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print(f"[Stage J 실 서비스 검증 결과] 총 {summary['elapsed_sec']:.1f}s, {len(targets)}건 영상")
    print("=" * 100)
    print(f"  PASS:        {fitness_count['PASS']}")
    print(f"  CONDITIONAL: {fitness_count['CONDITIONAL']}")
    print(f"  FAIL:        {fitness_count['FAIL']}")
    print(f"  ERROR:       {fitness_count['ERROR']}")
    print()
    for v in summary["videos"]:
        if "error" in v:
            print(f"  ❌ {v['stem']:<28} ERROR: {v['error']}")
            continue
        marker = "✅" if v["fitness"] == "PASS" else ("⚠️" if v["fitness"] == "CONDITIONAL" else "❌")
        print(
            f"  {marker} {v['stem']:<28} {v['fitness']:<12} "
            f"dir(user/auto)={v['direction_user']}/{v['direction_auto']} "
            f"side(user/auto)={v['side_user']}/{v['side_auto']} "
            f"IC={v['ic_count']:.0f}/{v['expected_ic']:.0f} "
            f"mp4 {v['overlay_mb']:.1f}MB"
        )
    print(f"\nsummary.json: {summary_path.relative_to(_REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
