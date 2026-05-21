"""랜드마크 + IC 마커 + HUD 텍스트 오버레이 영상 합성 (3-a).

원본 영상 위에 pose landmark 스켈레톤 + IC frame heel·foot_index 강조 +
좌상단 HUD 텍스트를 박아 mp4로 출력. PipelineResult 의존 박지 X (D7 분해).

설계 결정 (2026-05-21 lock, 상세는 PR description anchor):

- D1 Hybrid: ``landmarks_full`` 박힘 → 33점, None → 12점 sparse (운영 영향 0).
- D2 γ IC 마커: heel·foot_index 양발 radius 10 빨강 강조.
- D3 HUD 좌상단 (demo2 정합).
- D4 단일 파일. D5 인라인 매직넘버 + ⚠️ heuristic 주석.
- D6 mp4v codec. D7 시그니처 분해.

좌표계: MediaPipe 정규화 [0, 1], y는 화면 아래쪽 +. ``iter_frames`` 박힌
frame은 rotation 적용 후 박힌 BGR — VideoWriter 크기는 ``video_meta.width
/ video_meta.height`` (rotation 적용 후) 정합.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from choborunner_ai.pose_extractor import PoseLandmarks
from choborunner_ai.video_preprocessor import VideoMeta, iter_frames

logger = logging.getLogger(__name__)


# ============================================================
# 상수 (D1 — demo2 정합 35 tuple)
# ============================================================


POSE_CONNECTIONS: list[tuple[int, int]] = [
    # 얼굴 (8개)
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    # 입 (1개)
    (9, 10),
    # 왼팔·어깨 (7개)
    (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19),
    # 오른팔 (6개)
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22), (18, 20),
    # 몸통·다리 (13개)
    (11, 23), (12, 24), (23, 24),
    (23, 25), (24, 26),
    (25, 27), (26, 28),
    (27, 29), (28, 30),
    (29, 31), (30, 32),
    (27, 31), (28, 32),
]
"""MediaPipe Pose 33 keypoint connection — demo2 정합 35 tuple."""


# ============================================================
# MediaPipe Pose 33 keypoint index (D1 12점 sparse array 박힐 영역)
# ============================================================


_MP_PAIR_INDICES: list[tuple[int, int, str]] = [
    (11, 12, "shoulder"),
    (23, 24, "hip"),
    (25, 26, "knee"),
    (27, 28, "ankle"),
    (29, 30, "heel"),
    (31, 32, "foot_index"),
]
"""(left_idx, right_idx, attr_name) — 6 LandmarkPair → 33점 sparse 위치 매핑."""

_MP_NOSE_INDEX = 0
"""MediaPipe NOSE keypoint index."""


# ============================================================
# Helper — PoseLandmarks → (33, 4) sparse array (D1 Hybrid)
# ============================================================


def _pl_to_array33(pl: PoseLandmarks) -> np.ndarray:
    """``PoseLandmarks`` → ``(33, 4)`` numpy [x, y, z, visibility] 변환 (D1 Hybrid).

    ``landmarks_full`` 박힘 → 그대로. None → 6 종 12점 + nose만 박힌 sparse,
    나머지 26점은 NaN (isfinite 가드로 draw 시 자동 skip).

    Args:
        pl: PoseLandmarks.

    Returns:
        ``(33, 4)`` numpy ``[x, y, z, visibility]``.
    """
    if pl.landmarks_full is not None:
        return pl.landmarks_full

    arr = np.full((33, 4), np.nan, dtype=np.float64)
    for left_idx, right_idx, attr_name in _MP_PAIR_INDICES:
        pair = getattr(pl, attr_name)
        arr[left_idx, 0] = pair.left.x
        arr[left_idx, 1] = pair.left.y
        arr[left_idx, 2] = 0.0  # z 운영 미사용 (docs/2-3-3 §3-4)
        arr[left_idx, 3] = pair.left.visibility
        arr[right_idx, 0] = pair.right.x
        arr[right_idx, 1] = pair.right.y
        arr[right_idx, 2] = 0.0
        arr[right_idx, 3] = pair.right.visibility

    if pl.nose is not None:
        arr[_MP_NOSE_INDEX, 0] = pl.nose.x
        arr[_MP_NOSE_INDEX, 1] = pl.nose.y
        arr[_MP_NOSE_INDEX, 2] = 0.0
        arr[_MP_NOSE_INDEX, 3] = pl.nose.visibility

    return arr


# ============================================================
# Draw helper — 좌상단 HUD 텍스트 (D3 demo2 정합)
# ============================================================


def _draw_hud_bgr(image_bgr: np.ndarray, lines: list[str]) -> None:
    """좌상단 HUD 텍스트 (여러 줄). in-place.

    Args:
        image_bgr: BGR 영상 (H, W, 3). 직접 변경.
        lines: 표시할 텍스트 list. 빈 line은 skip. 120자 초과는 truncate.
    """
    y = 22  # ⚠️ heuristic — 첫 라인 y 오프셋 (demo2 정합)
    for line in lines:
        if not line:
            continue
        cv2.putText(
            image_bgr,
            line[:120],  # ⚠️ heuristic — 영상 폭 1280px 가정 시 cyan 1px 박혀도 가독성
            (8, y),  # ⚠️ heuristic — 좌측 8px 마진
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,  # ⚠️ heuristic — font scale (demo2 정합)
            (0, 255, 255),  # ⚠️ heuristic — cyan BGR (demo2 정합)
            1,  # ⚠️ heuristic — thickness 1px
            cv2.LINE_AA,
        )
        y += 22  # ⚠️ heuristic — line spacing 22px


# ============================================================
# Draw helper — landmark + connection (D1 Hybrid)
# ============================================================


def _draw_pose_landmarks_bgr(image_bgr: np.ndarray, lm33: np.ndarray) -> None:
    """``(33, 4)`` landmark + ``POSE_CONNECTIONS`` draw. in-place.

    isfinite 가드 — NaN landmark skip. connection은 양 끝 모두 유효 박힐 때만
    draw (일부 관절 NaN일 때 전체 스켈레톤 소실 방지).

    Args:
        image_bgr: BGR 영상 (H, W, 3). 직접 변경.
        lm33: ``(33, 4)`` numpy ``[x, y, z, visibility]`` 정규화 좌표.
    """
    h, w = image_bgr.shape[:2]
    pts: list[Optional[tuple[int, int]]] = []
    for i in range(33):
        x = float(lm33[i, 0])
        y = float(lm33[i, 1])
        if np.isfinite(x) and np.isfinite(y):
            pts.append((int(round(x * w)), int(round(y * h))))
        else:
            pts.append(None)

    # connection 박을 영역 (먼저 박기 — circle 위에 박힘 회피)
    for a, b in POSE_CONNECTIONS:
        pa, pb = pts[a], pts[b]
        if pa is not None and pb is not None:
            cv2.line(
                image_bgr,
                pa,
                pb,
                (0, 255, 255),  # ⚠️ heuristic — connection cyan BGR (demo2 정합)
                2,  # ⚠️ heuristic — connection thickness
                lineType=cv2.LINE_AA,
            )

    # landmark circle 박을 영역
    for p in pts:
        if p is not None:
            cv2.circle(
                image_bgr,
                p,
                3,  # ⚠️ heuristic — landmark radius (demo2 정합)
                (0, 255, 0),  # ⚠️ heuristic — landmark green BGR (demo2 정합)
                -1,
                lineType=cv2.LINE_AA,
            )


# ============================================================
# Draw helper — IC 마커 (D2 γ heel·foot_index 강조)
# ============================================================


def _draw_ic_marker(image_bgr: np.ndarray, pl: PoseLandmarks) -> None:
    """IC frame heel·foot_index 양발 강조 circle. in-place (D2 γ).

    isfinite 가드 — NaN landmark skip.

    Args:
        image_bgr: BGR 영상 (H, W, 3). 직접 변경.
        pl: PoseLandmarks.
    """
    h, w = image_bgr.shape[:2]
    targets = (
        pl.heel.left,
        pl.heel.right,
        pl.foot_index.left,
        pl.foot_index.right,
    )
    for lm in targets:
        if not (np.isfinite(lm.x) and np.isfinite(lm.y)):
            continue
        cx = int(round(lm.x * w))
        cy = int(round(lm.y * h))
        cv2.circle(
            image_bgr,
            (cx, cy),
            10,  # ⚠️ heuristic — IC marker radius (기본 3 대비 강조, D2 γ)
            (0, 0, 255),  # ⚠️ heuristic — IC marker red BGR (기본 green 분리)
            -1,
            lineType=cv2.LINE_AA,
        )


# ============================================================
# 공개 API (D7 시그니처)
# ============================================================


def write_overlay_video(
    video_path: Path,
    output_path: Path,
    landmarks_series: list[Optional[PoseLandmarks]],
    ic_frame_indices: list[int],
    video_meta: VideoMeta,
    *,
    hud_lines: Optional[list[str]] = None,
) -> None:
    """원본 영상 위에 landmark + IC 마커 + HUD 박은 mp4 출력 (D7 시그니처).

    rotation 정합: ``iter_frames`` 박힌 frame은 rotation 적용 후 BGR.
    VideoWriter 크기 = ``video_meta.width / video_meta.height`` (rotation 적용 후).

    Args:
        video_path: 입력 영상 파일 경로.
        output_path: 출력 mp4 파일 경로. 부모 디렉토리 자동 박힘.
        landmarks_series: frame별 PoseLandmarks. ``None`` frame은 landmark skip.
        ic_frame_indices: IC frame index list. 범위 외는 logger warning + skip.
        video_meta: 영상 메타. ``len(landmarks_series) == frame_count`` 정합 박혀야.
        hud_lines: 좌상단 HUD 텍스트 list. None / 빈 list → HUD 미박힘.

    Raises:
        ValueError: ``len(landmarks_series) != video_meta.frame_count``.
        RuntimeError: VideoWriter 박기 실패.
    """
    T = len(landmarks_series)
    if T != video_meta.frame_count:
        raise ValueError(
            f"landmarks_series 길이({T}) ≠ video_meta.frame_count"
            f"({video_meta.frame_count}) 불일치"
        )

    if T == 0:
        logger.warning("overlay: landmarks_series 비어있음 — 출력 영상 박지 X")
        return

    # ic_frame_indices 범위 catch
    ic_set: set[int] = set()
    for idx in ic_frame_indices:
        if 0 <= idx < T:
            ic_set.add(idx)
        else:
            logger.warning(
                "overlay: ic_frame_index=%d 범위 박지 X (0 <= idx < %d) — skip",
                idx,
                T,
            )

    hud = hud_lines or []

    # 출력 디렉토리 박지 X 박혔으면 박기
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # VideoWriter 박기 — D6 mp4v codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # ⚠️ heuristic — D6 결정 (OpenCV 기본)
    fps_safe = video_meta.fps if video_meta.fps > 1e-6 else 30.0  # 0 fps 가드
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps_safe,
        (video_meta.width, video_meta.height),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"VideoWriter 박기 실패 (codec=mp4v, 경로={output_path})"
        )

    try:
        frame_idx = 0
        for image in iter_frames(video_path, frame_stride=1):
            if frame_idx >= T:
                logger.warning(
                    "overlay: iter_frames 박힌 frame이 landmarks_series 길이(%d) "
                    "초과 — 잔여 frame skip",
                    T,
                )
                break

            pl = landmarks_series[frame_idx]
            if pl is not None:
                lm33 = _pl_to_array33(pl)
                _draw_pose_landmarks_bgr(image, lm33)

                if frame_idx in ic_set:
                    _draw_ic_marker(image, pl)

            if hud:
                _draw_hud_bgr(image, hud)

            writer.write(image)
            frame_idx += 1

        if frame_idx < T:
            logger.warning(
                "overlay: iter_frames 박힌 frame %d개만 박힘 / landmarks_series "
                "%d개 — frame_count 메타 박힌 영역과 실제 decode 박힌 영역 불일치 "
                "가능성",
                frame_idx,
                T,
            )
    finally:
        writer.release()
