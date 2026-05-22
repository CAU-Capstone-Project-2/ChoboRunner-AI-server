"""overlay.py unit 테스트 (3-a 3단계).

11 case — 4 함수 + POSE_CONNECTIONS 길이 + write_overlay_video edge.

영상 파일 의존 X — numpy black frame + 합성 PoseLandmarks / np.ndarray + 임시 mp4.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from choborunner_ai.overlay import (
    POSE_CONNECTIONS,
    _draw_hud_bgr,
    _draw_ic_marker,
    _draw_pose_landmarks_bgr,
    _pl_to_array33,
    write_overlay_video,
)
from choborunner_ai.pose_extractor import Landmark, LandmarkPair, PoseLandmarks
from choborunner_ai.video_preprocessor import VideoMeta


# ============================================================
# Helper
# ============================================================


def _lm(x: float, y: float, vis: float = 0.9) -> Landmark:
    return Landmark(x=x, y=y, visibility=vis)


def _make_default_pl(
    *,
    landmarks_full: np.ndarray | None = None,
    nose: Landmark | None = None,
) -> PoseLandmarks:
    """6 LandmarkPair 기본 박힌 PoseLandmarks 합성. 각 landmark visibility 0.9."""
    return PoseLandmarks(
        shoulder=LandmarkPair(left=_lm(0.45, 0.30), right=_lm(0.55, 0.30)),
        hip=LandmarkPair(left=_lm(0.45, 0.55), right=_lm(0.55, 0.55)),
        knee=LandmarkPair(left=_lm(0.45, 0.70), right=_lm(0.55, 0.70)),
        ankle=LandmarkPair(left=_lm(0.45, 0.85), right=_lm(0.55, 0.85)),
        heel=LandmarkPair(left=_lm(0.40, 0.90), right=_lm(0.60, 0.90)),
        foot_index=LandmarkPair(left=_lm(0.50, 0.92), right=_lm(0.70, 0.92)),
        nose=nose,
        landmarks_full=landmarks_full,
    )


def _make_black_frame(h: int = 240, w: int = 320) -> np.ndarray:
    """numpy black BGR frame (H, W, 3) — uint8 0."""
    return np.zeros((h, w, 3), dtype=np.uint8)


def _write_synthetic_video(
    path: Path,
    n_frames: int,
    *,
    h: int = 240,
    w: int = 320,
    fps: float = 30.0,
) -> None:
    """합성 black frame mp4 박기."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter 박기 실패 (테스트 합성 영상): {path}")
    try:
        for _ in range(n_frames):
            writer.write(_make_black_frame(h, w))
    finally:
        writer.release()


# ============================================================
# A. POSE_CONNECTIONS 길이
# ============================================================


def test_pose_connections_length() -> None:
    """demo2 정합 35 tuple."""
    assert len(POSE_CONNECTIONS) == 35


# ============================================================
# B. _draw_hud_bgr (D3 좌상단)
# ============================================================


def test_draw_hud_bgr_changes_top_left_pixels() -> None:
    """좌상단 영역 픽셀 변경 박힘 (cyan BGR (0, 255, 255))."""
    frame = _make_black_frame()
    _draw_hud_bgr(frame, ["test HUD line"])

    # 좌상단 영역 (0~50, 0~200) — 변경 박힘
    top_left = frame[:50, :200]
    assert top_left.sum() > 0

    # 우하단 영역 (150~, 250~) — 변경 박지 X
    bottom_right = frame[150:, 250:]
    assert bottom_right.sum() == 0


# ============================================================
# C. _draw_pose_landmarks_bgr — Hybrid 33점 / 12점 / NaN skip (D1)
# ============================================================


def test_draw_pose_landmarks_bgr_hybrid_33() -> None:
    """landmarks_full 박힌 (33, 4) → 33점 + connection draw 박힘."""
    frame = _make_black_frame()
    lm33 = np.full((33, 4), np.nan, dtype=np.float64)
    # 33점 모두 박힘 — 영상 영역 안 (0.2~0.8) 박힘
    for i in range(33):
        lm33[i, 0] = 0.3 + (i % 5) * 0.08
        lm33[i, 1] = 0.3 + (i // 5) * 0.08
        lm33[i, 2] = 0.0
        lm33[i, 3] = 0.9
    _draw_pose_landmarks_bgr(frame, lm33)

    # frame 박힌 영역 0 아닌 픽셀 박힘 (landmark + connection)
    assert frame.sum() > 0


def test_draw_pose_landmarks_bgr_hybrid_12_sparse() -> None:
    """landmarks_full None 박힘 → 12점 sparse → 6 pair 위치만 draw 박힘 (green).

    PoseLandmarks → _pl_to_array33 → (33, 4) sparse (12점만 박힘, 나머지 NaN) →
    _draw_pose_landmarks_bgr 박힘 → 6 pair 박힌 픽셀만 green.
    """
    frame = _make_black_frame()
    pl = _make_default_pl()  # landmarks_full=None
    lm33 = _pl_to_array33(pl)
    _draw_pose_landmarks_bgr(frame, lm33)

    h, w = frame.shape[:2]
    # heel.left 박힌 위치 (0.40, 0.90) 픽셀 green
    cy = int(round(0.90 * h))
    cx = int(round(0.40 * w))
    assert frame[cy, cx, 1] == 255  # G channel
    assert frame[cy, cx, 0] == 0  # B
    assert frame[cy, cx, 2] == 0  # R


def test_draw_pose_landmarks_bgr_nan_skip() -> None:
    """전체 NaN landmark → draw 박지 X (frame unchanged, isfinite 가드)."""
    frame = _make_black_frame()
    before = frame.copy()
    lm33 = np.full((33, 4), np.nan, dtype=np.float64)
    _draw_pose_landmarks_bgr(frame, lm33)
    assert np.array_equal(frame, before)


# ============================================================
# D. _draw_ic_marker (D2 γ heel·foot_index 강조)
# ============================================================


def test_draw_ic_marker_red_pixel() -> None:
    """IC frame heel + foot_index 양발 4개 픽셀 빨강 BGR (0, 0, 255) 박힘.

    catch #3 α — 픽셀 색상만 검증, radius 10 직접 검증 박지 X (코드 review).
    """
    frame = _make_black_frame()
    pl = _make_default_pl()
    _draw_ic_marker(frame, pl)
    h, w = frame.shape[:2]

    targets = [pl.heel.left, pl.heel.right, pl.foot_index.left, pl.foot_index.right]
    for lm in targets:
        cx = int(round(lm.x * w))
        cy = int(round(lm.y * h))
        # 중심 픽셀 빨강 (0, 0, 255)
        assert frame[cy, cx, 0] == 0  # B
        assert frame[cy, cx, 1] == 0  # G
        assert frame[cy, cx, 2] == 255  # R


def test_draw_ic_marker_non_ic_frame_green_pixel() -> None:
    """non-IC frame — _draw_pose_landmarks_bgr만 박힘. heel·foot_index 픽셀 green.

    catch #2 α — _draw_ic_marker 호출 박지 X, _draw_pose_landmarks_bgr만 박힘.
    heel·foot_index 픽셀 green BGR (0, 255, 0) 박힘 (radius 3, 기본 landmark 색상).
    """
    frame = _make_black_frame()
    pl = _make_default_pl()
    lm33 = _pl_to_array33(pl)
    _draw_pose_landmarks_bgr(frame, lm33)
    h, w = frame.shape[:2]

    targets = [pl.heel.left, pl.heel.right, pl.foot_index.left, pl.foot_index.right]
    for lm in targets:
        cx = int(round(lm.x * w))
        cy = int(round(lm.y * h))
        # 중심 픽셀 green (0, 255, 0) 박힘 — IC 빨강 박지 X
        assert frame[cy, cx, 0] == 0  # B
        assert frame[cy, cx, 1] == 255  # G
        assert frame[cy, cx, 2] == 0  # R


# ============================================================
# E. write_overlay_video (공개 API)
# ============================================================


def test_write_overlay_video_synthetic(tmp_path: Path) -> None:
    """합성 영상 (5 frame black) + 합성 landmark → mp4 출력 박힘 + frame_count 정합."""
    n_frames = 5
    h, w = 240, 320
    video_path = tmp_path / "input.mp4"
    _write_synthetic_video(video_path, n_frames, h=h, w=w, fps=30.0)

    pl = _make_default_pl()
    landmarks_series: list[PoseLandmarks | None] = [pl] * n_frames
    ic_frame_indices = [2]
    video_meta = VideoMeta(
        width=w, height=h, fps=30.0, frame_count=n_frames, rotation_degrees=0
    )

    output_path = tmp_path / "output.mp4"
    write_overlay_video(
        video_path,
        output_path,
        landmarks_series,
        ic_frame_indices,
        video_meta,
        hud_lines=["test hud"],
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0

    # 출력 영상 frame_count 정합
    cap = cv2.VideoCapture(str(output_path))
    actual_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert actual_frame_count == n_frames


def test_write_overlay_video_landmarks_length_mismatch(tmp_path: Path) -> None:
    """landmarks_series 길이 ≠ video_meta.frame_count → ValueError raise.

    catch #1 α — overlay.py 박힌 ValueError 정합.
    """
    video_path = tmp_path / "input.mp4"
    _write_synthetic_video(video_path, 5, fps=30.0)

    pl = _make_default_pl()
    landmarks_series: list[PoseLandmarks | None] = [pl] * 3  # 5 박지 X, 3 박힘
    video_meta = VideoMeta(
        width=320, height=240, fps=30.0, frame_count=5, rotation_degrees=0
    )

    with pytest.raises(ValueError, match="불일치"):
        write_overlay_video(
            video_path,
            tmp_path / "output.mp4",
            landmarks_series,
            [],
            video_meta,
        )


def test_write_overlay_video_invalid_output_dir(tmp_path: Path) -> None:
    """output_path.parent 미존재 → 자동 mkdir (catch #3)."""
    n_frames = 3
    video_path = tmp_path / "input.mp4"
    _write_synthetic_video(video_path, n_frames, fps=30.0)

    pl = _make_default_pl()
    video_meta = VideoMeta(
        width=320, height=240, fps=30.0, frame_count=n_frames, rotation_degrees=0
    )

    # 미존재 디렉토리 박힘
    output_path = tmp_path / "non_existent_dir" / "nested" / "output.mp4"
    assert not output_path.parent.exists()

    write_overlay_video(
        video_path,
        output_path,
        [pl] * n_frames,
        [],
        video_meta,
    )

    assert output_path.parent.exists()
    assert output_path.is_file()


def test_write_overlay_video_fps_zero_fallback(tmp_path: Path) -> None:
    """video_meta.fps == 0 → 30.0 fallback (catch #4) → VideoWriter 정상 박힘."""
    n_frames = 3
    video_path = tmp_path / "input.mp4"
    _write_synthetic_video(video_path, n_frames, fps=30.0)

    pl = _make_default_pl()
    # fps=0.0 박힘 (메타 박지 X 박힌 영상 가정)
    video_meta = VideoMeta(
        width=320, height=240, fps=0.0, frame_count=n_frames, rotation_degrees=0
    )

    output_path = tmp_path / "output.mp4"
    write_overlay_video(
        video_path,
        output_path,
        [pl] * n_frames,
        [],
        video_meta,
    )

    # fps=0 박혀도 정상 박힘 (30.0 fallback)
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
