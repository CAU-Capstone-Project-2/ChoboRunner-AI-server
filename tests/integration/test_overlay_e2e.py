"""overlay.py integration 테스트 — jaemin.mp4 + 합성 landmark.

1 case — jaemin.mp4 실제 영상 + 합성 landmark_series → mp4 출력 박힘 +
frame_count 정합 + 파일 크기 > 0.

jaemin.mp4 미존재 (CI 영역) → conftest ``jaemin_video_path`` fixture에서
자동 skip (pytest.skip).
"""
from __future__ import annotations

from pathlib import Path

import cv2

from choborunner_ai.overlay import write_overlay_video
from choborunner_ai.pose_extractor import Landmark, LandmarkPair, PoseLandmarks
from choborunner_ai.video_preprocessor import get_video_meta


def _lm(x: float, y: float, vis: float = 0.9) -> Landmark:
    return Landmark(x=x, y=y, visibility=vis)


def _make_default_pl() -> PoseLandmarks:
    """6 LandmarkPair 기본 박힌 PoseLandmarks 합성 (정적, 실제 영상 영역 안)."""
    return PoseLandmarks(
        shoulder=LandmarkPair(left=_lm(0.45, 0.30), right=_lm(0.55, 0.30)),
        hip=LandmarkPair(left=_lm(0.45, 0.55), right=_lm(0.55, 0.55)),
        knee=LandmarkPair(left=_lm(0.45, 0.70), right=_lm(0.55, 0.70)),
        ankle=LandmarkPair(left=_lm(0.45, 0.85), right=_lm(0.55, 0.85)),
        heel=LandmarkPair(left=_lm(0.40, 0.90), right=_lm(0.60, 0.90)),
        foot_index=LandmarkPair(left=_lm(0.50, 0.92), right=_lm(0.70, 0.92)),
    )


def test_overlay_e2e_jaemin(jaemin_video_path: Path, tmp_path: Path) -> None:
    """jaemin.mp4 + 합성 landmark_series → overlay mp4 출력 + frame_count 정합.

    conftest fixture ``jaemin_video_path`` 박힘 — 영상 미존재 시 자동 skip.
    """
    video_meta = get_video_meta(jaemin_video_path)
    assert video_meta.frame_count > 0

    # 합성 landmark_series — frame_count 정합 박힘 (정적 landmark)
    pl = _make_default_pl()
    landmarks_series: list[PoseLandmarks | None] = [pl] * video_meta.frame_count

    # IC frame indices — 30 frame 간격 박힘 (정합한 stride 가정)
    ic_frame_indices = list(range(10, video_meta.frame_count, 30))

    output_path = tmp_path / "overlay_jaemin.mp4"
    write_overlay_video(
        jaemin_video_path,
        output_path,
        landmarks_series,
        ic_frame_indices,
        video_meta,
        hud_lines=["jaemin.mp4 overlay e2e test"],
    )

    # 출력 박힘 catch
    assert output_path.is_file()
    assert output_path.stat().st_size > 0

    # frame_count 정합 catch — cv2.VideoWriter 메타 박힌 영역 ±2 허용
    # (실제 decode frame 박힌 영역 ≠ frame_count 메타 박힌 영역 가능성 — overlay.py
    # catch #5 박힌 영역 정합)
    cap = cv2.VideoCapture(str(output_path))
    actual_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert abs(actual_frame_count - video_meta.frame_count) <= 2
