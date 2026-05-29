# -*- coding: utf-8 -*-
"""MediaPipe Pose 모델 검증 smoke — docs/docker-container §4.

배포 이미지에 들어갈 .task 모델 가중치가 "검증된 모델 = 배포된 모델" 보장을 만족하는지
CI test 단계에서 명시적으로 확인한다. Dockerfile builder 스테이지가 동일한 SHA 검증을
수행하지만, build-push 잡 이전(test 잡)에서 한 번 더 막아 회귀 비용을 줄인다.

검증 두 축:
  1. SHA256 일치 — 검증된 가중치와 동일한 파일인지 확인 (Tae-young 2026-05-28 검증분)
  2. MediaPipe load — PoseLandmarker 객체가 실제로 초기화되는지 확인

환경변수:
  POSE_LITE_SHA256 — CI test 잡이 주입. 미설정 시 SHA 케이스는 skip (로컬 개발 환경).
  POSE_FULL_MODEL_PATH / POSE_FULL_SHA256 — Overlay 컨테이너용 full 모델 검증.
                                            CI test 잡이 함께 받아두고 path/SHA를 주입한다.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from choborunner_ai.config import AppConfig


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- LITE (WS 추론 서버 기본 모델) ----------

_LITE_PATH = AppConfig().mediapipe_pose.model_path


@pytest.mark.skipif(not _LITE_PATH.is_file(), reason=f"lite 모델 부재: {_LITE_PATH}")
def test_lite_model_sha256_matches_verified():
    """LITE 모델 SHA가 CI에 주입된 기대값과 일치하는지 확인."""
    expected = os.environ.get("POSE_LITE_SHA256")
    if not expected:
        pytest.skip("POSE_LITE_SHA256 미설정 — 로컬 개발 환경으로 간주")
    actual = _sha256_of(_LITE_PATH)
    assert actual == expected, (
        f"LITE 모델 SHA 불일치: actual={actual}, expected={expected}. "
        f"검증되지 않은 가중치가 배포될 위험 — Dockerfile ARG 및 CI 환경변수 갱신 필요."
    )


@pytest.mark.skipif(not _LITE_PATH.is_file(), reason=f"lite 모델 부재: {_LITE_PATH}")
def test_lite_model_loads_in_mediapipe():
    """MediaPipe PoseLandmarker가 LITE 모델을 실제로 로드 가능한지 확인."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        RunningMode,
    )

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_LITE_PATH)),
        running_mode=RunningMode.VIDEO,
    )
    landmarker = PoseLandmarker.create_from_options(options)
    try:
        assert landmarker is not None
    finally:
        landmarker.close()


# ---------- FULL (Overlay 컨테이너 모델) ----------

_FULL_PATH_ENV = os.environ.get("POSE_FULL_MODEL_PATH")
_FULL_PATH = Path(_FULL_PATH_ENV) if _FULL_PATH_ENV else None


@pytest.mark.skipif(
    _FULL_PATH is None or not _FULL_PATH.is_file(),
    reason="POSE_FULL_MODEL_PATH 미설정 또는 파일 부재 — full 모델 검증 skip",
)
def test_full_model_sha256_matches_verified():
    """FULL 모델 SHA가 검증된 가중치(2026-05-28 Stage J)와 일치하는지 확인."""
    expected = os.environ.get("POSE_FULL_SHA256")
    if not expected:
        pytest.skip("POSE_FULL_SHA256 미설정")
    assert _FULL_PATH is not None  # mypy 가드
    actual = _sha256_of(_FULL_PATH)
    assert actual == expected, (
        f"FULL 모델 SHA 불일치: actual={actual}, expected={expected}. "
        f"검증된 모델과 다른 가중치 — Overlay 배포 차단 필요."
    )


@pytest.mark.skipif(
    _FULL_PATH is None or not _FULL_PATH.is_file(),
    reason="POSE_FULL_MODEL_PATH 미설정 또는 파일 부재 — full 모델 검증 skip",
)
def test_full_model_loads_in_mediapipe():
    """MediaPipe PoseLandmarker가 FULL 모델을 실제로 로드 가능한지 확인."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        RunningMode,
    )

    assert _FULL_PATH is not None  # mypy 가드
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_FULL_PATH)),
        running_mode=RunningMode.VIDEO,
    )
    landmarker = PoseLandmarker.create_from_options(options)
    try:
        assert landmarker is not None
    finally:
        landmarker.close()
