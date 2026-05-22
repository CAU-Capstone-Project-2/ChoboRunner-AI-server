"""server/overlay/ 오버레이 API 단위 테스트 (영상 오버레이 설계 §4.2).

S3·MediaPipe 등 외부 의존은 모두 fake로 대체 — 오케스트레이션·계약·에러
매핑만 검증한다 (CLAUDE.md §9 — 모든 PR에 테스트 동반). 코어 합성 모듈
``choborunner_ai.overlay`` 테스트는 ``test_overlay.py`` 별도.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from choborunner_ai.config import AppConfig
from choborunner_ai.video_preprocessor import VideoMeta
from server.overlay import service as overlay_service
from server.overlay.main import create_overlay_app
from server.overlay.s3_client import S3TransferError
from server.overlay.schemas import OverlayRequest, OverlayResponse
from server.overlay.service import (
    OverlayProcessingError,
    derive_overlay_key,
    process_overlay,
)


# ============================================================
# derive_overlay_key — 오버레이 결과 key 유도
# ============================================================


@pytest.mark.parametrize(
    ("prefix", "source", "expected"),
    [
        ("overlay/", "run_42.mp4", "overlay/run_42.mp4"),
        ("overlay/", "videos/run.mov", "overlay/run.mp4"),  # 경로·확장자 정규화
        ("overlay/", "run", "overlay/run.mp4"),  # 확장자 없는 key
        ("ov_", "clip.MP4", "ov_clip.mp4"),  # 다른 prefix
        ("overlay/", "", "overlay/overlay.mp4"),  # 빈 stem fallback
    ],
)
def test_derive_overlay_key(prefix: str, source: str, expected: str) -> None:
    assert derive_overlay_key(prefix, source) == expected


# ============================================================
# 요청·응답 schema
# ============================================================


def test_overlay_request_schema() -> None:
    req = OverlayRequest.model_validate({"key": "run_1.mp4"})
    assert req.key == "run_1.mp4"


def test_overlay_request_rejects_missing_key() -> None:
    with pytest.raises(ValueError):
        OverlayRequest.model_validate({})


def test_overlay_response_keeps_design_field_name() -> None:
    # 설계 §4.2 — 필드명은 (의미상 key이지만) overlay_s3_url 보존
    resp = OverlayResponse(overlay_s3_url="overlay/run_1.mp4")
    assert resp.model_dump() == {"overlay_s3_url": "overlay/run_1.mp4"}


# ============================================================
# process_overlay — 오케스트레이션 (fake S3 + fake Pipeline)
# ============================================================


class _FakeIC:
    def __init__(self, frame_index: int) -> None:
        self.frame_index = frame_index


class _FakeResult:
    def __init__(self) -> None:
        # frame_count(5)와 실제 누적 frame(4) 불일치 — service가 정정해야 함
        self.video_meta = VideoMeta(width=720, height=1280, fps=30.0, frame_count=5)
        self.landmarks_series = [None, None, None, None]
        self.ic_results = [_FakeIC(1), _FakeIC(3)]


class _FakePipeline:
    """``with Pipeline(cfg) as p:`` 패턴을 흉내내는 fake."""

    def __init__(self, cfg: object) -> None:
        self.cfg = cfg

    def __enter__(self) -> "_FakePipeline":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def run_on_video_file(self, video_path: Path, side: str) -> _FakeResult:
        assert video_path.exists()  # download가 src 파일을 만들었어야 함
        return _FakeResult()


class _FakeS3Client:
    """download는 더미 파일 생성, upload는 호출 인자·내용 기록."""

    def __init__(self) -> None:
        self.uploaded: tuple[Path, str] | None = None
        self.uploaded_content: bytes | None = None

    def download(self, key: str, dest: Path) -> None:
        dest.write_bytes(b"fake-video")

    def upload(self, src: Path, key: str, content_type: str = "video/mp4") -> None:
        assert src.exists()
        self.uploaded = (src, key)
        # 정리 전 내용을 기록 — 업로드된 게 H.264 결과물인지 검증용.
        self.uploaded_content = src.read_bytes()


@pytest.fixture
def patched_pipeline(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Pipeline·write_overlay_video·transcode_to_h264를 fake로 교체.

    ffmpeg 실제 호출 없이 오케스트레이션만 검증한다. 반환 list[0]은
    write_overlay_video가 만든 mp4v 중간물 경로 (정리 검증용).
    """
    written: list[Path] = []

    def _fake_write(src: Path, raw: Path, series: object, ics: object,
                    meta: VideoMeta, **_: object) -> None:
        # write_overlay_video 계약: frame_count == len(series)
        assert meta.frame_count == len(series)
        raw.write_bytes(b"fake-overlay-mp4v")
        written.append(raw)

    def _fake_transcode(src: Path, dst: Path, timeout_sec: float) -> None:
        # 재인코딩 입력(mp4v 중간물)이 존재해야 한다.
        assert src.exists()
        assert timeout_sec > 0
        dst.write_bytes(b"fake-overlay-h264")

    monkeypatch.setattr(overlay_service, "Pipeline", _FakePipeline)
    monkeypatch.setattr(overlay_service, "write_overlay_video", _fake_write)
    monkeypatch.setattr(overlay_service, "transcode_to_h264", _fake_transcode)
    return written


def test_process_overlay_happy_path(patched_pipeline: list[Path]) -> None:
    cfg = AppConfig()
    s3 = _FakeS3Client()
    overlay_key = process_overlay(cfg, s3, "run_42.mp4")

    assert overlay_key == "overlay/run_42.mp4"
    assert s3.uploaded is not None
    assert s3.uploaded[1] == "overlay/run_42.mp4"
    # mp4v 중간물이 아니라 H.264 재인코딩 결과물이 업로드돼야 한다.
    assert s3.uploaded_content == b"fake-overlay-h264"
    # 임시 작업 디렉토리(mp4v 중간물 포함)는 finally에서 정리됨
    assert not patched_pipeline[0].exists()


def test_process_overlay_wraps_pipeline_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BoomPipeline(_FakePipeline):
        def run_on_video_file(self, video_path: Path, side: str) -> _FakeResult:
            raise RuntimeError("mediapipe 폭발")

    monkeypatch.setattr(overlay_service, "Pipeline", _BoomPipeline)
    with pytest.raises(OverlayProcessingError):
        process_overlay(AppConfig(), _FakeS3Client(), "run_1.mp4")


def test_process_overlay_propagates_s3_error() -> None:
    class _BadS3(_FakeS3Client):
        def download(self, key: str, dest: Path) -> None:
            raise S3TransferError("S3 다운로드 실패")

    with pytest.raises(S3TransferError):
        process_overlay(AppConfig(), _BadS3(), "run_1.mp4")


# ============================================================
# 라우트 — POST /analyze/overlay 계약·에러 매핑
# ============================================================


def test_route_success(monkeypatch: pytest.MonkeyPatch) -> None:
    import server.overlay.routes as routes_mod

    monkeypatch.setattr(
        routes_mod, "process_overlay", lambda cfg, s3, key: "overlay/run_1.mp4"
    )
    with TestClient(create_overlay_app()) as client:
        resp = client.post("/analyze/overlay", json={"key": "run_1.mp4"})
    assert resp.status_code == 200
    assert resp.json() == {"overlay_s3_url": "overlay/run_1.mp4"}


def test_route_rejects_blank_key() -> None:
    with TestClient(create_overlay_app()) as client:
        resp = client.post("/analyze/overlay", json={"key": "   "})
    assert resp.status_code == 400


def test_route_rejects_missing_key() -> None:
    with TestClient(create_overlay_app()) as client:
        resp = client.post("/analyze/overlay", json={})
    assert resp.status_code == 422  # Pydantic 검증 실패


def test_route_maps_failure_to_500(monkeypatch: pytest.MonkeyPatch) -> None:
    import server.overlay.routes as routes_mod

    def _boom(cfg: object, s3: object, key: str) -> str:
        raise S3TransferError("S3 업로드 실패")

    monkeypatch.setattr(routes_mod, "process_overlay", _boom)
    with TestClient(create_overlay_app()) as client:
        resp = client.post("/analyze/overlay", json={"key": "run_1.mp4"})
    assert resp.status_code == 500


def test_route_healthz() -> None:
    with TestClient(create_overlay_app()) as client:
        resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ============================================================
# transcode_to_h264 — 실제 ffmpeg(imageio-ffmpeg) 재인코딩
# ============================================================


def test_transcode_produces_h264_mp4(tmp_path: Path) -> None:
    """mp4v 영상을 실제 ffmpeg로 H.264 재인코딩 — 출력이 생성·비어있지 않음."""
    import cv2
    import numpy as np

    from server.overlay.transcode import transcode_to_h264

    # overlay.py와 동일하게 mp4v로 작은 영상 생성 (10 frame, 64x48)
    src = tmp_path / "src.mp4"
    writer = cv2.VideoWriter(
        str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48)
    )
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    dst = tmp_path / "out.mp4"
    transcode_to_h264(src, dst, timeout_sec=60.0)
    assert dst.exists()
    assert dst.stat().st_size > 0


def test_transcode_rejects_invalid_input(tmp_path: Path) -> None:
    """영상이 아닌 파일 → ffmpeg 비정상 종료 → TranscodeError."""
    from server.overlay.transcode import TranscodeError, transcode_to_h264

    bogus = tmp_path / "bogus.mp4"
    bogus.write_bytes(b"not a video file")
    with pytest.raises(TranscodeError):
        transcode_to_h264(bogus, tmp_path / "out.mp4", timeout_sec=60.0)


def test_transcode_times_out(tmp_path: Path) -> None:
    """timeout_sec 초과 시 ffmpeg를 kill하고 TranscodeError — 무한 대기 방지."""
    import cv2
    import numpy as np

    from server.overlay.transcode import TranscodeError, transcode_to_h264

    src = tmp_path / "src.mp4"
    writer = cv2.VideoWriter(
        str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48)
    )
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    # 1ms — ffmpeg 프로세스 기동조차 끝나기 전이라 TimeoutExpired 확정.
    with pytest.raises(TranscodeError, match="시간 초과"):
        transcode_to_h264(src, tmp_path / "out.mp4", timeout_sec=0.001)
