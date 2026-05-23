"""오버레이 합성 오케스트레이션 (영상 오버레이 설계 §3 처리 흐름).

CLAUDE.md §6 정책: 본 모듈은 **조립만** 담당한다 — S3 I/O는
``OverlayS3Client``, pose·IC 검출은 ``choborunner_ai.pipeline.Pipeline``,
영상 합성은 ``choborunner_ai.overlay.write_overlay_video``가 책임진다.

처리 흐름 (설계 §3):
    S3 다운로드 → Pipeline 실행 (landmark·IC) → 오버레이 영상 합성
    → S3 업로드 → 오버레이 key 반환.

CPU·I/O가 모두 무거운 동기 작업이라, 본 함수는 FastAPI sync 라우트(스레드풀)
에서 호출된다 (``server.overlay.routes``).
"""
from __future__ import annotations

import dataclasses
import logging
import shutil
import tempfile
from pathlib import Path

from choborunner_ai.config import AppConfig
from choborunner_ai.overlay import write_overlay_video
from choborunner_ai.pipeline import Pipeline

from server.overlay.s3_client import OverlayS3Client
from server.overlay.transcode import TranscodeError, transcode_to_h264

logger = logging.getLogger(__name__)


class OverlayProcessingError(RuntimeError):
    """오버레이 합성 단계 실패 — 라우터가 HTTP 500으로 매핑한다."""


def derive_overlay_key(prefix: str, source_key: str) -> str:
    """원본 key로부터 오버레이 결과 S3 key를 유도한다.

    원본 key(= 원본 파일명, prefix 없음 — 설계 §6.3)를 덮어쓰지 않도록
    prefix를 붙이고 확장자를 ``.mp4``로 고정한다 (업로드 대상은 H.264 mp4).

    Args:
        prefix: 오버레이 key prefix (예: ``"overlay/"``).
        source_key: 원본 영상 S3 key.

    Returns:
        오버레이 결과 S3 key. 예: ``overlay/run_42.mp4``.
    """
    stem = Path(source_key).stem or "overlay"
    return f"{prefix}{stem}.mp4"


def process_overlay(
    cfg: AppConfig, s3_client: OverlayS3Client, key: str
) -> str:
    """원본 영상 S3 key를 받아 오버레이 영상을 합성·업로드하고 그 key를 반환한다.

    Args:
        cfg: 통합 설정. ``cfg.overlay`` (분석측·prefix), Pipeline용 하위 설정 사용.
        s3_client: S3 입출력 클라이언트.
        key: 원본 영상 S3 객체 key.

    Returns:
        오버레이 결과 영상의 S3 key (설계 §4.2 ``overlay_s3_url``).

    Raises:
        S3TransferError: S3 다운로드·업로드 실패.
        OverlayProcessingError: pose·IC 검출, 영상 합성, H.264 재인코딩 실패.
    """
    # 임시 작업 디렉토리는 요청마다 고유(mkdtemp)라 충돌은 없지만, 임시
    # 파일명에 원본 stem을 박아 디버깅 시 어느 원본 기반인지 식별되게 한다.
    # key의 경로·확장자는 떼어낸다 (Path(key).stem) — derive_overlay_key 정합.
    work_dir = Path(tempfile.mkdtemp(prefix="choborunner_overlay_"))
    stem = Path(key).stem or "overlay"
    src_path = work_dir / f"{stem}{Path(key).suffix or '.mp4'}"
    # raw_path: write_overlay_video의 mp4v 출력(중간물). out_path: 그것을
    # H.264로 재인코딩한 최종 업로드 대상 (mp4v는 브라우저·Android 미재생).
    raw_path = work_dir / f"{stem}_overlay_mp4v.mp4"
    out_path = work_dir / f"{stem}_overlay.mp4"
    try:
        # 1. S3 원본 다운로드 (S3TransferError 그대로 전파)
        s3_client.download(key, src_path)

        # 2. Pipeline 실행 — landmark series + IC frame 검출
        #    분석측은 요청 바디에 없어 cfg.overlay.analysis_side 고정 (설계 §2).
        try:
            with Pipeline(cfg) as pipeline:
                result = pipeline.run_on_video_file(
                    src_path, cfg.overlay.analysis_side
                )
        except Exception as exc:  # noqa: BLE001 — 단계 실패를 500으로 매핑
            raise OverlayProcessingError(
                f"pose·IC 검출 파이프라인 실패 (key={key}): {exc}"
            ) from exc

        # 3. 오버레이 영상 합성
        #    write_overlay_video는 len(landmarks_series) == frame_count를
        #    요구한다. CAP_PROP_FRAME_COUNT 메타는 디코딩 실수와 어긋날 수
        #    있어, 실제 누적 frame 수로 frame_count를 정정한 메타를 넘긴다.
        meta = result.video_meta
        actual_frames = len(result.landmarks_series)
        if actual_frames != meta.frame_count:
            logger.warning(
                "overlay: frame_count 메타(%d) ≠ 실제 누적 frame(%d) — 정정",
                meta.frame_count,
                actual_frames,
            )
            meta = dataclasses.replace(meta, frame_count=actual_frames)
        ic_indices = [r.frame_index for r in result.ic_results]
        try:
            write_overlay_video(
                src_path,
                raw_path,
                result.landmarks_series,
                ic_indices,
                meta,
            )
        except Exception as exc:  # noqa: BLE001 — 합성 실패를 500으로 매핑
            raise OverlayProcessingError(
                f"오버레이 영상 합성 실패 (key={key}): {exc}"
            ) from exc

        if not raw_path.exists():
            raise OverlayProcessingError(
                f"오버레이 출력 파일이 생성되지 않음 (key={key})"
            )

        # 3-b. 웹·모바일 스트리밍 호환 H.264 + faststart 재인코딩.
        #      overlay.py는 mp4v(MPEG-4 Part 2)로 출력하는데, 이는 브라우저
        #      HTML5 video·Android 네이티브 플레이어가 스트리밍 재생을
        #      지원하지 않는다 — 업로드 전 반드시 재인코딩한다.
        try:
            transcode_to_h264(
                raw_path, out_path, cfg.overlay.transcode_timeout_sec
            )
        except TranscodeError as exc:
            raise OverlayProcessingError(
                f"H.264 재인코딩 실패 (key={key}): {exc}"
            ) from exc

        # 4. 오버레이 결과 S3 업로드 (S3TransferError 그대로 전파)
        overlay_key = derive_overlay_key(cfg.overlay.output_key_prefix, key)
        s3_client.upload(out_path, overlay_key)
        logger.info("오버레이 합성 완료 — %s → %s", key, overlay_key)
        return overlay_key
    finally:
        # 임시 작업 디렉토리 정리 (성공·실패 무관)
        shutil.rmtree(work_dir, ignore_errors=True)
