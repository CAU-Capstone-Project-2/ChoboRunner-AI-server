"""오버레이 분석 API 라우트 (영상 오버레이 설계 §4.2).

CLAUDE.md §3 / §6 정책: 본 모듈은 I/O·검증만 담당한다 — 합성 로직 0줄.
오케스트레이션은 ``server.overlay.service.process_overlay``.

엔드포인트:
    POST /analyze/overlay — 원본 영상 S3 key를 받아 오버레이 영상을 합성·
    업로드하고 그 key를 반환한다.

⚠️ 본 라우트는 sync ``def``로 선언한다. 오버레이 합성은 CPU·I/O가 모두
무거운 블로킹 작업이라, FastAPI가 sync 라우트를 스레드풀에서 실행하게 두어
이벤트 루프 점유를 막는다.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from server.overlay.s3_client import S3TransferError
from server.overlay.schemas import OverlayRequest, OverlayResponse
from server.overlay.service import OverlayProcessingError, process_overlay

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/analyze/overlay", response_model=OverlayResponse, tags=["overlay"])
def analyze_overlay(req: OverlayRequest, request: Request) -> OverlayResponse:
    """원본 영상 S3 key를 받아 오버레이 영상을 합성하고 그 key를 반환한다.

    설계 §4.2 Spring → AI 외부 호출 계약. 백엔드 ``OverlayAiClient``가 호출하며,
    비-2xx 응답·``overlay_s3_url`` 누락을 모두 오버레이 실패로 간주한다.

    Args:
        req: ``{"key": "<원본 영상 S3 key>"}``.
        request: FastAPI request — ``app.state``의 설정·S3 클라이언트 접근.

    Returns:
        ``{"overlay_s3_url": "<오버레이 영상 S3 key>"}``.

    Raises:
        HTTPException: 400 (빈 key) / 500 (S3·합성 실패).
    """
    key = req.key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="S3 key가 비어 있습니다.")

    cfg = request.app.state.cfg
    s3_client = request.app.state.s3_client
    try:
        overlay_key = process_overlay(cfg, s3_client, key)
    except (S3TransferError, OverlayProcessingError) as exc:
        logger.error("오버레이 실패 — key=%s: %s", key, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — 예기치 못한 오류도 500으로 응답
        logger.exception("오버레이 처리 중 예기치 못한 오류 — key=%s", key)
        raise HTTPException(
            status_code=500, detail="overlay processing failed"
        ) from exc

    return OverlayResponse(overlay_s3_url=overlay_key)
