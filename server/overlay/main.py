"""ChoboRunner 오버레이 API — FastAPI 진입점 (영상 오버레이 설계).

WebSocket 실시간 추론 서버(``server.main``)와 분리된 독립 앱이다. 별도
EC2에서 동일 8000 포트로 배포한다 (작업자 결정 2026-05-22).

실행:
    uvicorn server.overlay.main:app --host 0.0.0.0 --port 8000

⚠️ 의료 면책: 본 서버가 합성하는 오버레이 영상은 참고용이며 의료 진단이
아니다 (CLAUDE.md §1).
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from choborunner_ai.config import AppConfig
from server.overlay.routes import router as overlay_router
from server.overlay.s3_client import OverlayS3Client
from server.routes import health

logger = logging.getLogger(__name__)


def create_overlay_app() -> FastAPI:
    """오버레이 API FastAPI app 팩토리.

    lifespan에서 ``AppConfig``와 ``OverlayS3Client``를 1회 로드해
    ``app.state``에 보관하고 요청마다 공유한다 (요청마다 재생성 금지).
    healthcheck(``GET /healthz``)는 추론 서버와 동일 라우터를 재사용한다
    (docs/docker-container §6 — 별도 EC2도 동일 liveness probe 필요).

    Returns:
        구성 완료된 FastAPI app.
    """
    cfg = AppConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """앱 생명주기 — 설정·S3 클라이언트를 app.state에 보관."""
        app.state.cfg = cfg
        app.state.s3_client = OverlayS3Client(cfg.s3)
        logger.info(
            "ChoboRunner Overlay API 시작 — S3 bucket=%s, region=%s, "
            "analysis_side=%s",
            cfg.s3.bucket or "(미설정)",
            cfg.s3.region,
            cfg.overlay.analysis_side,
        )
        yield
        logger.info("ChoboRunner Overlay API 종료")

    app = FastAPI(
        title="ChoboRunner Overlay API",
        description=(
            "러닝 자세 오버레이 영상 합성 — 참고용 (의료 진단 아님). "
            "WebSocket 추론 서버와 분리 배포되는 독립 모듈."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(overlay_router)
    return app


app = create_overlay_app()
