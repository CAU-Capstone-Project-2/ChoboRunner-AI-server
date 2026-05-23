"""오버레이 API 요청·응답 Pydantic schema (영상 오버레이 설계 §4.2).

Backend(Spring) ↔ AI 간 wire 계약. 필드명은 설계문서 §4.2를 그대로 따른다 —
``overlay_s3_url``은 의미상 S3 key이지만 백엔드 ``OverlayAiResponse`` DTO와
정합을 맞추기 위해 설계문서의 이름을 보존한다.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class OverlayRequest(BaseModel):
    """Spring → AI 오버레이 요청 바디 (영상 오버레이 설계 §4.2).

    wire: ``{"key": "<원본 영상 S3 key>"}``.
    """

    key: str = Field(
        ...,
        description="원본 영상 S3 객체 key. AI 서버가 이 key로 S3에서 영상을 "
        "다운로드한다.",
    )


class OverlayResponse(BaseModel):
    """AI → Spring 오버레이 응답 바디 (영상 오버레이 설계 §4.2).

    wire: ``{"overlay_s3_url": "<오버레이 영상 S3 key>"}``.

    ⚠️ ``overlay_s3_url``은 full URL이 아니라 **순수 S3 key**다 (설계 §4.2).
    백엔드가 그대로 ``RunSession.videoS3Key``에 저장한다.
    """

    overlay_s3_url: str = Field(
        ...,
        description="오버레이 영상 S3 key (순수 key, full URL 아님).",
    )
