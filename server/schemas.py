"""server 수신 제어 메시지 Pydantic schema (docs/2-4-2 §5-1).

CLAUDE.md §3 — server/는 FastAPI 얇은 레이어. 본 모듈은 WebSocket으로 수신하는
제어 메시지(text frame)의 검증 schema만 둔다.

송신 응답 4종(frame_inference / analysis_progress / analysis_result / error)은
``choborunner_ai.result_serializer``가 단일 정답이며, 본 모듈에서 재정의하지
않는다 (docs/2-4-2 §5 — 중복 정의 금지).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class StopMessage(BaseModel):
    """docs/2-4-2 §5-1 — 분석 종료 신호 text frame.

    wire: ``{"type": "stop"}``. 수신 시 AI 서버는 현재까지 누적분으로
    ``analysis_result``를 1회 조립·송신한 뒤 세션을 정리한다.
    """

    type: Literal["stop"]


class SessionStartMessage(BaseModel):
    """docs/2-4-2 §3 — 세션 시작 metadata text frame (Stage C 구현).

    wire: ``{"type": "session_start", "analysis_side": "...", "direction": "..."}``.
    첫 binary frame 송신 전에 1회 전송한다. AI 서버는 본 메시지의
    ``analysis_side`` + ``direction`` 으로 ``StreamSession`` 을 생성한다.

    수신 정책 (Stage C — strict):
    - 본 메시지 수신 이전 binary frame 도착 → ``missing_session_metadata`` error
    - text frame 이지만 schema 위반 → ``malformed_session_metadata`` error
    - 두 case 모두 세션 즉시 종료
    - 동일 세션 내 본 메시지 2회 이상 수신 → 이후 메시지는 무시 (warning log)

    SoT: docs/2-3-4 §3-4 (사용자 선택 2조합). docs/2-4-2 §3 명세는 백엔드(재민)
    단일 정답이며 본 schema 는 AI 서버 수신 입장의 구현이다.
    """

    type: Literal["session_start"]
    analysis_side: Literal["left", "right"]
    direction: Literal["left_to_right", "right_to_left"]
