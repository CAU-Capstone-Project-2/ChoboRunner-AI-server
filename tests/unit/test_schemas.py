"""server/schemas.py unit 테스트 — SessionStartMessage + StopMessage (Stage C).

SessionStartMessage (docs/2-4-2 §3, Stage C):
- 정상 case 2건 (left+l2r, right+r2l)
- ValidationError case 6건 (type 위반 / 누락 / 잘못된 enum 값)
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from server.schemas import SessionStartMessage, StopMessage


# ============================================================
# A. SessionStartMessage — 정상 case
# ============================================================


def test_session_start_left_lr():
    msg = SessionStartMessage.model_validate_json(
        '{"type": "session_start", "analysis_side": "left", "direction": "left_to_right"}'
    )
    assert msg.type == "session_start"
    assert msg.analysis_side == "left"
    assert msg.direction == "left_to_right"


def test_session_start_right_rl():
    msg = SessionStartMessage.model_validate_json(
        '{"type": "session_start", "analysis_side": "right", "direction": "right_to_left"}'
    )
    assert msg.type == "session_start"
    assert msg.analysis_side == "right"
    assert msg.direction == "right_to_left"


# ============================================================
# B. SessionStartMessage — ValidationError case
# ============================================================


def test_session_start_missing_type():
    with pytest.raises(ValidationError):
        SessionStartMessage.model_validate_json(
            '{"analysis_side": "left", "direction": "left_to_right"}'
        )


def test_session_start_missing_analysis_side():
    with pytest.raises(ValidationError):
        SessionStartMessage.model_validate_json(
            '{"type": "session_start", "direction": "left_to_right"}'
        )


def test_session_start_missing_direction():
    with pytest.raises(ValidationError):
        SessionStartMessage.model_validate_json(
            '{"type": "session_start", "analysis_side": "left"}'
        )


def test_session_start_wrong_type():
    with pytest.raises(ValidationError):
        SessionStartMessage.model_validate_json(
            '{"type": "stop", "analysis_side": "left", "direction": "left_to_right"}'
        )


def test_session_start_invalid_analysis_side():
    with pytest.raises(ValidationError):
        SessionStartMessage.model_validate_json(
            '{"type": "session_start", "analysis_side": "middle", "direction": "left_to_right"}'
        )


def test_session_start_invalid_direction():
    with pytest.raises(ValidationError):
        SessionStartMessage.model_validate_json(
            '{"type": "session_start", "analysis_side": "left", "direction": "bottom_to_top"}'
        )


# ============================================================
# C. StopMessage — 회귀 보호 (Stage C 변경 없음 확인)
# ============================================================


def test_stop_message_valid():
    msg = StopMessage.model_validate_json('{"type": "stop"}')
    assert msg.type == "stop"


def test_stop_message_wrong_type():
    with pytest.raises(ValidationError):
        StopMessage.model_validate_json('{"type": "session_start"}')
