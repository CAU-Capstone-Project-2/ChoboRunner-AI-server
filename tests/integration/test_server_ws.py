# -*- coding: utf-8 -*-
"""Phase WS-B-2 integration test — WS /ws/inference end-to-end (docs/2-4-2 §3/§7).

Stage C 정정: 모든 흐름이 session_start text frame 으로 시작한다 (docs/2-4-2 §3).
기존 케이스 4건에 session_start 송신 추가 + Stage C 신규 케이스 3건 추가.

FastAPI TestClient로 WebSocket 연결을 맺어 docs/2-4-2 §3 메시지 흐름을 검증한다.
server/ WebSocket 레이어 전 구간(route → StreamSession → StreamPipeline)의
실질 통합 테스트 — 하위 레이어를 별도 중복 검증하지 않는다.

⚠️ StreamSession이 PoseExtractor를 생성하므로 model 파일(.task)이 필요하다.
"""
from __future__ import annotations

import struct

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from choborunner_ai.config import AppConfig

pytestmark = pytest.mark.skipif(
    not AppConfig().mediapipe_pose.model_path.is_file(),
    reason="pose model(.task) 부재",
)

_WS_PATH = "/ws/inference"
_SESSION_START_LEFT_LR = (
    '{"type": "session_start", "analysis_side": "left", "direction": "left_to_right"}'
)
_SESSION_START_RIGHT_RL = (
    '{"type": "session_start", "analysis_side": "right", "direction": "right_to_left"}'
)


def _binary_frame(ts_ms: int, jpeg: bytes) -> bytes:
    """docs/2-4-2 §4 wire format — [8B BE int64 ts_ms][JPEG]."""
    return struct.pack(">q", ts_ms) + jpeg


def _jpeg() -> bytes:
    """단색 BGR frame의 유효 JPEG (blank → pose 미검출)."""
    ok, buf = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _make_app():
    from server.main import create_app

    return create_app()


# ============================================================
# 기존 케이스 4건 (Stage C: session_start 송신 추가)
# ============================================================


def test_ws_frames_then_stop():
    """session_start → binary frame 연속 → frame_inference → stop → analysis_result."""
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text(_SESSION_START_LEFT_LR)
            indices = []
            for i in range(3):
                ws.send_bytes(_binary_frame(1000 + i * 33, _jpeg()))
                fi = ws.receive_json()
                assert fi["type"] == "frame_inference"
                indices.append(fi["frame_index"])
            assert indices == [0, 1, 2]

            ws.send_text('{"type": "stop"}')
            result = ws.receive_json()
    assert result["type"] == "analysis_result"
    assert result["status"] == "failed"  # blank frame만 → pose 0


def test_ws_error_paths():
    """session_start 후 잘못된 binary frame → error 메시지. 세션은 유지 (docs/2-4-2 §6)."""
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text(_SESSION_START_LEFT_LR)
            # 8B 헤더 미만
            ws.send_bytes(b"\x00\x01\x02")
            e1 = ws.receive_json()
            assert e1["type"] == "error"
            assert e1["error_code"] == "malformed_binary_frame"
            # 헤더 + 비-JPEG payload
            ws.send_bytes(_binary_frame(1000, b"not a jpeg"))
            e2 = ws.receive_json()
            assert e2["type"] == "error"
            assert e2["error_code"] == "failed_to_decode_binary_image"
            # error 후에도 stop으로 정상 종료
            ws.send_text('{"type": "stop"}')
            assert ws.receive_json()["type"] == "analysis_result"


def test_ws_no_frame_timeout(monkeypatch):
    """session_start 후 frame 없이 무수신 타임아웃 → analysis_result (docs/2-4-2 §7-6 c)."""
    monkeypatch.setenv("CHOBO_WEBSOCKET__NO_FRAME_TIMEOUT_SEC", "1.0")
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text(_SESSION_START_LEFT_LR)
            result = ws.receive_json()
    assert result["type"] == "analysis_result"
    assert result["status"] == "failed"


def test_ws_progress_at_interval(monkeypatch):
    """session_start 후 progress_interval_frames 도달 시 analysis_progress 송신."""
    monkeypatch.setenv("CHOBO_WEBSOCKET__PROGRESS_INTERVAL_FRAMES", "2")
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text(_SESSION_START_LEFT_LR)
            ws.send_bytes(_binary_frame(1000, _jpeg()))
            assert ws.receive_json()["type"] == "frame_inference"
            ws.send_bytes(_binary_frame(1033, _jpeg()))
            assert ws.receive_json()["type"] == "frame_inference"
            progress = ws.receive_json()
    assert progress["type"] == "analysis_progress"
    assert progress["stage"] == "warming_up"


# ============================================================
# Stage C 신규 케이스 — session_start 수신 정책 (strict)
# ============================================================


def test_ws_missing_session_metadata():
    """session_start 없이 binary frame 송신 → missing_session_metadata error."""
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_bytes(_binary_frame(1000, _jpeg()))
            err = ws.receive_json()
    assert err["type"] == "error"
    assert err["error_code"] == "missing_session_metadata"


def test_ws_malformed_session_metadata():
    """session_start schema 위반 text frame → malformed_session_metadata error."""
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text('{"type": "session_start", "analysis_side": "middle"}')
            err = ws.receive_json()
    assert err["type"] == "error"
    assert err["error_code"] == "malformed_session_metadata"


def test_ws_session_start_right_rl_full_flow():
    """session_start (right + r2l) 정상 흐름 — frame_inference + stop → analysis_result."""
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text(_SESSION_START_RIGHT_RL)
            ws.send_bytes(_binary_frame(1000, _jpeg()))
            fi = ws.receive_json()
            assert fi["type"] == "frame_inference"
            assert fi["frame_index"] == 0
            ws.send_text('{"type": "stop"}')
            result = ws.receive_json()
    assert result["type"] == "analysis_result"


def test_ws_duplicate_session_start_ignored():
    """session 시작 후 추가 session_start 도착 → 무시 (옵션 1: warning log only).

    이미 시작된 세션의 direction / analysis_side 는 변경되지 않는다. 두 번째
    session_start 송신 후에도 분석이 정상 진행되는지 검증 (frame_inference + stop).
    """
    with TestClient(_make_app()) as client:
        with client.websocket_connect(_WS_PATH) as ws:
            ws.send_text(_SESSION_START_LEFT_LR)
            ws.send_bytes(_binary_frame(1000, _jpeg()))
            assert ws.receive_json()["type"] == "frame_inference"
            # 중복 session_start — 무시되고 분석은 계속
            ws.send_text(_SESSION_START_RIGHT_RL)
            ws.send_bytes(_binary_frame(1033, _jpeg()))
            assert ws.receive_json()["type"] == "frame_inference"
            ws.send_text('{"type": "stop"}')
            result = ws.receive_json()
    assert result["type"] == "analysis_result"
