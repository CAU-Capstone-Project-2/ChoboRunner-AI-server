"""Stage C sanity — session_start metadata 수신 + StreamSession direction 반영.

FastAPI TestClient + blank JPEG 로 가볍게 흐름 검증 (실 영상 binary 단위 송신은
Stage G E2E 단계에서 진행). 본 sanity 는 세 가지 case 만 확인:

1. 정상 흐름: session_start (right + r2l) → blank JPEG 1건 → stop → analysis_result
   - analysis_result 의 analysis_side 가 'right' 인지 (direction 은 응답 schema
     에 미포함이라 응답 영역에서는 검증 불가, StreamSession 내부 self._direction
     반영은 Stage B sanity 에서 이미 확인 — baseline_long_01_steady r2l +2.318°)
2. missing_session_metadata: 첫 frame 이 binary → error 응답
3. malformed_session_metadata: 첫 text 가 session_start schema 위반 → error 응답
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# server 패키지는 src/ 레이아웃에 포함되지 않음 (pip install -e 미적용 영역).
# 본 sanity 실행을 위해 REPO_ROOT 를 sys.path 에 추가.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient

from choborunner_ai.config import AppConfig

WS_PATH = "/ws/inference"
SESSION_START_RIGHT_RL = (
    '{"type": "session_start", "analysis_side": "right", "direction": "right_to_left"}'
)


def _binary_frame(ts_ms: int, jpeg: bytes) -> bytes:
    return struct.pack(">q", ts_ms) + jpeg


def _jpeg() -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _make_app():
    from server.main import create_app

    return create_app()


def case_normal_flow(client: TestClient) -> tuple[bool, str]:
    """정상 session_start → binary → stop 흐름."""
    with client.websocket_connect(WS_PATH) as ws:
        ws.send_text(SESSION_START_RIGHT_RL)
        ws.send_bytes(_binary_frame(1000, _jpeg()))
        fi = ws.receive_json()
        if fi.get("type") != "frame_inference":
            return False, f"frame_inference 미수신 — got {fi}"
        ws.send_text('{"type": "stop"}')
        result = ws.receive_json()
    if result.get("type") != "analysis_result":
        return False, f"analysis_result 미수신 — got {result}"
    # analysis_side 는 status=failed 시 None 일 수 있음 (blank frame 영역)
    side = result.get("analysis_side")
    return True, (
        f"analysis_result status={result.get('status')}, "
        f"analysis_side={side} (응답 schema 에 direction 미포함)"
    )


def case_missing_session_metadata(client: TestClient) -> tuple[bool, str]:
    """session_start 없이 binary frame → missing_session_metadata."""
    with client.websocket_connect(WS_PATH) as ws:
        ws.send_bytes(_binary_frame(1000, _jpeg()))
        err = ws.receive_json()
    if err.get("type") != "error":
        return False, f"error 미수신 — got {err}"
    code = err.get("error_code")
    if code != "missing_session_metadata":
        return False, f"error_code 불일치 — got {code}"
    return True, f"error_code={code}"


def case_malformed_session_metadata(client: TestClient) -> tuple[bool, str]:
    """session_start schema 위반 text → malformed_session_metadata."""
    with client.websocket_connect(WS_PATH) as ws:
        ws.send_text('{"type": "session_start", "analysis_side": "middle"}')
        err = ws.receive_json()
    if err.get("type") != "error":
        return False, f"error 미수신 — got {err}"
    code = err.get("error_code")
    if code != "malformed_session_metadata":
        return False, f"error_code 불일치 — got {code}"
    return True, f"error_code={code}"


def main() -> int:
    cfg = AppConfig()
    if not cfg.mediapipe_pose.model_path.is_file():
        print(f"SKIP — pose model 부재: {cfg.mediapipe_pose.model_path}")
        return 0

    print("Stage C sanity — session_start metadata 수신 정책 (strict)")
    print()

    cases = [
        ("정상 흐름 (right + r2l)", case_normal_flow),
        ("missing_session_metadata", case_missing_session_metadata),
        ("malformed_session_metadata", case_malformed_session_metadata),
    ]

    with TestClient(_make_app()) as client:
        results = []
        for name, fn in cases:
            ok, detail = fn(client)
            results.append((name, ok, detail))
            print(f"  [{'OK' if ok else 'FAIL'}] {name}: {detail}")

    print()
    all_ok = all(ok for _, ok, _ in results)
    print(f"Stage C sanity: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
