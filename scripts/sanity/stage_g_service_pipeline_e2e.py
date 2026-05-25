"""Stage G sanity — 서비스 파이프라인 E2E 통합 검증.

목적: Stage A~D 합산 결과(WebSocket → StreamSession → StreamPipeline →
trunk_lean.compute_at_ic) 가 실제 클라이언트 시나리오에서 정합하는지 검증.

mode: mock (FastAPI TestClient + WebSocket) — Stage C sanity 동일 패턴.
real server (uvicorn)는 별도 프로세스 cleanup 부담 ↑, mock 으로 충분한 자산
catch 가능 (TestClient 도 동일 WebSocket route 호출 흐름).

시나리오 4건 — 각 JSON 보고서 1건:
1. normal_flow — session_start (left + r2l) + 영상 전체 binary 송신 + stop
   → analysis_result 수신 + analysis_side / status / trunk_lean 검증
2. missing_session_metadata — session_start 없이 binary 송신 → error 응답
3. malformed_session_metadata — schema 위반 text 송신 → error 응답
4. direction_inversion — 동일 영상 r2l / l2r 두 방향 호출 → trunk_lean 부호 반전

영상: baseline_long_01_steady.mp4 (553 frame @ 30fps, 18s, 본인 trigger r2l 영역).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

import cv2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient

from choborunner_ai.config import AppConfig
from choborunner_ai.video_preprocessor import get_video_meta, iter_frames

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("stage_g_e2e")

DEFAULT_VIDEO = _REPO_ROOT / "data/recalibration_v1/baseline/baseline_long_01_steady.mp4"
DEFAULT_REPORT_DIR = _REPO_ROOT / "scripts/stage_g_e2e_report"
WS_PATH = "/ws/inference"


def _binary_frame(ts_ms: int, jpeg: bytes) -> bytes:
    return struct.pack(">q", ts_ms) + jpeg


def _session_start(direction: str, analysis_side: str = "left") -> str:
    return json.dumps(
        {"type": "session_start", "analysis_side": analysis_side, "direction": direction}
    )


def _make_app():
    from server.main import create_app

    return create_app()


def _stream_video(ws, video_path: Path, fps: float) -> dict:
    """영상 전체 frame 송신 + frame_inference/analysis_progress 수신 통계 반환."""
    frame_inference_count = 0
    progress_count = 0
    error_count = 0
    last_status = None

    for idx, frame in enumerate(iter_frames(video_path)):
        ts_ms = int(idx * 1000.0 / fps)
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        ws.send_bytes(_binary_frame(ts_ms, buf.tobytes()))
        # 매 frame 송신 후 응답 수신 — frame_inference 1건 + 가능하면 progress 1건
        while True:
            msg = ws.receive_json()
            mtype = msg.get("type")
            if mtype == "frame_inference":
                frame_inference_count += 1
                break
            if mtype == "analysis_progress":
                progress_count += 1
                last_status = msg.get("stage")
                # progress 후 frame_inference 가 별도로 오므로 계속 수신
                continue
            if mtype == "error":
                error_count += 1
                break
            break

    return {
        "frame_inference_count": frame_inference_count,
        "progress_count": progress_count,
        "error_count": error_count,
        "last_progress_stage": last_status,
    }


def case_normal_flow(client: TestClient, video_path: Path) -> dict:
    """session_start (left + r2l) → 영상 전체 송신 → stop → analysis_result."""
    meta = get_video_meta(video_path)
    fps_safe = meta.fps if meta.fps > 1e-6 else 30.0

    t_start = time.perf_counter()
    with client.websocket_connect(WS_PATH) as ws:
        ws.send_text(_session_start("right_to_left", "left"))
        stream_stats = _stream_video(ws, video_path, fps_safe)
        ws.send_text('{"type": "stop"}')
        # stop 후 analysis_progress 잔여 가능 — analysis_result 까지 수신
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "analysis_result":
                final = msg
                break
    elapsed = time.perf_counter() - t_start

    # 검증
    checks = []
    checks.append(
        ("type==analysis_result", final.get("type") == "analysis_result", final.get("type"))
    )
    status = final.get("status")
    checks.append(("status set", status is not None, status))
    if status == "success":
        checks.append(
            ("analysis_side=='left'", final.get("analysis_side") == "left", final.get("analysis_side"))
        )
        metrics = final.get("metrics") or {}
        trunk_deg = metrics.get("trunk_lean_deg")
        checks.append(("trunk_lean_deg present", trunk_deg is not None, trunk_deg))
    # frame_inference 가 영상 frame 수와 거의 일치 (백프레셔로 일부 drop 가능)
    checks.append(
        (
            "frame_inference > 0",
            stream_stats["frame_inference_count"] > 0,
            stream_stats["frame_inference_count"],
        )
    )

    all_pass = all(ok for _, ok, _ in checks)
    return {
        "scenario": "normal_flow",
        "input": {
            "video": str(video_path.relative_to(_REPO_ROOT)),
            "direction": "right_to_left",
            "analysis_side": "left",
        },
        "elapsed_sec": elapsed,
        "stream_stats": stream_stats,
        "final_status": status,
        "final_analysis_side": final.get("analysis_side"),
        "final_metrics": final.get("metrics"),
        "checks": [
            {"name": name, "pass": ok, "value": val} for name, ok, val in checks
        ],
        "result": "PASS" if all_pass else "FAIL",
    }


def case_missing_session_metadata(client: TestClient, video_path: Path) -> dict:
    """session_start 없이 binary frame 송신 → missing_session_metadata error."""
    import numpy as np

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    ok_jpeg, buf = cv2.imencode(".jpg", blank)
    if not ok_jpeg:
        return {"scenario": "missing_session_metadata", "result": "SKIP", "reason": "JPEG encode 실패"}
    t_start = time.perf_counter()
    with client.websocket_connect(WS_PATH) as ws:
        ws.send_bytes(_binary_frame(1000, buf.tobytes()))
        err = ws.receive_json()
    elapsed = time.perf_counter() - t_start

    checks = [
        ("type==error", err.get("type") == "error", err.get("type")),
        (
            "error_code=='missing_session_metadata'",
            err.get("error_code") == "missing_session_metadata",
            err.get("error_code"),
        ),
    ]
    all_pass = all(ok for _, ok, _ in checks)
    return {
        "scenario": "missing_session_metadata",
        "input": {"first_message": "binary frame (session_start 없이)"},
        "elapsed_sec": elapsed,
        "response": err,
        "checks": [{"name": n, "pass": p, "value": v} for n, p, v in checks],
        "result": "PASS" if all_pass else "FAIL",
    }


def case_malformed_session_metadata(client: TestClient) -> dict:
    """SessionStartMessage schema 위반 text → malformed_session_metadata error."""
    t_start = time.perf_counter()
    with client.websocket_connect(WS_PATH) as ws:
        ws.send_text('{"type": "session_start", "analysis_side": "middle"}')
        err = ws.receive_json()
    elapsed = time.perf_counter() - t_start

    checks = [
        ("type==error", err.get("type") == "error", err.get("type")),
        (
            "error_code=='malformed_session_metadata'",
            err.get("error_code") == "malformed_session_metadata",
            err.get("error_code"),
        ),
    ]
    all_pass = all(ok for _, ok, _ in checks)
    return {
        "scenario": "malformed_session_metadata",
        "input": {"first_message": 'text: {"type":"session_start","analysis_side":"middle"} (direction 누락)'},
        "elapsed_sec": elapsed,
        "response": err,
        "checks": [{"name": n, "pass": p, "value": v} for n, p, v in checks],
        "result": "PASS" if all_pass else "FAIL",
    }


def case_direction_inversion(client: TestClient, video_path: Path) -> dict:
    """동일 영상 r2l / l2r 두 방향 호출 → trunk_lean 부호 반전 검증."""
    meta = get_video_meta(video_path)
    fps_safe = meta.fps if meta.fps > 1e-6 else 30.0

    def run_one(direction: str) -> dict:
        with client.websocket_connect(WS_PATH) as ws:
            ws.send_text(_session_start(direction, "left"))
            _stream_video(ws, video_path, fps_safe)
            ws.send_text('{"type": "stop"}')
            while True:
                msg = ws.receive_json()
                if msg.get("type") == "analysis_result":
                    return msg

    t_start = time.perf_counter()
    res_r2l = run_one("right_to_left")
    res_l2r = run_one("left_to_right")
    elapsed = time.perf_counter() - t_start

    metrics_r2l = res_r2l.get("metrics") or {}
    metrics_l2r = res_l2r.get("metrics") or {}
    trunk_r2l = metrics_r2l.get("trunk_lean_deg")
    trunk_l2r = metrics_l2r.get("trunk_lean_deg")

    checks = []
    checks.append(("r2l status set", res_r2l.get("status") is not None, res_r2l.get("status")))
    checks.append(("l2r status set", res_l2r.get("status") is not None, res_l2r.get("status")))
    if trunk_r2l is not None and trunk_l2r is not None:
        checks.append(
            (
                "trunk_lean 부호 반전 (r2l * l2r < 0)",
                trunk_r2l * trunk_l2r < 0,
                f"r2l={trunk_r2l:+.4f}, l2r={trunk_l2r:+.4f}",
            )
        )
        checks.append(
            (
                "|값| 동일 (Δ < 0.01°)",
                abs(abs(trunk_r2l) - abs(trunk_l2r)) < 0.01,
                f"Δ={abs(abs(trunk_r2l) - abs(trunk_l2r)):.6f}",
            )
        )
    else:
        checks.append(
            (
                "trunk_lean_deg 응답 영역 확인",
                False,
                f"r2l={trunk_r2l}, l2r={trunk_l2r} (status=failed 시 None 가능)",
            )
        )

    all_pass = all(ok for _, ok, _ in checks)
    return {
        "scenario": "direction_inversion",
        "input": {
            "video": str(video_path.relative_to(_REPO_ROOT)),
            "analysis_side": "left",
            "directions": ["right_to_left", "left_to_right"],
        },
        "elapsed_sec": elapsed,
        "r2l_result": {
            "status": res_r2l.get("status"),
            "analysis_side": res_r2l.get("analysis_side"),
            "trunk_lean_deg": trunk_r2l,
        },
        "l2r_result": {
            "status": res_l2r.get("status"),
            "analysis_side": res_l2r.get("analysis_side"),
            "trunk_lean_deg": trunk_l2r,
        },
        "checks": [{"name": n, "pass": p, "value": v} for n, p, v in checks],
        "result": "PASS" if all_pass else "FAIL",
    }


def write_report(report_dir: Path, name: str, payload: dict) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{name}_result.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage G — 서비스 파이프라인 E2E sanity")
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--server_mode", choices=("mock", "real"), default="mock")
    p.add_argument("--report_dir", type=Path, default=DEFAULT_REPORT_DIR)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.server_mode == "real":
        logger.error("real server mode 미구현 — mock 만 지원. Stage H 이후 별도 작업.")
        return 2

    if not args.video.is_file():
        logger.error("영상 미존재: %s", args.video)
        return 1

    cfg = AppConfig()
    if not cfg.mediapipe_pose.model_path.is_file():
        logger.error("pose model 부재: %s", cfg.mediapipe_pose.model_path)
        return 1

    args.report_dir.mkdir(parents=True, exist_ok=True)
    print(f"Stage G E2E sanity (mock mode) — 영상: {args.video.relative_to(_REPO_ROOT)}")
    print(f"보고서 경로: {args.report_dir.relative_to(_REPO_ROOT)}")
    print()

    t_start = time.perf_counter()
    with TestClient(_make_app()) as client:
        # 1. normal_flow
        logger.info("== 1. normal_flow ==")
        r1 = case_normal_flow(client, args.video)
        p1 = write_report(args.report_dir, "normal_flow", r1)
        # 2. missing_session_metadata
        logger.info("== 2. missing_session_metadata ==")
        r2 = case_missing_session_metadata(client, args.video)
        p2 = write_report(args.report_dir, "missing_session_metadata", r2)
        # 3. malformed_session_metadata
        logger.info("== 3. malformed_session_metadata ==")
        r3 = case_malformed_session_metadata(client)
        p3 = write_report(args.report_dir, "malformed_session_metadata", r3)
        # 4. direction_inversion
        logger.info("== 4. direction_inversion ==")
        r4 = case_direction_inversion(client, args.video)
        p4 = write_report(args.report_dir, "direction_inversion", r4)
    total_sec = time.perf_counter() - t_start

    # ── 콘솔 보고 ──
    print()
    print("=" * 100)
    print(f"[Stage G E2E sanity 결과] 총 {total_sec:.1f}s")
    print("=" * 100)
    for r, p in ((r1, p1), (r2, p2), (r3, p3), (r4, p4)):
        marker = "✅" if r["result"] == "PASS" else "❌"
        print(
            f"  {marker} {r['scenario']:<32} {r['result']:<6}  "
            f"({r.get('elapsed_sec', 0):.1f}s)  → {p.relative_to(_REPO_ROOT)}"
        )
        for c in r["checks"]:
            ok = "✓" if c["pass"] else "✗"
            print(f"      [{ok}] {c['name']}: {c['value']}")
    all_pass = all(r["result"] == "PASS" for r in (r1, r2, r3, r4))
    print()
    print(f"Stage G sanity: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
