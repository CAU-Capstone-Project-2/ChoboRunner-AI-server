# -*- coding: utf-8 -*-
"""좌표계 catch debug script (read-only, working tree 변경 X).

jaemin.mp4 측면 영상에서 3 frame (IC 시점) 추출 후:
1. raw landmark dump (shoulder/hip/heel/foot_index)
2. trunk_lean / foot_strike 중간 계산값 dump
3. atan2 결과 + 좌표계 가설 검증

가설 검증 매트릭스:
- H1 occluded side: visibility 양/단방 catch
- H2 pose_extractor 좌표 정규화/flip: pose_extractor.py 단순 _lm 추출 (확인됨)
- H3 shoulder/hip center 계산: trunk_lean.py line 137-140 (확인됨)
- H4 world_landmarks vs image_landmarks: pose_landmarks (image normalized)
- H5 rotation: iter_frames._apply_rotation 박힘 (기각)
"""
from __future__ import annotations

import math
from pathlib import Path

from choborunner_ai.config import AppConfig
from choborunner_ai.pipeline import Pipeline


VIDEO_PATH = Path("legacy/demo_02/jaemin.mp4")
MAX_FRAMES = 100  # Phase 8-I sanity와 동일 — IC 4개 산출


def _print_landmark(name: str, lm) -> None:
    print(f"    {name:20s}: x={lm.x:.4f}, y={lm.y:.4f}, vis={lm.visibility:.3f}")


def _dump_trunk_frame(idx: int, pl) -> None:
    print(f"\n[trunk frame {idx}]")
    _print_landmark("shoulder.L (11)", pl.shoulder.left)
    _print_landmark("shoulder.R (12)", pl.shoulder.right)
    _print_landmark("hip.L (23)", pl.hip.left)
    _print_landmark("hip.R (24)", pl.hip.right)

    sx = (pl.shoulder.left.x + pl.shoulder.right.x) * 0.5
    sy = (pl.shoulder.left.y + pl.shoulder.right.y) * 0.5
    hx = (pl.hip.left.x + pl.hip.right.x) * 0.5
    hy = (pl.hip.left.y + pl.hip.right.y) * 0.5

    vx = sx - hx
    vy = sy - hy
    print(f"    shoulder_center: ({sx:.4f}, {sy:.4f})")
    print(f"    hip_center:      ({hx:.4f}, {hy:.4f})")
    print(f"    vx = sx - hx = {vx:+.4f}  (전방 +)")
    print(f"    vy = sy - hy = {vy:+.4f}  (MediaPipe y 아래 +, 정상 직립에서 음수 예상)")
    print(f"    -vy = {-vy:+.4f}  (위 방향, 정상 직립에서 양수 예상)")

    # 현재 코드 atan2 결과
    theta_curr_rad = math.atan2(vx, -vy)
    theta_curr_deg = math.degrees(theta_curr_rad)
    print(f"    >>> 현재 코드: atan2(vx, -vy) = {theta_curr_deg:+.2f}° (수직축 의도)")

    # 대안 1: atan2(vy, vx) — 수평축 기준 표준
    theta_alt1_rad = math.atan2(vy, vx)
    theta_alt1_deg = math.degrees(theta_alt1_rad)
    print(f"    대안 A1: atan2(vy, vx) = {theta_alt1_deg:+.2f}° (수평축, 직립 = -90°)")

    # 대안 2: 90 - abs(현재)
    theta_alt2 = 90.0 - abs(theta_curr_deg)
    sign = 1.0 if vx >= 0 else -1.0
    print(f"    대안 A2 (재민 분석): sign * (90 - abs) = {sign * theta_alt2:+.2f}°")

    # 추가 진단: shoulder가 hip 위인지 (정상)?
    if -vy > 0:
        print(f"    diagnostic: shoulder가 hip 위 (-vy={-vy:.4f} > 0) — 직립 정상")
    else:
        print(f"    ⚠️ diagnostic: shoulder가 hip 아래 (-vy={-vy:.4f} ≤ 0) — 이상")

    # |vx| vs |-vy| 비율
    if abs(vy) > 1e-9:
        ratio = vx / -vy
        print(f"    vx / -vy = {ratio:+.4f}  (직립 = 0 근처, ±tan(85.71°)≈±13.3)")


def _dump_foot_frame(
    idx: int, pl, analysis_side: str = "left", direction: str = "left_to_right"
) -> None:
    print(f"\n[foot frame {idx}] (side={analysis_side}, direction={direction})")
    heel = pl.heel.left if analysis_side == "left" else pl.heel.right
    foot = pl.foot_index.left if analysis_side == "left" else pl.foot_index.right
    _print_landmark(f"heel ({analysis_side})", heel)
    _print_landmark(f"foot_index ({analysis_side})", foot)

    direction_sign = 1.0 if direction == "left_to_right" else -1.0
    raw_vx = foot.x - heel.x
    vx_signed = direction_sign * raw_vx
    vy = foot.y - heel.y
    dist = math.hypot(raw_vx, vy)

    print(f"    foot.x - heel.x (raw) = {raw_vx:+.4f}")
    print(f"    direction_sign = {direction_sign:+.1f}")
    print(f"    vx_signed = {vx_signed:+.4f}  (heel→toe 진행방향 +)")
    print(f"    vy = foot.y - heel.y = {vy:+.4f}  (foot가 heel 위면 음수)")
    print(f"    heel-toe distance = {dist:.4f}  (측면 영상 정상 0.05~0.15 예상)")

    # 현재 코드 atan2
    theta_curr_rad = math.atan2(-vy, vx_signed)
    theta_curr_deg = math.degrees(theta_curr_rad)
    print(f"    >>> 현재 코드: atan2(-vy, vx_signed) = {theta_curr_deg:+.2f}° (수평축 의도)")

    # 진단: |vx_signed| vs |-vy|
    if abs(vx_signed) > 1e-9:
        ratio = -vy / vx_signed
        print(f"    -vy / vx_signed = {ratio:+.4f}  (수평 발 = 0 근처)")
    else:
        print(f"    ⚠️ |vx_signed| ≈ 0 — foot.x ≈ heel.x (이상)")


def main() -> int:
    if not VIDEO_PATH.exists():
        print(f"FAIL: video not found: {VIDEO_PATH}")
        return 1

    cfg = AppConfig()
    print(f"Debug: coordinate-system catch - jaemin.mp4 ({MAX_FRAMES} frames)")
    print(f"  analysis_side=left, direction=left_to_right (Phase 8-I sanity 정합)")

    with Pipeline(cfg) as p:
        result = p.run_on_video_file(
            video_path=VIDEO_PATH,
            analysis_side="left",
            max_frames=MAX_FRAMES,
            direction="left_to_right",
        )

    print(f"\n=== video_meta ===")
    print(f"  width={result.video_meta.width}, height={result.video_meta.height}")
    print(f"  fps={result.video_meta.fps:.2f}, frame_count={result.video_meta.frame_count}")
    print(f"  rotation_degrees={result.video_meta.rotation_degrees}")

    print(f"\n=== ic_results (IC 시점) ===")
    for i, ic in enumerate(result.ic_results):
        print(f"  IC[{i}]: frame_index={ic.frame_index}, confidence={ic.confidence}")

    # 3 IC frame 선택 (또는 가능한 만큼)
    n_dump = min(3, len(result.ic_results))
    print(f"\n=== {n_dump} IC frames dump ===")

    for i in range(n_dump):
        ic_frame_idx = result.ic_results[i].frame_index
        if ic_frame_idx >= len(result.landmarks_series):
            print(f"\n⚠️ IC frame {ic_frame_idx} out of range")
            continue
        pl = result.landmarks_series[ic_frame_idx]
        if pl is None:
            print(f"\n⚠️ IC frame {ic_frame_idx}: pose None")
            continue
        print(f"\n========== IC[{i}] @ frame {ic_frame_idx} ==========")
        _dump_trunk_frame(ic_frame_idx, pl)
        _dump_foot_frame(ic_frame_idx, pl, analysis_side="left", direction="left_to_right")

    # 종합 분석
    print(f"\n=== 종합 분석 ===")
    print(f"trunk_lean_results count: {len(result.trunk_lean_results)}")
    for i, tr in enumerate(result.trunk_lean_results):
        print(f"  [{i}] deg={tr.deg:+.2f}, classification={tr.classification}, "
              f"window_valid={tr.window_valid_count}/{tr.window_total_count}")
    print(f"foot_strike_results count: {len(result.foot_strike_results)}")
    for i, fr in enumerate(result.foot_strike_results):
        print(f"  [{i}] deg={fr.deg:+.2f}, classification={fr.classification}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
