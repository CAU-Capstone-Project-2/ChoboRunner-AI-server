"""Phase 7 IC + heel/toe 시각 검증 PNG 추출 (Stage E).

목적:
- 5/24 phase6_comprehensive 진단의 FSP 분류 이상 시그널 (r2l 8/10건 FFS 90%+)
  root catch 위해 IC 시점 + heel/toe landmark 위치 시각 확인.
- 본인 시각 catch: (1) IC 시점이 실제 접지 시점인지, (2) heel/toe landmark 위치가
  정확한지, (3) FSP 분류 이상 시그널의 원인 영역 catch.

처리 흐름:
1. Pipeline.run_on_video_file 호출 (회전 정정 자동 적용)
2. IC 시점 list 에서 대표 1건 선정 (영상 중간 + visibility 우수)
3. 짧은 IC 간격 (< 0.5s) 후보 있으면 추가 1건 선정
4. 각 IC 시점에서 PNG 2장 생성:
   - {stem}_ic{idx}_full.png: frame 전체 + landmark 전체 (heel/toe/ankle/knee/hip/shoulder)
   - {stem}_ic{idx}_close.png: heel/toe 영역 close-up (default 200px)

⚠️ 영구 코드 미수정. iter_frames + Pipeline 호출만 사용 (회전 정정 정합).

CLI 영역:
- Default: 3건 영상 batch (trunk_forward_excess_01 / baseline_long_01_steady /
  trunk_forward_01) — 영상별 direction/analysis_side 자동 매핑
- --video PATH 단일 영상 override 가능 (이때 --direction / --analysis_side 명시 권장)
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import cv2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from choborunner_ai.config import AppConfig
from choborunner_ai.pipeline import Pipeline
from choborunner_ai.video_preprocessor import iter_frames

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase7_ic_heel_toe_visual_dump")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "scripts/phase7_ic_visual_dump"

# 영상별 라벨 자동 매핑 (5/24 phase6_comprehensive 14 영상 진단 영역과 정합)
BATCH_PRESETS = [
    {
        "stem": "trunk_forward_excess_01",
        "path": "data/recalibration_v1/trunk/trunk_forward_excess_01.MOV",
        "direction": "right_to_left",
        "analysis_side": "left",
        "label": "forward_excess (r2l) — FSP 이상 시그널 영역",
    },
    {
        "stem": "baseline_long_01_steady",
        "path": "data/recalibration_v1/baseline/baseline_long_01_steady.mp4",
        "direction": "right_to_left",
        "analysis_side": "left",
        "label": "normal baseline (r2l) — IC + heel/toe 기준 검증",
    },
    {
        "stem": "trunk_forward_01",
        "path": "data/recalibration_v1/trunk/trunk_forward_01.mp4",
        "direction": "left_to_right",
        "analysis_side": "left",
        "label": "forward (l2r) — direction 정합 시각 자산",
    },
]

SHORT_IC_INTERVAL_SEC = 0.5

# BGR 색상 — landmark 시각화
COLOR_LEFT = (0, 0, 255)
COLOR_RIGHT = (255, 0, 0)
COLOR_HEEL_TOE_EMPHASIS = (0, 255, 255)


def draw_landmark(frame, point, color, label, w, h, radius=6, font_scale=0.55):
    if point is None:
        return
    px = int(point.x * w)
    py = int(point.y * h)
    cv2.circle(frame, (px, py), radius, color, -1)
    cv2.putText(
        frame,
        f"{label} v={point.visibility:.2f}",
        (px + 10, py),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        2,
    )


def draw_all_landmarks(frame, lm, w, h):
    """IC 시점 frame 에 분석 영역 6 LandmarkPair 시각화 (LEFT=빨강, RIGHT=파랑)."""
    if lm is None:
        return
    draw_landmark(frame, lm.shoulder.left, COLOR_LEFT, "L.sh", w, h)
    draw_landmark(frame, lm.shoulder.right, COLOR_RIGHT, "R.sh", w, h)
    draw_landmark(frame, lm.hip.left, COLOR_LEFT, "L.hip", w, h)
    draw_landmark(frame, lm.hip.right, COLOR_RIGHT, "R.hip", w, h)
    draw_landmark(frame, lm.knee.left, COLOR_LEFT, "L.knee", w, h)
    draw_landmark(frame, lm.knee.right, COLOR_RIGHT, "R.knee", w, h)
    draw_landmark(frame, lm.ankle.left, COLOR_LEFT, "L.ankle", w, h)
    draw_landmark(frame, lm.ankle.right, COLOR_RIGHT, "R.ankle", w, h)
    draw_landmark(frame, lm.heel.left, COLOR_LEFT, "L.heel", w, h)
    draw_landmark(frame, lm.heel.right, COLOR_RIGHT, "R.heel", w, h)
    draw_landmark(frame, lm.foot_index.left, COLOR_LEFT, "L.toe", w, h)
    draw_landmark(frame, lm.foot_index.right, COLOR_RIGHT, "R.toe", w, h)


def add_header_label(frame, lines: list[str]):
    """frame 좌상단에 다중 라인 라벨 (검은 배경 + 흰 텍스트)."""
    y = 30
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(
            frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )
        y += 26


def make_close_up(frame, lm_left_heel, lm_left_toe, close_up_size: int, h: int, w: int):
    """heel/toe 영역 close-up 추출 (frame 경계 보정).

    heel + toe 중점을 center로 close_up_size × close_up_size 영역 자르기.
    """
    if lm_left_heel is None or lm_left_toe is None:
        return None
    cx_norm = (lm_left_heel.x + lm_left_toe.x) / 2.0
    cy_norm = (lm_left_heel.y + lm_left_toe.y) / 2.0
    cx = int(cx_norm * w)
    cy = int(cy_norm * h)
    half = close_up_size // 2
    x0 = max(0, cx - half)
    y0 = max(0, cy - half)
    x1 = min(w, cx + half)
    y1 = min(h, cy + half)
    cropped = frame[y0:y1, x0:x1].copy()
    if cropped.size == 0:
        return None
    # close-up 안에 heel + toe 다시 표시 (cropping 좌표 보정)
    crop_h, crop_w = cropped.shape[:2]
    for lm_pt, color, name in (
        (lm_left_heel, COLOR_HEEL_TOE_EMPHASIS, "L.heel"),
        (lm_left_toe, COLOR_HEEL_TOE_EMPHASIS, "L.toe"),
    ):
        px = int(lm_pt.x * w) - x0
        py = int(lm_pt.y * h) - y0
        if 0 <= px < crop_w and 0 <= py < crop_h:
            cv2.circle(cropped, (px, py), 8, color, 2)
            cv2.putText(
                cropped,
                f"{name} v={lm_pt.visibility:.2f}",
                (px + 12, py),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
    # close-up 확대 (가독성 — 최대 512px)
    target_size = min(512, max(crop_h, crop_w) * 3)
    scale = target_size / max(crop_h, crop_w)
    if scale > 1.0:
        cropped = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return cropped


def select_target_ics(ic_results, fps: float) -> list[dict]:
    """대표 IC 1건 (영상 중간 + L.heel visibility 최고) + 짧은 IC 후보 1건 선정."""
    if not ic_results:
        return []
    n = len(ic_results)
    mid_idx = n // 2
    representative = {
        "ic_idx": mid_idx,
        "frame_index": ic_results[mid_idx].frame_index,
        "type": "representative",
        "reason": f"영상 중간 IC ({mid_idx + 1}/{n})",
    }
    targets = [representative]

    # 짧은 IC 간격 후보 (이전 IC와 < 0.5s)
    short_candidate = None
    for i in range(1, n):
        gap_frames = ic_results[i].frame_index - ic_results[i - 1].frame_index
        gap_sec = gap_frames / fps
        if gap_sec < SHORT_IC_INTERVAL_SEC:
            short_candidate = {
                "ic_idx": i,
                "frame_index": ic_results[i].frame_index,
                "type": "short_interval",
                "reason": f"짧은 IC 간격 {gap_sec:.3f}s < {SHORT_IC_INTERVAL_SEC}s (이전 IC frame {ic_results[i - 1].frame_index})",
            }
            break
    if short_candidate is not None and short_candidate["frame_index"] != representative["frame_index"]:
        targets.append(short_candidate)
    return targets


def run_one(
    video_path: Path,
    direction: str,
    analysis_side: str,
    output_dir: Path,
    close_up_size: int,
    label: str,
) -> dict:
    if not video_path.is_file():
        raise FileNotFoundError(f"영상 미존재: {video_path}")

    stem = video_path.stem
    logger.info("== %s [%s | %s] ==", stem, direction, analysis_side)

    cfg = AppConfig()
    with Pipeline(cfg) as pipeline:
        result = pipeline.run_on_video_file(
            video_path=video_path,
            analysis_side=analysis_side,
            direction=direction,
        )
        synced_fps = pipeline._cfg.ic.fps

    ic_results = result.ic_results
    landmarks_series = result.landmarks_series
    if not ic_results:
        logger.warning("IC 추출 0건 — PNG 생성 skip: %s", stem)
        return {"stem": stem, "ic_count": 0, "pngs": []}

    targets = select_target_ics(ic_results, synced_fps)
    target_frames = {t["frame_index"] for t in targets}

    # iter_frames 1회 순회 — target frame 영역 캐싱 (회전 정정 적용)
    frame_cache: dict[int, "cv2.typing.MatLike"] = {}
    max_target = max(target_frames)
    for idx, frame in enumerate(iter_frames(video_path)):
        if idx in target_frames:
            frame_cache[idx] = frame.copy()
        if idx >= max_target:
            break

    pngs = []
    for t in targets:
        f_idx = t["frame_index"]
        if f_idx not in frame_cache or f_idx >= len(landmarks_series):
            continue
        lm = landmarks_series[f_idx]
        if lm is None:
            logger.warning("frame %d landmark None — skip", f_idx)
            continue

        base_frame = frame_cache[f_idx]
        h, w = base_frame.shape[:2]
        ic_idx_oneindex = t["ic_idx"] + 1  # 1-indexed for filename

        # ── full PNG ──
        full_frame = base_frame.copy()
        draw_all_landmarks(full_frame, lm, w, h)
        ts_sec = f_idx / synced_fps
        prev_gap = ""
        if t["ic_idx"] > 0:
            prev_f = ic_results[t["ic_idx"] - 1].frame_index
            prev_gap = f" | prev IC gap {(f_idx - prev_f) / synced_fps:.3f}s"
        add_header_label(
            full_frame,
            [
                f"{stem} | {label}",
                f"direction={direction} | analysis_side={analysis_side} | fps={synced_fps}",
                f"IC #{ic_idx_oneindex}/{len(ic_results)} ({t['type']}) | frame {f_idx} | t={ts_sec:.3f}s{prev_gap}",
                f"reason: {t['reason']}",
                f"L.heel vis={lm.heel.left.visibility:.3f} | L.toe vis={lm.foot_index.left.visibility:.3f} | R.heel vis={lm.heel.right.visibility:.3f}",
            ],
        )
        full_path = output_dir / f"{stem}_ic{ic_idx_oneindex}_{t['type']}_full.png"
        cv2.imwrite(str(full_path), full_frame)

        # ── close-up PNG ──
        close = make_close_up(base_frame.copy(), lm.heel.left, lm.foot_index.left, close_up_size, h, w)
        close_path = None
        if close is not None:
            add_header_label(
                close,
                [
                    f"{stem} | IC #{ic_idx_oneindex} close-up ({close_up_size}px → x3)",
                    f"L.heel ({lm.heel.left.x:.3f}, {lm.heel.left.y:.3f}) v={lm.heel.left.visibility:.2f}",
                    f"L.toe  ({lm.foot_index.left.x:.3f}, {lm.foot_index.left.y:.3f}) v={lm.foot_index.left.visibility:.2f}",
                ],
            )
            close_path = output_dir / f"{stem}_ic{ic_idx_oneindex}_{t['type']}_close.png"
            cv2.imwrite(str(close_path), close)

        pngs.append(
            {
                "frame_index": f_idx,
                "ic_idx_1based": ic_idx_oneindex,
                "type": t["type"],
                "full": str(full_path.relative_to(REPO_ROOT)),
                "close": str(close_path.relative_to(REPO_ROOT)) if close_path else None,
                "left_heel": {
                    "x": lm.heel.left.x,
                    "y": lm.heel.left.y,
                    "vis": lm.heel.left.visibility,
                },
                "left_toe": {
                    "x": lm.foot_index.left.x,
                    "y": lm.foot_index.left.y,
                    "vis": lm.foot_index.left.visibility,
                },
            }
        )
        logger.info("  PNG: frame %d (%s) — full + close", f_idx, t["type"])

    return {
        "stem": stem,
        "direction": direction,
        "analysis_side": analysis_side,
        "ic_count": len(ic_results),
        "fps": synced_fps,
        "pngs": pngs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage E — IC + heel/toe 시각 검증 PNG 추출 (3건 batch default)"
    )
    p.add_argument(
        "--video", type=Path, default=None,
        help="단일 영상 처리 시 경로 (지정 시 batch 영역 skip)",
    )
    p.add_argument(
        "--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"PNG 출력 디렉토리 (default: {DEFAULT_OUTPUT_DIR.relative_to(REPO_ROOT)})",
    )
    p.add_argument(
        "--analysis_side", choices=("left", "right"), default="left",
        help="분석측 (단일 영상 mode 에서만 사용, default: left)",
    )
    p.add_argument(
        "--direction", choices=("left_to_right", "right_to_left"), default="left_to_right",
        help="진행 방향 (단일 영상 mode 에서만 사용, default: left_to_right)",
    )
    p.add_argument(
        "--close_up_size", type=int, default=200,
        help="heel/toe close-up 영역 크기 (px, default: 200)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    if args.video is not None:
        # 단일 영상 mode
        try:
            r = run_one(
                args.video.resolve(),
                args.direction,
                args.analysis_side,
                args.output_dir,
                args.close_up_size,
                label="(단일 영상 mode)",
            )
        except FileNotFoundError as e:
            logger.error("%s", e)
            return 1
        results = [r]
    else:
        # Batch mode (3건 preset)
        results = []
        for preset in BATCH_PRESETS:
            try:
                r = run_one(
                    REPO_ROOT / preset["path"],
                    preset["direction"],
                    preset["analysis_side"],
                    args.output_dir,
                    args.close_up_size,
                    label=preset["label"],
                )
                results.append(r)
            except FileNotFoundError as e:
                logger.error("%s", e)
                continue

    total_sec = time.perf_counter() - t_start

    # ── 보고 ──
    print()
    print("=" * 100)
    print(f"[Stage E PNG 추출 결과] 총 {total_sec:.1f}s")
    print("=" * 100)
    total_png = 0
    for r in results:
        n_full = sum(1 for p in r.get("pngs", []) if p.get("full"))
        n_close = sum(1 for p in r.get("pngs", []) if p.get("close"))
        total_png += n_full + n_close
        print(
            f"  {r['stem']:<32} dir={r.get('direction', 'n/a'):<14} "
            f"IC={r['ic_count']:<3d}  PNG: full {n_full} + close {n_close}"
        )
        for p in r.get("pngs", []):
            lh = p["left_heel"]
            print(
                f"    - IC #{p['ic_idx_1based']} ({p['type']}): "
                f"frame {p['frame_index']}, L.heel ({lh['x']:.3f}, {lh['y']:.3f}) vis {lh['vis']:.3f}"
            )
    print(f"\n총 PNG: {total_png}장")
    print(f"출력 경로: {args.output_dir.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
