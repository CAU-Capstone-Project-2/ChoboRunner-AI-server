"""Stage B sanity — Pipeline.run_on_video_file이 direction 인자를 trunk_lean까지 전달.

영상: data/recalibration_v1/baseline/baseline_long_01_steady.mp4
- 1080p 30fps, 553 frame, ~18s (가장 작은 1080p 영상)
- 직전 phase6_comprehensive 14건 종합 단정: r2l 박힌 catch, trunk mean -2.32°

Stage B 정정 후 direction='right_to_left' 박은 catch → direction_sign=-1 곱셈 →
trunk_lean 부호 정정 catch 박혀야 정합 (이전 -2.32° → 정정 후 +2.32° 부근).

부호 검증 catch:
- direction='right_to_left' 호출 시 mean > 0 (정상 자세 forward) 박혀야 정합
- direction='left_to_right' 호출 시 mean < 0 (부호 반전 — sanity check 검증)
"""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from choborunner_ai.config import AppConfig
from choborunner_ai.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VIDEO = REPO_ROOT / "data/recalibration_v1/baseline/baseline_long_01_steady.mp4"


def run(direction: str) -> dict:
    cfg = AppConfig()
    with Pipeline(cfg) as pipeline:
        result = pipeline.run_on_video_file(
            video_path=VIDEO,
            analysis_side="left",
            direction=direction,  # type: ignore[arg-type]
        )
    valid = [r.deg for r in result.trunk_lean_results if r.is_valid and math.isfinite(r.deg)]
    return {
        "direction": direction,
        "ic_count": len(result.ic_results),
        "trunk_valid_n": len(valid),
        "trunk_mean": statistics.mean(valid) if valid else float("nan"),
        "trunk_median": statistics.median(valid) if valid else float("nan"),
    }


def main() -> int:
    if not VIDEO.is_file():
        print(f"FAIL — 영상 미존재: {VIDEO}")
        return 1

    print(f"sanity 영상: {VIDEO.relative_to(REPO_ROOT)}")
    print()

    r_r2l = run("right_to_left")
    r_l2r = run("left_to_right")

    print(f"direction=right_to_left  → IC {r_r2l['ic_count']:3d}, "
          f"trunk valid {r_r2l['trunk_valid_n']:3d}, "
          f"mean {r_r2l['trunk_mean']:+.3f}°, median {r_r2l['trunk_median']:+.3f}°")
    print(f"direction=left_to_right  → IC {r_l2r['ic_count']:3d}, "
          f"trunk valid {r_l2r['trunk_valid_n']:3d}, "
          f"mean {r_l2r['trunk_mean']:+.3f}°, median {r_l2r['trunk_median']:+.3f}°")
    print()

    # 부호 반전 catch — 두 방향 mean 부호 반전 정합
    sign_inversion = r_r2l["trunk_mean"] * r_l2r["trunk_mean"] < 0
    mag_close = abs(abs(r_r2l["trunk_mean"]) - abs(r_l2r["trunk_mean"])) < 0.01
    # 직전 진단 영역 r2l mean -2.32° → Stage B 정정 후 r_l2r mean -2.32° 박혀야 정합
    # (l2r direction 박으면 atan2(vx, -vy) 그대로 catch — 직전 진단과 동일 결과)
    prev_match = abs(r_l2r["trunk_mean"] - (-2.32)) < 0.5

    print(f"부호 반전 catch:    {'OK' if sign_inversion else 'FAIL'} "
          f"(r2l * l2r = {r_r2l['trunk_mean'] * r_l2r['trunk_mean']:+.3f})")
    print(f"|값| 동일 catch:    {'OK' if mag_close else 'FAIL'} "
          f"(Δ = {abs(abs(r_r2l['trunk_mean']) - abs(r_l2r['trunk_mean'])):.4f})")
    print(f"직전 진단 정합:     {'OK' if prev_match else 'WARN'} "
          f"(l2r mean {r_l2r['trunk_mean']:+.3f}° vs 직전 -2.32° ±0.5)")
    print()

    all_ok = sign_inversion and mag_close
    print(f"Stage B sanity: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
