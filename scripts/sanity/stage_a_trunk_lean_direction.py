"""Stage A sanity — trunk_lean_deg direction 인자 부호 반전 검증.

합성 PoseLandmarks 1개로 'left_to_right' / 'right_to_left' 두 direction 호출.
부호 반전 (theta_lr * theta_rl < 0) + |값| 동일 검증.

직전 진단 (phase6_comprehensive.json) 정합 확인용:
- trunk_forward_excess_01 (r2l): -24.32° mean
- trunk_forward_01 (l2r):       +18.45° mean
→ Stage A 정정 후 두 영상 모두 동일 부호 (forward = +) 정합 예정.
"""
from __future__ import annotations

import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from choborunner_ai.config import TrunkLeanConfig
from choborunner_ai.metrics.trunk_lean import trunk_lean_deg
from choborunner_ai.pose_extractor import Landmark, LandmarkPair, PoseLandmarks


def make_pose(theta_deg: float, h: float = 0.3) -> PoseLandmarks:
    """전방 기울기 theta_deg PoseLandmarks 합성 (어깨 = hip + h*tan(theta) 우측 + h 위)."""
    theta_rad = math.radians(theta_deg)
    hip_x = 0.5
    hip_y = 0.7
    sc_x = hip_x + h * math.tan(theta_rad)
    sc_y = hip_y - h

    def lm(x: float, y: float) -> Landmark:
        return Landmark(x=x, y=y, visibility=0.9)

    return PoseLandmarks(
        shoulder=LandmarkPair(left=lm(sc_x - 0.05, sc_y), right=lm(sc_x + 0.05, sc_y)),
        hip=LandmarkPair(left=lm(hip_x - 0.05, hip_y), right=lm(hip_x + 0.05, hip_y)),
        knee=LandmarkPair(left=lm(0.5, 0.8), right=lm(0.5, 0.8)),
        ankle=LandmarkPair(left=lm(0.5, 0.9), right=lm(0.5, 0.9)),
        heel=LandmarkPair(left=lm(0.5, 0.95), right=lm(0.5, 0.95)),
        foot_index=LandmarkPair(left=lm(0.5, 0.98), right=lm(0.5, 0.98)),
    )


def main() -> int:
    cfg = TrunkLeanConfig()
    pl = make_pose(theta_deg=20.0)

    theta_lr = trunk_lean_deg(pl, "left_to_right", cfg)
    theta_rl = trunk_lean_deg(pl, "right_to_left", cfg)

    print(f"l2r theta = {theta_lr:+.4f} deg")
    print(f"r2l theta = {theta_rl:+.4f} deg")
    print(f"|lr| - |rl| = {abs(theta_lr) - abs(theta_rl):+.2e}")
    print(f"lr * rl    = {theta_lr * theta_rl:+.4f} (음수 시 부호 반전 정합)")

    sign_ok = theta_lr * theta_rl < 0
    mag_ok = abs(abs(theta_lr) - abs(theta_rl)) < 1e-6
    val_ok = abs(theta_lr - 20.0) < 1e-3

    print()
    print(f"부호 반전 검증: {'OK' if sign_ok else 'FAIL'} (lr * rl < 0)")
    print(f"|값| 동일 검증:  {'OK' if mag_ok else 'FAIL'} (|lr|=|rl|)")
    print(f"l2r 값 정합 :   {'OK' if val_ok else 'FAIL'} (lr ≈ +20.0°)")
    print()

    # ValueError 검증
    try:
        trunk_lean_deg(pl, "diagonal", cfg)  # type: ignore[arg-type]
        err_ok = False
        print("ValueError 검증: FAIL (예외 미발생)")
    except ValueError as e:
        err_ok = True
        print(f"ValueError 검증: OK ({e})")

    all_ok = sign_ok and mag_ok and val_ok and err_ok
    print()
    print(f"Stage A sanity: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
