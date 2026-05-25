# Stage F — 세 metric 임계값 정합 분석 (2026-05-25)

## 배경

Stage A~D + G 완결 시점에서 본인이 catch:
> "knee_flexion + foot_strike 수치 검증 영역은 어디서 진행되나?"

direction 정합(trunk_lean) 정정은 완결됐으나 KF + FSP 수치 검증 영역 미진행.
본 보고서는 5/24 phase6_comprehensive 14 영상 자산을 기반으로 세 metric의
임계값 정합 + 5/24 부가 발견(r2l 영상 FFS 90%+) root 1차 catch.

**자산 소스**: `scripts/phase6_comprehensive.json` (Stage D 시점 직전 5/24 진단)
**코드 변경**: 없음 (자산 정독만)

---

## F-1. 5/24 자산 구조

`phase6_comprehensive.json` 영역 구조:

| 키 | 영역 |
|---|---|
| `videos` (14건) | 영상별 `stem`, `direction`, `label`, `ic_count`, `trunk_lean_stats`, `knee_flexion_stats`, `foot_strike_deg_stats`, `foot_strike_cls_count`, `foot_strike_cls_pct` |
| `direction_comparison` | r2l vs l2r 통합 분포 (trunk_lean / knee_flexion) |
| `label_trunk_stats` | 라벨별 trunk 분포 |

영상 라벨 매핑:
- **normal**: baseline_taeyoung_01, baseline_mom_01, baseline_dad_01, baseline_long_01_steady, baseline_jaemin_01 (5건)
- **forward / forward_excess**: trunk_forward_01, trunk_forward_02 (l2r), trunk_forward_excess_01 (r2l)
- **upright**: trunk_upright_01
- **forefoot / heel / midfoot**: fsp_forefoot_01, fsp_heel_01, fsp_midfoot_02, fsp_midfoot_01_trim
- **knee_overstride**: knee_overstride_02

---

## F-2. trunk_lean 임계값 (재정리, 이미 결정)

docs/2-3-4 §7-6 임계값: Near Vertical <5° / Forward Lean 5~10° / Above Typical >10°

Stage A/B 부호 정정 후 라벨별 평균 (label_trunk_stats):

| 라벨 | mean | 학술 기준 정합 | 결정 |
|---|---|---|---|
| forward_excess (r2l) | +24.32° | Above >10° ✅ | 유지 |
| forward (l2r) | +18.06° | Above >10° ✅ | 유지 |
| heel (r2l) | +5.11° | Forward 5~10° ✅ (경계) | 유지 |
| forefoot (r2l) | +3.39° | Near Vertical (정상 +5~10° 약간 미달) | 유지 |
| knee_overstride (r2l) | +3.99° | Near Vertical (약간 미달) | 유지 |
| midfoot (혼합) | +2.64° | Near Vertical (약간 미달) | 유지 |
| normal pool (5건) | +1.98° | Near Vertical (정상 +5~10° 약간 미달) | 유지 + 5/31 재촬영 검증 |
| upright | +0.91° | Near Vertical ✅ | 유지 |

→ **결정 완료** (5/24 시점). 정정 작업 X.

---

## F-3. KF (Initial Knee Flexion) 임계값 정합 ⭐ 신규

docs/2-3-4 §6-6 임계값 (Teng & Powers 2014 정성적 근거):
- **Below Typical**: < 15°
- **Typical**: 15° ≤ θ < 25°
- **Above Typical**: ≥ 25°

### F-3-1. 14건 영상 KF 분포

| 영상 | dir | 라벨 | KF mean | KF median | KF p25 | KF p75 | 학술 분류 (mean) |
|---|---|---|---|---|---|---|---|
| baseline_taeyoung_01 | r2l | normal | 23.67 | 22.19 | 14.37 | 31.27 | **Typical** ✅ |
| baseline_mom_01 | r2l | normal | 19.42 | 15.70 | 9.66 | 22.93 | **Typical** ✅ |
| baseline_dad_01 | r2l | normal | 17.61 | 14.12 | 11.14 | 20.05 | **Typical** ✅ |
| **baseline_long_01_steady** | r2l | normal | **44.47** ⚠️ | 43.54 | 40.86 | 47.71 | Above (큰 값) |
| baseline_jaemin_01 | l2r | normal | 26.27 | 26.07 | 22.48 | 30.16 | Above (경계) |
| fsp_forefoot_01 | r2l | forefoot | 22.46 | 21.39 | 13.11 | 29.23 | Typical |
| fsp_heel_01 | r2l | heel | 20.52 | 17.53 | 9.31 | 29.60 | Typical |
| fsp_midfoot_02 | r2l | midfoot | 29.80 | 30.47 | 21.11 | 37.67 | Above |
| **fsp_midfoot_01_trim** | l2r | midfoot | **58.71** ⚠️ | 58.88 | 49.17 | 62.11 | Above (매우 큰 값) |
| knee_overstride_02 | r2l | knee_overstride | 27.83 | 26.53 | 14.93 | 38.91 | Above |
| **trunk_forward_excess_01** | r2l | forward_excess | **62.70** ⚠️ | 70.48 | 49.92 | 78.86 | Above (매우 큰 값) |
| trunk_upright_01 | r2l | upright | 21.30 | 19.20 | 14.01 | 25.05 | Typical |
| trunk_forward_01 | l2r | forward | 33.20 | 37.23 | 20.70 | 40.54 | Above |
| trunk_forward_02 | l2r | forward | 35.55 | 30.57 | 25.77 | 40.95 | Above |

### F-3-2. KF 정합 catch

| 정합 영역 | 영상 수 | catch |
|---|---|---|
| normal pool 5건 분포 | 17.61 ~ 44.47° (범위 27°) | **매우 큰 영상별 분산** |
| 정상 baseline 3건 (taeyoung/mom/dad) | 17.61 ~ 23.67° | Typical 정합 ✅ |
| baseline_long_01_steady | 44.47° | **outlier 영역** — 정상 영상인데 Above 큰 값 |
| trunk_forward_excess_01 | 62.70° | 매우 큰 값 — forward 자세 + 무릎 추가 굴곡 가능성 있으나 학술 기준 초과 |
| fsp_midfoot_01_trim | 58.71° | l2r 영상, midfoot 라벨 + 큰 값 — 라벨 무관 |

### F-3-3. KF 임계값 결정

| 결정 | 영역 |
|---|---|
| **현재 임계값 (15°/25°) 유지** | 정상 baseline 3건 Typical 정합 — 학술 임계값 정합 |
| **5/26 별도 진단 영역 분리** | baseline_long_01_steady KF 44° + trunk_forward_excess_01 KF 62° + fsp_midfoot_01_trim KF 58° outlier root catch (가설: landmark 정확도 / IC ±window 평균 / hip-knee-ankle 각도 계산식 영역) |

⚠️ outlier 3건 root catch는 임계값 정정 X — 임계값보다 **landmark/IC 영역 root**가 우선 영역.

---

## F-4. FSP 임계값 정합 + 5/24 부가 발견 root ⭐ 핵심

docs/2-3-4 §5-5 임계값 (Knorz 2017 인용):
- **RFS** (Rearfoot): θ_foot ≥ +5°
- **MFS** (Midfoot): −5° < θ_foot < +5°
- **FFS** (Forefoot): θ_foot ≤ −5°

### F-4-1. 14건 영상 FSP 분류 비율

| 영상 | dir | 라벨 | FSP rfs% | FSP mfs% | FSP ffs% | 라벨 정합 |
|---|---|---|---|---|---|---|
| baseline_taeyoung_01 | r2l | normal | 5.4 | 3.3 | **91.3** | ❌ (normal ≠ FFS 100%) |
| baseline_mom_01 | r2l | normal | 3.5 | 0.0 | **96.5** | ❌ |
| baseline_dad_01 | r2l | normal | 13.0 | 11.1 | **75.9** | ❌ |
| baseline_long_01_steady | r2l | normal | 0.0 | 0.0 | **100.0** | ❌ |
| **fsp_forefoot_01** | r2l | **forefoot** | 1.4 | 4.3 | **94.3** | ✅ (forefoot = FFS) |
| **fsp_heel_01** | r2l | **heel** | 3.7 | 5.6 | **90.7** | ❌ (heel = RFS여야 정합) |
| **fsp_midfoot_02** | r2l | **midfoot** | 5.0 | 6.7 | **88.3** | ❌ (midfoot = MFS여야 정합) |
| knee_overstride_02 | r2l | knee_overstride | 10.5 | 7.0 | **82.5** | (라벨 KF 영역, FSP 무관) |
| trunk_forward_excess_01 | r2l | forward_excess | 13.7 | 2.0 | **84.3** | (라벨 trunk 영역) |
| trunk_upright_01 | r2l | upright | 9.3 | 0.0 | **90.7** | (라벨 trunk 영역) |
| **baseline_jaemin_01** | l2r | normal | 0.0 | **95.2** | 4.8 | ⚠️ MFS 압도 (l2r 영상) |
| **fsp_midfoot_01_trim** | l2r | **midfoot** | 0.0 | 16.7 | **83.3** | ❌ (midfoot = MFS여야 정합) |
| trunk_forward_01 | l2r | forward | 13.3 | 23.3 | **63.3** | (혼재) |
| trunk_forward_02 | l2r | forward | 5.6 | 38.9 | **55.6** | (혼재) |

### F-4-2. 핵심 시그널 catch

**시그널 1 — r2l 영상 압도적 FFS**:
- 10/10 r2l 영상이 FFS 75~100% (라벨 무관 — normal/forefoot/heel/midfoot/overstride/trunk 모두)
- 라벨 'heel'인 fsp_heel_01도 FFS 90.7% (RFS여야 정합)
- 라벨 'midfoot'인 fsp_midfoot_02도 FFS 88.3% (MFS여야 정합)

**시그널 2 — l2r 영상 분포 차이**:
- baseline_jaemin_01 (normal): MFS 95.2% (압도)
- fsp_midfoot_01_trim (midfoot): FFS 83.3% (mismatch)
- trunk_forward 영역: MFS + FFS 혼재 (23~39% MFS, 55~63% FFS)
- **direction에 따라 분류 비율 패턴이 다른 catch — foot_strike.foot_strike_deg는 direction 인자 받음 (정합)**

**시그널 3 — 라벨 무관 분류 catch**:
- 의도 영상 (forefoot/heel/midfoot)도 라벨과 mismatch
- normal 영상도 라벨과 mismatch (정상 러너 ≠ FFS 100%)
- → **임계값보다 root 영역 root** (IC 시점, heel/toe landmark, 계산식)

### F-4-3. 5/24 부가 발견 root 1차 catch

| 가설 | 근거 | 진단 영역 |
|---|---|---|
| IC 시점 정확도 | IC가 실제 접지 시점이 아니면 foot angle 부정확 | Stage E 검증 + 5/26 진단 |
| heel/toe landmark 위치 | LITE landmark 위치 부정확 시 vx_signed 부호 catch | Stage E close-up PNG 검증 |
| foot_strike.foot_strike_deg 계산식 | atan2(-vy, vx_signed) 영역 자체 root 가능성 | 5/26 별도 진단 |
| 영상 자체 특성 (카메라 각도) | r2l vs l2r 영상 차이 — 본인 촬영 환경 영역 | 5/31 재촬영 + 추가 진단 |

→ **Stage A/B/C 정정(trunk_lean)은 본 시그널과 무관** — FSP는 5/24 시점부터 이미 direction 인자 박혀 있음. 본 시그널은 **IC + landmark + 계산식 root 영역**.

### F-4-4. FSP 임계값 결정

| 결정 | 영역 |
|---|---|
| **현재 임계값 (±5°) 유지** | 임계값 정정 X — 분류 mismatch는 임계값보다 root 영역 |
| **5/26 별도 진단 영역 분리** | (1) Stage E 시각 검증 결과 catch (heel/toe 정확도) + (2) IC 시점 검증 + (3) foot_strike 계산식 영역 (별도 진단) |

⚠️ FSP 임계값 정정은 root catch 후 결정 — 본 단계 임계값 정정 영역 X.

---

## F-5. 종합 결정

| metric | 현재 임계값 | 5/24 진단 분포 | 결정 |
|---|---|---|---|
| **trunk_lean** | 5°/10° | 정합 (normal +1.98° 약간 미달) | **유지** + 5/31 재촬영 검증 |
| **KF** | 15°/25° | 정상 3건 정합 + outlier 3건 (baseline_long/trunk_forward_excess/fsp_midfoot_01_trim) | **유지** + 5/26 outlier root 진단 |
| **FSP** | ±5° | r2l 100% FFS / l2r MFS 압도 — 라벨 무관 대규모 mismatch | **유지** + 5/26 root 진단 (IC + heel/toe + 계산식) |

### 5/26 이후 진단 영역 분리

| 영역 | 진단 목표 |
|---|---|
| Stage E 시각 검증 결과 | heel/toe landmark 위치 + IC 시점 정확도 (본인 PNG catch 후) |
| KF outlier root | baseline_long_01_steady KF 44° / trunk_forward_excess_01 KF 62° / fsp_midfoot_01_trim KF 58° root 영역 (landmark / IC ±window 평균 / 계산식) |
| FSP root | r2l 영상 99% FFS 시그널 root (IC + heel/toe + 계산식) |
| 11건 영상 확장 검증 | Stage E PNG 추출 확장 (현재 3건만 추출) |
| 5/31 재촬영 | trunk_lean normal pool +1.98° (정상 +5~10° 약간 미달) 검증 |
| Stage I (v1.5) | direction 자동 검출 + cross-validation |

---

## F-6. 본 단계 결과물

| 영역 | 결과 |
|---|---|
| 분석 보고서 | `scripts/stage_f_threshold_analysis_report.md` (본 파일) |
| script | 미작성 (자산 정독만으로 충분, 분포 시각화 필요 시 별도) |
| commit 영역 | 옵션 A (별도 commit) 추천 — Stage A~G 패턴 일관 |

---

## 결론

1. **trunk_lean 임계값 정합** — Stage A/B/C/D 정정 결과 학술 기준 정합. 정정 X.
2. **KF 임계값은 현재 유지** — 정상 baseline 3건이 Typical 영역 정합. outlier 3건 (baseline_long/trunk_forward_excess/fsp_midfoot_01_trim) root는 5/26 진단 영역.
3. **FSP 임계값은 현재 유지** — 임계값 mismatch가 아닌 **IC + landmark + 계산식 root 영역**. 5/24 부가 발견(r2l FFS 90%+)은 direction 정정(Stage A/B)과 무관 — 별도 진단 영역.
4. **본 단계 catch**: 세 metric 임계값 정정 X, 5/26 진단 영역 명확 분리 — Stage I (direction 자동 검출) + FSP root (IC + heel/toe) + KF outlier root + 5/31 재촬영.
