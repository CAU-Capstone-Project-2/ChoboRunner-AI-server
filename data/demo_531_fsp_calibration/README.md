# data/demo_531_fsp_calibration — FSP outlier reject 검증 자산

## 메타

- **촬영일**: 2026-05-31
- **용도**: Foot Strike Pattern (FSP) 측정 이슈 진단 + outlier reject 정정 검증
- **영상**: 12건 .MOV (촬영 후 본 디렉토리로 이동, 원본은 Drive)
- **공통 메타**: side=right, direction=left_to_right (전부 우측 카메라 + 좌→우 진행)
- **모델 fps·해상도**: iPhone 슬로모션·일반 모드 혼재, 본 batch는 `iter_frames` 회전 정정 후 처리

## Ground truth 라벨 (파일명 기반)

| 파일 | 자세 의도 | 촬영자 |
|---|---|---|
| `0. baseline(7km_h)_taeyoung.MOV` | 전 지표 정상 (baseline) | taeyoung |
| `0-1. baseline(속도6km_h)_taeyoung.MOV` | 전 지표 정상 (baseline) | taeyoung |
| `1. TrunkLean(과도)_jaemin.MOV` | trunk_dominant = above_typical | jaemin |
| `1-1. TrunkLean(과도)_taeyoung.MOV` | trunk_dominant = above_typical | taeyoung |
| `2. Trunklean(수직)_taeyoung.MOV` | trunk_dominant = near_vertical | taeyoung |
| `3. KneeFlextion(overstride)_taeyoung.MOV` | knee_dominant = above_typical | taeyoung |
| `4. FSP(RFS)_jaemin.MOV` | foot_dominant = RFS | jaemin |
| `4-1. FSP(RFS)_taeyoung.MOV` | foot_dominant = RFS | taeyoung |
| `5. FSP(MFS)_jeongwu.MOV` | foot_dominant = MFS *(자가라벨, 실제 FFS 자세 — 시각검증 2026-05-31)* | jeongwu |
| `5-1.FSP(MFS)_jaemin.MOV` | foot_dominant = MFS *(IQR wrap 별건)* | jaemin |
| `6. FSP(FFS)_jeongwu.MOV` | foot_dominant = FFS | jeongwu |
| `6-1. FSP(FFS)_taeyoung.MOV` | foot_dominant = FFS | taeyoung |

## 분석 요약 (2026-05-31)

- LITE batch: FSP 12 영상 중 9건이 FFS로 쏠림, 정합률 2/6
- FULL batch: 일부 회복 (RFS-MFS overlap 6.37° → 어제 분석 Rule A 3.13°)
- root cause: `heel→foot_index` 짧은 vector + atan2 ±180° wrap-around frame
- 후속 PR `fix/fsp-outlier-reject` (commit `618229f`): frame-level outlier reject 적용
  - FULL 신뢰 그룹 재검증: #4 영상 dominant **MFS → RFS** 회복, RFS-MFS overlap 3.99°
- #5 영상 자가라벨 부정확(실제 FFS) 시각검증으로 확정 — MFS 변별은 정확한 영상 추가 수집 필요 (별도)
- **재촬영 예정**: 정확한 MFS 자세 영상 + baseline 안정성 확인 자산

## 관련 자산 (gitignored, 본 PC 보존)

- 분석 batch 결과: `scripts/sanity/verify_demo_feedback_trace.py` 출력
- outlier reject 분석: `scripts/sanity/analyze_fsp_outlier_reject.py`
- IC 시점 시각 검증: `scripts/sanity/verify_mfs_label_ic_dump.py` + PNG 자산

## .gitignore 정책 (data/)

본 디렉토리의 `.MOV` 파일은 `data/**/*` 규칙(`.gitignore:59`)으로 git 미포함.
`README.md`는 `!data/**/README.md` 예외(`.gitignore:62`)로 추적된다.
