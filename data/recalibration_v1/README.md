# data/recalibration_v1/ — 임계값 재교정 영상 영역

## 영상 출처 매핑

### baseline/ (정상 러닝)
| 파일명 | 출처 | duration | catch |
|---|---|---|---|
| baseline_long_01.mp4 | YouTube Enf3sp3dNtE | 11:32 | 원본 11분 32초 정상 러닝, 1920x1080, 29.97fps (참고용 보존) |
| baseline_long_01_steady.mp4 | 위 trim | 17.09s | 6:45~7:02 17초 정상 러닝, 1920x1080 (분석용) |
| baseline_short_01.mp4 | YouTube xZuclLnma_0 (shorts) | 9.89s | 거의 고정 쇼츠, 720x1280, 30fps |
| baseline_short_02.mp4 | YouTube 29wjCt7LkVI (shorts) | 19.37s | 약간 흔들림 쇼츠, 1080x1920, 30fps |
| baseline_slowmo_01.mp4 | YouTube MTXi7JpAYFU | 31.32s | 슬로모션, 640x480, 29.97fps. 정적 각도 (Trunk/Knee/FSP)만 분석, cadence·stride duration 분석 X |
| jaemin_side/baseline_jaemin_01.mp4 | Drive (재민 직접 촬영) | 32.73s | 1080x1920 (raw 1920x1080 + rotation -90), 120fps → 30fps grid cap. 5/13 Vertical Slice baseline (3.9°) 정합 |

### fsp/ (Foot Strike Pattern)
| 파일명 | 출처 | duration | catch |
|---|---|---|---|
| fsp_midfoot_01_raw.mp4 | YouTube TcZKw_hV6QE (shorts) | 79.99s | 원본 mid foot, 1080x1920, 30fps (보존) |
| fsp_midfoot_01_trim.mp4 | 위 trim | 9.03s | 0:32~0:41 mid foot, 1080x1920. 화면 중간 자막 (landmark 영향 catch 점검 필요) |
| fsp_heel_01.mp4 | 본인 촬영 2026-05-23 | 36.00s | 1280x720, 24fps, h264. FSP heel strike (의도) |
| fsp_midfoot_02.mp4 | 본인 촬영 2026-05-23 | 43.00s | 1280x720, 24fps, h264. FSP mid-foot (의도) |
| fsp_forefoot_01.mp4 | 본인 촬영 2026-05-23 | 43.01s | 1920x1080, 29.97fps, h264. FSP forefoot (의도, hevc → h264 transcode) |

### knee/ (Initial Knee Flexion)
| 파일명 | 출처 | duration | catch |
|---|---|---|---|
| knee_overstride_01_raw.mp4 | YouTube UvBaPaGlxWg (shorts) | 11.98s | 원본 12초 split-screen, 1080x1920, 29.92fps (보존) |
| knee_normal_01.mp4 | 위 좌측 분할 | 11.98s | 540x1920, Knee Flexion 정상 케이스 |
| knee_overstride_01_split.mp4 | 위 우측 분할 | 11.98s | 540x1920, Knee Flexion 오버스트라이드 케이스 |
| knee_overstride_02.mp4 | 본인 촬영 2026-05-23 | 34.00s | 1280x720, 24fps, h264. Knee 오버스트라이드 (의도) |

### trunk/ (Trunk Lean)
| 파일명 | 출처 | duration | catch |
|---|---|---|---|
| trunk_forward_01.mp4 | Drive (재민 공유) | 26.19s | 1080x1920, 30fps. Trunk Lean 과도 케이스 |
| trunk_forward_02.mp4 | Drive (재민 공유) | 14.88s | 1080x1920, 30fps. Trunk Lean 과도 케이스 |
| trunk_forward_excess_01.mp4 | 본인 촬영 2026-05-23 | 30.00s | 1280x720, 24fps, h264. Trunk Lean 과도 (의도) |
| trunk_upright_01.mp4 | 본인 촬영 2026-05-23 | 33.00s | 1280x720, 24fps, h264. Trunk upright (직립 5도 이하, 의도) |

### phase_9a/ (주변 인물 검증용)
- 5/24 (토) 본인 촬영 박힐 영역 (본가 헬스장)

### v2_rear/ (후면 영상, v2 후속)
- 미수집

## 명명 규칙

`{category}_{characteristic}_{sequence}[_{stage}].mp4`

- category: baseline / fsp / knee / trunk / phase_9a / v2_rear
- characteristic: long / short / slowmo / midfoot / heel / forefoot / overstride / normal / forward_excess / upright / jaemin / ...
- sequence: 01, 02, ... (카테고리 + 특성 내 순번)
- stage: raw / trim / steady / split / ... (편집 단계, 선택)

## .gitignore

data/ 박힌 영역 전체 ignore (line 59) 박힘. 영상 영역 박힌 영역 commit 박지 X.
