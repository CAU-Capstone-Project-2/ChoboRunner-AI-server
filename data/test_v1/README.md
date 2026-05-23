# test_v1 — 내부 검증용 baseline 데이터셋

## 목적

자연스러운 달리기 자세 박힌 baseline 영상 박힌 영역 *시스템 결과 검증용* 데이터셋. 재교정 박지 X — 임계값 catch 박힘 박힌 영역 박지 X.

## 디렉토리 구조

```
data/test_v1/
└── baseline/
    ├── taeyoung_side/baseline_taeyoung_01.mp4
    ├── mom_side/baseline_mom_01.mp4
    └── dad_side/baseline_dad_01.mp4
```

## 영상 메타데이터

| 파일 | 주체 | duration | W×H | FPS | codec | 촬영일 | 비고 |
|---|---|---|---|---|---|---|---|
| baseline/taeyoung_side/baseline_taeyoung_01.mp4 | 본인 (김태영) | 58.00s | 1280×720 | 24 | h264 | 2026-05-23 | 자연 자세 |
| baseline/mom_side/baseline_mom_01.mp4 | 엄마 | 33.00s | 1280×720 | 24 | h264 | 2026-05-23 | 자연 자세 |
| baseline/dad_side/baseline_dad_01.mp4 | 아빠 | 31.03s | 1920×1080 | 29.97 | h264 | 2026-05-23 | 자연 자세, 1920×1080 박힘 |

## 전처리 정보

- 시작 2s 컷 + 끝 ~2s 컷 박힘 (셋업·정리 영역 제외)
- audio strip 박힘 (`-an`)
- rotation=-180 박힌 영역 ffmpeg 자동 적용 박힘
- ffmpeg `-c:v libx264 -preset medium -crf 23` 박힘

## 확장 계획

향후 case 영상 (Trunk·Knee·FSP) 박힐 영역 동일 주체 박힌 영역 추가 박힐 가능성:
- `data/test_v1/trunk/{subject}_side/...`
- `data/test_v1/knee/{subject}_side/...`
- `data/test_v1/fsp/{subject}_side/...`

## 사용 영역

- pipeline 결과 검증 (분석 박힌 영역 결과 정합 catch)
- 신체 조건 박힌 영역 영향 catch (1920×1080 박힌 영역 vs 1280×720 박힌 영역)
- 5/29 캡스톤 데모 영역 후보 (확정 박지 X)
