# scripts/debug/ — 일회성 debug 스크립트 자산

본 폴더는 일회성 debug 스크립트를 보존하는 자산 영역입니다.
향후 유사한 catch 발생 시 패턴 참고용으로 활용 가능합니다.

## 스크립트 목록

### debug_coordinate_system.py
- **작성**: 2026-05-19 (Day 9, 좌표계 catch debug)
- **목적**: 재민 측 WS streaming 박힌 영역 trunk_lean -85.71° catch 박힌 영역 root cause 추적
- **방법**: jaemin.mp4 박힌 영역 file mode 재분석 + H1~H5 가설 박힌 영역 read-only 검증
- **결과**: R3 (WS rotation 미적용) 가설 정확 박힘. 본인 측 코드 변경 0건 + 5/13 baseline 3.9° 정합
- **재사용 시나리오**:
  - WS streaming vs file mode 박힌 영역 결과 catch 차이 발생 영역
  - landmark 좌표 박힌 영역 비대칭 catch 박힐 영역
  - 좌표계 정합 catch 박힐 영역
- **활용 패턴**: symptom fix 회피 + root cause catch 박힌 read-only debug step
