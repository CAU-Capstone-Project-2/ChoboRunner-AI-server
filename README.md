# ChoboRunner AI Server

측면 단일 카메라로 촬영한 러닝 영상에서 자세 지표(Trunk Lean / Initial Knee Flexion / Foot Strike Pattern)를 실시간 분석하고 참고 피드백을 제공하는 AI 서버.

> 본 서비스는 의료 진단 목적이 아닌 참고용 피드백을 제공합니다.

중앙대학교 소프트웨어학부 캡스톤 디자인(2) 프로젝트 — AI 파트 본 구현.

## 관련 레포지토리

| 영역 | 레포지토리 |
|---|---|
| 조직 | https://github.com/CAU-Capstone-Project-2 |
| AI 서버 (본 레포) | https://github.com/CAU-Capstone-Project-2/ChoboRunner-AI-server |
| 백엔드 (Java/Spring) | https://github.com/CAU-Capstone-Project-2/ChoboRunner-Backend |
| 안드로이드 프론트엔드 | https://github.com/CAU-Capstone-Project-2/ChoboRunner_Frontend |

---

## 핵심 기능

- **MediaPipe Pose Tasks (LIVE_STREAM)** — 측면 단일 카메라 영상에서 6종 LandmarkPair(어깨/엉덩이/무릎/발목/뒤꿈치/발끝) 추출.
- **IC 2-stage hybrid 검출** — Stage 1 Zeni 2008 (heel 상대좌표 local max) + Stage 2 Fellin 2010 (수직 속도 zero-crossing). 합성 데이터 sanity check MAE 33.3 → 9.6ms.
- **3대 생체역학 지표** — Trunk Lean / Initial Knee Flexion / Foot Strike Pattern. IC 시점 기준 stride 단위 산출.
- **WebSocket 실시간 파이프라인** — `/ws/inference` 진입, session_start strict + binary frame + 무수신 3초 timeout.
- **Overlay API** — `POST /analyze/overlay` (S3 key 수신 → landmark overlay mp4 합성 → S3 업로드).
- **품질 게이트** — visibility / body inclusion / foot cutoff / side view / camera stability / metric variability / IC validation 7영역 reason code 평가.
- **피드백 엔진** — 3 category × priority + 빈도 dedup + cycle당 TTS 1슬롯 부여.

---

## 아키텍처 개요

운영 컨테이너 2종을 분리해 latency·정밀도 trade-off를 다룬다.

| 컨테이너 | 진입점 | MediaPipe 모델 | 역할 |
|---|---|---|---|
| WS 추론 서버 | `server.main:app` (`Dockerfile`) | LITE (~5.5MB) | 실시간 frame 누적·분석 결과 응답 |
| Overlay API | `server.overlay.main:app` (`Dockerfile.overlay`) | FULL (~9.4MB, env override) | 사후 영상 오버레이 합성·S3 업로드 |

```
[Android 클라이언트]
       ▼ WS binary frame [8B BE ts_ms 헤더 + JPEG]
[Spring 백엔드 relay]
       ▼
[AI WS 추론 서버 (LITE)]
   - session_start metadata strict 수신
   - frame → MediaPipe pose 추출 → landmarks_series 누적
   - N frame마다 IC·지표·피드백 재계산 → AnalysisProgressMessage
   - stop/disconnect/timeout 시 finalize → AnalysisResultMessage
       ▼ 응답 JSON
[Spring 백엔드]
       ▼ (사후 영상 합성 요청, S3 key 전달)
[AI Overlay API (FULL)]
   - S3 다운로드 → Pipeline 실행 → landmark overlay 영상 → H.264 재인코딩 → S3 업로드
       ▼ overlay_s3_url
[Spring 백엔드]
```

모델 분기 메커니즘: `AppConfig`의 `CHOBO_*` env prefix(Pydantic Settings) → `CHOBO_MEDIAPIPE_POSE__MODEL_PATH`를 Overlay Dockerfile에서만 주입.

---

## 디렉토리 구조

```
ChoboRunner-AI-server/
├── src/choborunner_ai/         # AI 라이브러리 (계산·정책 단일 정답)
│   ├── pose_extractor.py       # MediaPipe LIVE_STREAM 추출
│   ├── metrics/
│   │   ├── ic_detector.py      # IC 2-stage hybrid (Zeni + Fellin)
│   │   ├── trunk_lean.py       # 체간 기울기
│   │   ├── knee_flexion.py     # 무릎 굴곡
│   │   └── foot_strike.py      # 발 착지 패턴
│   ├── quality_gate.py         # reason code 평가 7영역
│   ├── feedback_engine.py      # 피드백 생성·dedup·TTS 슬롯
│   ├── result_serializer.py    # 응답 4종 schema
│   ├── pipeline.py             # batch 진입(run_on_video_file)
│   ├── stream_pipeline.py      # WS 증분 진입(push_frame/finalize)
│   └── config.py               # Pydantic Settings (AppConfig + 19 sub-config)
├── server/                     # FastAPI 얇은 레이어
│   ├── main.py                 # WS 추론 앱
│   ├── routes/stream.py        # WS /ws/inference 핸들러
│   ├── session.py              # StreamSession 어댑터
│   └── overlay/
│       ├── main.py             # Overlay 앱
│       ├── routes.py           # POST /analyze/overlay
│       └── service.py          # S3 → Pipeline → 영상 합성 오케스트레이션
├── tests/                      # pytest (단위 + 통합)
├── data/                       # 검증 영상 (gitignore, README만 추적)
│   ├── recalibration_v1/       # 임계 재교정 (21건)
│   ├── test_v1/                # baseline 검증 (3건)
│   └── demo_531_fsp_calibration/ # FSP outlier reject 검증 (12건)
├── docs/                       # 설계 단일 정답 (2-3-1 ~ 2-3-7 + 2-4-2 + docker)
├── assets/models/              # MediaPipe .task (CI/CD가 빌드 시 fetch + SHA verify)
├── .github/workflows/deploy.yml # CI/CD (test → build-push → deploy)
├── Dockerfile                  # WS 추론 서버 이미지
├── Dockerfile.overlay          # Overlay API 이미지 (FULL env 주입)
└── pyproject.toml
```

---

## 실행 방법

### 사전 요구

- Python 3.11.x (`requires-python = ">=3.11,<3.12"`)
- MediaPipe Pose 모델 `.task` (LITE 필수, FULL 선택). CI는 빌드 시점에 SHA256 검증으로 fetch하지만 로컬은 직접 받는다.

### 1. 로컬 환경 세팅

```bash
# 가상환경 (권장)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 본 패키지 editable install + dev extras
pip install -e ".[dev]"
```

### 2. MediaPipe 모델 다운로드

`assets/models/pose_landmarker_lite.task`(필수) 및 `pose_landmarker_full.task`(선택)를 받아둔다. URL과 SHA256은 `.github/workflows/deploy.yml` 환경변수 `POSE_LITE_URL`/`POSE_LITE_SHA256` 등에 정의되어 있다.

```bash
# 예시 (URL·SHA는 deploy.yml의 값 사용)
mkdir -p assets/models
curl -fSL "<POSE_LITE_URL>" -o assets/models/pose_landmarker_lite.task
echo "<POSE_LITE_SHA256>  assets/models/pose_landmarker_lite.task" | sha256sum -c -
```

### 3. WS 추론 서버 로컬 실행

```bash
# 코드 default = LITE
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

- WebSocket 엔드포인트: `ws://localhost:8000/ws/inference`
- Healthcheck: `GET http://localhost:8000/healthz` → `{"status":"ok"}`
- 첫 메시지는 session_start text frame: `{"type":"session_start","analysis_side":"left","direction":"right_to_left"}` (schema 위반 시 즉시 종료).
- 이후 binary frame: `[8 byte BE int64 capture_ts_ms][JPEG bytes]`. `ts_ms ≤ 0`이면 서버 수신 시각 fallback.
- 종료 트리거 3종: `{"type":"stop"}` text frame / 연결 끊김 / 무수신 3초 (`cfg.websocket.no_frame_timeout_sec`).

### 4. Overlay API 로컬 실행

```bash
# FULL 모델로 동작시키려면 env 주입
# Windows PowerShell
$env:CHOBO_MEDIAPIPE_POSE__MODEL_PATH = "assets/models/pose_landmarker_full.task"
# macOS / Linux
export CHOBO_MEDIAPIPE_POSE__MODEL_PATH=assets/models/pose_landmarker_full.task

# S3 사용 시 추가
export CHOBO_S3__BUCKET=<bucket-name>
export CHOBO_S3__REGION=<region>

uvicorn server.overlay.main:app --host 0.0.0.0 --port 8000
```

- 엔드포인트: `POST /analyze/overlay`, 요청 `{"key":"<S3 객체 key>"}`, 응답 `{"overlay_s3_url":"<오버레이 영상 S3 key>"}`.
- AWS 자격 증명은 boto3 표준 chain(환경변수/IAM role 등)을 따른다.

### 5. Docker 빌드/실행

```bash
# WS 추론 서버 (LITE)
docker build -t choborunner-ai .
docker run --rm -p 8000:8000 choborunner-ai

# Overlay API (FULL — Dockerfile.overlay에서 env 주입 처리)
docker build -t choborunner-ai-overlay -f Dockerfile.overlay .
docker run --rm -p 8000:8000 \
  -e CHOBO_S3__BUCKET=<bucket> \
  -e CHOBO_S3__REGION=<region> \
  choborunner-ai-overlay
```

빌드 단계에서 builder stage가 MediaPipe `.task`를 SHA256 검증과 함께 자동 fetch하므로 로컬에 미리 받아두지 않아도 된다.

### 주요 환경변수

`AppConfig`는 `CHOBO_` prefix + `__` nested delimiter 규칙으로 env override를 지원한다.

| 환경변수 | 기본값 | 비고 |
|---|---|---|
| `CHOBO_MEDIAPIPE_POSE__MODEL_PATH` | `assets/models/pose_landmarker_lite.task` | Overlay 컨테이너는 FULL로 주입 |
| `CHOBO_WEBSOCKET__NO_FRAME_TIMEOUT_SEC` | 3.0 | 무수신 timeout(초) |
| `CHOBO_WEBSOCKET__PROGRESS_INTERVAL_FRAMES` | 15 | progress 송신 간격(frame) |
| `CHOBO_S3__BUCKET` | 빈 값 (운영 필수) | Overlay 컨테이너에서 사용 |
| `CHOBO_S3__REGION` | `ap-northeast-2` (heuristic) | S3 region |

---

## 테스트

```bash
# 전체 테스트 (단위 + 통합)
pytest

# 특정 영역
pytest tests/unit/test_metrics_fsp.py
pytest tests/integration/test_stream_pipeline.py
```

- 현재 309 tests 수집 (`testpaths = ["tests"]`).
- 통합 테스트 일부는 MediaPipe `.task` 모델과 SHA256 환경변수(`POSE_LITE_SHA256`, `POSE_FULL_SHA256`, `POSE_FULL_MODEL_PATH`)를 사용한다. CI(`deploy.yml`)는 이를 자동 주입하지만 로컬에서는 해당 모델 파일과 env가 있어야 일부 케이스가 skip 없이 실행된다.
- `tests/unit/test_overlay_api.py`는 `boto3` 의존이 있으므로 환경에 따라 collection skip이 발생할 수 있다.

---

## 기술 스택

- Python 3.11 / FastAPI / Pydantic v2 + pydantic-settings / Uvicorn
- MediaPipe Tasks (Pose Landmarker, LIVE_STREAM)
- OpenCV (headless), NumPy 1.x, boto3, imageio-ffmpeg
- pytest / pytest-cov / ruff
- Docker (multi-stage build) + GitHub Actions(test → build-push → deploy)

---

## 주요 참고문헌

알고리즘·임계값의 학술 근거. 전체 인용은 `docs/2-3-4.md` 참조.

- Zeni, J. A., et al. (2008). *Gait & Posture*, 27(4), 710–714. — IC Stage 1.
- Fellin, R. E., et al. (2010). *J Sci Med Sport*, 13(6), 646–650. — IC Stage 2.
- Bonci, T., et al. (2022). *Front Bioeng Biotechnol*, 10, 868928. — hybrid IC 패러다임.
- Milner, C. E., & Paquette, M. R. (2015) / Handsaker, J., et al. (2016). — running IC + RFS/MFS/FFS 강건 검출.
- Knorz, S., et al. (2017). *JoVE*, (122), e54818. — FSP 분류.
- Teng, H. L., & Powers, C. M. (2014) / Bramah, C., et al. (2018) / Kakouris, N., et al. (2021). — trunk_lean / knee_flexion 학술 기준.

---

## 라이선스 / 상태

- 캡스톤 디자인(2) 프로젝트 — 학내 사용 / 평가 목적.
- 의료 진단 도구 아님(`reference_feedback_only`).
