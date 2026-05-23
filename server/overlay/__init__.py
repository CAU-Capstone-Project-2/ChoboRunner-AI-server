"""ChoboRunner 영상 오버레이 API — 별도 배포 모듈 (영상 오버레이 설계).

WebSocket 실시간 추론 서버(``server.main``)와 분리된 독립 FastAPI 앱이다.
별도 EC2에서 동일 8000 포트로 배포한다 (작업자 결정 2026-05-22).

진입점:
    uvicorn server.overlay.main:app --host 0.0.0.0 --port 8000

⚠️ 의료 면책: 본 모듈이 합성하는 오버레이 영상은 참고용이며 의료 진단이
아니다 (CLAUDE.md §1).
"""
