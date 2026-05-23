"""오버레이 합성 결과를 웹·모바일 스트리밍 호환 포맷으로 재인코딩.

``choborunner_ai.overlay.write_overlay_video``는 OpenCV ``VideoWriter``로
**mp4v(MPEG-4 Part 2)** 코덱 영상을 출력한다 (overlay.py D6 결정). mp4v는
브라우저 HTML5 ``<video>``·Android 네이티브 플레이어가 스트리밍 재생을
지원하지 않으므로, S3 업로드 전 **H.264(avc1) + faststart**로 재인코딩한다.

ffmpeg 바이너리는 ``imageio-ffmpeg``가 번들하는 static 빌드를 사용한다 —
시스템 ffmpeg 설치에 의존하지 않아 dev(Windows)·EC2·Docker에서 동일 동작.

⚠️ 의료 로직 0줄 — 영상 인코딩 전용.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import imageio_ffmpeg

logger = logging.getLogger(__name__)


class TranscodeError(RuntimeError):
    """H.264 재인코딩 실패 — 호출자가 처리 실패(500)로 매핑한다."""


def transcode_to_h264(src: Path, dst: Path, timeout_sec: float) -> None:
    """``src`` 영상을 H.264 + faststart mp4로 재인코딩해 ``dst``에 쓴다.

    ffmpeg 옵션:

    - ``-hide_banner -loglevel error -nostats``: 진단 노이즈 억제. 기본
      ffmpeg는 progress stats를 stderr에 계속 찍어, 실패 시 잡아둔 stderr
      말미가 stats로 가려 정작 에러가 안 보인다 — error 레벨만 남긴다.
    - ``-c:v libx264``: 브라우저·Android 호환 H.264 비디오 코덱.
    - ``-preset veryfast``: 인코더 lookahead/ref 프레임 버퍼를 축소해 메모리·
      인코딩 시간을 함께 절감한다 (t3.micro 1GB·2vCPU에서 FHD 재인코딩 시
      ffmpeg OOM kill 발생 → 회피). 품질 저하는 미미, 파일 용량만 소폭 증가.
    - ``-threads 2``: 인코딩 스레드를 EC2 vCPU 수(2)로 고정 — 스레드당 인코더
      컨텍스트 메모리가 무한정 늘지 않게 상한을 둔다.
    - ``-pix_fmt yuv420p``: 일부 플레이어가 요구하는 4:2:0 크로마 서브샘플링.
    - ``-movflags +faststart``: moov atom을 파일 앞으로 이동 — 영상을 다 받기
      전에도 progressive streaming(앞부분부터 재생)이 가능해진다.
    - ``-an``: 오버레이 영상은 무음이라 오디오 스트림을 다루지 않는다.

    Args:
        src: 입력 영상 (overlay.py가 출력한 mp4v).
        dst: 출력 경로 (H.264 mp4). 기존 파일은 덮어쓴다.
        timeout_sec: ffmpeg 최대 허용 실행 시간(초). 초과 시 프로세스를
            kill하고 ``TranscodeError``를 던진다 (``OverlayConfig``
            ``transcode_timeout_sec``).

    Raises:
        TranscodeError: ffmpeg 실행 실패·시간 초과·비정상 종료(출력 미생성 포함).
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        # 진단 노이즈 억제 — progress stats가 stderr 말미를 가리지 않게 한다.
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostats",
        "-y",  # dst 덮어쓰기
        "-i",
        str(src),
        "-c:v",
        "libx264",
        # t3.micro(1GB·2vCPU) 대응 — veryfast는 lookahead/ref 프레임 버퍼를
        # 줄여 인코더 메모리·시간을 함께 절감한다 (FHD 재인코딩 OOM kill 회피).
        "-preset",
        "veryfast",
        # 인코딩 스레드를 인스턴스 vCPU 수(2)로 고정 — 스레드당 인코더 컨텍스트
        # 메모리에 상한을 둔다.
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",  # 오디오 없음 (오버레이는 무음)
        str(dst),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        # subprocess.run이 ffmpeg를 kill한 뒤 예외를 던진다 — 무한 대기 방지.
        raise TranscodeError(
            f"ffmpeg 재인코딩 시간 초과 ({exc.timeout:.0f}s)"
        ) from exc
    except OSError as exc:
        raise TranscodeError(f"ffmpeg 실행 실패: {exc}") from exc

    if proc.returncode != 0:
        # ffmpeg stderr는 길어 마지막 500자만 — 원인 진단에 충분.
        raise TranscodeError(
            f"ffmpeg 재인코딩 실패 (exit={proc.returncode}): "
            f"{proc.stderr.strip()[-500:]}"
        )
    if not dst.exists():
        raise TranscodeError("ffmpeg가 출력 파일을 생성하지 않음")

    logger.info("H.264 재인코딩 완료 — %s → %s", src, dst)
