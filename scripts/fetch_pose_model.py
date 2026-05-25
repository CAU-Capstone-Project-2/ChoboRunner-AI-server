"""MediaPipe Pose Landmarker .task 모델 다운로드 자산.

Google MediaPipe 공식 float16 모델을 `assets/models/`로 다운로드한다.

사용:
    python scripts/fetch_pose_model.py                  # default: full
    python scripts/fetch_pose_model.py --model lite     # ~5.5 MB
    python scripts/fetch_pose_model.py --model heavy    # ~29 MB
    python scripts/fetch_pose_model.py --force          # 기존 파일 덮어쓰기
    python scripts/fetch_pose_model.py --output-dir custom_dir/

모델 사이즈 / 정확도 (Google MediaPipe 공식):
- lite:  ~5.5 MB, 가장 빠름, 정확도 lower (default in config.py)
- full:  ~9 MB,   중간 속도, 중간 정확도 (self-occluded landmark에서 lite 대비 ↑)
- heavy: ~29 MB,  가장 느림, 가장 정확
"""
from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

# cp949 콘솔에서 한국어 깨짐 방어
if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

DEFAULT_OUTPUT_DIR = Path("assets/models")


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """urllib.request.urlretrieve 진행률 표시 hook."""
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    pct = min(100.0, downloaded * 100.0 / total_size)
    total_mb = total_size / (1024 * 1024)
    done_mb = downloaded / (1024 * 1024)
    sys.stdout.write(f"\r  진행: {pct:5.1f}% ({done_mb:.2f} / {total_mb:.2f} MB)")
    sys.stdout.flush()


def fetch_model(model: str, output_dir: Path, force: bool) -> int:
    """모델 1개 다운로드. 반환: 0 성공, 1 실패."""
    if model not in MODEL_URLS:
        print(f"⚠️ unknown model: {model}", file=sys.stderr)
        return 1

    url = MODEL_URLS[model]
    filename = f"pose_landmarker_{model}.task"
    output_path = output_dir / filename

    if output_path.is_file() and not force:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"이미 박혀있음: {output_path} ({size_mb:.2f} MB)")
        print(f"  덮어쓰려면 --force 추가")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"다운로드 시작: {model}")
    print(f"  URL: {url}")
    print(f"  목적지: {output_path}")

    try:
        urllib.request.urlretrieve(url, str(output_path), _progress_hook)
        print()  # progress 줄바꿈
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✅ 다운로드 완료: {output_path} ({size_mb:.2f} MB)")
        return 0
    except urllib.error.URLError as e:
        print(f"\n⚠️ 다운로드 실패: {e}", file=sys.stderr)
        if output_path.is_file() and output_path.stat().st_size == 0:
            output_path.unlink()
        return 1
    except Exception as e:
        print(f"\n⚠️ 예기치 못한 오류: {e}", file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MediaPipe Pose Landmarker .task 모델 다운로드",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_URLS.keys()),
        default="full",
        help="다운로드할 모델 (default: full)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="이미 박힌 파일 덮어쓰기",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"출력 디렉토리 (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    return fetch_model(args.model, args.output_dir, args.force)


if __name__ == "__main__":
    sys.exit(main())
