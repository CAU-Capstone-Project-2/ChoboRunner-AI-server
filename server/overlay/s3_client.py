"""S3 영상 입출력 클라이언트 (영상 오버레이 설계 §4.2).

원본 영상 다운로드 + 오버레이 결과 업로드만 담당하는 얇은 boto3 래퍼다.
자격증명은 boto3 기본 자격증명 체인(운영 EC2의 IAM instance role 권장)으로
해결하므로 본 모듈은 access key를 다루지 않는다.

⚠️ 의료 로직 0줄 — I/O 전용. 합성 로직은 ``server.overlay.service``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from choborunner_ai.config import S3Config

logger = logging.getLogger(__name__)


class S3TransferError(RuntimeError):
    """S3 download/upload 실패 — 호출자가 500으로 매핑한다."""


class OverlayS3Client:
    """오버레이 입출력용 S3 클라이언트.

    앱 lifespan에서 1회 생성해 ``app.state``에 보관하고 요청마다 공유한다
    (boto3 client는 thread-safe).

    Attributes:
        bucket: 원본·오버레이 영상이 모두 저장되는 버킷 이름.
    """

    def __init__(self, cfg: S3Config) -> None:
        """boto3 S3 client 생성.

        Args:
            cfg: S3 버킷·리전·엔드포인트 설정.
        """
        self.bucket = cfg.bucket
        self._client = boto3.client(
            "s3",
            region_name=cfg.region,
            endpoint_url=cfg.endpoint_url,
        )

    def _require_bucket(self) -> None:
        """버킷명 미설정 가드 — env CHOBO_S3__BUCKET 미주입 시 즉시 실패."""
        if not self.bucket:
            raise S3TransferError(
                "S3 버킷명이 비어 있음 — env CHOBO_S3__BUCKET 주입 필요"
            )

    def download(self, key: str, dest: Path) -> None:
        """S3 객체를 로컬 파일로 다운로드.

        Args:
            key: 원본 영상 S3 객체 key.
            dest: 저장할 로컬 경로. 부모 디렉토리는 호출자가 보장한다.

        Raises:
            S3TransferError: 버킷 미설정, 객체 부재, 네트워크·권한 오류.
        """
        self._require_bucket()
        try:
            self._client.download_file(self.bucket, key, str(dest))
        except (BotoCoreError, ClientError) as exc:
            raise S3TransferError(
                f"S3 다운로드 실패 (bucket={self.bucket}, key={key}): {exc}"
            ) from exc
        logger.info("S3 다운로드 완료 — key=%s → %s", key, dest)

    def upload(
        self, src: Path, key: str, content_type: str = "video/mp4"
    ) -> None:
        """로컬 파일을 S3 객체로 업로드.

        Args:
            src: 업로드할 로컬 파일 경로.
            key: 대상 S3 객체 key.
            content_type: 객체 Content-Type. 오버레이 결과는 mp4.

        Raises:
            S3TransferError: 버킷 미설정, 네트워크·권한 오류.
        """
        self._require_bucket()
        try:
            self._client.upload_file(
                str(src),
                self.bucket,
                key,
                ExtraArgs={"ContentType": content_type},
            )
        except (BotoCoreError, ClientError) as exc:
            raise S3TransferError(
                f"S3 업로드 실패 (bucket={self.bucket}, key={key}): {exc}"
            ) from exc
        logger.info("S3 업로드 완료 — %s → key=%s", src, key)
