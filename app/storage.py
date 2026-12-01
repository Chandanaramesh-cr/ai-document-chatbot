"""
Document Storage
Keeps the original uploaded files. Uses AWS S3 when S3_BUCKET is set,
otherwise falls back to a local uploads/ folder so the project runs
without an AWS account.

Originals are stored separately from the search index, so the index
can always be rebuilt from the source files.
"""

import os
import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

LOCAL_UPLOAD_DIR = "uploads"


class DocumentStorage:
    def __init__(self, bucket: str | None = None, prefix: str = "documents/"):
        self.bucket = bucket if bucket is not None else os.getenv("S3_BUCKET")
        self.prefix = prefix
        self.local_dir = Path(LOCAL_UPLOAD_DIR)
        self._s3 = None

        if self.bucket:
            import boto3  # only needed when S3 is actually used

            self._s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))
            logger.info(f"Storage: S3 bucket '{self.bucket}'")
        else:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Storage: local folder '{self.local_dir}'")

    @property
    def backend(self) -> str:
        return "s3" if self._s3 else "local"

    def save(self, filename: str, data: bytes) -> str:
        """Store a file and return where it went (s3:// URI or local path)."""
        safe_name = Path(filename).name  # drop any folder parts from the name
        if self._s3:
            key = f"{self.prefix}{safe_name}"
            self._s3.put_object(Bucket=self.bucket, Key=key, Body=data)
            return f"s3://{self.bucket}/{key}"

        path = self.local_dir / safe_name
        path.write_bytes(data)
        return str(path)

    def list_files(self) -> List[str]:
        if self._s3:
            response = self._s3.list_objects_v2(Bucket=self.bucket, Prefix=self.prefix)
            return [obj["Key"][len(self.prefix):] for obj in response.get("Contents", [])]
        return sorted(p.name for p in self.local_dir.iterdir() if p.is_file())
