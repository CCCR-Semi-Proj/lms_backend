import logging
import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import lru_cache

from boto3.session import Session
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

_log = logging.getLogger(__name__)
_STORAGE_ERRORS = (BotoCoreError, ClientError)


class ContentStorageError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def s3_client():
    return Session().client(
        "s3", config=Config(connect_timeout=3, read_timeout=10, retries={"mode": "standard", "total_max_attempts": 2})
    )


@contextmanager
def stage_markdown(key: str, body: str) -> Iterator[tuple[str, str]]:
    with stage_file(key, body.encode("utf-8"), "text/markdown; charset=utf-8") as result:
        yield result


@contextmanager
def stage_file(key: str, body: bytes, content_type: str) -> Iterator[tuple[str, str]]:
    bucket = os.getenv("LMS_CONTENT_BUCKET", "").strip()
    if not bucket:
        raise ContentStorageError("LMS_CONTENT_BUCKET is missing")
    try:
        client = s3_client()
        if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
            raise ContentStorageError("Content bucket versioning must be enabled")
        result = client.put_object(
            Bucket=bucket, Key=key, Body=body, ContentType=content_type,
        )
    except _STORAGE_ERRORS as exc:
        raise ContentStorageError("S3 upload failed") from exc
    version_id = result.get("VersionId")
    if not version_id or version_id == "null":
        raise ContentStorageError("S3 did not return an object version")
    try:
        yield bucket, version_id
    except Exception:
        # The caller commits outside this context. Only delete on a known pre-commit failure.
        try:
            client.delete_object(Bucket=bucket, Key=key, VersionId=version_id)
        except _STORAGE_ERRORS as exc:
            _log.error("S3 cleanup failed for %s/%s version %s: %s", bucket, key, version_id, type(exc).__name__)
        raise


def read_markdown(bucket: str, key: str, version_id: str) -> str:
    return read_file(bucket, key, version_id).decode("utf-8")


def read_file(bucket: str, key: str, version_id: str) -> bytes:
    result = s3_client().get_object(Bucket=bucket, Key=key, VersionId=version_id)
    with closing(result["Body"]) as body:
        return body.read()
