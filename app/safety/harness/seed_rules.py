"""하네스 초기 규칙 등록 명령어. 자동으로 실행되지 않는다.

    uv run --locked python -m app.safety.harness.seed_rules

DB에 버전이 없는 규칙에만 초기 버전 1을 넣고 config.seed 감사 로그를 같은 트랜잭션에 남긴다.
기존 규칙과 운영값은 바꾸지 않는다. 연결 정보는 app.database와 같은 PG* 환경 변수를 쓴다.
"""

import argparse
import re
import secrets
from datetime import UTC, datetime

import psycopg

from app.backend.auth.accounts import use_auth_schema
from app.safety.harness.store import seed_initial_rules

_REQUEST_ID = re.compile(r"req_[A-Za-z0-9]{16}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register initial LMS harness rules that are missing from the DB.")
    parser.add_argument("--request-id", default=None, help="req_ + 16 characters. Generated when omitted.")
    args = parser.parse_args()
    request_id = args.request_id or f"req_{secrets.token_hex(8)}"
    if not _REQUEST_ID.fullmatch(request_id):
        parser.error("--request-id must be req_ followed by 16 letters or digits.")

    with psycopg.connect(connect_timeout=5) as db:
        use_auth_schema(db)
        inserted = seed_initial_rules(db, now=datetime.now(UTC), request_id=request_id)

    if inserted:
        print(f"Registered {len(inserted)} harness rules: {', '.join(inserted)} (request_id={request_id}).")
    else:
        print("All harness rules already exist. Nothing changed.")


if __name__ == "__main__":
    main()
