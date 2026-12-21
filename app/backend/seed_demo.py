"""Create the LMS demo accounts and sample learning data on demand."""

import argparse
import json
import os

import psycopg
from psycopg.types.json import Jsonb

from app.backend.auth.accounts import use_auth_schema
from app.backend.auth.security import password_hash

_ACCOUNTS = (
    ("demo-admin", "데모 관리자", "admin"),
    ("demo-instructor", "데모 강사", "instructor"),
    ("demo-learner-1", "데모 수강생 1", "learner"),
    ("demo-learner-2", "데모 수강생 2", "learner"),
    ("demo-learner-3", "데모 수강생 3", "learner"),
)
_COURSE_ID = "demo-aws-basics"
_COURSE_TITLE = "AWS 기초 데모"
_S3_UNIT = "demo-aws-s3"
_IAM_UNIT = "demo-aws-iam"
_S3_INTRO = "demo-aws-s3-intro"
_S3_VERSIONING = "demo-aws-s3-versioning"

_UNITS = (
    (_S3_UNIT, _COURSE_ID, 1, "S3 객체 스토리지", "버킷, 객체, 버전 관리를 배웁니다."),
    (_IAM_UNIT, _COURSE_ID, 2, "IAM 권한", "역할과 정책을 배웁니다."),
)
_SECTIONS = (
    (_S3_INTRO, _S3_UNIT, "intro", 1, "lesson", "버킷과 객체",
     "S3는 데이터를 객체로 저장합니다. 버킷은 객체를 담으며, 객체 키는 버킷 안에서 객체를 식별합니다."),
    (_S3_VERSIONING, _S3_UNIT, "versioning", 2, "lesson", "버전 관리",
     "버전 관리를 켜면 같은 키에 새 객체를 저장해도 이전 객체 버전을 조회할 수 있습니다."),
    ("demo-aws-iam-role", _IAM_UNIT, "role", 1, "lesson", "IAM 역할",
     "애플리케이션은 IAM 역할을 맡아 임시 자격 증명으로 AWS 리소스에 접근할 수 있습니다."),
    ("demo-aws-iam-policy", _IAM_UNIT, "policy", 2, "lesson", "최소 권한",
     "정책에는 작업에 필요한 권한을 추가합니다. 가능한 경우 작업 유형과 대상 리소스를 좁힙니다."),
)
_COMPLETIONS = (
    ("demo-learner-1", _S3_INTRO),
    ("demo-learner-1", _S3_VERSIONING),
    ("demo-learner-2", _S3_INTRO),
)
_MCQ = (
    ("demo-aws-s3-mcq-1", _S3_UNIT, "버킷 안에서 S3 객체를 식별하는 값은?",
     Jsonb(["객체 키", "가용 영역", "IAM 역할", "보안 그룹"]), 0, "객체 키는 버킷 안의 객체를 식별합니다."),
    ("demo-aws-s3-mcq-2", _S3_UNIT, "같은 S3 키의 이전 객체 버전을 보관하는 기능은?",
     Jsonb(["전송 가속", "버전 관리", "수명 주기 만료", "정적 웹 사이트 호스팅"]), 1,
     "버전 관리를 사용하면 같은 객체 키의 여러 버전을 보관할 수 있습니다."),
    ("demo-aws-iam-mcq-1", _IAM_UNIT, "애플리케이션에 AWS 권한을 부여하는 방법으로 적절한 것은?",
     Jsonb(["루트 계정 공유", "소스에 액세스 키 추가", "필요한 권한을 가진 IAM 역할 사용", "모든 권한 허용"]),
     2, "필요한 권한을 담은 IAM 역할을 사용하면 임시 자격 증명으로 접근할 수 있습니다."),
)


class DemoSeedError(RuntimeError):
    pass


def read_passwords() -> dict[str, str]:
    try:
        passwords = json.loads(os.environ.get("LMS_DEMO_PASSWORDS", ""))
    except ValueError:
        raise DemoSeedError("LMS_DEMO_PASSWORDS must contain a JSON object with the five demo account IDs.") from None
    account_ids = {user_id for user_id, _, _ in _ACCOUNTS}
    if not isinstance(passwords, dict) or passwords.keys() != account_ids:
        raise DemoSeedError("LMS_DEMO_PASSWORDS must contain a JSON object with the five demo account IDs.")
    if any(not isinstance(value, str) or not value.strip() for value in passwords.values()):
        raise DemoSeedError("Each demo account requires a nonempty password.")
    if len(set(passwords.values())) != len(account_ids):
        raise DemoSeedError("Use a different password for each demo account.")
    return passwords


def seed_demo(db: psycopg.Connection, passwords: dict[str, str]) -> int:
    created_accounts = 0
    with db.transaction():
        use_auth_schema(db)
        for user_id, name, role in _ACCOUNTS:
            email = f"{user_id}@lms.test"
            inserted = db.execute(
                """
                INSERT INTO users (user_id, email, name, role, password_hash)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING
                RETURNING user_id
                """,
                (user_id, email, name, role, password_hash.hash(passwords[user_id])),
            ).fetchone()
            if inserted is not None:
                created_accounts += 1
            elif db.execute(
                "SELECT 1 FROM users WHERE user_id = %s AND email = %s AND role = %s FOR SHARE",
                (user_id, email, role),
            ).fetchone() is None:
                raise DemoSeedError(f"An existing account conflicts with demo account {user_id}.")

        db.execute(
            "INSERT INTO courses (course_id, title) VALUES (%s, %s) ON CONFLICT (course_id) DO NOTHING",
            (_COURSE_ID, _COURSE_TITLE),
        )
        with db.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO course_memberships (user_id, course_id) VALUES (%s, %s)
                ON CONFLICT (user_id, course_id) DO NOTHING
                """,
                [(user_id, _COURSE_ID) for user_id, _, role in _ACCOUNTS if role != "admin"],
            )
            cursor.executemany(
                """
                INSERT INTO units (unit_id, course_id, sort_order, title, summary)
                VALUES (%s, %s, %s, %s, %s) ON CONFLICT (unit_id) DO NOTHING
                """,
                _UNITS,
            )
            cursor.executemany(
                """
                INSERT INTO sections (section_id, unit_id, key, sort_order, kind, title, body)
                VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (section_id) DO NOTHING
                """,
                _SECTIONS,
            )
            cursor.executemany(
                """
                INSERT INTO section_completions (user_id, section_id, completed_at)
                VALUES (%s, %s, clock_timestamp()) ON CONFLICT (user_id, section_id) DO NOTHING
                """,
                _COMPLETIONS,
            )
            cursor.executemany(
                """
                INSERT INTO questions (
                    question_id, unit_id, question_type, prompt, difficulty, max_score,
                    source_refs, choices, correct_choice, explanation
                )
                VALUES (%s, %s, 'mcq', %s, 'easy', 1, '[]'::jsonb, %s, %s, %s)
                ON CONFLICT (question_id) DO NOTHING
                """,
                _MCQ,
            )
        db.execute(
            """
            INSERT INTO questions (question_id, unit_id, question_type, prompt, difficulty, max_score, source_refs, rubric)
            VALUES ('demo-aws-s3-essay-1', %s, 'essay', %s, 'medium', 2, '[]'::jsonb, %s)
            ON CONFLICT (question_id) DO NOTHING
            """,
            (
                _S3_UNIT,
                "S3 버전 관리를 활성화한 버킷에서 같은 키로 새 객체를 올리면 이전 버전은 어떻게 되나요?",
                Jsonb([{
                    "rubricId": "demo-s3-retention",
                    "criterion": "이전 객체 버전이 보존된다고 설명",
                    "points": 2,
                    "strict": ["보존됩니다", "유지됩니다", "남아 있습니다"],
                }]),
            ),
        )
    return created_accounts


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the LMS demo database using LMS_DEMO_PASSWORDS.")
    parser.parse_args()
    try:
        passwords = read_passwords()
        with psycopg.connect(connect_timeout=5) as db:
            created_accounts = seed_demo(db, passwords)
    except DemoSeedError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Demo data ready. Created {created_accounts} account(s).")


if __name__ == "__main__":
    main()
