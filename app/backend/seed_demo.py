"""Create the LMS demo accounts on demand. Courses and learning data are managed by the administrator."""

import argparse
import json
import os

import psycopg

from app.backend.auth.accounts import use_auth_schema
from app.backend.auth.security import password_hash

_ACCOUNTS = (
    ("demo-admin", "데모 관리자", "admin"),
    ("demo-instructor", "데모 강사", "instructor"),
    ("demo-learner-1", "데모 수강생 1", "learner"),
    ("demo-learner-2", "데모 수강생 2", "learner"),
    ("demo-learner-3", "데모 수강생 3", "learner"),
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
    return created_accounts


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the LMS demo accounts using LMS_DEMO_PASSWORDS.")
    parser.parse_args()
    try:
        passwords = read_passwords()
        with psycopg.connect(connect_timeout=5) as db:
            created_accounts = seed_demo(db, passwords)
    except DemoSeedError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Demo accounts ready. Created {created_accounts} account(s).")


if __name__ == "__main__":
    main()
