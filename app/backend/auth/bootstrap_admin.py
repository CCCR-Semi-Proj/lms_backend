import argparse
import warnings
from getpass import GetPassWarning, getpass

import psycopg

from app.backend.auth.accounts import use_auth_schema
from app.backend.auth.security import password_hash


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the initial LMS administrator.")
    parser.add_argument("--id", default="u-admin-1")
    parser.add_argument("--email", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    user_id, email, name = (value.strip() for value in (args.id, args.email, args.name))
    if not all((user_id, email, name)):
        parser.error("ID, email and name must be nonempty.")

    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        try:
            password = getpass("Admin password: ")
            confirmation = getpass("Confirm password: ")
        except (EOFError, GetPassWarning):
            parser.error("Run this command in an interactive terminal that can hide passwords.")

    if not password.strip() or password != confirmation:
        parser.error("Enter a nonempty matching password.")

    with psycopg.connect(connect_timeout=5) as db:
        use_auth_schema(db)
        row = db.execute(
            """
            INSERT INTO users (user_id, email, name, role, password_hash)
            VALUES (%s, %s, %s, 'admin', %s)
            ON CONFLICT DO NOTHING
            RETURNING user_id
            """,
            (user_id, email, name, password_hash.hash(password)),
        ).fetchone()

    if row is None:
        parser.exit(1, "An account with that ID or email already exists.\n")
    print(f"Created administrator {user_id}.")


if __name__ == "__main__":
    main()
