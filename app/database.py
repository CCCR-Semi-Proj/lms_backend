from collections.abc import Iterator
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def initialize(db: psycopg.Connection) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS courses (
            id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            title VARCHAR(150) NOT NULL
        )
    """)


def get_db() -> Iterator[psycopg.Connection]:
    with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
        yield db


if __name__ == "__main__":
    with psycopg.connect(connect_timeout=5) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        initialize(db)
