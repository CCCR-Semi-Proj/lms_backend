from pathlib import Path
import re

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

schema = context.get_x_argument(as_dictionary=True).get("schema", "public")
if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema):
    raise ValueError("Use a lowercase PostgreSQL identifier for -x schema.")

schema_setup = []
if schema != "public":
    schema_setup.append(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
schema_setup.append(f'SET LOCAL search_path TO "{schema}", public')


def run_migrations_offline() -> None:
    context.configure(
        dialect_name="postgresql",
        literal_binds=True,
        version_table_schema=schema,
    )
    with context.begin_transaction():
        for statement in schema_setup:
            context.execute(statement)
        context.run_migrations()


def run_migrations_online() -> None:
    # The psycopg driver uses the same PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD
    # environment variables as app.database.
    engine = create_engine("postgresql+psycopg://", poolclass=NullPool)
    try:
        with engine.begin() as connection:
            for statement in schema_setup:
                connection.exec_driver_sql(statement)
            context.configure(connection=connection, version_table_schema=schema)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
