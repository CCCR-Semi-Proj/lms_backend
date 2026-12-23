"""Allow units to be deactivated without removing their history."""

from alembic import op

revision = "0011_unit_active"
down_revision = "0010_unit_question_lookup"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE units ADD COLUMN is_active boolean NOT NULL DEFAULT true")


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM units WHERE NOT is_active) THEN
            RAISE EXCEPTION 'Cannot remove unit active state while inactive units exist';
        END IF;
    END $$""")
    op.execute("ALTER TABLE units DROP COLUMN is_active")
