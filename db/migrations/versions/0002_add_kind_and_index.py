"""add the column kind and an index on it

Revision ID: 0002_add_kind_and_index
Revises: 0001_create_notes

A new column that must not be empty needs a default, or the notes that are already there would break the rule. The default is other.
Downgrade drops the index and then the column, and the values in the column are lost.
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_add_kind_and_index"
down_revision = "0001_create_notes"
branch_labels = None
depends_on = None


def schema_name():
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    schema = schema_name()
    op.add_column("al_notes", sa.Column("kind", sa.Text(), nullable=False, server_default="other"), schema=schema)
    op.create_index("al_notes_kind_idx", "al_notes", ["kind"], schema=schema)


def downgrade():
    schema = schema_name()
    op.drop_index("al_notes_kind_idx", table_name="al_notes", schema=schema)
    op.drop_column("al_notes", "kind", schema=schema)
