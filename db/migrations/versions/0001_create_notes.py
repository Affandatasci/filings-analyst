"""create the table al_notes

Revision ID: 0001_create_notes
Revises: nothing (the first revision)

One review note on one piece of a filing: an id, the point id, the note and the time. The id is made by the database (an identity column).
Downgrade drops the table, and the notes in it go with it.
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_create_notes"
down_revision = None
branch_labels = None
depends_on = None


def schema_name():
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    op.create_table(
        "al_notes",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("point_id", sa.Text(), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("length(note) between 3 and 200", name="al_notes_note_length"),
        sa.UniqueConstraint("point_id", "note", name="al_notes_point_note_key"),
        schema=schema_name(),
    )


def downgrade():
    op.drop_table("al_notes", schema=schema_name())
