"""fill kind from the text of the notes, then allow only three kinds

Revision ID: 0003_backfill_and_check
Revises: 0002_add_kind_and_index

A data migration: the notes that are already in the table get their kind from their text, and only then is the rule added, so no old note
can break it. The order matters. Downgrade removes the rule and leaves the values, because the old kind of each note is not known any more.
"""
from alembic import op
import sqlalchemy as sa

revision = "0003_backfill_and_check"
down_revision = "0002_add_kind_and_index"
branch_labels = None
depends_on = None


def schema_name():
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    schema = schema_name()
    notes = sa.table("al_notes", sa.column("kind", sa.Text()), sa.column("note", sa.Text()), schema=schema)
    op.execute(notes.update().where(notes.c.note.contains("right page")).values(kind="good_page"))
    op.execute(notes.update().where(notes.c.note.contains("wrong page")).values(kind="wrong_page"))
    op.create_check_constraint("al_notes_kind_values", "al_notes", "kind in ('wrong_page', 'good_page', 'other')", schema=schema)


def downgrade():
    op.drop_constraint("al_notes_kind_values", "al_notes", type_="check", schema=schema_name())
