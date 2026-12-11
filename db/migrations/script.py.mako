"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}
"""
from alembic import op
import sqlalchemy as sa
${imports if imports else ""}

# revision identifiers, used by Alembic (keep the id at 32 characters or less: the version table holds it in 32).
revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}
branch_labels = ${repr(branch_labels)}
depends_on = ${repr(depends_on)}


def schema_name():
    """The schema of the table is the schema that holds the version table. env.py checked that it is lab (or a pytest_ schema)."""
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    schema = schema_name()  # pass schema=schema to every op that makes or changes a table
    ${upgrades if upgrades else "pass"}


def downgrade():
    schema = schema_name()
    ${downgrades if downgrades else "pass"}
