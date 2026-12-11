"""Turn 12: how Alembic finds the database, the schema and the model. Alembic runs this file for every command (upgrade, downgrade, current, history).

Three rules, the same as in the rest of db\\:
  1. The address comes from DATABASE_URL (config.py reads .env), or the lab hands over a connection. It is never written in this file.
  2. Only the schema lab is changed (the tests use a schema that starts with pytest_). Any other schema is refused before a statement runs.
  3. Only the table al_notes and the table of Alembic itself (alembic_version) are looked at. The other tables of the schema are left alone.
A schema other than lab can be asked for on the command line:  alembic -x schema=pytest_try upgrade head  (only a pytest_ schema is accepted).
"""
import logging
import sys
from pathlib import Path

from alembic import context
from alembic.util import CommandError
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.schema import CreateSchema

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from db import alembic_lab  # noqa: E402
from db import engine as dbengine  # noqa: E402

config = context.config
if not config.attributes.get("quiet"):  # the alembic command shows what it runs; db\\alembic_lab.py says it in its own words and sets quiet
    logging.basicConfig(format="{levelname} {name}: {message}", style="{", level=logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.INFO)
asked = config.attributes.get("schema") or context.get_x_argument(as_dictionary=True).get("schema") or alembic_lab.SCHEMA
try:
    schema = alembic_lab.check_schema(asked)
except ValueError as err:
    raise CommandError(str(err) + " (only lab, or a schema that starts with pytest_, is accepted)") from None
SETTINGS = dict(
    target_metadata=alembic_lab.model_metadata(schema),
    version_table_schema=schema,  # the revision of the database is written in schema.alembic_version, and the revisions read the schema from there
    include_schemas=True,
    include_name=alembic_lab.name_filter(schema),
    compare_type=True,
)


def migrate(connection):
    """Make the schema when it is not there yet, then run the revisions. The caller keeps the transaction: it is committed when the caller says so."""
    if schema not in inspect(connection).get_schema_names():
        connection.execute(CreateSchema(schema))
    context.configure(connection=connection, **SETTINGS)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_offline():
    """--sql: no database. Alembic only writes the SQL it would run."""
    context.configure(url=dbengine.DRIVER + "://", literal_binds=True, dialect_opts={"paramstyle": "named"}, **SETTINGS)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    given = config.attributes.get("connection")
    if given is not None:  # db\alembic_lab.py hands over its own connection (and its own transaction)
        migrate(given)
        return
    try:
        engine = dbengine.make_engine(dbengine.database_url(), read_only=False)
    except dbengine.DatabaseError as err:
        raise CommandError(str(err)) from None
    try:
        with engine.begin() as connection:  # begin() commits at the end, so a failed revision leaves nothing behind
            migrate(connection)
    except OperationalError as err:  # a lost or refused connection: one plain phrase, because the raw text holds the host and the user name
        raise CommandError(dbengine.describe_error(err)) from None
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
