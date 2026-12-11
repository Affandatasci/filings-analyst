"""Turn 5: psycopg2, the plain Postgres driver, step by step on two small tables of your own in the schema lab.

    python -m db.psycopg2_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.psycopg2_lab --clean     drop the two tables of this lab (lab.py_notes and lab.py_pages)

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. db\\sqlalchemy_lab.py teaches the same ideas with SQLAlchemy.

What each step shows, in the order it runs:
  1. A value goes in as a bound value (the %s marker and a tuple), never inside the text of the statement.
  2. A table name cannot be a bound value. psycopg2.sql.Identifier quotes it, so even a hostile name stays a name.
  3. INSERT ... RETURNING: the new id comes back in the same call (fetchone).
  4. execute_values: many records in one call. db\\pgvector.py copies the 11,164 pieces with the same helper.
  5. Nothing is kept until commit. rollback throws the work away.
  6. An error stops the transaction. Catch the exact error class, call rollback, and go on.
  7. A server side cursor reads a large table in chunks, so the whole table never sits in memory at once.
  8. A hostile text is stored as plain text, because it is a bound value.
Every statement is a fixed text. The only part that is ever put into a text is the schema name, and that goes through Identifier.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
TABLES = ("py_notes", "py_pages")

CREATE_SCHEMA = "create schema if not exists {schema}"
CREATE_NOTES = (
    "create table if not exists {schema}.py_notes ("
    "id bigint generated always as identity primary key, "
    "point_id text not null, "
    "note text not null check (length(note) between 3 and 200), "
    "created_at timestamptz not null default now(), "
    "unique (point_id, note))"
)
CREATE_PAGES = "create table if not exists {schema}.py_pages (id integer primary key, doc text not null, page integer not null)"
COUNT_NOTES = "select count(*) from {schema}.py_notes"
COUNT_FOR_POINT = "select count(*) from {schema}.py_notes where point_id = %s"
INSERT_RETURNING = (
    "insert into {schema}.py_notes (point_id, note) values (%s, %s) "
    "on conflict (point_id, note) do update set note = excluded.note returning id, created_at"
)
INSERT_PLAIN = "insert into {schema}.py_notes (point_id, note) values (%s, %s)"
INSERT_MANY = "insert into {schema}.py_notes (point_id, note) values %s on conflict (point_id, note) do nothing"
INSERT_PAGES = (
    "insert into {schema}.py_pages (id, doc, page) "
    "select g, 'doc_' || (g / 100)::text, g - (g / 100) * 100 from generate_series(1, 5000) as g "
    "on conflict (id) do nothing"
)
READ_PAGES = "select id, page from {schema}.py_pages order by id"
READ_NOTE = "select note from {schema}.py_notes where point_id = %s and note = %s"
DROP_TABLE = "drop table if exists {schema}.{name}"


def check_schema(schema):
    """The lab writes only into the schema lab (the tests use a schema that starts with pytest_). Anything else is refused."""
    if schema != SCHEMA and not re.fullmatch(r"pytest_[a-z0-9_]{1,40}", schema or ""):
        raise ValueError("this lab writes only into the schema lab")
    return schema


def fill(template, schema, **names):
    """The statement text with the schema (and a table name, when one is given) quoted as identifiers. The values still go in as bound values."""
    from psycopg2 import sql

    return sql.SQL(template).format(schema=sql.Identifier(check_schema(schema)), **{key: sql.Identifier(value) for key, value in names.items()})


def connect(url=None):
    """A psycopg2 connection to DATABASE_URL (or to url). The address is turned from the SQLAlchemy form into the plain form that psycopg2 reads."""
    import psycopg2

    address = dbengine.normalize_url(url if url is not None else dbengine.database_url())
    if not address:
        raise dbengine.DatabaseError("DATABASE_URL is not set. Put it in .env (laptop).")
    return psycopg2.connect(address.replace(dbengine.DRIVER + "://", "postgresql://", 1), **dbengine.connect_arguments(address))


def count_notes(cursor, schema):
    statement = fill(COUNT_NOTES, schema)
    cursor.execute(statement)
    return cursor.fetchone()[0]


def prepare(connection, schema):
    cursor = connection.cursor()
    for template in (CREATE_SCHEMA, CREATE_NOTES, CREATE_PAGES):
        statement = fill(template, schema)
        cursor.execute(statement)
    connection.commit()
    cursor.close()


def step_1_bound_values(connection, schema, say):
    cursor = connection.cursor()
    statement = fill(COUNT_FOR_POINT, schema)
    cursor.execute(statement, ("p-not-there",))
    found = cursor.fetchone()[0]
    connection.commit()
    say("1. bound value: counted the notes of one point id with the %s marker and a tuple. Found " + str(found) + ". The value never touched the text of the statement.")
    return {"count_for_unknown_point": found}


def step_2_identifier(connection, schema, say):
    from psycopg2 import sql

    plain = sql.Identifier("py_notes").as_string(connection)
    hostile = sql.Identifier('x"; drop table lab.py_notes; --').as_string(connection)
    say("2. identifier: py_notes is written as " + plain + " and a hostile name is written as " + hostile + ". The quotes keep it one name.")
    return {"plain": plain, "hostile": hostile}


def step_3_insert_returning(connection, schema, say):
    cursor = connection.cursor()
    statement = fill(INSERT_RETURNING, schema)
    cursor.execute(statement, ("p1", "first note from psycopg2"))
    new_id, created = cursor.fetchone()
    connection.commit()
    say("3. RETURNING: the insert gave back id " + str(new_id) + " and the time " + created.isoformat(timespec="seconds") + " in the same call.")
    return {"id": new_id, "created": created}


def step_4_execute_values(connection, schema, say):
    from psycopg2.extras import execute_values

    cursor = connection.cursor()
    statement = fill(INSERT_MANY, schema)
    records = [(f"p{number}", f"bulk note {number}") for number in range(1, 101)]
    execute_values(cursor, statement, records, page_size=40)
    connection.commit()
    total = count_notes(cursor, schema)
    say("4. execute_values: 100 notes sent in 3 calls (40 at a time). The table holds " + str(total) + " notes now.")
    return {"notes": total}


def step_5_commit_and_rollback(connection, schema, say):
    cursor = connection.cursor()
    before = count_notes(cursor, schema)
    statement = fill(INSERT_PLAIN, schema)
    cursor.execute(statement, ("p999", "a note that is thrown away"))
    inside = count_notes(cursor, schema)
    connection.rollback()
    after = count_notes(cursor, schema)
    connection.commit()
    say("5. rollback: " + str(before) + " notes before, " + str(inside) + " inside the transaction, " + str(after) + " after rollback. Nothing was kept.")
    return {"before": before, "inside": inside, "after": after}


def step_6_errors(connection, schema, say):
    from psycopg2 import errors

    cursor = connection.cursor()
    statement = fill(INSERT_PLAIN, schema)
    caught = []
    for point_id, note in (("p1", "first note from psycopg2"), ("p2", "x")):  # the same note twice, then a note that is too short
        try:
            cursor.execute(statement, (point_id, note))
        except (errors.UniqueViolation, errors.CheckViolation) as err:
            caught.append(type(err).__name__)
            connection.rollback()  # after an error the transaction is dead until a rollback
    cursor.execute(fill(COUNT_NOTES, schema))
    still_works = cursor.fetchone()[0] > 0
    connection.commit()
    say("6. errors: caught " + " and ".join(caught) + ", called rollback each time, and the connection still works: " + ("yes" if still_works else "no") + ".")
    return {"caught": caught, "still_works": still_works}


def step_7_server_side_cursor(connection, schema, say):
    cursor = connection.cursor()
    statement = fill(INSERT_PAGES, schema)
    cursor.execute(statement)
    connection.commit()
    named = connection.cursor(name="lab_py_pages")  # a name makes it a server side cursor: the records stay in Postgres until they are asked for
    statement = fill(READ_PAGES, schema)
    named.execute(statement)
    total, chunks = 0, 0
    while True:
        chunk = named.fetchmany(1000)
        if not chunk:
            break
        chunks += 1
        total += len(chunk)
    named.close()
    connection.commit()
    say("7. server side cursor: read " + str(total) + " records in " + str(chunks) + " chunks of 1000, never all at once.")
    return {"records": total, "chunks": chunks}


def step_8_hostile_text(connection, schema, say):
    cursor = connection.cursor()
    hostile = "x'); drop table " + schema + ".py_notes; --"
    statement = fill(INSERT_RETURNING, schema)
    cursor.execute(statement, ("p-hostile", hostile))
    cursor.fetchone()
    statement = fill(READ_NOTE, schema)
    cursor.execute(statement, ("p-hostile", hostile))
    stored = cursor.fetchone()[0]
    total = count_notes(cursor, schema)
    connection.commit()
    say("8. hostile text: stored as plain text (" + stored + "). The table is still there with " + str(total) + " notes.")
    return {"stored": stored, "same": stored == hostile, "notes": total}


STEPS = (step_1_bound_values, step_2_identifier, step_3_insert_returning, step_4_execute_values,
         step_5_commit_and_rollback, step_6_errors, step_7_server_side_cursor, step_8_hostile_text)


def run(connection, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    prepare(connection, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(connection, schema, say)
    return found


def clean(connection, schema=SCHEMA):
    """Drop the two tables of this lab. Nothing else."""
    cursor = connection.cursor()
    for name in TABLES:
        statement = fill(DROP_TABLE, schema, name=name)
        cursor.execute(statement)
    connection.commit()
    cursor.close()


def main(argv=None, connection=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="psycopg2, step by step, on two small tables in the schema lab (Turn 5).")
    parser.add_argument("--clean", action="store_true", help="drop lab.py_notes and lab.py_pages")
    args = parser.parse_args(argv)
    print(FLAGS)
    own = connection is None
    try:
        if own:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            connection = connect()
        if args.clean:
            clean(connection)
            print("Dropped lab.py_notes and lab.py_pages.")
            return 0
        run(connection)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.py_notes order by id limit 10;")
        print("Take it away again with:  python -m db.psycopg2_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    finally:
        if own and connection is not None:
            connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
