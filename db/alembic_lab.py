"""Turn 12: Alembic, step by step, on one small table of your own, lab.al_notes. Alembic changes the shape of a database in numbered steps (revisions) that can be run forward and backward.

    python -m db.alembic_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.alembic_lab --clean     drop lab.al_notes and lab.alembic_version

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. It needs one library:  pip install alembic
db\\schema.sql is still how the real tables are made. This lab is where I learn what a migration tool does, on a table that can be thrown away.
The revisions are in db\\migrations\\versions: 0001 makes the table, 0002 adds a column and an index, 0003 fills the column from the text of the notes and adds a rule.
The same revisions run from the command line too (see alembic.ini):  alembic upgrade head

What each step shows, in the order it runs:
  1. The history: the revisions in order, read from the files. Nothing is run.
  2. upgrade to the first revision: the table is made, and Alembic writes the revision in lab.alembic_version. Three notes are added by hand.
  3. upgrade to head: the next two revisions run. A column and an index are added, the old notes get their kind from their text, and a rule is added.
  4. check: the database is compared with the model in this file (autogenerate). No difference. Then a column is added by hand and the difference is seen.
  5. downgrade by one: only the last revision is undone. The rule goes, the data stays.
  6. downgrade to base and up again: a downgrade that drops a table drops the data too.
  7. sql only: Alembic writes the SQL of all revisions without a database and runs none of it.
  8. stamp: tell Alembic where a database is without running anything (how a database that exists already is taken over).
Every step is one transaction: all of it is kept, or none of it. Postgres can undo even a change of the shape of a table.
"""
import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, CheckConstraint, Column, DateTime, Identity, Index, MetaData, String, Table, Text, UniqueConstraint, func, insert, inspect, select  # noqa: E402

from db import engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "lab"
TABLE = "al_notes"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
FIRST, SECOND, HEAD = "0001_create_notes", "0002_add_kind_and_index", "0003_backfill_and_check"
NOTES = (
    {"point_id": "p1", "note": "right page for the capex question"},
    {"point_id": "p2", "note": "wrong page: this is the notes section"},
    {"point_id": "p3", "note": "page looked fine to me"},
)


# ---------- the model: what the table should look like after the last revision ----------

def model_metadata(schema=SCHEMA):
    """The table al_notes as it should be after the last revision. Autogenerate compares the database with this. The schema is checked first."""
    metadata = MetaData()
    Table(
        TABLE, metadata,
        Column("id", BigInteger, Identity(), primary_key=True),
        Column("point_id", Text, nullable=False),
        Column("note", Text, nullable=False),
        Column("kind", Text, nullable=False, server_default="other"),
        Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
        CheckConstraint("length(note) between 3 and 200", name="al_notes_note_length"),
        CheckConstraint("kind in ('wrong_page', 'good_page', 'other')", name="al_notes_kind_values"),
        UniqueConstraint("point_id", "note", name="al_notes_point_note_key"),
        Index("al_notes_kind_idx", "kind"),
        schema=check_schema(schema),
    )
    return metadata


def note_table(schema=SCHEMA):
    return model_metadata(schema).tables[schema + "." + TABLE]


def version_table(schema=SCHEMA):
    """The table where Alembic writes the revision a database is at."""
    return Table("alembic_version", MetaData(), Column("version_num", String(32), nullable=False, primary_key=True), schema=check_schema(schema))


def name_filter(schema):
    """For autogenerate: look only at the schema asked for and, in it, only at the table al_notes. The other tables of the schema are not ours."""

    def include_name(name, type_, parent_names):
        if type_ == "schema":
            return name == schema
        if type_ == "table":
            return name == TABLE
        return True

    return include_name


# ---------- helpers ----------

def make_config(schema, connection=None):
    """The Alembic settings: alembic.ini, with the folder of the revisions given as a full path (so it works from any folder)."""
    from alembic.config import Config

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "db" / "migrations").replace(chr(37), chr(37) * 2))
    config.attributes["schema"] = check_schema(schema)
    config.attributes["quiet"] = True  # env.py then does not switch on the logging of the alembic command
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def revisions(schema=SCHEMA):
    """[(revision, the one before it, what it does)], oldest first, read from the files in db\\migrations\\versions."""
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(make_config(schema))
    return [(item.revision, item.down_revision, " ".join((item.doc or "").split())) for item in reversed(list(script.walk_revisions()))]


def current(engine, schema=SCHEMA):
    """The revision written in schema.alembic_version, or None when the database has none."""
    from alembic.runtime.migration import MigrationContext

    with engine.connect() as connection:
        return MigrationContext.configure(connection, opts={"version_table_schema": check_schema(schema)}).get_current_revision()


def go(engine, schema, name, revision, **options):
    """Run one Alembic command (upgrade, downgrade or stamp) in one transaction."""
    from alembic import command

    with engine.begin() as connection:
        getattr(command, name)(make_config(schema, connection), revision, **options)


def columns(engine, schema=SCHEMA):
    return [item["name"] for item in inspect(engine).get_columns(TABLE, schema=schema)]


def rules(engine, schema=SCHEMA):
    """The names of the CHECK rules of the table."""
    return sorted(item["name"] for item in inspect(engine).get_check_constraints(TABLE, schema=schema))


def index_names(engine, schema=SCHEMA):
    """The names of the indexes that were made as indexes (the one behind the UNIQUE rule is not counted: it comes with the rule)."""
    return sorted(item["name"] for item in inspect(engine).get_indexes(TABLE, schema=schema) if not item.get("duplicates_constraint"))


def has_table(engine, schema=SCHEMA):
    return inspect(engine).has_table(TABLE, schema=schema)


def add_notes(engine, schema=SCHEMA):
    with engine.begin() as connection:
        connection.execute(insert(note_table(schema)), list(NOTES))


def kinds(engine, schema=SCHEMA):
    table = note_table(schema)
    with engine.connect() as connection:
        return {note: kind for note, kind in connection.execute(select(table.c.note, table.c.kind).order_by(table.c.id))}


def differences(engine, schema=SCHEMA):
    """What autogenerate finds when it compares the database with the model, as short texts such as 'remove_column scratch'. An empty list means they agree."""
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"compare_type": True, "include_schemas": True, "include_name": name_filter(schema), "version_table_schema": schema}
        )
        found = compare_metadata(context, model_metadata(schema))
    texts = []
    for item in found:
        for part in item if isinstance(item, list) else [item]:
            subject = part[3] if len(part) > 3 and hasattr(part[3], "name") else part[1] if hasattr(part[1], "name") else part[-1]
            texts.append(str(part[0]) + " " + str(getattr(subject, "name", subject)))
    return texts


def change_by_hand(engine, schema, add):
    """Add (or remove) a column called scratch with Alembic's own operations, outside any revision: the kind of change that makes a database drift away from its model."""
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    with engine.begin() as connection:
        operations = Operations(MigrationContext.configure(connection))
        if add:
            operations.add_column(TABLE, Column("scratch", Text()), schema=schema)
        else:
            operations.drop_column(TABLE, "scratch", schema=schema)


def sql_only(schema=SCHEMA):
    """The SQL of all revisions as text. Nothing connects to a database."""
    from alembic import command

    config = make_config(schema)
    config.output_buffer = io.StringIO()
    command.upgrade(config, "base:head", sql=True)
    return config.output_buffer.getvalue()


# ---------- the eight steps ----------

def step_1_history(engine, schema, say):
    found = revisions(schema)
    say("1. history: " + str(len(found)) + " revisions, oldest first: " + "; ".join(number + " (" + what + ")" for number, _, what in found) + ". Nothing was run: the files were only read.")
    return {"revisions": [number for number, _, _ in found], "chain": [before for _, before, _ in found]}


def step_2_first_revision(engine, schema, say):
    go(engine, schema, "upgrade", FIRST)
    found = {"current": current(engine, schema), "columns": columns(engine, schema)}
    add_notes(engine, schema)
    say("2. upgrade to the first revision: lab.alembic_version says " + str(found["current"]) + ", and the table has the columns " + ", ".join(found["columns"]) + ". Three notes were added by hand.")
    return found


def step_3_upgrade_to_head(engine, schema, say):
    go(engine, schema, "upgrade", "head")
    found = {"current": current(engine, schema), "columns": columns(engine, schema), "rules": rules(engine, schema), "indexes": index_names(engine, schema), "kinds": kinds(engine, schema)}
    say("3. upgrade to head: now at " + str(found["current"]) + ". New column kind and its index (" + ", ".join(found["indexes"]) + "), a rule on kind (" + ", ".join(found["rules"]) + "). "
        "The three old notes got their kind from their text, in order: " + ", ".join(found["kinds"].values()) + ".")
    return found


def step_4_check_for_drift(engine, schema, say):
    agree = differences(engine, schema)
    change_by_hand(engine, schema, add=True)
    drift = differences(engine, schema)
    change_by_hand(engine, schema, add=False)
    after = differences(engine, schema)
    say("4. check: the database and the model have " + str(len(agree)) + " differences. After a column was added by hand the check says: " + ", ".join(drift) + ". The column was dropped again: " + str(len(after)) + " differences.")
    return {"agree": agree, "drift": drift, "after": after}


def step_5_downgrade_one(engine, schema, say):
    go(engine, schema, "downgrade", "-1")
    found = {"current": current(engine, schema), "rules": rules(engine, schema), "kinds": kinds(engine, schema)}
    say("5. downgrade by one: now at " + str(found["current"]) + ". The rule on kind is gone (rules left: " + ", ".join(found["rules"]) + "), the three notes and their kinds are still there.")
    return found


def step_6_round_trip(engine, schema, say):
    go(engine, schema, "downgrade", "base")
    gone = not has_table(engine, schema)
    at_base = current(engine, schema)
    go(engine, schema, "upgrade", "head")
    found = {"table_gone": gone, "current_at_base": at_base, "current": current(engine, schema), "notes": len(kinds(engine, schema))}
    say("6. downgrade to base: the table was gone (" + ("yes" if gone else "no") + ") and its three notes with it. upgrade head made the table again: " + str(found["notes"]) + " notes in it, at " + str(found["current"]) + ".")
    return found


def step_7_sql_only(engine, schema, say):
    text_ = sql_only(schema)
    statements = [line for line in text_.splitlines() if line.strip().endswith(";")]
    first = next((line.strip().rstrip(" (") for line in text_.splitlines() if line.strip().upper().startswith("CREATE TABLE " + schema.upper() + "." + TABLE.upper())), "")
    found = {"statements": len(statements), "has_create": bool(first), "writes_version": "alembic_version" in text_}
    say("7. sql only: Alembic wrote " + str(len(statements)) + " statements for all revisions and ran none of them (no database was asked). One of them: " + (first or "(none found)") + ".")
    return found


def step_8_stamp(engine, schema, say):
    go(engine, schema, "stamp", "base")
    unknown = current(engine, schema)
    refused = ""
    try:
        go(engine, schema, "upgrade", "head")  # Alembic thinks the database is empty and tries to make the table that is there
    except Exception as err:  # noqa: BLE001 - the kind of error is the lesson; the text can hold the host, so only the class name is kept
        refused = type(getattr(err, "orig", None) or err).__name__
    go(engine, schema, "stamp", "head")
    found = {"unknown": unknown, "refused": refused, "current": current(engine, schema), "table_kept": has_table(engine, schema)}
    say("8. stamp: stamp base wrote 'no revision' without touching the table (current: " + str(unknown) + "). upgrade then tried to make the table again and the database said no (" + (refused or "it did not") + "). "
        "stamp head told Alembic the truth, current: " + str(found["current"]) + ".")
    return found


STEPS = (step_1_history, step_2_first_revision, step_3_upgrade_to_head, step_4_check_for_drift,
         step_5_downgrade_one, step_6_round_trip, step_7_sql_only, step_8_stamp)


def run(engine, schema=SCHEMA, say=print):
    """Clean the lab tables, then run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    clean(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(engine, schema, say)
    return found


def clean(engine, schema=SCHEMA):
    """Drop the table of this lab and the table where Alembic writes the revision. Nothing else."""
    check_schema(schema)
    note_table(schema).drop(engine, checkfirst=True)
    version_table(schema).drop(engine, checkfirst=True)


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Alembic, step by step, on one small table in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.al_notes and lab.alembic_version")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        import alembic  # noqa: F401
    except ImportError:
        print("PROBLEM: the library alembic is not installed here. Install it with:  pip install alembic")
        return 1
    try:
        if engine is None:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            engine = dbengine.get_engine(read_only=False)
        if args.clean:
            clean(engine)
            print("Dropped lab.al_notes and lab.alembic_version.")
            return 0
        run(engine)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.al_notes order by id;   and the revision:  select * from lab.alembic_version;")
        print("Take it away again with:  python -m db.alembic_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
