"""Turn 5: SQLAlchemy, step by step, on one small table of your own, lab.sa_notes. Core first (statements), then the ORM (a class and a Session).

    python -m db.sqlalchemy_lab           run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.sqlalchemy_lab --clean   drop lab.sa_notes

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. db\\psycopg2_lab.py teaches the same ideas with plain psycopg2.

What each step shows, in the order it runs:
  1. A class (Note) describes a table. create_all makes the table, and the Inspector reads it back.
  2. Core: insert(...).returning(...) with an upsert (ON CONFLICT DO UPDATE). The new id comes back in the same call.
  3. What SQLAlchemy really sends: the text of a statement has markers, the values travel apart. text() takes the same markers by hand.
  4. ORM: add objects to a Session, flush gives them their ids (an INSERT ... RETURNING under the hood), commit keeps them.
  5. A query with a group and a count, and a query that gives back one object.
  6. The unit of work: change an attribute and commit, and SQLAlchemy writes the UPDATE; delete an object and it writes the DELETE.
  7. An error (IntegrityError) and rollback: after an error the Session must be rolled back; a rolled back object is never stored.
  8. The same count in two ways, ORM and Core, to show that they are one engine underneath.
The class is written once with the schema lab. The tests tell the engine that lab is called something else (schema_translate_map).
"""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Identity, Text, UniqueConstraint, delete, func, inspect, select, text  # noqa: E402
from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column  # noqa: E402
from sqlalchemy.schema import CreateSchema  # noqa: E402

from db import engine as dbengine  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"


class LabBase(DeclarativeBase):
    pass


class Note(LabBase):
    """One review note on one piece. The table lives in the schema lab."""

    __tablename__ = "sa_notes"
    __table_args__ = (UniqueConstraint("point_id", "note"), CheckConstraint("length(note) between 3 and 200"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    point_id: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text, default="other")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def check_schema(schema):
    """The lab writes only into the schema lab (the tests use a schema that starts with pytest_). Anything else is refused."""
    if schema != SCHEMA and not re.fullmatch(r"pytest_[a-z0-9_]{1,40}", schema or ""):
        raise ValueError("this lab writes only into the schema lab")
    return schema


def bound(engine, schema):
    """The engine, told that the schema lab is called something else. Only the tests do that."""
    check_schema(schema)
    return engine if schema == SCHEMA else engine.execution_options(schema_translate_map={SCHEMA: schema})


def step_1_create_and_inspect(engine, schema, say):
    with engine.begin() as connection:
        if schema not in inspect(connection).get_schema_names():
            connection.execute(CreateSchema(schema))
    LabBase.metadata.create_all(engine)
    columns = [column["name"] for column in inspect(engine).get_columns("sa_notes", schema=schema)]
    say("1. create_all made " + schema + ".sa_notes from the class Note. The Inspector reads its columns back: " + ", ".join(columns) + ".")
    return {"columns": columns}


def step_2_core_upsert_returning(engine, schema, say):
    statement = pg_insert(Note.__table__).values(point_id="p1", note="first note from SQLAlchemy", kind="good_page")
    statement = statement.on_conflict_do_update(index_elements=["point_id", "note"], set_={"kind": "good_page"}).returning(Note.id)
    with engine.begin() as connection:
        new_id = connection.execute(statement).scalar_one()
    say("2. Core upsert: the id that came back is " + str(new_id) + ". Run it again and it is the same id: the second call updates, it does not add.")
    return {"id": new_id}


def step_3_what_is_sent(engine, schema, say):
    statement = select(Note.id).where(Note.kind == "good_page")
    sent = str(statement).replace("\n", " ")
    params = statement.compile().params
    with engine.connect() as connection:
        record = connection.execute(text("select length(:note) as characters, upper(:kind) as shouted"), {"note": "first note", "kind": "good_page"}).mappings().one()
    say("3. what is sent: the text has markers (" + sent + "), the values go apart (" + str(params) + "). By hand with text(): " + str(dict(record)) + ".")
    return {"sent": sent, "params": params, "by_hand": dict(record)}


def step_4_orm_session(engine, schema, say):
    with Session(engine) as session:
        session.execute(delete(Note).where(Note.point_id.startswith("orm-")))
        notes = [Note(point_id="orm-" + str(number), note="orm note " + str(number), kind="other" if number > 1 else "good_page") for number in (1, 2, 3)]
        session.add_all(notes)
        session.flush()
        ids = [item.id for item in notes]
        session.commit()
    say("4. ORM: three objects were added. flush gave them the ids " + ", ".join(str(item) for item in ids) + " and commit kept them.")
    return {"ids": ids}


def step_5_queries(engine, schema, say):
    with Session(engine) as session:
        grouped = session.execute(select(Note.kind, func.count()).group_by(Note.kind).order_by(Note.kind)).all()
        counts = {kind: count for kind, count in grouped}
        one = session.scalars(select(Note).where(Note.point_id == "orm-2")).one()
        found = one.note
    say("5. queries: notes per kind " + str(counts) + ". One object by point id: '" + found + "'.")
    return {"counts": counts, "one": found}


def step_6_unit_of_work(engine, schema, say):
    with Session(engine) as session:
        note = session.scalars(select(Note).where(Note.point_id == "orm-2")).one()
        note.kind = "wrong_page"
        session.commit()
        kind_after = session.scalars(select(Note.kind).where(Note.point_id == "orm-2")).one()
        gone = session.scalars(select(Note).where(Note.point_id == "orm-3")).one()
        session.delete(gone)
        session.commit()
        left = session.scalar(select(func.count()).select_from(Note).where(Note.point_id == "orm-3"))
    say("6. unit of work: orm-2 changed kind to " + kind_after + " (one UPDATE), orm-3 was deleted (one DELETE): " + str(left) + " left.")
    return {"kind_after": kind_after, "left": left}


def step_7_error_and_rollback(engine, schema, say):
    with Session(engine) as session:
        session.add(Note(point_id="orm-1", note="orm note 1"))  # the same point id and note as in step 4
        try:
            session.commit()
            error = ""
        except IntegrityError as err:
            error = type(err.orig).__name__
            session.rollback()
        session.add(Note(point_id="orm-9", note="a note that is thrown away"))
        session.rollback()
        thrown_away = session.scalar(select(func.count()).select_from(Note).where(Note.point_id == "orm-9"))
    say("7. error: the duplicate was refused (" + error + "), the Session was rolled back, and the rolled back note was stored " + str(thrown_away) + " times.")
    return {"error": error, "thrown_away": thrown_away}


def step_8_two_ways(engine, schema, say):
    with Session(engine) as session:
        by_orm = session.scalar(select(func.count()).select_from(Note))
    with engine.connect() as connection:
        by_core = connection.execute(select(func.count()).select_from(Note.__table__)).scalar_one()
    say("8. two ways: the ORM counted " + str(by_orm) + " notes and Core counted " + str(by_core) + ". One engine, one connection pool, one table.")
    return {"orm": by_orm, "core": by_core}


STEPS = (step_1_create_and_inspect, step_2_core_upsert_returning, step_3_what_is_sent, step_4_orm_session,
         step_5_queries, step_6_unit_of_work, step_7_error_and_rollback, step_8_two_ways)


def run(engine, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    engine = bound(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(engine, schema, say)
    return found


def clean(engine, schema=SCHEMA):
    """Drop the table of this lab. Nothing else."""
    Note.__table__.drop(bound(engine, schema), checkfirst=True)


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="SQLAlchemy, step by step, on one small table in the schema lab (Turn 5).")
    parser.add_argument("--clean", action="store_true", help="drop lab.sa_notes")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        if engine is None:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            engine = dbengine.get_engine(read_only=False)
        if args.clean:
            clean(engine)
            print("Dropped lab.sa_notes.")
            return 0
        run(engine)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.sa_notes order by id;")
        print("Take it away again with:  python -m db.sqlalchemy_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
