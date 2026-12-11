"""Turn 12: hunting a slow query, step by step, on two small tables of your own in the schema lab: lab.sq_docs (200 documents) and lab.sq_events (100,000 events).

    python -m db.slow_query_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.slow_query_lab --clean     drop lab.sq_events and lab.sq_docs

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. It builds 100,000 events inside the database in one statement (about a second).
Every statement is a SQLAlchemy object (Core or the ORM), never a text made from strings. EXPLAIN and ANALYZE are two small statement classes at the top of this file.

What each step shows, in the order it runs:
  1. Build the two tables, fill them inside the database with generate_series, and ANALYZE them so the planner knows what is in them.
  2. EXPLAIN (ANALYZE, BUFFERS): the plan of a query as data. With no index the planner reads every event (Seq Scan) and throws most of them away.
  3. An index on doc_id, and the same query again: the plan changes to an index scan, and the number of pages read drops.
  4. A function in the WHERE part (a cast of the time to a date) cannot use an index on the time. The same question as a range can.
  5. Statistics: after a change that the planner has not seen, its estimate is far off. ANALYZE brings it back.
  6. The unused index finder: the statistics views say how often each index was used, and an index that is never used only slows every write.
  7. pg_stat_statements: the slowest statements of the whole server, when the extension is on (Supabase has it on; a plain local Postgres does not).
  8. The N plus 1 trap in the ORM: one query for 10 documents and then one more for the events of each. Count the statements, then fix it with selectinload and with a group by.
An index is not free: it is written again on every insert and update, and it takes room. A plan with Seq Scan is not always wrong (a small table is faster to read whole).
"""
import argparse
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, Column, Date, DateTime, ForeignKey, Identity, Index, Integer, MetaData, Table, Text, cast, column, event, func, insert, inspect, literal_column, select, table, update  # noqa: E402
from sqlalchemy.exc import DBAPIError  # noqa: E402
from sqlalchemy.ext.compiler import compiles  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, selectinload  # noqa: E402
from sqlalchemy.schema import CreateSchema  # noqa: E402
from sqlalchemy.sql.base import Executable  # noqa: E402
from sqlalchemy.sql.expression import ClauseElement  # noqa: E402

from db import engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
DOCS, EVENTS = 200, 100000
KINDS = 5


class SlowBase(DeclarativeBase):
    pass


class Doc(SlowBase):
    """A filing. 200 of them, each with 500 events."""

    __tablename__ = "sq_docs"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company: Mapped[str] = mapped_column(Text)
    year: Mapped[int] = mapped_column(Integer)
    events: Mapped[list["Event"]] = relationship(back_populates="doc")


class Event(SlowBase):
    """One question that was asked about a filing: when, what kind, what it cost."""

    __tablename__ = "sq_events"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    doc_id: Mapped[int] = mapped_column(ForeignKey(SCHEMA + ".sq_docs.id"))
    kind: Mapped[str] = mapped_column(Text)
    asked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    cost_cents: Mapped[int] = mapped_column(Integer)
    note: Mapped[str] = mapped_column(Text)
    doc: Mapped["Doc"] = relationship(back_populates="events")


# ---------- EXPLAIN and ANALYZE as statements ----------

class Explain(Executable, ClauseElement):
    """EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) in front of a SELECT. ANALYZE runs the query for real, so only ever give it a SELECT."""

    inherit_cache = False

    def __init__(self, statement):
        self.statement = statement


@compiles(Explain, "postgresql")
def compile_explain(element, compiler, **kw):
    return "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + compiler.process(element.statement, **kw)


class Analyze(Executable, ClauseElement):
    """ANALYZE of one table: the planner counts what is in it again."""

    inherit_cache = False

    def __init__(self, table_):
        self.table = table_


@compiles(Analyze, "postgresql")
def compile_analyze(element, compiler, **kw):
    return "ANALYZE " + compiler.preparer.format_table(element.table)


# ---------- helpers ----------

def bound(engine, schema):
    """The engine, told that the schema lab is called something else. Only the tests do that."""
    check_schema(schema)
    return engine if schema == SCHEMA else engine.execution_options(schema_translate_map={SCHEMA: schema})


def make_index(name, column_name, kind, schema=SCHEMA):
    """An Index on lab.sq_events that is not part of the model, so create_all never makes it by itself and each step makes it when it is time."""
    stand_in = Table("sq_events", MetaData(), Column(column_name, kind), schema=SCHEMA)
    return Index(name, stand_in.c[column_name])


def walk(node):
    yield node
    for child in node.get("Plans", []):
        yield from walk(child)


def read_plan(connection, statement):
    """Run EXPLAIN (ANALYZE, BUFFERS) and keep the numbers that matter: the kind of scan, the estimate, what was found, what was thrown away, the pages and the time."""
    found = connection.execute(Explain(statement)).scalar_one()[0]
    root = found["Plan"]
    scan = next((node for node in walk(root) if "Scan" in node["Node Type"]), root)
    return {
        "scan": scan["Node Type"],
        "estimated": scan["Plan Rows"],
        "found": scan["Actual Rows"],
        "thrown_away": scan.get("Rows Removed by Filter", 0),
        "pages": root.get("Shared Hit Blocks", 0) + root.get("Shared Read Blocks", 0),
        "milliseconds": found["Execution Time"],
        "types": sorted({node["Node Type"] for node in walk(root)}),
    }


def uses_index(plan):
    return any("Index" in kind or "Bitmap" in kind for kind in plan["types"])


def per_doc_query(doc_id=42):
    return select(func.count(), func.sum(Event.cost_cents)).where(Event.doc_id == doc_id)


# ---------- the eight steps ----------

def step_1_build(engine, schema, say, found):
    clean(engine, schema)
    with engine.begin() as connection:
        if schema not in inspect(connection).get_schema_names():
            connection.execute(CreateSchema(schema))
    SlowBase.metadata.create_all(engine)
    number = func.generate_series(1, DOCS).column_valued("number")
    step = func.generate_series(1, EVENTS).column_valued("step")
    with engine.begin() as connection:
        connection.execute(insert(Doc.__table__).from_select(
            ["id", "company", "year"], select(number, func.concat("company ", number), 2015 + func.mod(number, 8))))
        connection.execute(insert(Event.__table__).from_select(
            ["doc_id", "kind", "asked_at", "cost_cents", "note"],
            select(func.mod(step, DOCS) + 1, func.concat("kind_", func.mod(step, KINDS)),
                   literal_column("timestamptz '2025-01-01 00:00:00+00'") + step * literal_column("interval '5 minutes'"),
                   func.mod(step, 97), func.concat("note ", step))))
        connection.execute(Analyze(Doc.__table__))
        connection.execute(Analyze(Event.__table__))
        counted = {
            "docs": connection.execute(select(func.count()).select_from(Doc)).scalar_one(),
            "events": connection.execute(select(func.count()).select_from(Event)).scalar_one(),
        }
    say("1. build: " + str(counted["docs"]) + " documents and " + str(counted["events"]) + " events were made inside the database in two statements, then ANALYZE counted them for the planner.")
    return counted


def step_2_without_an_index(engine, schema, say, found):
    with engine.connect() as connection:
        plan = read_plan(connection, per_doc_query())
    say("2. no index: the planner chose " + plan["scan"] + ". It expected " + str(plan["estimated"]) + " events for one document, found " + str(plan["found"]) + ", and read and threw away "
        + str(plan["thrown_away"]) + " others. " + str(plan["pages"]) + " pages, " + format(plan["milliseconds"], ".1f") + " milliseconds.")
    return plan


def step_3_with_an_index(engine, schema, say, found):
    index = make_index("sq_events_doc_idx", "doc_id", Integer)
    with engine.begin() as connection:
        index.create(connection)
        connection.execute(Analyze(Event.__table__))
    with engine.connect() as connection:
        plan = read_plan(connection, per_doc_query())
    before = found["step_2_without_an_index"]
    say("3. with an index on doc_id: the planner chose " + " and ".join(plan["types"]) + ". It read " + str(plan["pages"]) + " pages (step 2 read " + str(before["pages"]) + ") and threw away "
        + str(plan["thrown_away"]) + " events (step 2: " + str(before["thrown_away"]) + "). " + format(plan["milliseconds"], ".1f") + " milliseconds (step 2: " + format(before["milliseconds"], ".1f")
        + "). The events of one document sit all over the table, so many pages are still read: an index helps most when the answer is a small part of the table that sits together.")
    return plan


def step_4_a_function_defeats_the_index(engine, schema, say, found):
    index = make_index("sq_events_asked_idx", "asked_at", DateTime(timezone=True))
    with engine.begin() as connection:
        index.create(connection)
        connection.execute(Analyze(Event.__table__))
    day = date(2025, 3, 15)
    start = datetime(2025, 3, 15, tzinfo=timezone.utc)
    end = datetime(2025, 3, 16, tzinfo=timezone.utc)
    by_cast = select(func.count()).where(cast(Event.asked_at, Date) == day)
    by_range = select(func.count()).where(Event.asked_at >= start, Event.asked_at < end)
    with engine.connect() as connection:
        slow = read_plan(connection, by_cast)
        fast = read_plan(connection, by_range)
    say("4. a function on the column: asked in a cast to a date, the index on asked_at was not used (" + slow["scan"] + ", " + str(slow["thrown_away"]) + " events thrown away, "
        + str(slow["pages"]) + " pages). The same day as a range used it (" + " and ".join(fast["types"]) + ", " + str(fast["pages"]) + " pages).")
    return {"cast": slow, "range": fast}


def step_5_statistics(engine, schema, say, found):
    rare = select(func.count()).where(Event.kind == "rare")
    with engine.begin() as connection:
        connection.execute(update(Event.__table__).where(Event.id <= 100).values(kind="rare"))  # a change the planner has not seen yet
    with engine.connect() as connection:
        stale = read_plan(connection, rare)
    with engine.begin() as connection:
        connection.execute(Analyze(Event.__table__))
    with engine.connect() as connection:
        fresh = read_plan(connection, rare)
    say("5. statistics: after 100 events were changed to a new kind, the planner expected " + str(stale["estimated"]) + " of them and there were " + str(stale["found"])
        + ". After ANALYZE it expected " + str(fresh["estimated"]) + ". A plan built on a wrong estimate can pick the wrong join and the wrong index.")
    return {"stale": stale["estimated"], "fresh": fresh["estimated"], "actual": fresh["found"]}


def step_6_unused_indexes(engine, schema, say, found):
    index = make_index("sq_events_note_idx", "note", Text)
    with engine.begin() as connection:
        index.create(connection)
    stats = table("pg_stat_user_indexes", column("indexrelid"), column("schemaname"), column("relname"), column("indexrelname"), column("idx_scan"), schema="pg_catalog")
    rules = table("pg_index", column("indexrelid"), column("indisunique"), schema="pg_catalog")
    engine.dispose()  # a connection reports its counters when it ends, so close the idle ones first, or the scans of steps 3 and 4 are not counted yet
    time.sleep(0.3)
    with engine.connect() as connection:
        listed = connection.execute(
            select(stats.c.indexrelname, stats.c.idx_scan, rules.c.indisunique).join(rules, rules.c.indexrelid == stats.c.indexrelid)
            .where(stats.c.schemaname == schema, stats.c.relname == "sq_events").order_by(stats.c.indexrelname)
        ).all()
    used = {name: count for name, count, _ in listed}
    unused = sorted(name for name, count, enforces_a_rule in listed if count == 0 and not enforces_a_rule)
    say("6. unused indexes: scans of each index so far: " + ", ".join(name + " " + str(count) + " times" for name, count in sorted(used.items())) + ". An index that was never used and enforces no rule: "
        + (", ".join(unused) or "none") + ". An index nobody uses still has to be written on every insert, and the server reports its counters only when a connection ends or goes idle.")
    return {"scans": used, "unused": unused}


def step_7_pg_stat_statements(engine, schema, say, found):
    extensions = table("pg_extension", column("extname"), schema="pg_catalog")
    statements = table("pg_stat_statements", column("query"), column("calls"), column("total_exec_time"), column("mean_exec_time"))
    top = []
    with engine.connect() as connection:
        present = connection.execute(select(func.count()).select_from(extensions).where(extensions.c.extname == "pg_stat_statements")).scalar_one() > 0
    if present:
        try:
            with engine.connect() as connection:
                found = connection.execute(select(statements.c.query, statements.c.calls, statements.c.total_exec_time).order_by(statements.c.total_exec_time.desc()).limit(3)).all()
            top = [(" ".join(str(query).split())[:70], int(calls), round(float(total), 1)) for query, calls, total in found]
        except DBAPIError:
            present = False  # the extension is made but the server did not load it at start (shared_preload_libraries)
    if top:
        say("7. pg_stat_statements: the three statements that used the most time on this server: " + "; ".join(str(calls) + " calls, " + str(total) + " ms: " + query for query, calls, total in top) + ".")
    else:
        say("7. pg_stat_statements is not on here. It counts every statement of the server by shape: how often it ran and how long it took in all. Supabase has it on (the Query Performance report reads it); "
            "on your own Postgres it needs shared_preload_libraries and create extension, which a lab must not change. Steps 2 to 6 are the tools that work without it.")
    return {"available": present and bool(top), "top": top}


def count_statements(engine, work):
    """Run work() and count the statements the database was sent."""
    counter = {"count": 0}

    def hit(*arguments):
        counter["count"] += 1

    event.listen(engine, "before_cursor_execute", hit)
    try:
        result = work()
    finally:
        event.remove(engine, "before_cursor_execute", hit)
    return counter["count"], result


def step_8_n_plus_one(engine, schema, say, found):
    def lazy():
        with Session(engine) as session:
            docs = session.scalars(select(Doc).order_by(Doc.id).limit(10)).all()
            return sum(len(doc.events) for doc in docs)  # each doc.events is a statement of its own

    def eager():
        with Session(engine) as session:
            docs = session.scalars(select(Doc).options(selectinload(Doc.events)).order_by(Doc.id).limit(10)).all()
            return sum(len(doc.events) for doc in docs)

    def grouped():
        with Session(engine) as session:
            found = session.execute(select(Doc.id, func.count(Event.id)).join(Event).group_by(Doc.id).order_by(Doc.id).limit(10)).all()
            return sum(count for _, count in found)

    lazy_count, lazy_total = count_statements(engine, lazy)
    eager_count, eager_total = count_statements(engine, eager)
    grouped_count, grouped_total = count_statements(engine, grouped)
    say("8. N plus 1: counting the events of 10 documents took " + str(lazy_count) + " statements with lazy loading (one for the documents, one more for each), " + str(eager_count)
        + " with selectinload and " + str(grouped_count) + " with a group by that never loads an event. All three counted " + str(lazy_total) + " events.")
    return {"lazy": lazy_count, "selectin": eager_count, "grouped": grouped_count, "totals": [lazy_total, eager_total, grouped_total]}


STEPS = (step_1_build, step_2_without_an_index, step_3_with_an_index, step_4_a_function_defeats_the_index,
         step_5_statistics, step_6_unused_indexes, step_7_pg_stat_statements, step_8_n_plus_one)


def run(engine, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    engine = bound(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(engine, schema, say, found)
    return found


def clean(engine, schema=SCHEMA):
    """Drop the two tables of this lab (their indexes go with them). Nothing else."""
    SlowBase.metadata.drop_all(bound(engine, schema), checkfirst=True)


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Hunting a slow query, step by step, on two tables in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.sq_events and lab.sq_docs")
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
            print("Dropped lab.sq_events and lab.sq_docs.")
            return 0
        run(engine)
        print("Done. Look at a plan yourself in the Supabase SQL Editor:  explain (analyze, buffers) select count(*) from lab.sq_events where doc_id = 42;")
        print("Take the tables away again with:  python -m db.slow_query_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
