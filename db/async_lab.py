"""Turn 12: async SQLAlchemy over asyncpg, step by step, on one small table of your own, lab.as_notes.

    python -m db.async_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.async_lab --clean     drop lab.as_notes

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. Needs:  pip install asyncpg greenlet
db\\sqlalchemy_lab.py teaches the same ideas without async. db\\async_engine.py is the engine this lab uses.

What each step shows, in the order it runs:
  1. An async engine, one await, and the driver that answers (asyncpg).
  2. Making the table: create_all is sync code, so it runs through run_sync inside the async connection.
  3. AsyncSession: add objects, flush gives them ids, commit keeps them, then read them back.
  4. The point of async: 20 queries that each wait 0.05 seconds. One after the other they need a second. Together (asyncio.gather) they need a fraction of it.
  5. The trap: after commit an object is expired, and reading an attribute needs a query that a plain attribute read cannot await (MissingGreenlet). Await a refresh, or keep the objects (expire_on_commit=False).
  6. Streaming: 20,000 numbers come in chunks of 1,000 from a server side cursor, never all in memory.
  7. Timeouts: a query that is too slow is cut after 0.3 seconds (asyncio.wait_for), and a second one is cut by the database itself (statement_timeout). The pool still works after both.
  8. run_sync for sync-only tools (the Inspector), and dispose: the idle connections are closed.
An async engine belongs to one event loop: make it inside asyncio.run and dispose it before the loop ends. Two awaits one after the other are still sequential: only gather (or TaskGroup) runs them together.
"""
import argparse
import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Identity, Text, UniqueConstraint, delete, func, inspect, select, text  # noqa: E402
from sqlalchemy.exc import DBAPIError, MissingGreenlet  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column  # noqa: E402
from sqlalchemy.schema import CreateSchema  # noqa: E402

from db import async_engine, engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
QUERIES = 20
WAIT = 0.05


class AsyncBase(DeclarativeBase):
    pass


class AsNote(AsyncBase):
    """One review note on one piece, the same shape as lab.sa_notes. The table lives in the schema lab."""

    __tablename__ = "as_notes"
    __table_args__ = (UniqueConstraint("point_id", "note"), CheckConstraint("length(note) between 3 and 200"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    point_id: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text, default="other")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def bound(engine, schema):
    """The engine, told that the schema lab is called something else. Only the tests do that."""
    check_schema(schema)
    return engine if schema == SCHEMA else engine.execution_options(schema_translate_map={SCHEMA: schema})


def column_names(sync_connection, schema):
    return [item["name"] for item in inspect(sync_connection).get_columns("as_notes", schema=schema)]


def schema_names(sync_connection):
    return inspect(sync_connection).get_schema_names()


async def pause(engine):
    """One query that waits 0.05 seconds inside the database, on a connection of its own."""
    async with engine.connect() as connection:
        await connection.execute(select(func.pg_sleep(WAIT)))


# ---------- the eight steps ----------

async def step_1_connect(engine, schema, say):
    async with engine.connect() as connection:
        version = await connection.scalar(select(func.current_setting("server_version")))
    found = {"driver": engine.dialect.driver, "version": str(version).split()[0]}
    say("1. connect: one await on the async engine, answered by the driver " + found["driver"] + " from Postgres " + found["version"] + ".")
    return found


async def step_2_make_the_table(engine, schema, say):
    async with engine.begin() as connection:
        if schema not in await connection.run_sync(schema_names):
            await connection.execute(CreateSchema(schema))
        await connection.run_sync(AsyncBase.metadata.create_all)  # create_all is sync code: run_sync lends it a sync connection
        columns = await connection.run_sync(column_names, schema)
    say("2. create_all through run_sync made " + schema + ".as_notes with the columns " + ", ".join(columns) + ".")
    return {"columns": columns}


async def step_3_async_session(engine, schema, say):
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await session.execute(delete(AsNote).where(AsNote.point_id.startswith("async-")))
        notes = [AsNote(point_id="async-" + str(number), note="async note " + str(number)) for number in (1, 2, 3)]
        session.add_all(notes)
        await session.flush()
        ids = [item.id for item in notes]
        await session.commit()
        back = (await session.scalars(select(AsNote).where(AsNote.point_id.startswith("async-")).order_by(AsNote.id))).all()
    say("3. AsyncSession: three notes were added, flush gave them the ids " + ", ".join(str(item) for item in ids) + ", commit kept them, and a query read " + str(len(back)) + " back.")
    return {"ids": ids, "back": len(back)}


async def step_4_together(engine, schema, say):
    started = time.perf_counter()
    for _ in range(QUERIES):
        await pause(engine)  # an await that is waited for before the next line runs: sequential
    sequential = time.perf_counter() - started
    started = time.perf_counter()
    await asyncio.gather(*(pause(engine) for _ in range(QUERIES)))  # all at once
    together = time.perf_counter() - started
    say("4. together: " + str(QUERIES) + " queries that each wait " + str(WAIT) + " seconds took " + format(sequential, ".2f") + " seconds one after the other and " + format(together, ".2f")
        + " seconds with asyncio.gather. The pool of this engine allows " + str(engine.pool.size() + 1) + " at the same time.")
    return {"sequential": sequential, "together": together, "queries": QUERIES}


async def step_5_the_trap(engine, schema, say):
    error = ""
    async with AsyncSession(engine) as session:  # expire_on_commit is True, the default
        note = AsNote(point_id="async-trap", note="read me after the commit")
        session.add(note)
        await session.commit()
        try:
            note.note  # noqa: B018 - after commit the attribute is expired: reading it needs a query, and a plain read cannot await
        except MissingGreenlet as err:
            error = type(err).__name__
        await session.refresh(note)  # the fix: await the refresh
        fixed = note.note
        await session.delete(note)
        await session.commit()
    say("5. the trap: after commit, reading note.note raised " + (error or "nothing") + ". After await session.refresh(note) it reads '" + fixed + "'. The other cure is AsyncSession(engine, expire_on_commit=False).")
    return {"error": error, "fixed": fixed}


async def step_6_streaming(engine, schema, say):
    chunks, total = 0, 0
    async with engine.connect() as connection:
        result = await connection.stream(select(func.generate_series(1, 20000).column_valued("number")))
        async for part in result.partitions(1000):
            chunks += 1
            total += len(part)
    say("6. streaming: " + str(total) + " numbers came in " + str(chunks) + " chunks of 1000 from a server side cursor, never all at once.")
    return {"total": total, "chunks": chunks}


async def step_7_timeouts(engine, schema, say):
    started = time.perf_counter()
    client = ""
    try:
        async with engine.connect() as connection:
            await asyncio.wait_for(connection.execute(select(func.pg_sleep(2))), timeout=0.3)
    except TimeoutError as err:
        client = type(err).__name__
    client_seconds = time.perf_counter() - started
    started = time.perf_counter()
    server = ""
    try:
        async with engine.connect() as connection:
            await connection.execute(text("set local statement_timeout = '300ms'"))
            await connection.execute(select(func.pg_sleep(2)))
    except DBAPIError as err:
        cause = getattr(err.orig, "__cause__", None) or err.orig  # SQLAlchemy wraps the error of asyncpg; the cause is the real class
        server = type(cause).__name__ if cause is not None else type(err).__name__
    server_seconds = time.perf_counter() - started
    async with engine.connect() as connection:
        alive = await connection.scalar(select(func.count()).select_from(AsNote))
    say("7. timeouts: a query that needed 2 seconds was cut by the program after " + format(client_seconds, ".1f") + " seconds (" + (client or "no error") + ") and by the database after "
        + format(server_seconds, ".1f") + " seconds (" + (server or "no error") + "). The pool still works: the table holds " + str(alive) + " notes.")
    return {"client": client, "client_seconds": client_seconds, "server": server, "server_seconds": server_seconds, "alive": alive}


async def step_8_run_sync_and_dispose(engine, schema, say):
    async with engine.connect() as connection:
        columns = await connection.run_sync(column_names, schema)  # the Inspector is sync-only
    idle_before = engine.pool.checkedin()
    await engine.dispose()  # closes the idle connections; the engine makes new ones when it is used again
    idle_after = engine.pool.checkedin()
    say("8. run_sync and dispose: the Inspector read the columns (" + ", ".join(columns) + ") through run_sync. The pool held " + str(idle_before) + " idle connections, and after dispose "
        + str(idle_after) + ".")
    return {"columns": columns, "idle_before": idle_before, "idle_after": idle_after}


STEPS = (step_1_connect, step_2_make_the_table, step_3_async_session, step_4_together,
         step_5_the_trap, step_6_streaming, step_7_timeouts, step_8_run_sync_and_dispose)


async def run(engine, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step. Await it, or use asyncio.run(run(engine))."""
    engine = bound(engine, schema)
    await clean(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = await step(engine, schema, say)
    return found


async def clean(engine, schema=SCHEMA):
    """Drop the table of this lab. Nothing else."""
    engine = bound(engine, schema)
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync_connection: AsNote.__table__.drop(sync_connection, checkfirst=True))


async def amain(args, engine=None):
    own = engine is None
    try:
        if own:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            engine = async_engine.make_async_engine(read_only=False, pool_size=10)
        if args.clean:
            await clean(engine)
            print("Dropped lab.as_notes.")
            return 0
        await run(engine)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.as_notes order by id;")
        print("Take it away again with:  python -m db.async_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + async_engine.describe_error(err))
        return 1
    finally:
        if own and engine is not None:
            await engine.dispose()
    return 0


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Async SQLAlchemy over asyncpg, step by step, on one small table in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.as_notes")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        import asyncpg  # noqa: F401
        import greenlet  # noqa: F401
    except ImportError:
        print("PROBLEM: asyncpg or greenlet is not installed here. Install them with:  pip install asyncpg greenlet")
        return 1
    return asyncio.run(amain(args, engine))


if __name__ == "__main__":
    sys.exit(main())
