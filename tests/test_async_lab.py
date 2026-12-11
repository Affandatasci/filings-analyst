"""Tests for turn 12: the async side of the database layer (db\\async_engine.py and python -m db.async_lab).

    python -m pytest -q tests\\test_async_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
Both need asyncpg and greenlet (pip install asyncpg greenlet) and are skipped, not failed, where they are not installed. No plugin for async tests is used: every test runs its own event loop with asyncio.run.
"""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402

SUPABASE = "postgresql://postgres.abcdefgh:topsecretword@aws-0-eu-central-1.pooler.supabase.com:6543/postgres?sslmode=require&connect_timeout=5&application_name=old"


def need_async_libraries():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("asyncpg")
    pytest.importorskip("greenlet")


# ---------- 1. no database ----------

def test_the_address_is_made_for_asyncpg_and_the_psycopg2_words_are_taken_out():
    need_async_libraries()
    from sqlalchemy.engine import make_url

    from db import async_engine, engine as dbengine

    for text in (SUPABASE, SUPABASE.replace("postgresql://", "postgres://", 1), SUPABASE.replace("postgresql://", "postgresql+psycopg2://", 1)):
        parsed = async_engine.async_url(text)
        assert parsed.drivername == "postgresql+asyncpg" and parsed.host.endswith("supabase.com") and parsed.port == 6543 and parsed.password == "topsecretword"
        assert dict(parsed.query) == {}, "sslmode, connect_timeout and application_name are not words of asyncpg: they are given another way"
        assert "topsecretword" not in str(parsed) and "topsecretword" not in repr(parsed), "the password is hidden whenever the address is printed"
    assert make_url("postgresql+asyncpg://u@h/d").drivername == async_engine.DRIVER
    with pytest.raises(dbengine.DatabaseError, match="Postgres only"):
        async_engine.async_url("sqlite:///x.db")


def test_what_asyncpg_gets_besides_the_address_depends_on_where_the_database_is():
    need_async_libraries()
    from db import async_engine, engine as dbengine

    remote = async_engine.connect_arguments(SUPABASE)
    assert remote["ssl"] == "require" and remote["statement_cache_size"] == 0 and remote["prepared_statement_cache_size"] == 0, "a pooler in transaction mode cannot keep prepared statements"
    assert remote["timeout"] == dbengine.CONNECT_SECONDS and remote["server_settings"] == {"application_name": async_engine.APPLICATION_NAME}
    local = async_engine.connect_arguments("postgresql://postgres@localhost:5432/postgres")
    assert local["ssl"] == "disable" and "statement_cache_size" not in local
    assert async_engine.connect_arguments("postgresql://u:p@db.example.com/postgres?sslmode=verify-full")["ssl"] == "verify-full", "an address that asks for sslmode itself is obeyed"


def test_an_async_engine_needs_an_address_is_read_only_by_default_and_connects_to_nothing_when_made(monkeypatch):
    need_async_libraries()
    from sqlalchemy.ext.asyncio import AsyncEngine

    from db import async_engine, engine as dbengine

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    with pytest.raises(dbengine.DatabaseError, match="DATABASE_URL is not set"):
        async_engine.make_async_engine()
    reading = async_engine.make_async_engine(SUPABASE)  # made, not used: no connection is opened
    writing = async_engine.make_async_engine(SUPABASE, read_only=False, pool_size=7)
    assert isinstance(reading, AsyncEngine) and reading.get_execution_options().get("postgresql_readonly") is True
    assert "postgresql_readonly" not in writing.get_execution_options() and writing.pool.size() == 7
    assert reading.url.drivername == "postgresql+asyncpg" and "topsecretword" not in str(reading.url)


def test_an_async_error_is_one_plain_phrase_and_never_the_host_or_the_user():
    need_async_libraries()
    from db import async_engine

    assert async_engine.describe_error(ConnectionRefusedError("Multiple exceptions: [Errno 111] Connect call failed ('10.1.2.3', 5432)")) == "the database could not be reached"
    assert async_engine.describe_error(OSError("connect call failed ('10.1.2.3', 5432) for user topsecret")) == "the database could not be reached"
    assert async_engine.describe_error(TimeoutError()) == "the database did not answer in time"
    assert "ValueError" in async_engine.describe_error(ValueError("host db.private.example user secret"))
    assert "secret" not in async_engine.describe_error(ValueError("host db.private.example user secret"))


def test_check_says_what_is_wrong_and_never_raises_and_never_shows_the_address(monkeypatch):
    need_async_libraries()
    from db import async_engine

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    ok, message = asyncio.run(async_engine.check())
    assert ok is False and "DATABASE_URL is not set" in message
    ok, message = asyncio.run(async_engine.check("postgresql://secret_user:secret_word@localhost:1/secret_db"))  # nothing listens on port 1
    assert ok is False and message == "the database could not be reached"
    for hidden in ("secret_user", "secret_word", "secret_db", "localhost"):
        assert hidden not in message


def test_the_async_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_uses_the_engine():
    need_async_libraries()
    from db import async_lab

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            asyncio.run(async_lab.run(None, schema=wrong, say=lambda line: None))
        with pytest.raises(ValueError):
            asyncio.run(async_lab.clean(None, schema=wrong))
    assert len(async_lab.STEPS) == 8


def test_without_the_libraries_both_commands_say_how_to_install_them(monkeypatch, capsys):
    pytest.importorskip("sqlalchemy")
    from db import async_engine, async_lab

    monkeypatch.setitem(sys.modules, "asyncpg", None)  # an import of asyncpg now fails, as on a computer that does not have it
    assert async_lab.main([]) == 1 and "pip install asyncpg greenlet" in capsys.readouterr().out
    assert async_engine.main([]) == 1 and "pip install asyncpg greenlet" in capsys.readouterr().out


def test_without_an_address_both_commands_say_so_and_stop(monkeypatch, capsys):
    need_async_libraries()
    from db import async_engine, async_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert async_lab.main([]) == 2 and "DATABASE_URL is not set" in capsys.readouterr().out
    assert async_engine.main([]) == 2 and "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_eight_steps_show_the_point_of_async_and_its_traps_and_leave_the_schema_clean():
    need_async_libraries()
    from sqlalchemy import text

    from db import async_engine, async_lab

    async def scenario(schema):
        engine = async_engine.make_async_engine(pgh.URL, read_only=False, pool_size=10)  # made inside the loop that uses it: an async engine belongs to one event loop
        try:
            messages = []
            found = await async_lab.run(engine, schema=schema, say=messages.append)
            async with engine.connect() as connection:
                names = [item[0] for item in await connection.execute(text("select table_name from information_schema.tables where table_schema = :schema order by 1"), {"schema": schema})]
            await async_lab.clean(engine, schema=schema)
            async with engine.connect() as connection:
                left = (await connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema})).scalar()
            return messages, found, names, left
        finally:
            await engine.dispose()

    with pgh.schema_to_drop("as") as schema:
        messages, found, names, left = asyncio.run(scenario(schema))
    assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
    assert found["step_1_connect"]["driver"] == "asyncpg" and found["step_1_connect"]["version"][:1].isdigit()
    assert found["step_2_make_the_table"]["columns"] == ["id", "point_id", "note", "kind", "created_at"]
    assert found["step_3_async_session"] == {"ids": [1, 2, 3], "back": 3}
    timing = found["step_4_together"]
    assert timing["queries"] == 20 and timing["together"] < timing["sequential"] / 2, "twenty waits of 0.05 seconds: a second one after the other, a fraction of it with gather"
    assert found["step_5_the_trap"] == {"error": "MissingGreenlet", "fixed": "read me after the commit"}
    assert found["step_6_streaming"] == {"total": 20000, "chunks": 20}
    cut = found["step_7_timeouts"]
    assert cut["client"] == "TimeoutError" and 0.2 < cut["client_seconds"] < 1.5, "the program gave up after 0.3 seconds"
    assert cut["server"] == "QueryCanceledError" and 0.2 < cut["server_seconds"] < 1.5, "the database gave up after 0.3 seconds"
    assert cut["alive"] == 3, "the pool still worked after both"
    last = found["step_8_run_sync_and_dispose"]
    assert last["columns"] == found["step_2_make_the_table"]["columns"] and last["idle_before"] >= 1 and last["idle_after"] == 0
    assert names == ["as_notes"] and left == 0


@needs_postgres
def test_the_default_async_engine_cannot_write_and_check_reports_the_server_without_the_address():
    need_async_libraries()
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    from db import async_engine

    async def scenario():
        engine = async_engine.make_async_engine(pgh.URL)  # read_only is the default
        try:
            async with engine.connect() as connection:
                assert (await connection.execute(text("select 1"))).scalar() == 1
                with pytest.raises(DBAPIError):
                    await connection.execute(text("create temp table pytest_cannot_write_here (a integer)"))
            return await async_engine.check(pgh.URL)
        finally:
            await engine.dispose()

    ok, message = asyncio.run(scenario())
    assert ok is True and message.startswith("connected (postgresql with asyncpg") and "localhost" not in message
