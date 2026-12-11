"""Turn 12: shared helpers for the database tests of this turn (alembic, transactions, slow queries, bulk load, async, the SQL gaps).

The older tests keep their own copies in test_sql_lab.py and are not touched. What is different here:
  1. A test is skipped, not failed, when the Postgres is switched off: the server is asked once, with a 3 second limit, when the test files are read.
  2. A test runs only against a Postgres on this computer (TEST_DATABASE_URL, host localhost or 127.0.0.1): the tests make and drop schemas of their own.
  3. A scratch schema always starts with pytest_ (the labs refuse every other name) and ends with the number of the running process, and it is dropped at the end.
"""
import contextlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402

URL = os.getenv("TEST_DATABASE_URL", "")
CONNECT_SECONDS = 3

PIECES = [  # point_id, doc, company, year, type, page, piece, text, access: the same small stand-in for filing_chunks that test_sql_lab.py uses
    ("p1", "3M_2018_10K", "3M", 2018, "10K", 59, 0, "Capital expenditures were 1,577 million in 2018 and the company expects capital expenditures to be higher next year.", "public"),
    ("p2", "3M_2018_10K", "3M", 2018, "10K", 60, 0, "Capital expenditures, also called purchases of property, plant and equipment, totaled 1,577 million. Capital expenditures matter.", "public"),
    ("p3", "3M_2018_10K", "3M", 2018, "10K", 60, 1, "Net income attributable to 3M was 5,349 million in 2018.", "public"),
    ("p4", "3M_2018_10K", "3M", 2018, "10K", 61, 0, "The board declared a dividend of 1.44 per share every quarter.", "public"),
    ("p5", "3M_2019_10K", "3M", 2019, "10K", 40, 0, "Net income was 4,570 million in 2019. Capital expenditures of 1,750 million were spent on new plants.", "public"),
    ("p6", "3M_2019_10K", "3M", 2019, "10K", 41, 0, "Restructuring charges reduced net operating income.", "public"),
    ("p7", "Apple_2020_10K", "Apple", 2020, "10K", 22, 0, "Net sales were 274,515 million. Capital expenditure for property and equipment was 7,309 million.", "public"),
    ("p8", "Apple_2020_10K", "Apple", 2020, "10K", 23, 0, "Services net sales increased.", "public"),
    ("p9", "HR_2020_policy", "Acme Internal", 2020, "policy", 1, 0, "Salary bands are confidential. Capital expenditures are not discussed here.", "hr"),
]


def local_address():
    """TEST_DATABASE_URL as a plain psycopg2 address, or an empty text when it is not set or does not point at this computer."""
    if not URL:
        return ""
    try:
        from sqlalchemy.engine import make_url

        address = dbe.normalize_url(URL)
        if (make_url(address).host or "") not in dbe.LOCAL_HOSTS:
            return ""
        return address.replace("postgresql+psycopg2://", "postgresql://", 1)
    except Exception:  # noqa: BLE001 - a broken address means: no database tests
        return ""


def server_answers(address):
    try:
        import psycopg2

        psycopg2.connect(address, connect_timeout=CONNECT_SECONDS).close()
        return True
    except Exception:  # noqa: BLE001 - any reason (server off, wrong login, no driver) means: skip
        return False


def reason_to_skip():
    """An empty text when the database tests can run, else the reason why they are skipped."""
    if not URL:
        return "set TEST_DATABASE_URL to a Postgres on this computer to run these tests"
    address = local_address()
    if not address:
        return "TEST_DATABASE_URL must point at a Postgres on this computer (localhost or 127.0.0.1)"
    if not server_answers(address):
        return "the Postgres at TEST_DATABASE_URL is not answering: start it and run the tests again"
    return ""


SKIP = reason_to_skip()
needs_postgres = pytest.mark.skipif(bool(SKIP), reason=SKIP or "needs a Postgres")


def scratch_name(prefix):
    """A schema name that the labs accept (pytest_ and then letters, digits and underscores, at most 40 of them)."""
    return ("pytest_" + prefix + "_" + str(os.getpid()))[:47]


def sync_engine(read_only=False):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    return dbe.make_engine(URL, read_only=read_only)


@contextlib.contextmanager
def schema_to_drop(prefix):
    """The name of a scratch schema. Whatever the test does, the schema (and everything in it) is dropped at the end."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    name = scratch_name(prefix)
    engine = dbe.make_engine(URL, read_only=False)
    try:
        yield name
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql("drop schema if exists " + name + " cascade")
        engine.dispose()


@contextlib.contextmanager
def filings_transaction(with_log=False):
    """An open transaction in which the schema pytest_lab comes first on the search path and holds a stand-in filing_chunks (and, with with_log, the real tables of db/schema.sql).
    Everything is rolled back at the end, the labs of schema lab included."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import text

    engine = dbe.make_engine(URL, read_only=False)
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql("create schema pytest_lab")
        connection.exec_driver_sql("set local search_path = pytest_lab, public")
        connection.exec_driver_sql(
            "create table filing_chunks (point_id text primary key, doc text not null default '', company text not null default '', year integer not null default 0, "
            "period text not null default '', type text not null default '', page integer not null default 0, piece integer not null default 0, "
            "text text not null default '', source text not null default '', access text not null default '', embedding text, copied_at timestamptz not null default now())")
        for point_id, doc, company, year, kind, page, piece, body, access in PIECES:
            connection.execute(
                text("insert into filing_chunks (point_id, doc, company, year, period, type, page, piece, text, access) "
                     "values (:point_id, :doc, :company, :year, 'FY', :type, :page, :piece, :text, :access)"),
                dict(point_id=point_id, doc=doc, company=company, year=year, type=kind, page=page, piece=piece, text=body, access=access))
        if with_log:
            connection.exec_driver_sql((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
        yield connection
    finally:
        transaction.rollback()
        connection.close()
        engine.dispose()


def fetch(connection, sql, **params):
    """All records of a query as dictionaries."""
    from sqlalchemy import text

    return [dict(item) for item in connection.execute(text(sql), params).mappings().all()]
