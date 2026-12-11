#!/usr/bin/env python3
# apply_turn3.py: pgvector (copy, HNSW and IVFFlat, eight search options measured) and my first SQL practice run on the real request log
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn3.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn3.py --check      say what would change, write nothing
#     python patches\apply_turn3.py --undo       put everything back
# It changes only the files listed below, never pushes, installs nothing and never opens .env.
import argparse
import codecs
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


# ---------- what this turn does ----------
TURN = 3
TITLE = 'pgvector (copy, HNSW and IVFFlat, eight search options measured) and my first SQL practice run on the real request log'
INTRO = ['1. db\\pgvector.py: copies the Qdrant collection into one Postgres table (filing_chunks, closed to the two public API logins), searches it, and '
 'has a 5 second self test.',
 '2. The self test proves the three slips of the old RAGaAS notes: empty vectors, a missing ::vector cast, an index that was never used (cosine '
 'against L2).',
 '3. db\\pgvector_lab.sql: the lab for the Supabase SQL Editor, the repaired cell 6 (HNSW and IVFFlat built for the same operator as the query, with '
 'the plans).',
 '4. evals\\pg_lab.py: eight search options (exact, HNSW with 3 settings, IVFFlat with 3 settings, Qdrant) measured on the same questions. 0 Claude '
 'cents.',
 '5. db\\practice.sql and db\\practice.py: the 16 queries of the old data_analyst_sql.sql run on the request log, results saved in '
 'results\\sql_practice.',
 '6. Tests: the vector text, the lab SQL, the copy loop, a stand-in run on a real Postgres, and the 16 queries checked against plain Python. GitHub '
 'gets a job with a real pgvector.']

REQUIRES = [
    ('db/engine.py', r'''def make_engine''', 'Turn 3 needs turn 2 first: the database layer is missing. Run python patches\\apply_turn1.py and then python patches\\apply_turn2.py first.'),
    ('db/schema.sql', r'''Turn 2: eleven views''', 'Turn 3 needs turn 2 first: the Turn 2 SQL block is missing. Run python patches\\apply_turn2.py first.'),
    ('tests/test_workflows.py', r'''def test_the_deploy_job_runs_only_after_the_tests''', 'Turn 3 expects the turn 1 workflow test. Run python patches\\apply_turn1.py first.'),
    ('.github/workflows/checks.yml', r'''TEST_DATABASE_URL''', 'Turn 3 needs turn 2 first: the checks workflow has no Postgres service yet. Run python patches\\apply_turn2.py first.'),
]

EDITS = [
    {"id": 'checks.yml: a job with a real pgvector', "path": '.github/workflows/checks.yml',
     "old": r'''  deploy:
    needs: tests
''',
     "new": r'''  pgvector:
    # Turn 3: the vector tests need a Postgres that has the pgvector extension, so this job starts one (the pgvector image).
    # It is not in the needs of the deploy job, and a problem here never stops a deploy. When it has been green for a while, add it to those needs.
    if: github.event_name == 'push' || github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    timeout-minutes: 10
    continue-on-error: true
    services:
      postgres:
        image: pgvector/pgvector:pg16
        env:
          POSTGRES_HOST_AUTH_METHOD: trust
        ports:
          - 5432:5432
        options: >-
          --health-cmd "pg_isready -U postgres"
          --health-interval 5s
          --health-timeout 5s
          --health-retries 10
    env:
      TEST_DATABASE_URL: postgresql+psycopg2://postgres@localhost:5432/postgres
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: requirements-ci.txt
      - name: Install the light libraries only
        run: pip install -r requirements-ci.txt
      - name: The vector tests, the SQL practice and the views on a Postgres with pgvector
        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py

  deploy:
    needs: tests
'''},
    {"id": 'tests: the workflow has four jobs now', "path": 'tests/test_workflows.py',
     "old": r'''def test_the_checks_workflow_has_three_jobs_and_runs_every_night():
    data = load(".github/workflows/checks.yml")
    assert set(data["jobs"]) == {"tests", "deploy", "ping"}
''',
     "new": r'''def test_the_checks_workflow_has_its_jobs_and_runs_every_night():
    data = load(".github/workflows/checks.yml")
    assert set(data["jobs"]) == {"tests", "deploy", "ping", "pgvector"}  # turn 3 added the pgvector job
'''},
    {"id": 'README: pgvector and the SQL practice', "path": 'README.md',
     "old": r'''

## Run it yourself
''',
     "new": r'''
- **pgvector in Postgres:** the pieces of the Qdrant collection copied into one Postgres table (`python -m db.pgvector copy --yes`), searched with the cosine operator, with an HNSW and an IVFFlat index built and compared with Qdrant on eight search options (`python -m evals.pg_lab --run`), and a five second proof of the three slips of my old pgvector notes: empty vectors, a missing `::vector` cast and an index that was never used (`python -m db.pgvector selftest`). The table is closed to the two public API logins of Supabase.
- **My first SQL practice on real data:** its 16 queries (ranks, running totals, moving averages, cohorts, a funnel, a recursive date spine) run on the request log, and every result is saved as a file (`python -m db.practice`).

## Run it yourself
'''},
    {"id": 'README: the evals folder', "path": 'README.md',
     "old": r'''- `evals/` the exam: cases, free code checks, the judge, the report, the experiments, the 40 attacks
''',
     "new": r'''- `evals/` the exam: cases, free code checks, the judge, the report, the experiments, the 40 attacks, the pgvector lab
'''},
    {"id": 'README: the db folder', "path": 'README.md',
     "old": r'''- `db/` the SQL (the tables and the 11 views in `schema.sql`) and the SQLAlchemy and psycopg2 code that reads it (`python -m db.sql_report`)
''',
     "new": r'''- `db/` the SQL (the tables and the 11 views in `schema.sql`, the pgvector lab in `pgvector_lab.sql`, the 16 practice queries in `practice.sql`) and the SQLAlchemy and psycopg2 code (`python -m db.sql_report`, `db.pgvector`, `db.practice`)
'''},
]

APPENDS = [
    {"id": 'tests: the pgvector job', "path": 'tests/test_workflows.py', "marker": r'''def test_the_pgvector_job_is_apart''',
     "text": r'''

def test_the_pgvector_job_is_apart_from_the_deploy_and_uses_the_pgvector_image():
    data = load(".github/workflows/checks.yml")
    job = data["jobs"]["pgvector"]
    assert job["services"]["postgres"]["image"].startswith("pgvector/pgvector")
    assert job["continue-on-error"] is True and data["jobs"]["deploy"]["needs"] == "tests"
    assert any("tests/test_pgvector.py" in step.get("run", "") for step in job["steps"])
    assert "TEST_DATABASE_URL" in job["env"]
'''},
    {"id": '.gitignore: the two result folders', "path": '.gitignore', "marker": r'''results/pg_lab/''',
     "text": r'''
# Turn 3: the pgvector lab results and the saved SQL practice results stay on my laptop
results/pg_lab/
results/sql_practice/
'''},
]

REPLACES = [
]

NEW_FILES = [
    {"path": 'db/pgvector.py',
     "text": r'''"""Turn 3: pgvector. The pieces that Qdrant holds, copied into one table of your Postgres, with an HNSW and an IVFFlat index to try.

    python -m db.pgvector status      is the vector extension on, is the table there, how many pieces it holds
    python -m db.pgvector selftest    a few seconds, nothing stays behind: proves the three slips of the old pgvector notes (below)
    python -m db.pgvector copy        the copy as a dry run. Add --yes to write. Qdrant is only read.

The three slips of the old RAGaAS notes, and what proves each one here:
  B  documents.embedding was empty ........ selftest stores 40 vectors and counts them back. copy fills filing_chunks with the real ones.
  C  no ::vector cast ..................... selftest sends a plain Python list (Postgres refuses it) and then the same vector as text with a cast.
  D  an index that was never used ......... selftest builds indexes and reads the plan: an index is used when its operator class matches the
                                            operator of the query (cosine with cosine), and an IVFFlat index built for L2 is not used by cosine.

Rules, the same as the rest of db\\:
  1. The table name and the index names are fixed in this file. Nothing a person typed is ever put into SQL text.
  2. Qdrant is only read. The copy writes only into filing_chunks, and it needs a login that may write (your own login in .env).
  3. A vector travels as text like [0.1,0.2] with a cast to vector. A Python list would arrive as a numeric array.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db import engine as dbengine  # noqa: E402

TABLE = "filing_chunks"
HNSW_INDEX = "filing_chunks_hnsw_cos"
IVFFLAT_INDEX = "filing_chunks_ivfflat_cos"
FIELDS = ("doc", "company", "year", "period", "type", "page", "piece", "text", "source", "access")
NUMBER_FIELDS = ("year", "page", "piece")
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"


class VectorError(Exception):
    """Something the vector tools can say in one plain sentence."""


# ---------- fixed SQL (the only SQL in this file; see the rules above) ----------

EXTENSION_SQL = (
    "select (select extversion from pg_extension where extname = 'vector') as installed, "
    "(select default_version from pg_available_extensions where name = 'vector') as available"
)
HAS_TABLE_SQL = "select to_regclass('filing_chunks') is not null"
COUNT_SQL = "select count(*) from filing_chunks"
INDEX_SQL = "select indexname from pg_indexes where tablename = 'filing_chunks' and schemaname = current_schema() order by indexname"
DROP_TABLE_SQL = "drop table if exists filing_chunks"
ANALYZE_SQL = "analyze filing_chunks"
HNSW_SQL = (
    "create index if not exists filing_chunks_hnsw_cos on filing_chunks using hnsw (embedding vector_cosine_ops) "
    "with (m = 16, ef_construction = 64)"
)
DROP_HNSW_SQL = "drop index if exists filing_chunks_hnsw_cos"
DROP_IVFFLAT_SQL = "drop index if exists filing_chunks_ivfflat_cos"

# The two public API logins of Supabase must not read the pieces, and a table with no policy shows nothing to any other login.
LOCK_SQL = """do $$
declare who text;
begin
  alter table filing_chunks enable row level security;
  foreach who in array array['anon', 'authenticated'] loop
    if exists (select 1 from pg_roles where rolname = who) then
      execute 'revoke all on filing_chunks from ' || quote_ident(who);
    end if;
  end loop;
end $$"""

INSERT_SQL = (
    "insert into filing_chunks (point_id, doc, company, year, period, type, page, piece, text, source, access, embedding) values %s "
    "on conflict (point_id) do update set doc = excluded.doc, company = excluded.company, year = excluded.year, "
    "period = excluded.period, type = excluded.type, page = excluded.page, piece = excluded.piece, text = excluded.text, "
    "source = excluded.source, access = excluded.access, embedding = excluded.embedding, copied_at = now()"
)
INSERT_TEMPLATE = "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, cast(%s as vector))"

SELECT_PART = (
    "select point_id, 1 - (embedding <=> cast(:q as vector)) as score, doc, company, year, period, type, page, piece, text, source, access "
    "from filing_chunks"
)
EXPLAIN_SELFTEST = "explain (format json) select id from selftest_vectors order by embedding <=> cast(:q as vector) limit 5"


def create_table_sql(dim=None):
    """The CREATE TABLE text. Only the number of dimensions is put in, and it goes through int()."""
    size = str(int(dim or config.EMBED_DIM))
    return (
        "create table if not exists filing_chunks (\n"
        "  point_id   text primary key,\n"
        "  doc        text not null default '',\n"
        "  company    text not null default '',\n"
        "  year       integer not null default 0,\n"
        "  period     text not null default '',\n"
        "  type       text not null default '',\n"
        "  page       integer not null default 0,\n"
        "  piece      integer not null default 0,\n"
        "  text       text not null default '',\n"
        "  source     text not null default '',\n"
        "  access     text not null default '',\n"
        "  embedding  vector(" + size + ") not null,\n"
        "  copied_at  timestamptz not null default now()\n"
        ")"
    )


def ivfflat_sql(lists):
    """The IVFFlat index text. Only the number of lists is put in, and it goes through int()."""
    return (
        "create index if not exists filing_chunks_ivfflat_cos on filing_chunks using ivfflat (embedding vector_cosine_ops) "
        "with (lists = " + str(max(int(lists), 1)) + ")"
    )


def lists_for(count):
    """The pgvector rule of thumb for the number of IVFFlat lists up to a million vectors: the number of vectors divided by 1000."""
    return max(round(int(count) / 1000), 1)


def search_sql(companies=False, years=False, access=False):
    """The search text. Only fixed pieces are joined, chosen by three yes-or-no questions. The values come in as bound parameters."""
    conditions = []
    if companies:
        conditions.append("company = any(:companies)")
    if years:
        conditions.append("year = any(:years)")
    if access:
        conditions.append("access = any(:access)")
    where = (" where " + " and ".join(conditions)) if conditions else ""
    return SELECT_PART + where + " order by embedding <=> cast(:q as vector) limit :k"


# ---------- vectors as text ----------

def vector_text(values):
    """[0.1,0.2,0.3] as text, the form pgvector reads. Refuses an empty vector and NaN or infinity (pgvector refuses them too)."""
    numbers = [float(value) for value in values]
    if not numbers:
        raise ValueError("a vector needs at least one number")
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError("a vector may not hold NaN or infinity")
    return "[" + ",".join(format(number, ".9g") for number in numbers) + "]"


def _as_list(value):
    if value is None or value == "" or value == []:
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


# ---------- looking at the database ----------

def extension_info(connection):
    """(the installed version or None, the version this server could install or None)."""
    from sqlalchemy import text

    installed, available = connection.execute(text(EXTENSION_SQL)).one()
    return installed, available


def status(connection):
    """What there is: the extension, the table, how many pieces, which indexes."""
    from sqlalchemy import text

    installed, available = extension_info(connection)
    found = {"installed": installed, "available": available, "table": False, "pieces": None, "indexes": []}
    if connection.execute(text(HAS_TABLE_SQL)).scalar():
        found["table"] = True
        found["pieces"] = int(connection.execute(text(COUNT_SQL)).scalar())
        found["indexes"] = [name for (name,) in connection.execute(text(INDEX_SQL)).all()]
    return found


def ensure_table(connection, dim=None):
    """Make filing_chunks (and cut the two public API logins off from it) when it is not there yet."""
    installed, available = extension_info(connection)
    if not installed:
        raise VectorError(
            "the vector extension is not on in this database"
            + (": run  create extension vector  once (Supabase: Database, Extensions, vector)" if available else " and this server does not offer it")
        )
    connection.exec_driver_sql(create_table_sql(dim))
    connection.exec_driver_sql(LOCK_SQL)
    connection.commit()


# ---------- the copy ----------

def _vector_of(point):
    vector = point.vector
    if isinstance(vector, dict):  # a collection with named vectors: take the first
        vector = next(iter(vector.values()), None)
    if vector is None:
        raise VectorError("a point came back without its vector (with_vectors was off?)")
    return vector


def piece_record(point, dim):
    """One Qdrant point as the values of one filing_chunks record, in the order of INSERT_SQL."""
    payload = point.payload or {}
    vector = _vector_of(point)
    if len(vector) != int(dim):
        raise VectorError("a vector has " + str(len(vector)) + " numbers, the table expects " + str(int(dim)))
    values = [str(point.id)]
    for name in FIELDS:
        value = payload.get(name)
        if name in NUMBER_FIELDS:
            value = int(value or 0)
        else:
            value = "" if value is None else str(value)  # a missing access label stays empty: no role can read it
        values.append(value)
    values.append(vector_text(vector))
    return tuple(values)


def _insert(connection, records):
    from psycopg2.extras import execute_values

    cursor = connection.connection.cursor()
    try:
        execute_values(cursor, INSERT_SQL, records, template=INSERT_TEMPLATE, page_size=max(len(records), 1))
    finally:
        cursor.close()


def copy_collection(client, collection, connection, batch=200, limit=None, replace=False, progress=None):
    """Read every piece of a Qdrant collection, vector included, and upsert it into filing_chunks. Returns how many pieces were copied.
    Running it twice changes nothing (the same point id updates the same record). replace=True drops the table first, which is
    what to do when the number of dimensions changes (the large model)."""
    total, offset, dim = 0, None, None
    while True:
        wanted = batch if limit is None else min(batch, limit - total)
        if wanted <= 0:
            break
        points, offset = client.scroll(collection_name=collection, limit=wanted, offset=offset, with_payload=True, with_vectors=True)
        if not points:
            break
        if dim is None:
            dim = len(_vector_of(points[0]))
            if replace:
                connection.exec_driver_sql(DROP_TABLE_SQL)
            ensure_table(connection, dim)
        _insert(connection, [piece_record(point, dim) for point in points])
        connection.commit()
        total += len(points)
        if progress:
            progress(total)
        if offset is None:
            break
    if total:
        connection.exec_driver_sql(ANALYZE_SQL)
        connection.commit()
    return total


# ---------- the search ----------

def search(connection, vector, k=5, companies=None, years=None, access=None):
    """The k closest pieces to a question vector, best first, each as a dict. score is cosine similarity (higher is closer), like Qdrant's.
    companies, years and access are one value or a list, and an empty one means no filter, like retrieval.search."""
    from sqlalchemy import text

    companies, years, access = _as_list(companies), [int(year) for year in _as_list(years)], _as_list(access)
    params = {"q": vector_text(vector), "k": int(k)}
    if companies:
        params["companies"] = companies
    if years:
        params["years"] = years
    if access:
        params["access"] = access
    records = connection.execute(text(search_sql(bool(companies), bool(years), bool(access))), params).mappings().all()
    return [dict(record, score=float(record["score"])) for record in records]


# ---------- the proof ----------

def selftest(connection):
    """The checks, in one transaction on temporary objects. Returns a list of (what is proved, passed, detail).
    The caller rolls the transaction back, so nothing stays behind."""
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        return bool(ok)

    installed, available = extension_info(connection)
    if not installed:
        check("the vector extension is on", False,
              "not on in this database" + ("; this server has it, run  create extension vector  (Supabase: Database, Extensions, vector)" if available else " and this server does not offer it"))
        return results
    check("the vector extension is on", True, "pgvector " + installed)

    connection.exec_driver_sql("create temp table selftest_vectors (id integer primary key, embedding vector(3))")
    generator = random.Random(7)
    records = []
    for number in range(1, 41):
        numbers = [generator.uniform(-1, 1) for _ in range(3)]
        size = math.sqrt(sum(value * value for value in numbers)) or 1.0
        records.append({"id": number, "v": vector_text([value / size for value in numbers])})
    connection.execute(text("insert into selftest_vectors (id, embedding) values (:id, cast(:v as vector))"), records)
    total, with_vector, smallest, largest = connection.execute(
        text("select count(*), count(embedding), min(vector_dims(embedding)), max(vector_dims(embedding)) from selftest_vectors")
    ).one()
    check("slip B: stored vectors are really there (not empty)", (total, with_vector, smallest, largest) == (40, 40, 3, 3),
          str(with_vector) + " of " + str(total) + " have a vector of " + str(largest) + " numbers")

    question = [0.1, 0.2, 0.3]
    nearest = "select id from selftest_vectors order by embedding <=> :q limit 1"
    savepoint = connection.begin_nested()
    try:
        connection.execute(text(nearest), {"q": question}).all()
        refused, detail = False, "Postgres accepted a plain Python list"
        savepoint.rollback()
    except DBAPIError as err:
        savepoint.rollback()
        detail = str(err.orig).strip().splitlines()[0]
        refused = "operator does not exist" in detail
    check("slip C: a plain Python list is refused", refused, detail)
    found = connection.execute(text("select id from selftest_vectors order by embedding <=> cast(:q as vector) limit 1"), {"q": vector_text(question)}).first()
    check("slip C: the same vector as text with ::vector works", found is not None, "closest record: " + str(found[0] if found else None))

    connection.exec_driver_sql("analyze selftest_vectors")
    connection.exec_driver_sql("set local enable_seqscan = off")  # the table is tiny: without this the planner may rightly prefer a plain scan

    def used(index_name):
        plan = connection.execute(text(EXPLAIN_SELFTEST), {"q": vector_text(question)}).scalar()
        return index_name in json.dumps(plan)

    steps = (
        ("selftest_hnsw_cos", "create index selftest_hnsw_cos on selftest_vectors using hnsw (embedding vector_cosine_ops)",
         "drop index selftest_hnsw_cos", True, "slip D: an HNSW index built for cosine is used by a cosine query"),
        ("selftest_ivf_l2", "create index selftest_ivf_l2 on selftest_vectors using ivfflat (embedding vector_l2_ops) with (lists = 2)",
         "drop index selftest_ivf_l2", False, "slip D: an IVFFlat index built for L2 is NOT used by a cosine query (the old notes did exactly this)"),
        ("selftest_ivf_cos", "create index selftest_ivf_cos on selftest_vectors using ivfflat (embedding vector_cosine_ops) with (lists = 2)",
         "drop index selftest_ivf_cos", True, "slip D: an IVFFlat index built for cosine is used by a cosine query"),
    )
    for name, create, drop, expected, label in steps:
        connection.exec_driver_sql(create)
        was_used = used(name)
        connection.exec_driver_sql(drop)
        check(label, was_used == expected, "the plan " + ("names" if was_used else "does not name") + " " + name)
    return results


# ---------- the command line ----------

def _open(writable):
    """A SQLAlchemy connection. Reading uses the read-only engine; the copy and the self test need a login that may write."""
    return dbengine.get_engine(read_only=not writable).connect()


def _say_status(found):
    if found["installed"]:
        print("pgvector: on (version " + found["installed"] + ")")
    elif found["available"]:
        print("pgvector: this server has it (version " + found["available"] + ") but it is not on. Run  create extension vector  once.")
    else:
        print("pgvector: not on, and this server does not offer it.")
    if found["table"]:
        print("table " + TABLE + ": " + str(found["pieces"]) + " pieces. Indexes: " + (", ".join(found["indexes"]) or "none (so searches are exact)"))
    else:
        print("table " + TABLE + ": not there yet. python -m db.pgvector copy --yes  makes and fills it.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m db.pgvector", description="pgvector tools: status, selftest, copy.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="the extension, the table, the pieces, the indexes")
    commands.add_parser("selftest", help="prove the three slips of the old notes on temporary objects (nothing stays)")
    copy = commands.add_parser("copy", help="copy the Qdrant collection into filing_chunks (a dry run unless --yes)")
    copy.add_argument("--collection", default=None, help="the Qdrant collection (default: config.COLLECTION)")
    copy.add_argument("--limit", type=int, default=None, help="copy only this many pieces (to try it)")
    copy.add_argument("--batch", type=int, default=200)
    copy.add_argument("--replace", action="store_true", help="drop the table first (needed when the number of dimensions changes)")
    copy.add_argument("--yes", action="store_true", help="really write")
    args = parser.parse_args(argv)

    print(FLAGS)
    if not dbengine.database_url():
        print("DATABASE_URL is not set. Put the whole Supabase connection text in .env as DATABASE_URL=...")
        return 2
    try:
        with _open(writable=args.command != "status") as connection:
            if args.command == "status":
                _say_status(status(connection))
                return 0
            if args.command == "selftest":
                try:
                    results = selftest(connection)
                finally:
                    connection.rollback()
                for name, ok, detail in results:
                    print(("PASS  " if ok else "FAIL  ") + name + (" -- " + detail if detail else ""))
                passed = sum(1 for _, ok, _ in results if ok)
                print("selftest: " + str(passed) + " of " + str(len(results)) + " checks passed. Nothing was kept in the database.")
                return 0 if results and passed == len(results) else 1
            return _copy_command(args, connection)
    except VectorError as err:
        print(str(err))
        return 2
    except Exception as err:  # noqa: BLE001
        print("The database call failed: " + dbengine.describe_error(err))
        return 2


def _copy_command(args, connection):
    from retrieval.search import get_client

    collection = args.collection or config.COLLECTION
    client = get_client()
    count = client.count(collection_name=collection, exact=True).count
    found = status(connection)
    dim = config.EMBED_DIM
    print("Qdrant collection " + collection + ": " + str(count) + " pieces (vectors of " + str(dim) + " numbers, about " + str(round(count * dim * 4 / 1e6)) + " MB of numbers).")
    print("Table " + TABLE + ": " + (str(found["pieces"]) + " pieces now" if found["table"] else "not there yet") + ". The pieces with their text and one index are about three times the size of the numbers.")
    if not args.yes:
        print("Dry run: nothing was written. Add --yes to copy" + (" (only " + str(args.limit) + " pieces)" if args.limit else "") + ". Qdrant is only read.")
        return 0
    done = copy_collection(client, collection, connection, batch=args.batch, limit=args.limit, replace=args.replace,
                           progress=lambda number: print("  copied " + str(number), end="\r", flush=True))
    after = status(connection)
    print("Copied " + str(done) + " pieces. The table now holds " + str(after["pieces"]) + ". Next: python -m db.pgvector selftest, then python -m evals.pg_lab")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'db/pgvector_lab.sql',
     "text": r'''-- Turn 3: the pgvector lab, to paste into the Supabase SQL Editor (or psql), one part at a time. Safe to run twice.
--
-- It replaces cell 6 of the old basics.sql. There, lines 385, 386 and 388 were cut off, the HNSW index was built for cosine, the IVFFlat
-- index was built for L2, and the test query used cosine, so the IVFFlat index could never be used. The rule that fixes it:
--     the operator class of the index must match the operator of the query
--     vector_cosine_ops with <=> (cosine distance)    vector_l2_ops with <-> (L2 distance)    vector_ip_ops with <#> (negative inner product)
--
-- The table filing_chunks is filled by  python -m db.pgvector copy --yes  (the 11,164 pieces of the Qdrant collection, with their vectors).
-- python -m db.pgvector selftest  proves parts 3, 4 and 5 below on temporary objects, so nothing is left in your database.
-- python -m evals.pg_lab --run    measures eight ways to search (parts 4 and 5 with numbers).
-- No percent sign in this file: the database driver reads it as a marker.

-- ===== Part 1: the extension and the table (the same text as create_table_sql in db\pgvector.py; copy --yes makes it too)
create extension if not exists vector;

create table if not exists filing_chunks (
  point_id   text primary key,
  doc        text not null default '',
  company    text not null default '',
  year       integer not null default 0,
  period     text not null default '',
  type       text not null default '',
  page       integer not null default 0,
  piece      integer not null default 0,
  text       text not null default '',
  source     text not null default '',
  access     text not null default '',
  embedding  vector(384) not null,
  copied_at  timestamptz not null default now()
);

-- The two public API logins of Supabase must not read the pieces. A table with this switch on and no policy shows nothing to any other login.
do $$
declare who text;
begin
  alter table filing_chunks enable row level security;
  foreach who in array array['anon', 'authenticated'] loop
    if exists (select 1 from pg_roles where rolname = who) then
      execute 'revoke all on filing_chunks from ' || quote_ident(who);
    end if;
  end loop;
end $$;

-- ===== Part 2: are the vectors really there? (old slip B: documents.embedding was empty, so the claim about stored 384-number vectors was not proved)
select count(*)                       as pieces,
       count(embedding)               as with_a_vector,
       min(vector_dims(embedding))    as numbers_in_the_smallest,
       max(vector_dims(embedding))    as numbers_in_the_largest
from filing_chunks;

-- ===== Part 3: the five pieces closest to one stored piece (cosine distance: 0 is the same piece, 1 is unrelated)
-- Old slip C: from Python, never pass a list. It reaches Postgres as a numeric array and the answer is "operator does not exist: vector <=> numeric[]".
-- Pass the vector as text like [0.1,0.2] and cast it to vector (db\pgvector.py does that). Here the question vector comes from the table itself.
select point_id, doc, page, round((embedding <=> (select embedding from filing_chunks order by point_id limit 1))::numeric, 4) as cosine_distance
from filing_chunks
order by embedding <=> (select embedding from filing_chunks order by point_id limit 1)
limit 5;

-- ===== Part 4: an HNSW index, built for cosine like the query, and the plan that shows it is used
create index if not exists filing_chunks_hnsw_cos on filing_chunks using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);
analyze filing_chunks;

begin;
set local enable_seqscan = off;   -- on a small table the planner may prefer a plain scan, and it is right to; this switch makes it show the index
set local hnsw.ef_search = 40;    -- how many candidates the search keeps while it walks the graph (40 is the default): more finds more, slower
explain (analyze, buffers)
select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 5;
rollback;
-- Look for the line  Index Scan using filing_chunks_hnsw_cos.  A line  Seq Scan  means the index was not used.

-- ===== Part 5: an IVFFlat index, also built for cosine. IVFFlat learns its lists from the data, so build it after the copy.
-- lists: the number of records divided by 1000 (11,164 pieces: 11). probes: how many lists the search looks into (1 is the default).
drop index if exists filing_chunks_hnsw_cos;   -- so the planner has only one index to choose from
create index if not exists filing_chunks_ivfflat_cos on filing_chunks using ivfflat (embedding vector_cosine_ops) with (lists = 11);
analyze filing_chunks;

begin;
set local enable_seqscan = off;
set local ivfflat.probes = 3;
explain (analyze, buffers)
select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 5;
rollback;
-- Look for  Index Scan using filing_chunks_ivfflat_cos.
-- Old slip D, shown but not run: an IVFFlat index built with vector_l2_ops is not used by the cosine query above, even with enable_seqscan off.
--   create index filing_chunks_ivfflat_l2 on filing_chunks using ivfflat (embedding vector_l2_ops) with (lists = 11);
--   (the plan of the same explain shows  Seq Scan  and no index name; drop the L2 index again afterwards)

-- ===== Part 6: how many of the true five closest does the IVFFlat index find? Exact first (no index may be used), then the index with 1 probe.
begin;
set local enable_indexscan = off;
set local enable_bitmapscan = off;
create temp table exact_closest on commit drop as
select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 6;

set local enable_indexscan = on;
set local enable_seqscan = off;
set local ivfflat.probes = 1;
select count(*) as found_of_the_exact_six
from (select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 6) approximate
join exact_closest using (point_id);
rollback;
-- With probes = 1 the number can be below 6. Raise ivfflat.probes (3, then 11 = all lists) and it climbs to 6, the cost being time.

-- ===== Part 7: clean up. Without an index every search is exact, which is right for 11,164 pieces and is what the app backend uses.
drop index if exists filing_chunks_hnsw_cos;
drop index if exists filing_chunks_ivfflat_cos;
'''},
    {"path": 'db/practice.sql',
     "text": r'''-- Turn 3: the SQL of your old practice files (data_analyst_sql.sql, 24 queries in 15 labelled sections), run on the real request log.
-- The old file used 10 made-up sales records, so it proved the syntax only. Here the same ideas run on the table requests, and
-- python -m db.practice saves every result as a file in results\sql_practice, so there is something to show and to check.
--
-- Rules for this file: one statement per query, each query starts with a line   -- query: name | title | what it teaches
-- Only counts, sums and averages come out. No question and no answer text. No percent sign anywhere (the database driver reads it as a marker).
-- Days are UTC days, like the 11 views.

-- query: p01_cost_by_mode | Computed columns and GROUP BY | cost and time per answer of the public page, by mode
select mode,
       count(*)                              as answers,
       round(sum(cost_cents), 5)             as total_cents,
       round(sum(cost_cents) / count(*), 5)  as cents_per_answer,
       max(seconds)                          as slowest_seconds
from requests
where source = 'app'
group by mode
order by mode;

-- query: p02_where_vs_having | WHERE against HAVING | WHERE keeps single records before the grouping, HAVING keeps whole groups after it
select role, count(*) as clean_answers
from requests
where no_citation = false and blocked = ''
group by role
having count(*) >= 2
order by clean_answers desc, role;

-- query: p03_join_role_share | JOIN with two subqueries in FROM | each role's part of all the cost (a fraction from 0 to 1)
select r.role, round(r.cents, 5) as cents, round(r.cents / t.total, 4) as share_of_cost
from (select role, sum(cost_cents) as cents from requests group by role) r
join (select sum(cost_cents) as total from requests) t on t.total > 0
order by r.cents desc, r.role;

-- query: p04_correlated_subquery | Correlated subquery | the answers that were slower than the average of their own mode
select r.mode, r.seconds
from requests r
where r.seconds > (select avg(x.seconds) from requests x where x.mode = r.mode)
order by r.seconds desc, r.mode;

-- query: p05_case_speed_bands | CASE WHEN | how many answers are fast, normal or slow
select case when seconds < 3 then '1 fast, under 3 seconds'
            when seconds < 8 then '2 normal, 3 to 8 seconds'
            else '3 slow, 8 seconds or more' end as band,
       count(*) as answers
from requests
group by 1
order by 1;

-- query: p06_null_handling | NULL handling | thumb is empty for an answer nobody rated: count, coalesce and avg treat the empty ones differently
select count(*)                                   as answers,
       count(thumb)                               as rated,
       count(*) - count(thumb)                    as unrated,
       coalesce(sum((thumb = -1)::int), 0)        as thumbs_down,
       round(avg(thumb), 3)                       as average_thumb_of_the_rated
from requests;

-- query: p07_rank_per_mode | RANK, DENSE_RANK and PARTITION BY | the 3 dearest answers of each mode, ties share a place
select mode, cost_cents, price_rank, dense_price_rank
from (select mode, cost_cents,
             rank()       over (partition by mode order by cost_cents desc) as price_rank,
             dense_rank() over (partition by mode order by cost_cents desc) as dense_price_rank
      from requests) ranked
where price_rank <= 3
order by mode, price_rank, cost_cents desc;

-- query: p08_running_total | Running total | the cost of each day and the total so far
select day, round(cents, 5) as cents, round(sum(cents) over (order by day), 5) as running_cents
from (select (created_at at time zone 'UTC')::date as day, sum(cost_cents) as cents from requests group by 1) d
order by day;

-- query: p09_moving_average | Moving average | the answers of a day averaged with the 2 days before it (days with no answers are not in the table)
select day, answers,
       round(avg(answers) over (order by day range between interval '2 days' preceding and current row), 2) as average_last_3_days
from (select (created_at at time zone 'UTC')::date as day, count(*) as answers from requests group by 1) d
order by day;

-- query: p10_lag_lead | LAG and LEAD | the seconds from one question of a visit to the next one of the same visit
select left(md5(session), 6) as visit,
       created_at,
       round(extract(epoch from created_at - lag(created_at) over (partition by session order by created_at))::numeric, 1) as seconds_since_previous,
       round(extract(epoch from lead(created_at) over (partition by session order by created_at) - created_at)::numeric, 1) as seconds_until_next
from requests
where session is not null
order by visit, created_at;

-- query: p11_ntile_percent_rank | NTILE, PERCENT_RANK and CUME_DIST | in which quarter of the speeds each answer is, and how far up the list it stands
select seconds,
       ntile(4) over (order by seconds)                             as quarter,
       round((percent_rank() over (order by seconds))::numeric, 3)  as percent_rank_fraction,
       round((cume_dist() over (order by seconds))::numeric, 3)     as cume_dist_fraction
from requests
order by seconds desc
limit 10;

-- query: p12_rfm_by_role | CTE and RFM scores | recency, frequency and money of each role, scored 1 to 3
with per_role as (
  select role, max(created_at) as last_seen, count(*) as answers, sum(cost_cents) as cents from requests group by role
)
select role,
       (last_seen at time zone 'UTC')::date as last_day,
       answers,
       round(cents, 5)                      as cents,
       ntile(3) over (order by last_seen)   as recency_score,
       ntile(3) over (order by answers)     as frequency_score,
       ntile(3) over (order by cents)       as money_score
from per_role
order by role;

-- query: p13_cohort_return | Cohort retention | roles grouped by the day they first asked, and how many of them came back on a later day
with first_day as (
  select role, min((created_at at time zone 'UTC')::date) as cohort_day from requests group by role
), days as (
  select distinct role, (created_at at time zone 'UTC')::date as day from requests
)
select f.cohort_day,
       count(distinct f.role)                                       as roles,
       count(distinct d.role) filter (where d.day > f.cohort_day)   as came_back_later
from first_day f
join days d on d.role = f.role
group by f.cohort_day
order by f.cohort_day;

-- query: p14_filter_pivot | FILTER pivot | the problems side by side, one line per mode
select mode,
       count(*)                                as answers,
       count(*) filter (where blocked <> '')   as blocked,
       count(*) filter (where pii_hidden)      as pii_hidden,
       count(*) filter (where injection)       as injection,
       count(*) filter (where no_citation)     as no_citation,
       count(*) filter (where thumb = -1)      as thumbs_down
from requests
group by mode
order by mode;

-- query: p15_funnel | Funnel | from every question down to the answers that were allowed, cited and liked
select step_no, step, answers
from (select 1 as step_no, 'asked' as step, count(*) as answers from requests
      union all select 2, 'not blocked', count(*) from requests where blocked = ''
      union all select 3, 'with a citation', count(*) from requests where blocked = '' and no_citation = false
      union all select 4, 'thumbs up', count(*) from requests where blocked = '' and no_citation = false and thumb = 1) funnel
order by step_no;

-- query: p16_date_spine | Recursive CTE | every day from the first to the last answer, with 0 for the days nobody asked
with recursive spine(day) as (
  select min((created_at at time zone 'UTC')::date) from requests
  union all
  select day + 1 from spine where day < (select max((created_at at time zone 'UTC')::date) from requests)
)
select s.day, count(r.id) as answers
from spine s
left join requests r on (r.created_at at time zone 'UTC')::date = s.day
group by s.day
order by s.day;
'''},
    {"path": 'db/practice.py',
     "text": r'''"""Turn 3: your old SQL practice, run on the real request log.

    python -m db.practice --list             the 16 queries and what each one teaches
    python -m db.practice                    run all 16, print the first records of each, save each result as a file in results\\sql_practice
    python -m db.practice p08_running_total  run only the named ones

The queries are in db\\practice.sql. They read the tables requests (the log of the app). Only counts, sums and averages come out: no question
and no answer text. The files in results\\sql_practice are the saved proof that the 24-query practice of the old data_analyst_sql.sql works
on real data (the old file had 10 made-up sales records and no saved results).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db import engine as dbengine  # noqa: E402

PRACTICE = Path(__file__).resolve().parent / "practice.sql"
HEADER = re.compile(r"^-- query: ([a-z0-9_]+) \| ([^|]+) \| (.+)$")
SHOW = 6


def read_queries(path=None):
    """[(name, title, lesson, sql)] in file order. A query starts at its header line and ends at the next header or the end."""
    found, current = [], None
    for line in (path or PRACTICE).read_text(encoding="utf-8").splitlines():
        match = HEADER.match(line)
        if match:
            current = [match.group(1), match.group(2).strip(), match.group(3).strip(), []]
            found.append(current)
        elif current is not None:
            current[3].append(line)
    queries = []
    for name, title, lesson, lines in found:
        body = "\n".join(lines).strip().rstrip(";").strip()
        if not body:
            raise ValueError("the query " + name + " has no SQL")
        queries.append((name, title, lesson, body))
    return queries


def run_query(connection, sql):
    """(the column names, the records) of one query. The SQL is a fixed text from practice.sql."""
    result = connection.exec_driver_sql(sql)
    return list(result.keys()), [tuple(record) for record in result.fetchall()]


def save_csv(folder, name, columns, records):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (name + ".csv")
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(records)
    return target


def show(columns, records, limit=SHOW):
    cells = [[str(value) for value in record] for record in records[:limit]]
    widths = [max([len(str(column))] + [len(item[number]) for item in cells]) for number, column in enumerate(columns)]
    print("  " + " | ".join(str(column).ljust(widths[number]) for number, column in enumerate(columns)))
    for item in cells:
        print("  " + " | ".join(value.ljust(widths[number]) for number, value in enumerate(item)))
    if len(records) > limit:
        print("  ... and " + str(len(records) - limit) + " more (all of them are in the saved file)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m db.practice", description="Run the old SQL practice on the request log.")
    parser.add_argument("names", nargs="*", help="query names (default: all)")
    parser.add_argument("--list", action="store_true", help="only list the queries")
    parser.add_argument("--no-save", action="store_true", help="do not write the files")
    args = parser.parse_args(argv)

    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents")
    queries = read_queries()
    if args.list:
        for name, title, lesson, _ in queries:
            print(name.ljust(28) + title + ": " + lesson)
        return 0
    wanted = [query for query in queries if not args.names or query[0] in args.names]
    unknown = [name for name in args.names if name not in [query[0] for query in queries]]
    if unknown:
        print("No query with the name: " + ", ".join(unknown) + ". Try  python -m db.practice --list")
        return 2
    if not dbengine.database_url():
        print("DATABASE_URL is not set. Put the whole Supabase connection text in .env as DATABASE_URL=...")
        return 2
    folder = config.RESULTS_DIR / "sql_practice"
    failed = 0
    try:
        with dbengine.get_engine().connect() as connection:  # read-only transactions
            for name, title, lesson, sql in wanted:
                print("\n" + name + "  " + title + ": " + lesson)
                try:
                    columns, records = run_query(connection, sql)
                except Exception as err:  # noqa: BLE001
                    connection.rollback()
                    failed += 1
                    print("  FAILED: " + dbengine.describe_error(err))
                    continue
                show(columns, records)
                if not args.no_save:
                    save_csv(folder, name, columns, records)
    except Exception as err:  # noqa: BLE001
        print("The database call failed: " + dbengine.describe_error(err))
        return 2
    print("\n" + str(len(wanted) - failed) + " of " + str(len(wanted)) + " queries ran." + ("" if args.no_save else " The results are in " + str(folder) + "."))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'evals/pg_lab.py',
     "text": r'''"""Turn 3: the pgvector lab. Eight ways to search the same pieces, measured on the same questions. It costs 0 Claude cents.

    python -m evals.pg_lab                what it would do (nothing is changed)
    python -m evals.pg_lab --run          build and drop indexes on the table filing_chunks and measure all eight (needs a login that may write)
    options: --queries 100  --k 5  --seed 7  --no-qdrant  --keep none|hnsw|ivfflat  --collection NAME

The eight options: pgvector with no index (exact, the yardstick), HNSW with ef_search 10, 40 and 200, IVFFlat with probes 1, 3 and all lists,
and Qdrant (what the app uses now). The questions are stored pieces: the vector of a random piece is the question, that piece is left out of
the answer, and an option is scored by how many of the exact best k it also finds. So no model is loaded and nothing goes to Claude, Groq or Gemini.
Qdrant is only read. The times include your network to Qdrant and to Supabase, so compare them with care. The lab drops both indexes first and
leaves the table without an index at the end (so the app search stays exact) unless you ask for --keep.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db import engine as dbengine  # noqa: E402
from db import pgvector  # noqa: E402

PICK_SQL = "select point_id, cast(embedding as text) from filing_chunks order by md5(point_id || :seed) limit :n"
NEAREST_SQL = "select point_id from filing_chunks order by embedding <=> cast(:q as vector) limit :k"
EXPLAIN_NEAREST_SQL = "explain (format json) select point_id from filing_chunks order by embedding <=> cast(:q as vector) limit :k"
SETTING_SQL = "select set_config(:name, :value, false)"
SIZE_SQL = "select pg_relation_size(cast(:name as regclass))"
RESET_SQL = "reset all"


@dataclass(frozen=True)
class Option:
    key: str
    label: str
    kind: str  # exact, hnsw, ivfflat or qdrant
    setting: object  # ef_search or probes; None means no setting (exact, Qdrant) or all the lists (IVFFlat)


OPTIONS = (
    Option("exact", "pgvector, no index (exact)", "exact", None),
    Option("hnsw_10", "pgvector HNSW, ef_search 10", "hnsw", 10),
    Option("hnsw_40", "pgvector HNSW, ef_search 40 (the default)", "hnsw", 40),
    Option("hnsw_200", "pgvector HNSW, ef_search 200", "hnsw", 200),
    Option("ivfflat_1", "pgvector IVFFlat, probes 1 (the default)", "ivfflat", 1),
    Option("ivfflat_3", "pgvector IVFFlat, probes 3", "ivfflat", 3),
    Option("ivfflat_all", "pgvector IVFFlat, every list searched", "ivfflat", None),
    Option("qdrant", "Qdrant (what the app uses now)", "qdrant", None),
)


def nearest_rank(values, share):
    """The value that a share (0.5, 0.95) of the values do not beat, by nearest rank, like the dashboard. 0.0 when there is nothing."""
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)) - 1, 0)] if ordered else 0.0


def overlap(found, truth):
    """How many of the true best pieces were found."""
    return len(set(found) & set(truth))


class PgBackend:
    """pgvector on the table filing_chunks. It owns the two indexes while the lab runs."""

    def __init__(self, connection):
        from sqlalchemy import text

        self.connection = connection
        self.vectors = {}
        self.current = None  # which index exists now: None, hnsw or ivfflat
        self.info = {}
        self.lists = 1
        self.count = int(connection.execute(text(pgvector.COUNT_SQL)).scalar())
        connection.rollback()

    def start(self):
        self._drop_all()
        self.current = None

    def pick(self, number, seed):
        """The ids of the questions: random stored pieces, the same ones for the same seed."""
        from sqlalchemy import text

        records = self.connection.execute(text(PICK_SQL), {"seed": str(seed), "n": int(number)}).all()
        self.connection.rollback()
        self.vectors = {point_id: vector for point_id, vector in records}
        return list(self.vectors)

    def _drop_all(self):
        self.connection.exec_driver_sql(pgvector.DROP_HNSW_SQL)
        self.connection.exec_driver_sql(pgvector.DROP_IVFFLAT_SQL)
        self.connection.commit()

    def _build(self, create_sql, index_name):
        from sqlalchemy import text

        started = time.perf_counter()
        self.connection.exec_driver_sql(create_sql)
        self.connection.exec_driver_sql(pgvector.ANALYZE_SQL)
        self.connection.commit()
        size = self.connection.execute(text(SIZE_SQL), {"name": index_name}).scalar()
        self.connection.rollback()
        return {"build_seconds": round(time.perf_counter() - started, 1), "index_mb": round(int(size) / 1e6, 1)}

    def _set(self, name, value):
        from sqlalchemy import text

        self.connection.execute(text(SETTING_SQL), {"name": name, "value": str(value)})
        self.connection.commit()

    def prepare(self, option):
        wanted = None if option.kind == "exact" else option.kind
        if wanted != self.current:
            self._drop_all()
            self.info = {}
            if wanted == "hnsw":
                self.info = self._build(pgvector.HNSW_SQL, pgvector.HNSW_INDEX)
            elif wanted == "ivfflat":
                self.lists = pgvector.lists_for(self.count)
                self.info = self._build(pgvector.ivfflat_sql(self.lists), pgvector.IVFFLAT_INDEX)
            self.current = wanted
        if option.kind == "hnsw":
            self._set("hnsw.ef_search", option.setting)
        elif option.kind == "ivfflat":
            self._set("ivfflat.probes", option.setting or self.lists)
        # on a table this small the planner may prefer a plain scan; for the index options we want to measure the index
        self._set("enable_seqscan", "off" if option.kind in ("hnsw", "ivfflat") else "on")
        return self.info

    def search(self, option, query_id, k):
        from sqlalchemy import text

        records = self.connection.execute(text(NEAREST_SQL), {"q": self.vectors[query_id], "k": int(k) + 1}).all()
        self.connection.rollback()
        return [point_id for (point_id,) in records if point_id != query_id][: int(k)]

    def index_used(self, option, query_id):
        """True when the plan names the index of this option, False when it does not, None for the options that have no index."""
        from sqlalchemy import text

        if option.kind not in ("hnsw", "ivfflat"):
            return None
        plan = self.connection.execute(text(EXPLAIN_NEAREST_SQL), {"q": self.vectors[query_id], "k": 6}).scalar()
        self.connection.rollback()
        return (pgvector.HNSW_INDEX if option.kind == "hnsw" else pgvector.IVFFLAT_INDEX) in json.dumps(plan)

    def finish(self, keep="none"):
        """Back to the normal settings, and no index (or the one asked for)."""
        self.connection.rollback()
        self.connection.exec_driver_sql(RESET_SQL)
        self._drop_all()
        if keep == "hnsw":
            self.connection.exec_driver_sql(pgvector.HNSW_SQL)
        elif keep == "ivfflat":
            self.connection.exec_driver_sql(pgvector.ivfflat_sql(self.lists))
        self.connection.exec_driver_sql(pgvector.ANALYZE_SQL)
        self.connection.commit()


class QdrantBackend:
    """Qdrant, only read. The question vectors are the ones the PgBackend picked."""

    def __init__(self, client, collection, pg):
        self.client, self.collection, self.pg = client, collection, pg

    def prepare(self, option):
        return {}

    def search(self, option, query_id, k):
        from retrieval.search import _ask_qdrant

        points = _ask_qdrant(self.client, self.collection, json.loads(self.pg.vectors[query_id]), int(k) + 1, None)
        return [str(point.id) for point in points if str(point.id) != query_id][: int(k)]

    def index_used(self, option, query_id):
        return None


def run_lab(backends, options, query_ids, k=5, clock=time.perf_counter, progress=None):
    """Measure every option on every question. backends maps an option kind to an object with prepare, search and index_used.
    The exact option must come first: it is the yardstick. Returns one dict per option."""
    if not query_ids:
        raise ValueError("there are no questions to ask")
    if not options or options[0].kind != "exact":
        raise ValueError("the exact option must come first: it is the yardstick")
    truth, results = {}, []
    for option in options:
        backend = backends[option.kind]
        info = backend.prepare(option) or {}
        milliseconds, found = [], []
        for query_id in query_ids:
            started = clock()
            ids = backend.search(option, query_id, k)
            milliseconds.append((clock() - started) * 1000.0)
            if option.kind == "exact":
                truth[query_id] = ids
            else:
                found.append(overlap(ids, truth[query_id]))
        exact = option.kind == "exact"
        results.append({
            "key": option.key, "label": option.label, "kind": option.kind, "setting": option.setting,
            "found_average": float(k) if exact else round(sum(found) / len(found), 2),
            "found_worst": k if exact else min(found),
            "p50_ms": round(nearest_rank(milliseconds, 0.5), 1),
            "p95_ms": round(nearest_rank(milliseconds, 0.95), 1),
            "index_used": backend.index_used(option, query_ids[0]),
            "build_seconds": info.get("build_seconds"),
            "index_mb": info.get("index_mb"),
        })
        if progress:
            progress(results[-1])
    return results


def _cell(value):
    return "-" if value is None else ("yes" if value is True else "NO" if value is False else str(value))


def format_report(results, k, questions, pieces):
    head = ["#", "option", "found of " + str(k), "worst", "p50 ms", "p95 ms", "index used", "build s", "index MB"]
    table = [head]
    for number, item in enumerate(results, 1):
        found = (str(item["found_average"]) + " (yardstick)") if item["kind"] == "exact" else str(item["found_average"])
        table.append([str(number), item["label"], found, str(item["found_worst"]), str(item["p50_ms"]), str(item["p95_ms"]),
                      _cell(item["index_used"]), _cell(item["build_seconds"]), _cell(item["index_mb"])])
    widths = [max(len(line[column]) for line in table) for column in range(len(head))]
    lines = ["Each option answered " + str(questions) + " questions over " + str(pieces) + " pieces. 'found' is the average number of the exact best "
             + str(k) + " that the option also returned; 'worst' is its worst question."]
    for line in table:
        lines.append("  ".join(cell.ljust(widths[column]) for column, cell in enumerate(line)).rstrip())
    return "\n".join(lines)


def save_results(results, settings, folder=None):
    folder = Path(folder) if folder else config.RESULTS_DIR / "pg_lab"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ("pg_lab_" + datetime.now(timezone.utc).isoformat(timespec="seconds")[:19].replace("-", "").replace(":", "").replace("T", "_") + ".json")
    target.write_text(json.dumps({"settings": settings, "results": results}, indent=2), encoding="utf-8")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evals.pg_lab", description="Measure eight ways to search the same pieces.")
    parser.add_argument("--run", action="store_true", help="really run (build and drop indexes on filing_chunks)")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-qdrant", action="store_true", help="measure only the seven pgvector options")
    parser.add_argument("--keep", choices=("none", "hnsw", "ivfflat"), default="none", help="the index to leave on the table at the end")
    parser.add_argument("--collection", default=None, help="the Qdrant collection (default: config.COLLECTION)")
    args = parser.parse_args(argv)

    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents")
    if not dbengine.database_url():
        print("DATABASE_URL is not set. Put the whole Supabase connection text in .env as DATABASE_URL=...")
        return 2
    try:
        with dbengine.get_engine(read_only=not args.run).connect() as connection:
            found = pgvector.status(connection)
            connection.rollback()
            if not found["installed"] or not found["table"] or not found["pieces"]:
                print("The table filing_chunks is not ready. Run  python -m db.pgvector status  and then  python -m db.pgvector copy --yes")
                return 2
            minimum = max(args.queries * 2, 200)
            if found["pieces"] < minimum:
                print("Only " + str(found["pieces"]) + " pieces are in the table, too few for a fair test with " + str(args.queries)
                      + " questions (at least " + str(minimum) + "). Copy the whole collection first.")
                return 2
            options = [option for option in OPTIONS if not (args.no_qdrant and option.kind == "qdrant")]
            print("The table filing_chunks holds " + str(found["pieces"]) + " pieces. The options:")
            for number, option in enumerate(options, 1):
                print("  " + str(number) + "  " + option.label)
            if not args.run:
                print("\nDry run: nothing was changed. --run drops both indexes, builds one HNSW and one IVFFlat index in turn, asks "
                      + str(args.queries) + " questions of each option and writes the result to results\\pg_lab. It takes a few minutes.")
                return 0
            return _run(args, connection, options)
    except Exception as err:  # noqa: BLE001
        print("The database call failed: " + dbengine.describe_error(err))
        return 2


def _run(args, connection, options):
    pg = PgBackend(connection)
    backends = {"exact": pg, "hnsw": pg, "ivfflat": pg}
    if any(option.kind == "qdrant" for option in options):
        from retrieval.search import get_client

        backends["qdrant"] = QdrantBackend(get_client(), args.collection or config.COLLECTION, pg)
    try:
        pg.start()
        query_ids = pg.pick(args.queries, args.seed)
        results = run_lab(backends, options, query_ids, k=args.k,
                          progress=lambda item: print("  done: " + item["label"] + ", found " + str(item["found_average"]) + " of " + str(args.k)))
    finally:
        pg.finish(args.keep)
    print()
    print(format_report(results, args.k, len(query_ids), pg.count))
    settings = {"queries": len(query_ids), "k": args.k, "seed": args.seed, "pieces": pg.count, "lists": pg.lists, "kept_index": args.keep}
    print("\nSaved: " + str(save_results(results, settings)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'tests/test_pgvector.py',
     "text": r'''"""Turn 3: the pgvector module, the 8-option lab and the command line texts.

Three kinds of test:
  1. No database at all (always run): the vector text, the fixed SQL, the lab SQL file, the copy loop on an in-memory Qdrant, the lab on stand-in backends.
  2. A real Postgres on this computer, with a stand-in for the vector type (TEST_DATABASE_URL, like tests\\test_db_views.py): the copy, the search and
     its filters, the cut-off of the two API logins. The stand-in checks the SQL and the plumbing, not the vector maths.
  3. A real pgvector (only where the server offers the extension, for example the pgvector/pgvector image on GitHub): the self test, HNSW and IVFFlat, the lab.
Nothing stays behind in a database: part 2 rolls back, part 3 uses a schema that is dropped again.

    set TEST_DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/postgres        (Windows; your own local Postgres)
    python -m pytest -q tests\\test_pgvector.py
"""
import math
import os
import re
import sys
import types
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from db import engine as dbe  # noqa: E402
from db import pgvector  # noqa: E402
from evals import pg_lab  # noqa: E402

LAB_SQL = (ROOT / "db" / "pgvector_lab.sql").read_text(encoding="utf-8")
URL = os.getenv("TEST_DATABASE_URL", "")


# ---------- 1. no database ----------

def test_vector_text_is_what_pgvector_reads_and_refuses_what_pgvector_refuses():
    assert pgvector.vector_text([0.1, 0.25, -3]) == "[0.1,0.25,-3]"
    assert pgvector.vector_text((1, 2)) == "[1,2]"
    numpy = pytest.importorskip("numpy")
    assert pgvector.vector_text(numpy.array([0.5, 1.5], dtype="float32")) == "[0.5,1.5]"
    for bad in ([], [float("nan")], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            pgvector.vector_text(bad)


def test_only_whole_numbers_get_into_the_two_sql_texts_that_take_a_number():
    assert "vector(384)" in pgvector.create_table_sql(384)
    assert "vector(" + str(config.EMBED_DIM) + ")" in pgvector.create_table_sql()
    assert "lists = 11" in pgvector.ivfflat_sql(11) and "vector_cosine_ops" in pgvector.ivfflat_sql(11)
    with pytest.raises(ValueError):
        pgvector.create_table_sql("3); drop table requests; --")
    with pytest.raises(ValueError):
        pgvector.ivfflat_sql("2); drop table requests; --")
    assert pgvector.lists_for(11164) == 11 and pgvector.lists_for(10) == 1


def test_the_search_text_is_made_of_fixed_pieces_only():
    plain = pgvector.search_sql()
    assert " where " not in plain and plain.endswith("order by embedding <=> cast(:q as vector) limit :k")
    full = pgvector.search_sql(True, True, True)
    for piece in ("company = any(:companies)", "year = any(:years)", "access = any(:access)"):
        assert piece in full
    assert full.count(" and ") == 2 and "1 - (embedding <=> cast(:q as vector)) as score" in full


def active_statements(sql):
    return "\n".join(line for line in sql.splitlines() if not line.strip().startswith("--"))


def test_every_index_in_the_lab_sql_has_a_query_of_the_matching_operator():
    body = active_statements(LAB_SQL)
    operators = {"vector_cosine_ops": "<=>", "vector_l2_ops": "<->", "vector_ip_ops": "<#>"}
    classes = re.findall(r"using (?:hnsw|ivfflat) \(embedding (vector_\w+_ops)\)", body)
    assert len(classes) >= 2
    for name in classes:
        assert "order by embedding " + operators[name] in body, name
    assert set(classes) == {"vector_cosine_ops"}  # the app asks by cosine
    assert "vector_l2_ops" in LAB_SQL and "vector_l2_ops" not in body  # the old slip is shown in a comment and never run


def test_the_lab_sql_and_the_python_use_the_same_names_and_settings():
    for text in (pgvector.HNSW_INDEX, pgvector.IVFFLAT_INDEX, "m = 16, ef_construction = 64", "using hnsw (embedding vector_cosine_ops)"):
        assert text in LAB_SQL, text
    assert "m = 16, ef_construction = 64" in pgvector.HNSW_SQL and pgvector.HNSW_INDEX in pgvector.HNSW_SQL
    assert pgvector.IVFFLAT_INDEX in pgvector.ivfflat_sql(5)


def test_the_lab_sql_has_no_percent_sign_and_is_plain_ascii():
    assert chr(37) not in LAB_SQL
    assert all(ord(character) < 128 for character in LAB_SQL)


def test_the_table_in_the_lab_sql_has_the_same_columns_as_the_python_text():
    def columns(sql):
        block = sql[sql.index("create table if not exists filing_chunks"):]
        block = block[block.index("(") + 1:]
        found = []
        for line in block.splitlines():
            line = line.strip()
            if line.startswith(")"):
                break
            if line:
                found.append(" ".join(line.rstrip(",").split()))
        return found

    assert columns(LAB_SQL) == columns(pgvector.create_table_sql(384))
    assert len(columns(LAB_SQL)) == 13


def point(identifier, vector, **payload):
    return types.SimpleNamespace(id=identifier, vector=vector, payload=payload)


def test_a_piece_record_follows_the_order_of_the_insert_text():
    full = point("u1", [0.5, 0.25, 0.125], doc="3M_2018_10K", company="3M", year="2018", period="FY", type="10K", page=60, piece=2,
                 text="hello", source="real", access="public", sha="x", context="c")
    assert pgvector.piece_record(full, 3) == ("u1", "3M_2018_10K", "3M", 2018, "FY", "10K", 60, 2, "hello", "real", "public", "[0.5,0.25,0.125]")
    names = re.search(r"\(point_id, (.*?), embedding\)", pgvector.INSERT_SQL).group(1).split(", ")
    assert tuple(names) == pgvector.FIELDS


def test_a_missing_access_label_stays_empty_so_no_role_can_read_the_piece():
    record = pgvector.piece_record(point("u2", [1, 2, 3], doc="d"), 3)
    assert record[pgvector.FIELDS.index("access") + 1] == ""
    assert record[pgvector.FIELDS.index("year") + 1] == 0


def test_a_vector_of_the_wrong_size_or_no_vector_is_refused_and_a_named_vector_is_read():
    with pytest.raises(pgvector.VectorError, match="2 numbers"):
        pgvector.piece_record(point("u", [1, 2]), 3)
    with pytest.raises(pgvector.VectorError):
        pgvector.piece_record(point("u", None), 3)
    assert pgvector.piece_record(point("u", {"dense": [1, 2, 3]}), 3)[-1] == "[1,2,3]"


def new_qdrant(name, count, dim=3, vectors=None):
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    client.create_collection(collection_name=name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, "turn3/" + name + "/" + str(number))) for number in range(count)]
    points = [
        models.PointStruct(id=identifier, vector=(vectors[number] if vectors else [1.0 + number, 2.0, 3.0][:dim]),
                           payload={"doc": "D" + str(number), "company": "C", "year": 2018, "page": number + 1, "piece": 1, "text": "t" + str(number), "access": "public"})
        for number, identifier in enumerate(ids)
    ]
    if points:
        client.upsert(collection_name=name, points=points)
    return client, ids


def test_the_copy_loop_reads_every_point_in_batches_and_stops_at_the_limit(monkeypatch):
    client, ids = new_qdrant("c", 7)
    seen = {"batches": [], "ensured": [], "sql": [], "commits": 0, "progress": []}
    monkeypatch.setattr(pgvector, "ensure_table", lambda connection, dim=None: seen["ensured"].append(dim))
    monkeypatch.setattr(pgvector, "_insert", lambda connection, records: seen["batches"].append([record[0] for record in records]))

    class Fake:
        def exec_driver_sql(self, sql):
            seen["sql"].append(sql)

        def commit(self):
            seen["commits"] += 1

    assert pgvector.copy_collection(client, "c", Fake(), batch=3, progress=seen["progress"].append) == 7
    assert [len(batch) for batch in seen["batches"]] == [3, 3, 1] and seen["ensured"] == [3]
    assert sorted(item for batch in seen["batches"] for item in batch) == sorted(ids)
    assert pgvector.ANALYZE_SQL in seen["sql"] and seen["progress"] == [3, 6, 7] and seen["commits"] >= 3

    seen.update(batches=[], ensured=[], sql=[], progress=[])
    assert pgvector.copy_collection(client, "c", Fake(), batch=3, limit=5, replace=True) == 5
    assert [len(batch) for batch in seen["batches"]] == [3, 2] and seen["sql"][0] == pgvector.DROP_TABLE_SQL

    seen.update(batches=[], ensured=[], sql=[])
    empty, _ = new_qdrant("empty", 0)
    assert pgvector.copy_collection(empty, "empty", Fake()) == 0 and seen["batches"] == [] and seen["sql"] == []


@pytest.mark.parametrize("command", [pgvector, pg_lab])
def test_the_commands_say_plainly_when_there_is_no_database_address(monkeypatch, capsys, command):
    monkeypatch.setattr(dbe, "database_url", lambda: "")
    assert command.main(["status"] if command is pgvector else []) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- the lab on stand-in backends ----------

class Fake:
    def __init__(self, answers, used=None, info=None):
        self.answers, self.used, self.info = answers, used, info or {}

    def prepare(self, option):
        return self.info

    def search(self, option, query_id, k):
        return self.answers[query_id][:k]

    def index_used(self, option, query_id):
        return self.used


def test_there_are_eight_options_and_the_exact_one_is_first_and_qdrant_last():
    assert len(pg_lab.OPTIONS) == 8 and len({option.key for option in pg_lab.OPTIONS}) == 8
    assert pg_lab.OPTIONS[0].kind == "exact" and pg_lab.OPTIONS[-1].kind == "qdrant"
    assert sorted({option.kind for option in pg_lab.OPTIONS}) == ["exact", "hnsw", "ivfflat", "qdrant"]


def test_the_lab_scores_each_option_by_how_many_of_the_exact_best_it_finds():
    ids = ["q1", "q2", "q3", "q4"]
    truth = {name: [name + "a", name + "b", name + "c"] for name in ids}
    partial = {name: [name + "a", name + "b", name + "x"] for name in ids}
    ticks = iter(range(1000))
    results = pg_lab.run_lab({"exact": Fake(truth), "hnsw": Fake(partial, used=True, info={"build_seconds": 1.5, "index_mb": 2.0})},
                             pg_lab.OPTIONS[:2], ids, k=3, clock=lambda: next(ticks) * 0.001)
    assert results[0]["found_average"] == 3.0 and results[0]["index_used"] is None
    assert results[1]["found_average"] == 2.0 and results[1]["found_worst"] == 2
    assert results[1]["index_used"] is True and results[1]["build_seconds"] == 1.5 and results[1]["index_mb"] == 2.0
    assert results[1]["p50_ms"] == 1.0 and results[1]["p95_ms"] == 1.0


def test_the_lab_needs_questions_and_the_exact_option_first():
    with pytest.raises(ValueError):
        pg_lab.run_lab({}, pg_lab.OPTIONS, [], k=3)
    with pytest.raises(ValueError):
        pg_lab.run_lab({}, pg_lab.OPTIONS[1:], ["q"], k=3)


def test_the_report_names_all_eight_options_and_has_no_percent_sign(tmp_path):
    ids = ["q1", "q2"]
    truth = {name: [name + "a", name + "b"] for name in ids}
    backends = {kind: Fake(truth, used=True if kind in ("hnsw", "ivfflat") else None) for kind in ("exact", "hnsw", "ivfflat", "qdrant")}
    results = pg_lab.run_lab(backends, pg_lab.OPTIONS, ids, k=2)
    report = pg_lab.format_report(results, 2, len(ids), 11164)
    for option in pg_lab.OPTIONS:
        assert option.label in report
    assert chr(37) not in report and "yardstick" in report and "11164 pieces" in report
    target = pg_lab.save_results(results, {"queries": 2}, folder=tmp_path / "pg_lab")
    assert target.exists() and target.name.startswith("pg_lab_") and target.suffix == ".json"


def test_nearest_rank_is_the_rule_of_the_dashboard():
    from monitor import metrics

    values = [3.0, 1.0, 2.0, 10.0, 7.0, 4.0, 9.0]
    assert pg_lab.nearest_rank(values, 0.95) == metrics.slowest_one_in_20(values) == 10.0
    assert pg_lab.nearest_rank(values, 0.5) == 4.0 and pg_lab.nearest_rank([], 0.5) == 0.0


# ---------- 2. a real Postgres on this computer, with a stand-in for the vector type ----------

def local_database():
    if not URL:
        return False
    from sqlalchemy.engine import make_url

    return (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS


needs_postgres = pytest.mark.skipif(not local_database(), reason="set TEST_DATABASE_URL to a Postgres on this computer")

STAND_IN = """
create schema pytest_vector;
set local search_path = pytest_vector;
create domain vector as text;
create function vector_dims(v text) returns integer language sql immutable as $$
  select cardinality(string_to_array(trim(both '[]' from v), ','))
$$;
create function cosine_distance(a text, b text) returns double precision language sql immutable as $$
  select 1 - sum(p.v * q.v) / (sqrt(sum(p.v * p.v)) * sqrt(sum(q.v * q.v)))
  from unnest(string_to_array(trim(both '[]' from a), ',')::float8[]) with ordinality as p(v, i)
  join unnest(string_to_array(trim(both '[]' from b), ',')::float8[]) with ordinality as q(v, i) using (i)
$$;
create operator <=> (leftarg = text, rightarg = text, function = cosine_distance);
"""


class KeepOpen:
    """A connection whose commit does nothing, so the test can roll everything back at the end."""

    def __init__(self, connection):
        self._connection = connection

    def __getattr__(self, name):
        return getattr(self._connection, name)

    def commit(self):
        pass


def open_stand_in(prepare=None):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import create_engine

    engine = create_engine(dbe.normalize_url(URL))
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql(STAND_IN)
        if prepare:
            prepare(connection)
    except BaseException:
        transaction.rollback()
        connection.close()
        engine.dispose()
        raise
    return engine, connection, transaction


def close_stand_in(engine, connection, transaction):
    transaction.rollback()
    connection.close()
    engine.dispose()


@pytest.fixture
def standin(monkeypatch):
    parts = open_stand_in()
    real = pgvector.create_table_sql
    monkeypatch.setattr(pgvector, "extension_info", lambda connection: ("0.0-stand-in", None))
    monkeypatch.setattr(pgvector, "create_table_sql", lambda dim=None: real(dim).replace("vector(" + str(int(dim)) + ")", "vector"))
    yield KeepOpen(parts[1])
    close_stand_in(*parts)


@pytest.fixture
def plain():
    parts = open_stand_in()
    yield KeepOpen(parts[1])
    close_stand_in(*parts)


SPREAD = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.9, 0.1], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0]]


def spread_collection():
    client, ids = new_qdrant("spread", 6, vectors=SPREAD)
    from qdrant_client import models

    shape = [("A", 2018, "public"), ("A", 2019, "public"), ("B", 2018, "internal"), ("B", 2019, "public"), ("A", 2018, "hr"), ("B", 2018, None)]
    for identifier, (company, year, access) in zip(ids, shape):
        client.set_payload(collection_name="spread", payload={"company": company, "year": year, "access": access or "public"}, points=[identifier])
        if not access:  # this piece has no access label at all
            client.delete_payload(collection_name="spread", keys=["access"], points=[identifier])
    return client, ids


@needs_postgres
def test_without_the_extension_the_table_is_refused_with_a_plain_sentence(plain):
    installed, _ = pgvector.extension_info(plain)
    if installed:
        pytest.skip("this server has pgvector on")
    with pytest.raises(pgvector.VectorError, match="vector extension"):
        pgvector.ensure_table(plain, 3)
    assert pgvector.status(plain)["table"] is False
    results = pgvector.selftest(plain)
    assert results and results[0][1] is False


@needs_postgres
def test_the_copy_is_safe_to_repeat_and_the_search_filters_by_company_year_and_access(standin):
    from sqlalchemy import text

    client, ids = spread_collection()
    assert pgvector.copy_collection(client, "spread", standin, batch=4) == 6
    assert pgvector.copy_collection(client, "spread", standin, batch=4) == 6  # again: the same 6 records
    found = pgvector.status(standin)
    assert found["table"] is True and found["pieces"] == 6

    top = pgvector.search(standin, [1, 0, 0], k=3)
    assert [item["point_id"] for item in top] == [ids[0], ids[1], ids[5]]
    assert top[0]["score"] == pytest.approx(1.0) and top[1]["score"] == pytest.approx(0.9 / math.sqrt(0.82))
    assert set(top[0]) >= {"point_id", "score", "doc", "company", "year", "period", "type", "page", "piece", "text", "source", "access"}
    assert top[0]["doc"] == "D0" and top[0]["text"] == "t0" and top[0]["page"] == 1

    public = pgvector.search(standin, [1, 0, 0], k=3, access=["public"])  # the piece with no access label is invisible here
    assert [item["point_id"] for item in public][:2] == [ids[0], ids[1]] and ids[5] not in [item["point_id"] for item in public]
    assert {item["access"] for item in public} == {"public"}
    mixed = pgvector.search(standin, [1, 0, 0], k=5, companies="B", years=[2018])
    assert [item["point_id"] for item in mixed] == [ids[5], ids[2]]
    assert pgvector.search(standin, [1, 0, 0], k=3, companies=["A", "B"], years=2019, access=["public", "internal"])[0]["point_id"] == ids[1]
    assert pgvector.search(standin, [1, 0, 0], k=3, companies="nobody") == []

    client.set_payload(collection_name="spread", payload={"text": "changed"}, points=[ids[0]])
    pgvector.copy_collection(client, "spread", standin)
    assert standin.execute(text("select text from filing_chunks where point_id = :p"), {"p": ids[0]}).scalar() == "changed"
    assert pgvector.copy_collection(client, "spread", standin, limit=2, replace=True) == 2
    assert pgvector.status(standin)["pieces"] == 2


@needs_postgres
def test_the_two_api_logins_of_supabase_cannot_read_the_pieces(monkeypatch):
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    def prepare(connection):
        try:
            with connection.begin_nested():
                connection.exec_driver_sql("do $$ begin if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if; "
                                           "if not exists (select 1 from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if; end $$")
                connection.exec_driver_sql("alter default privileges in schema pytest_vector grant select on tables to anon, authenticated")
        except DBAPIError:
            pytest.skip("this database login may not create roles")

    parts = open_stand_in(prepare)
    try:
        real = pgvector.create_table_sql
        monkeypatch.setattr(pgvector, "extension_info", lambda connection: ("0.0-stand-in", None))
        monkeypatch.setattr(pgvector, "create_table_sql", lambda dim=None: real(dim).replace("vector(" + str(int(dim)) + ")", "vector"))
        connection = KeepOpen(parts[1])
        pgvector.ensure_table(connection, 3)
        for who in ("anon", "authenticated"):
            assert connection.execute(text("select has_table_privilege(:who, 'filing_chunks', 'select')"), {"who": who}).scalar() is False, who
        assert connection.execute(text("select relrowsecurity from pg_class where oid = to_regclass('filing_chunks')")).scalar() is True
    finally:
        close_stand_in(*parts)


# ---------- 3. a real pgvector ----------

def vector_available():
    if not local_database():
        return False
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(dbe.normalize_url(URL))
        with engine.connect() as connection:
            found = connection.execute(text("select count(*) from pg_available_extensions where name = 'vector'")).scalar() > 0
        engine.dispose()
        return found
    except Exception:  # noqa: BLE001
        return False


needs_pgvector = pytest.mark.skipif(not vector_available(), reason="this Postgres has no pgvector (on GitHub the pgvector job has it)")


@pytest.fixture
def real_vector():
    from sqlalchemy import create_engine

    engine = create_engine(dbe.normalize_url(URL), connect_args={"options": "-csearch_path=pytest_pgvector,public"})
    with engine.begin() as connection:
        connection.exec_driver_sql("drop schema if exists pytest_pgvector cascade")
        connection.exec_driver_sql("create schema pytest_pgvector")
        connection.exec_driver_sql("create extension if not exists vector schema pytest_pgvector")
    yield engine
    with engine.begin() as connection:
        connection.exec_driver_sql("drop schema if exists pytest_pgvector cascade")
    engine.dispose()


@needs_pgvector
def test_the_selftest_passes_on_a_real_pgvector(real_vector):
    with real_vector.connect() as connection:
        results = pgvector.selftest(connection)
        connection.rollback()
    failed = [(name, detail) for name, ok, detail in results if not ok]
    assert not failed, failed
    assert len(results) == 7


@needs_pgvector
def test_copy_search_and_the_lab_work_on_a_real_pgvector(real_vector):
    pytest.importorskip("numpy")
    import numpy

    generator = numpy.random.default_rng(3)
    vectors = generator.normal(size=(300, 8)).tolist()
    client, ids = new_qdrant("real", 300, dim=8, vectors=vectors)
    with real_vector.connect() as connection:
        assert pgvector.copy_collection(client, "real", connection, batch=100) == 300
        top = pgvector.search(connection, vectors[7], k=3)
        connection.rollback()
        assert top[0]["point_id"] == ids[7] and top[0]["score"] == pytest.approx(1.0, abs=1e-5)
        backend = pg_lab.PgBackend(connection)
        backend.start()
        questions = backend.pick(20, 3)
        options = [option for option in pg_lab.OPTIONS if option.kind != "qdrant"]
        results = {item["key"]: item for item in pg_lab.run_lab({"exact": backend, "hnsw": backend, "ivfflat": backend}, options, questions, k=3)}
        backend.finish()
        names = pgvector.status(connection)["indexes"]
        connection.rollback()
    assert len(results) == 7 and results["exact"]["found_average"] == 3.0
    assert results["ivfflat_all"]["found_average"] == 3.0 and results["hnsw_200"]["found_average"] >= 2.5
    assert all(results[key]["index_used"] is True for key in ("hnsw_10", "hnsw_40", "hnsw_200", "ivfflat_1", "ivfflat_3", "ivfflat_all"))
    assert pgvector.HNSW_INDEX not in names and pgvector.IVFFLAT_INDEX not in names
'''},
    {"path": 'tests/test_sql_practice.py',
     "text": r'''"""Turn 3: the 16 practice queries of db\\practice.sql (your old data_analyst_sql.sql, run on the request log).

The file checks need nothing. The result checks run on a real Postgres on this computer (TEST_DATABASE_URL, like tests\\test_db_views.py),
in a transaction that is rolled back, with ten made-up requests whose answers are worked out again here in plain Python.

    set TEST_DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/postgres        (Windows; your own local Postgres)
    python -m pytest -q tests\\test_sql_practice.py
"""
import csv
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402
from db import practice  # noqa: E402

URL = os.getenv("TEST_DATABASE_URL", "")
QUERIES = practice.read_queries()
BY_NAME = {name: sql for name, _, _, sql in QUERIES}


# ---------- the file ----------

def test_the_file_holds_16_queries_in_order_each_with_a_title_and_a_lesson():
    assert [name[:3] for name, *_ in QUERIES] == ["p" + format(number, "02d") for number in range(1, 17)]
    assert len({name for name, *_ in QUERIES}) == 16
    for name, title, lesson, sql in QUERIES:
        assert title and lesson and re.fullmatch(r"p\d\d_[a-z0-9_]+", name), name
        assert sql.lower().lstrip().startswith(("select", "with")), name


def test_the_queries_only_read_and_never_show_a_question_or_an_answer_text():
    for name, _, _, sql in QUERIES:
        body = "\n".join(line for line in sql.splitlines() if not line.strip().startswith("--")).lower()
        assert not re.search(r"\b(insert|update|delete|drop|create|alter|truncate|grant|revoke)\b", body), name
        assert not re.search(r"\b(question|answer|review_note|citations)\b", body), name
        assert ";" not in body, name


def test_the_sql_file_has_no_percent_sign_and_is_plain_ascii():
    text = practice.PRACTICE.read_text(encoding="utf-8")
    assert chr(37) not in text and all(ord(character) < 128 for character in text)


def test_the_list_and_an_unknown_name_need_no_database(capsys):
    assert practice.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name, *_ in QUERIES)
    assert practice.main(["p99_nothing"]) == 2
    assert "No query with the name: p99_nothing" in capsys.readouterr().out


def test_a_result_is_saved_as_a_csv_file_and_shown_as_plain_text(tmp_path, capsys):
    target = practice.save_csv(tmp_path / "out", "p01_demo", ["mode", "answers"], [("agent", 2), ("plain", 5)])
    with open(target, encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle)) == [["mode", "answers"], ["agent", "2"], ["plain", "5"]]
    practice.show(["mode", "answers"], [("agent", 2)] * 8, limit=3)
    shown = capsys.readouterr().out
    assert "agent" in shown and "and 5 more" in shown


# ---------- the results, on a real Postgres ----------

def local_database():
    if not URL:
        return False
    from sqlalchemy.engine import make_url

    return (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS


needs_postgres = pytest.mark.skipif(not local_database(), reason="set TEST_DATABASE_URL to a Postgres on this computer to check the results")

DEFAULTS = {"source": "app", "role": "guest", "mode": "plain", "cost_cents": 1.0, "seconds": 2.0, "no_citation": False, "blocked": "",
            "thumb": None, "session": None, "pii_hidden": False, "injection": False}
SAMPLE = [
    dict(created_at="2026-11-02T10:00:00+00:00", role="guest", cost_cents=1.25, seconds=2.5, session="s1"),
    dict(created_at="2026-11-02T10:30:00+00:00", role="guest", cost_cents=0.75, seconds=3.5, no_citation=True, thumb=-1, session="s1"),
    dict(created_at="2026-11-03T09:00:00+00:00", role="staff", mode="agent", cost_cents=2.0, seconds=10.0, thumb=1, session="s2"),
    dict(created_at="2026-11-03T11:00:00+00:00", role="staff", cost_cents=3.0, seconds=4.0, session="s2"),
    dict(created_at="2026-11-05T10:00:00+00:00", role="guest", cost_cents=3.0, seconds=6.0, no_citation=True, session="s3"),
    dict(created_at="2026-11-05T12:00:00+00:00", role="hr", cost_cents=0.5, seconds=1.5, thumb=-1, session="s4"),
    dict(created_at="2026-11-05T13:00:00+00:00", role="hr", cost_cents=0.5, seconds=1.0, blocked="advice", session="s4"),
    dict(created_at="2026-11-06T10:00:00+00:00", role="guest", cost_cents=9.0, seconds=9.0, source="eval"),
    dict(created_at="2026-11-07T10:00:00+00:00", role="guest", mode="agent", cost_cents=1.1, seconds=7.0, no_citation=True, thumb=1, session="s5"),
    dict(created_at="2026-11-07T10:20:00+00:00", role="guest", cost_cents=1.2, seconds=8.0, session="s5"),
]
FULL = [dict(DEFAULTS, **record) for record in SAMPLE]


@pytest.fixture
def pg():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import create_engine

    engine = create_engine(dbe.normalize_url(URL))
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql("create schema pytest_practice")
        connection.exec_driver_sql("set local search_path = pytest_practice")
        connection.exec_driver_sql((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
    except BaseException:
        transaction.rollback()
        connection.close()
        engine.dispose()
        raise
    yield connection
    transaction.rollback()
    connection.close()
    engine.dispose()


def fill(connection, records):
    from sqlalchemy import text

    for record in records:
        names = list(record)
        connection.execute(text("insert into requests (" + ", ".join(names) + ") values (" + ", ".join(":" + name for name in names) + ")"), record)


def run(connection, name):
    columns, records = practice.run_query(connection, BY_NAME[name])
    return [dict(zip(columns, record)) for record in records]


def day_of(record):
    return record["created_at"][:10]


@needs_postgres
def test_every_query_runs_on_an_empty_log_and_on_the_sample(pg):
    for name, *_ in QUERIES:
        run(pg, name)  # empty tables: no error
    fill(pg, FULL)
    for name, *_ in QUERIES:
        assert run(pg, name) is not None


@needs_postgres
def test_groups_filters_joins_and_subqueries_give_what_plain_python_gives(pg):
    fill(pg, FULL)
    app = [record for record in FULL if record["source"] == "app"]
    p01 = {item["mode"]: item for item in run(pg, "p01_cost_by_mode")}
    for mode in {record["mode"] for record in app}:
        mine = [record for record in app if record["mode"] == mode]
        assert p01[mode]["answers"] == len(mine)
        assert float(p01[mode]["total_cents"]) == pytest.approx(sum(record["cost_cents"] for record in mine))
        assert float(p01[mode]["cents_per_answer"]) == pytest.approx(sum(record["cost_cents"] for record in mine) / len(mine), abs=1e-5)
        assert float(p01[mode]["slowest_seconds"]) == max(record["seconds"] for record in mine)

    clean = {}
    for record in FULL:
        if not record["no_citation"] and record["blocked"] == "":
            clean[record["role"]] = clean.get(record["role"], 0) + 1
    expected = sorted(((role, count) for role, count in clean.items() if count >= 2), key=lambda item: (-item[1], item[0]))
    assert [(item["role"], item["clean_answers"]) for item in run(pg, "p02_where_vs_having")] == expected

    total = sum(record["cost_cents"] for record in FULL)
    shares = run(pg, "p03_join_role_share")
    for item in shares:
        mine = sum(record["cost_cents"] for record in FULL if record["role"] == item["role"])
        assert float(item["share_of_cost"]) == pytest.approx(mine / total, abs=1e-4)
    assert [item["role"] for item in shares] == ["guest", "staff", "hr"]

    average = {mode: sum(r["seconds"] for r in FULL if r["mode"] == mode) / len([r for r in FULL if r["mode"] == mode]) for mode in ("plain", "agent")}
    slower = sorted(((record["mode"], record["seconds"]) for record in FULL if record["seconds"] > average[record["mode"]]), key=lambda item: (-item[1], item[0]))
    assert [(item["mode"], float(item["seconds"])) for item in run(pg, "p04_correlated_subquery")] == slower

    bands = run(pg, "p05_case_speed_bands")
    assert [item["answers"] for item in bands] == [
        len([r for r in FULL if r["seconds"] < 3]), len([r for r in FULL if 3 <= r["seconds"] < 8]), len([r for r in FULL if r["seconds"] >= 8])]
    assert bands[0]["band"].startswith("1 ") and bands[2]["band"].startswith("3 ")

    only = run(pg, "p06_null_handling")[0]
    rated = [record["thumb"] for record in FULL if record["thumb"] is not None]
    assert (only["answers"], only["rated"], only["unrated"], only["thumbs_down"]) == (10, len(rated), 10 - len(rated), len([t for t in rated if t == -1]))
    assert float(only["average_thumb_of_the_rated"]) == pytest.approx(sum(rated) / len(rated))


@needs_postgres
def test_ranks_windows_and_cohorts_give_what_plain_python_gives(pg):
    fill(pg, FULL)
    ranked = run(pg, "p07_rank_per_mode")
    for mode in ("plain", "agent"):
        costs = [record["cost_cents"] for record in FULL if record["mode"] == mode]
        expected = sorted(((cost, 1 + len([c for c in costs if c > cost]), 1 + len({c for c in costs if c > cost})) for cost in costs), key=lambda item: (item[1], -item[0]))
        expected = [item for item in expected if item[1] <= 3]
        assert [(float(i["cost_cents"]), i["price_rank"], i["dense_price_rank"]) for i in ranked if i["mode"] == mode] == expected
    assert (3.0, 2, 2) in [(float(i["cost_cents"]), i["price_rank"], i["dense_price_rank"]) for i in ranked]  # a tie shares a place

    days = sorted({day_of(record) for record in FULL})
    per_day = {day: [record for record in FULL if day_of(record) == day] for day in days}
    running = run(pg, "p08_running_total")
    so_far = 0.0
    for item, day in zip(running, days):
        so_far += sum(record["cost_cents"] for record in per_day[day])
        assert str(item["day"]) == day and float(item["running_cents"]) == pytest.approx(so_far)

    moving = run(pg, "p09_moving_average")
    for item, day in zip(moving, days):
        low = (date.fromisoformat(day) - timedelta(days=2)).isoformat()
        window = [len(per_day[other]) for other in days if low <= other <= day]
        assert float(item["average_last_3_days"]) == pytest.approx(sum(window) / len(window), abs=0.01)

    lag = run(pg, "p10_lag_lead")
    assert len(lag) == 9  # the one request with no visit is left out
    assert sorted(float(item["seconds_since_previous"]) for item in lag if item["seconds_since_previous"] is not None) == [1200.0, 1800.0, 3600.0, 7200.0]
    assert sorted(float(item["seconds_until_next"]) for item in lag if item["seconds_until_next"] is not None) == [1200.0, 1800.0, 3600.0, 7200.0]

    quarters = run(pg, "p11_ntile_percent_rank")
    assert len(quarters) == 10
    assert (float(quarters[0]["seconds"]), quarters[0]["quarter"], float(quarters[0]["percent_rank_fraction"]), float(quarters[0]["cume_dist_fraction"])) == (10.0, 4, 1.0, 1.0)
    assert (float(quarters[-1]["seconds"]), quarters[-1]["quarter"], float(quarters[-1]["percent_rank_fraction"])) == (1.0, 1, 0.0)

    rfm = {item["role"]: item for item in run(pg, "p12_rfm_by_role")}
    assert {role: item["recency_score"] for role, item in rfm.items()} == {"staff": 1, "hr": 2, "guest": 3}
    assert {role: item["money_score"] for role, item in rfm.items()} == {"hr": 1, "staff": 2, "guest": 3}

    cohorts = [(str(item["cohort_day"]), item["roles"], item["came_back_later"]) for item in run(pg, "p13_cohort_return")]
    assert cohorts == [("2026-11-02", 1, 1), ("2026-11-03", 1, 0), ("2026-11-05", 1, 0)]


@needs_postgres
def test_the_pivot_the_funnel_and_the_date_spine_give_what_plain_python_gives(pg):
    fill(pg, FULL)
    for item in run(pg, "p14_filter_pivot"):
        mine = [record for record in FULL if record["mode"] == item["mode"]]
        assert item["answers"] == len(mine)
        assert item["blocked"] == len([r for r in mine if r["blocked"] != ""]) and item["no_citation"] == len([r for r in mine if r["no_citation"]])
        assert item["thumbs_down"] == len([r for r in mine if r["thumb"] == -1]) and item["pii_hidden"] == 0 and item["injection"] == 0

    allowed = [r for r in FULL if r["blocked"] == ""]
    cited = [r for r in allowed if not r["no_citation"]]
    assert [item["answers"] for item in run(pg, "p15_funnel")] == [len(FULL), len(allowed), len(cited), len([r for r in cited if r["thumb"] == 1])]

    spine = [(str(item["day"]), item["answers"]) for item in run(pg, "p16_date_spine")]
    assert spine == [("2026-11-02", 2), ("2026-11-03", 2), ("2026-11-04", 0), ("2026-11-05", 3), ("2026-11-06", 1), ("2026-11-07", 2)]


@needs_postgres
def test_an_empty_log_gives_empty_or_zero_results_and_never_an_error(pg):
    assert run(pg, "p01_cost_by_mode") == [] and run(pg, "p08_running_total") == []
    assert [item["answers"] for item in run(pg, "p15_funnel")] == [0, 0, 0, 0]
    assert run(pg, "p16_date_spine") == [{"day": None, "answers": 0}]
    assert run(pg, "p06_null_handling")[0]["answers"] == 0
'''},
]

NEXT = ["Supabase, once: Database, Extensions, switch on 'vector' (or run: create extension if not exists vector;). No new Python library is needed.",
 'DATABASE_URL in .env must be your own owner login (not the read-only report login): the copy writes the new table filing_chunks.',
 'python -m db.pgvector status, then python -m db.pgvector selftest (5 seconds, keeps nothing). It proves the three old slips. Send me what it '
 'prints.',
 'python -m db.pgvector copy (a dry run), then python -m db.pgvector copy --yes (reads Qdrant only, writes only filing_chunks).',
 'python -m evals.pg_lab (what it will do), then python -m evals.pg_lab --run (a few minutes, 0 Claude cents). The result goes to results\\pg_lab.',
 'python -m db.practice runs the 16 old SQL queries on your real request log and saves each result in results\\sql_practice.',
 'Tests: python -m pytest -q tests\\test_pgvector.py tests\\test_sql_practice.py (the Postgres ones need TEST_DATABASE_URL, see their first lines).',
 'Not run on a real pgvector by me: the selftest, the HNSW and IVFFlat indexes and the lab. The selftest is how you prove them on your Supabase in 5 '
 'seconds.',
 'Look at the change with git diff. Commit and push only when you decide. This patch never pushes.']

PAID = None


# ---------------------------------------------------------------------------------------------
# The engine. It is the same in the four patch files; only the part above it differs.
# It reads only the files named above, writes only those files, backs them up first, installs nothing and never pushes.
# ---------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BACKUP = ROOT / ".patches_backup" / ("turn%d" % TURN)
MANIFEST = BACKUP / "manifest.json"
BLANK_KEYS = ("ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "SUPABASE_URL", "SUPABASE_KEY", "LANGSMITH_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "DATABASE_URL")
TEST_TIMEOUT = 1800  # seconds for one test run


def say(text=""):
    print(text, flush=True)


def sha_of(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return text.replace("\r\n", "\n")


def fit(text, eol):
    text = norm(text)
    return text.replace("\n", "\r\n") if eol == "crlf" else text


def project_eol():
    try:
        raw = (ROOT / "config.py").read_bytes()
    except OSError:
        return "lf"
    return "crlf" if raw.count(b"\r\n") * 2 > raw.count(b"\n") else "lf"


class FileState:
    def __init__(self, rel, text, eol, existed):
        self.rel, self.text, self.eol, self.existed = rel, text, eol, existed
        self.original = text

    @property
    def changed(self):
        return (not self.existed) or self.text != self.original


def read_state(rel):
    raw = (ROOT / rel).read_bytes()
    text = raw.decode("utf-8")
    crlf = raw.count(b"\r\n")
    lone_lf = raw.count(b"\n") - crlf
    lone_cr = raw.count(b"\r") - crlf
    if lone_cr or (crlf and lone_lf):
        return FileState(rel, text, "mixed", True)
    return FileState(rel, text, "crlf" if crlf else "lf", True)


def load_manifest():
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def check_syntax(rel, text):
    """An empty text when the new content is sound, otherwise the problem."""
    try:
        if rel.endswith(".py"):
            compile(norm(text), rel, "exec")
        elif rel.endswith(".json"):
            json.loads(text)
        elif rel.endswith((".yml", ".yaml")):
            try:
                import yaml
            except ImportError:
                return ""
            list(yaml.safe_load_all(text))
    except Exception as err:  # noqa: BLE001
        return "%s: the new content would not be valid (%s: %s)" % (rel, type(err).__name__, str(err)[:160])
    return ""


def build_plan():
    """Work out every change in memory first. Returns (files, report, problems). Nothing is written here."""
    files, report, problems, reported = {}, [], [], set()
    made_before = set(load_manifest().get("created", []))
    new_eol = project_eol()

    def complain(rel, text):
        if (rel, text) not in reported:
            reported.add((rel, text))
            problems.append(text)

    def get(rel):
        if rel in files:
            return files[rel]
        if not (ROOT / rel).is_file():
            files[rel] = None
            return None
        try:
            state = read_state(rel)
        except (OSError, UnicodeDecodeError) as err:
            complain(rel, "%s: I cannot read it as UTF-8 text (%s)." % (rel, type(err).__name__))
            files[rel] = None
            return None
        if state.eol == "mixed":
            complain(rel, "%s: its line endings are mixed (Windows and Unix). I will not guess." % rel)
            files[rel] = None
            return None
        files[rel] = state
        return state

    def missing(rel):
        if (ROOT / rel).exists():
            return  # already reported as unreadable
        complain(rel, "%s: the file is not there. Is this the filings_analyst folder?" % rel)

    for rel, text, message in REQUIRES:
        state = get(rel)
        if state is None or norm(text) not in norm(state.text):
            complain(rel, message)

    for op in EDITS:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        old, new = fit(op["old"], state.eol), fit(op["new"], state.eol)
        if new in state.text:
            report.append(("already", rel, op["id"]))
            continue
        want = op.get("count", 1)
        found = state.text.count(old)
        if found != want:
            complain(rel, "%s: the place for change '%s' was found %d time(s), I expected %d. The file is not the one I tested against." % (rel, op["id"], found, want))
            continue
        state.text = state.text.replace(old, new)
        report.append(("edit", rel, op["id"]))

    for op in APPENDS:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        if norm(op["marker"]) in norm(state.text):
            report.append(("already", rel, op["id"]))
            continue
        line_end = "\r\n" if state.eol == "crlf" else "\n"
        if state.text and not state.text.endswith("\n"):
            state.text += line_end
        state.text += fit(op["text"], state.eol)
        if not state.text.endswith("\n"):
            state.text += line_end
        report.append(("append", rel, op["id"]))

    for op in REPLACES:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        if norm(state.text) == norm(op["text"]):
            report.append(("already", rel, op["id"]))
        elif sha_of(norm(state.text).encode("utf-8")) == op["old_sha"]:
            state.text = fit(op["text"], state.eol)
            report.append(("replace", rel, op["id"]))
        else:
            complain(rel, "%s: this is not the version I tested against, so I will not replace it." % rel)

    for op in NEW_FILES:
        rel = op["path"]
        if (ROOT / rel).exists():
            state = get(rel)
            if state is not None and (norm(state.text) == norm(op["text"]) or rel in made_before):
                report.append(("already", rel, "new file"))
            elif state is not None:
                complain(rel, "%s: it exists already with other content, so I will not overwrite it." % rel)
            continue
        files[rel] = FileState(rel, fit(op["text"], new_eol), new_eol, False)
        report.append(("new", rel, "new file"))

    for rel, state in files.items():
        if state is not None and state.changed:
            bad = check_syntax(rel, state.text)
            if bad:
                complain(rel, bad)
    return files, report, problems


def write_files(files):
    """Back up what exists, write the manifest, then write the files (each through a temporary file). Returns the paths written."""
    BACKUP.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest.update({"turn": TURN, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    for key in ("modified", "created"):
        manifest.setdefault(key, [])
    manifest.setdefault("sha", {})
    todo = []
    for rel, state in files.items():
        if state is None or not state.changed:
            continue
        data = state.text.encode("utf-8")
        todo.append((rel, data))
        if state.existed:
            if rel not in manifest["modified"]:
                manifest["modified"].append(rel)
            saved = BACKUP / rel
            if not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(ROOT / rel), str(saved))
        elif rel not in manifest["created"]:
            manifest["created"].append(rel)
        manifest["sha"][rel] = sha_of(data)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        for rel, data in todo:
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".patch_tmp")
            temp.write_bytes(data)
            os.replace(str(temp), str(target))
    except Exception as err:  # noqa: BLE001
        say("A write failed (%s). I am putting your files back." % type(err).__name__)
        for note in restore(manifest, force=True):
            say("  " + note)
        raise
    return [rel for rel, _ in todo]


def restore(manifest, force=False):
    """Put the backed-up files back and remove the files this patch made. Returns notes about what was left alone."""
    notes = []
    shas = manifest.get("sha", {})
    for rel in manifest.get("modified", []):
        saved, target = BACKUP / rel, ROOT / rel
        if not saved.exists():
            notes.append("%s: no backup found, left as it is." % rel)
            continue
        original = saved.read_bytes()
        if target.exists() and not force:
            now = target.read_bytes()
            if now != original and shas.get(rel) and sha_of(now) != shas[rel]:
                notes.append("%s: you changed it after the patch, so I left it (add --force to put the old version back anyway)." % rel)
                continue
        target.write_bytes(original)
    for rel in manifest.get("created", []):
        target = ROOT / rel
        if not target.exists():
            continue
        if not force and shas.get(rel) and sha_of(target.read_bytes()) != shas[rel]:
            notes.append("%s: you changed it after the patch, so I left it (add --force to remove it anyway)." % rel)
            continue
        target.unlink()
        parent = target.parent
        while parent != ROOT and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()  # a folder this patch made and nothing else uses
            parent = parent.parent
    return notes


def undo(force):
    manifest = load_manifest()
    if not manifest:
        say("Nothing to undo: there is no backup of turn %d (%s)." % (TURN, BACKUP))
        return 0
    notes = restore(manifest, force=force)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    BACKUP.rename(BACKUP.with_name("turn%d_undone_%s" % (TURN, stamp)))
    say("Turn %d is undone: %d file(s) put back, %d file(s) removed." % (TURN, len(manifest.get("modified", [])), len(manifest.get("created", []))))
    for note in notes:
        say("  " + note)
    return 0


def parse_run(text, code, seconds):
    failed = set(re.findall(r"^(?:FAILED|ERROR) (\S+)", text, re.M))
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for line in reversed([line for line in text.strip().splitlines() if line.strip()]):
        found = re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", line)
        if found:
            for number, word in found:
                counts["error" if word.startswith("error") else word] = int(number)
            break
    return {"code": code, "seconds": seconds, "failed_ids": failed, "ok": code in (0, 1), **counts}


def run_tests(label):
    """One free test run: no keys, no network. Returns a dict, or None when pytest is missing."""
    if importlib.util.find_spec("pytest") is None:
        say("")
        say("pytest is not installed in this Python, so I skip the tests. To install it:  python -m pip install pytest")
        return None
    env = dict(os.environ)
    for name in BLANK_KEYS:
        env[name] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    say("")
    say("Tests %s (free: no keys, no network). This can take a few minutes ..." % label)
    command = [sys.executable, "-u", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "console_output_style=classic", "--tb=line", "-rfE", "--maxfail=300"]
    started = time.time()
    process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer = threading.Timer(TEST_TIMEOUT, process.kill)
    timer.start()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pieces = []
    try:
        while True:
            chunk = process.stdout.read(1)
            if not chunk:
                break
            shown = decoder.decode(chunk)
            pieces.append(shown)
            sys.stdout.write(shown)
            sys.stdout.flush()
    finally:
        timer.cancel()
    code = process.wait()
    say("")
    return parse_run("".join(pieces), code, time.time() - started)


def summary(run):
    return "%d passed, %d failed, %d errors, %d skipped (%.0f s)" % (run["passed"], run["failed"], run["error"], run["skipped"], run["seconds"])


def show_diff(files):
    for rel, state in files.items():
        if state is None or not state.changed:
            continue
        old = [] if not state.existed else norm(state.original).splitlines()
        for line in difflib.unified_diff(old, norm(state.text).splitlines(), "a/" + rel, "b/" + rel, lineterm="", n=2):
            say(line)


def run_paid():
    say("")
    say("PAID PROOF: " + PAID["what"])
    say("COLAB: no | MODEL: unchanged | CLAUDE COST: " + PAID["estimate"])
    command = [sys.executable, str(ROOT / PAID["script"])] + list(PAID.get("args", []))
    return subprocess.call(command, cwd=str(ROOT))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn %d: %s" % (TURN, TITLE))
    parser.add_argument("--check", action="store_true", help="say what would change and write nothing")
    parser.add_argument("--diff", action="store_true", help="with --check: show every changed line")
    parser.add_argument("--undo", action="store_true", help="put every file back as it was before this patch")
    parser.add_argument("--force", action="store_true", help="with --undo: also put back files you changed after the patch")
    parser.add_argument("--no-tests", action="store_true", help="do not run the tests before and after")
    if PAID:
        parser.add_argument("--spend", action="store_true", help="after the patch, run the paid proof (%s)" % PAID["estimate"])
    args = parser.parse_args(argv)
    spend = bool(PAID) and args.spend

    if not (ROOT / "config.py").is_file() or not (ROOT / "bot").is_dir():
        say("This file must sit in the patches folder inside filings_analyst, next to config.py and the bot folder. Not found in: %s" % ROOT)
        return 2
    say("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents" + ((" (the paid proof, only with --spend: %s)" % PAID["estimate"]) if PAID else ""))
    say("Turn %d: %s" % (TURN, TITLE))
    say("Project folder: %s" % ROOT)
    if args.undo:
        return undo(args.force)

    files, report, problems = build_plan()
    if problems:
        say("")
        say("I did NOT change anything, because these do not fit:")
        for problem in problems:
            say("  - " + problem)
        say("Send me this text and I will fix the patch.")
        return 2

    changed = [rel for rel, state in files.items() if state is not None and state.changed]
    kinds = {}
    for kind, _rel, _id in report:
        kinds[kind] = kinds.get(kind, 0) + 1
    say("")
    for line in INTRO:
        say("  " + line)
    say("")
    say("Plan: %d change(s) in existing files, %d new file(s), %d part(s) already in place." % (
        kinds.get("edit", 0) + kinds.get("append", 0) + kinds.get("replace", 0), kinds.get("new", 0), kinds.get("already", 0)))
    for rel in changed:
        say("  %s %s" % ("new   " if not files[rel].existed else "change", rel))
    if args.check:
        if args.diff:
            say("")
            show_diff(files)
        say("")
        say("Nothing was written (--check).")
        return 0

    if not changed:
        say("")
        say("Turn %d is already applied. Nothing to do." % TURN)
        if spend:
            return run_paid()
        if PAID:
            say("The paid proof was not run. To run it (%s):  python patches\\apply_turn%d.py --spend" % (PAID["estimate"], TURN))
        return 0

    before = None if args.no_tests else run_tests("BEFORE the patch")
    write_files(files)
    say("Wrote %d file(s). Old versions are saved in %s" % (len(changed), BACKUP))
    say("To go back:  python patches\\apply_turn%d.py --undo" % TURN)
    after = None if args.no_tests else run_tests("AFTER the patch")

    new_failures = []
    if after is not None:
        if before is not None:
            say("Before the patch: " + summary(before))
        say("After the patch:  " + summary(after))
        new_failures = sorted(after["failed_ids"] - (before["failed_ids"] if before else set()))
        if not after["ok"] and not after["failed_ids"]:
            new_failures = ["(pytest stopped early, exit code %s)" % after["code"]]
    say("")
    if after is None:
        say("RESULT: turn %d applied. The tests were not run." % TURN)
    elif new_failures:
        say("RESULT: turn %d applied, BUT these tests fail now and did not fail before:" % TURN)
        for name in new_failures[:30]:
            say("  - " + name)
        say("Your files are patched. To go back:  python patches\\apply_turn%d.py --undo   (or send me this text to repair it)" % TURN)
    else:
        say("RESULT: turn %d applied. No new test failures." % TURN)
    say("")
    say("What to do next:")
    for line in NEXT:
        say("  - " + line)
    if spend and not new_failures:
        run_paid()
    elif PAID and not spend:
        say("  - The paid proof was NOT run. To run it (%s):  python patches\\apply_turn%d.py --spend" % (PAID["estimate"], TURN))
    elif spend and new_failures:
        say("  - I did not start the paid proof because of the failing tests above.")
    return 1 if new_failures else 0


if __name__ == "__main__":
    sys.exit(main())
