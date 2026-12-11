"""Turn 3: pgvector. The pieces that Qdrant holds, copied into one table of your Postgres, with an HNSW and an IVFFlat index to try.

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
