"""Turn 12: loading a lot of data fast, step by step, with plain psycopg2 on three small tables of your own in the schema lab.

    python -m db.bulk_load_lab             run the seven steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.bulk_load_lab --clean     drop lab.bulk_pages, lab.bulk_stage and lab.bulk_indexed

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. db\\pgvector.py copies the 11,164 pieces with the same helpers.
The made-up pieces hold a comma, quotes, a tab, a backslash and a line break on purpose: that is what breaks a COPY that was written by hand.
Every statement is a fixed text. The only part that is ever put into a text is the schema name, and that goes through psycopg2.sql.Identifier (db\\psycopg2_lab.py).
One statement for each record is slow because each one is a round trip to the database. Over the internet a round trip costs far more than the work, so the gap is wider on Supabase than here.

What each step shows, in the order it runs (the slow methods get 100 records, the fast ones 20,000, and the time is also given for 1,000 records so they can be compared):
  1. One statement for each record: execute in a loop, one commit at the end.
  2. executemany: it looks like one call, but psycopg2 still sends one statement for each record.
  3. execute_values: many records in one statement, 1,000 at a time (page_size).
  4. COPY from memory: the fastest way in. The records are written as CSV text and Postgres reads the whole text in one call.
  5. COPY through a file and back out: the same, from a file on disk, and then COPY TO to export. What comes back is equal to what went in.
  6. Indexes: load first and make the indexes after, or make the indexes first. The first is usually faster, and the gap grows with the number of records, because an index is built once
     instead of being changed 20,000 times. With only 20,000 small records the two times can be close.
  7. Staging and ON CONFLICT: load into a table without rules, then move into the real table with an upsert. Run it twice and the second time changes nothing.
After every load a checksum made inside the database (an md5 of all the records) is compared with the checksum of the same records made here: the same bytes arrived.
"""
import argparse
import csv
import hashlib
import io
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema, connect, fill  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
TABLES = ("bulk_pages", "bulk_stage", "bulk_indexed")
SLOW_COUNT = 100
BULK_COUNT = 20000
PAGE_SIZE = 1000
DOCS = ("3M_2018_10K", "Apple_2020_10K", "Acme_2020_policy", "Nike_2019_10K")

CREATE_SCHEMA = "create schema if not exists {schema}"
DROP_TABLE = "drop table if exists {schema}.{name}"
CREATE_PAGES = "create table if not exists {schema}.bulk_pages (id integer primary key, doc text not null, page integer not null, body text not null)"
CREATE_STAGE = "create unlogged table if not exists {schema}.bulk_stage (id integer, doc text, page integer, body text)"
CREATE_INDEXED = "create table {schema}.bulk_indexed (id integer primary key, doc text not null, page integer not null, body text not null)"
INDEX_DOC = "create index bulk_indexed_doc_idx on {schema}.bulk_indexed (doc)"
INDEX_PAGE = "create index bulk_indexed_page_idx on {schema}.bulk_indexed (page)"
EMPTY = "truncate {schema}.{name}"
INSERT_ONE = "insert into {schema}.bulk_pages (id, doc, page, body) values (%s, %s, %s, %s)"
INSERT_MANY = "insert into {schema}.bulk_pages (id, doc, page, body) values %s"
COPY_IN = "copy {schema}.bulk_pages (id, doc, page, body) from stdin with (format csv)"
COPY_OUT = "copy {schema}.bulk_pages (id, doc, page, body) to stdout with (format csv)"
COPY_INDEXED = "copy {schema}.bulk_indexed (id, doc, page, body) from stdin with (format csv)"
COPY_STAGE = "copy {schema}.bulk_stage (id, doc, page, body) from stdin with (format csv)"
CHECKSUM = "select count(*), md5(string_agg(id::text || '|' || doc || '|' || page::text || '|' || body, chr(10) order by id)) from {schema}.bulk_pages"
CHECKSUM_INDEXED = "select count(*), md5(string_agg(id::text || '|' || doc || '|' || page::text || '|' || body, chr(10) order by id)) from {schema}.bulk_indexed"
COUNT_PAGES = "select count(*) from {schema}.bulk_pages"
UPSERT = (
    "insert into {schema}.bulk_pages (id, doc, page, body) select id, doc, page, body from {schema}.bulk_stage "
    "on conflict (id) do update set body = excluded.body where {schema}.bulk_pages.body is distinct from excluded.body"
)


# ---------- the made-up records ----------

def make_records(count, start=1, changed=False):
    """count made-up pieces as (id, doc, page, body). The body is the nasty part: comma, quotes, tab, backslash and a line break."""
    suffix = " (changed)" if changed else ""
    return [(number, DOCS[number % 4], 1 + number % 300, 'record ' + str(number) + ': "quoted", with a comma,\ta tab and a back\\slash\nsecond line' + suffix)
            for number in range(start, start + count)]


def expected_checksum(records):
    """The same md5 that the database makes, made here from the records before they went in."""
    text = chr(10).join(str(number) + "|" + doc + "|" + str(page) + "|" + body for number, doc, page, body in sorted(records))
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def csv_text(records):
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(records)
    buffer.seek(0)
    return buffer


# ---------- helpers ----------

def timed(work):
    started = time.perf_counter()
    result = work()
    return result, time.perf_counter() - started


def per_thousand(seconds, count):
    return seconds * 1000 / count


def stored(cursor, schema, template=CHECKSUM):
    cursor.execute(fill(template, schema))
    return cursor.fetchone()


def prepare(connection, schema):
    cursor = connection.cursor()
    for template in (CREATE_SCHEMA, CREATE_PAGES, CREATE_STAGE):
        cursor.execute(fill(template, schema))
    connection.commit()
    cursor.close()


def empty(connection, schema, name="bulk_pages"):
    cursor = connection.cursor()
    cursor.execute(fill(EMPTY, schema, name=name))
    connection.commit()


def compared(slow, slow_count, seconds, count):
    """How a load compares with step 1, in words that stay true for any measurement: the seconds for 1,000 records of one against the other."""
    ratio = per_thousand(slow, slow_count) / max(per_thousand(seconds, count), 0.000001)
    if ratio >= 1.5:
        return (format(ratio, ".1f") if ratio < 10 else format(ratio, ".0f")) + " times faster than"
    if ratio <= 1 / 1.5:
        return (format(1 / ratio, ".1f") if 1 / ratio < 10 else format(1 / ratio, ".0f")) + " times slower than"
    return "about as fast as"


def line(label, count, seconds):
    return label + ": " + format(count, ",") + " records in " + format(seconds, ".2f") + " seconds, " + format(per_thousand(seconds, count), ".2f") + " seconds for 1,000"


# ---------- the seven steps ----------

def step_1_one_by_one(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(SLOW_COUNT)
    cursor = connection.cursor()
    statement = fill(INSERT_ONE, schema)

    def load():
        for record in records:
            cursor.execute(statement, record)
        connection.commit()

    _, seconds = timed(load)
    count, checksum = stored(cursor, schema)
    connection.commit()
    say("1. " + line("one statement for each record", count, seconds) + ". The checksum in the database is the checksum of the records: " + ("yes" if checksum == expected_checksum(records) else "NO") + ".")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_2_executemany(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(SLOW_COUNT)
    cursor = connection.cursor()
    statement = fill(INSERT_ONE, schema)
    _, seconds = timed(lambda: (cursor.executemany(statement, records), connection.commit()))
    count, checksum = stored(cursor, schema)
    connection.commit()
    slow = found["step_1_one_by_one"]["seconds"]
    say("2. " + line("executemany", count, seconds) + ". That is " + compared(slow, SLOW_COUNT, seconds, count) + " step 1: psycopg2 still sends one statement for each record, only the loop is hidden.")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_3_execute_values(connection, schema, say, found):
    from psycopg2.extras import execute_values

    empty(connection, schema)
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    statement = fill(INSERT_MANY, schema)
    _, seconds = timed(lambda: (execute_values(cursor, statement, records, page_size=PAGE_SIZE), connection.commit()))
    count, checksum = stored(cursor, schema)
    connection.commit()
    slow = found["step_1_one_by_one"]["seconds"]
    say("3. " + line("execute_values (" + str(PAGE_SIZE) + " at a time, " + str(BULK_COUNT // PAGE_SIZE) + " statements)", count, seconds) + ". For 1,000 records that is "
        + compared(slow, SLOW_COUNT, seconds, count) + " step 1.")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_4_copy_from_memory(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    statement = fill(COPY_IN, schema)

    def load():
        cursor.copy_expert(statement, csv_text(records))
        connection.commit()

    _, seconds = timed(load)
    count, checksum = stored(cursor, schema)
    connection.commit()
    before = found["step_3_execute_values"]["seconds"]
    say("4. " + line("COPY from memory", count, seconds) + ". execute_values needed " + format(before, ".2f") + " seconds for the same records. The checksum matches: " + ("yes" if checksum == expected_checksum(records) else "NO") + " (comma, quotes, tab and line break all arrived).")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_5_copy_with_a_file(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "pieces_in.csv"
        source.write_text(csv_text(records).read(), encoding="utf-8", newline="")

        def load():
            with open(source, "r", encoding="utf-8", newline="") as handle:
                cursor.copy_expert(fill(COPY_IN, schema), handle)
            connection.commit()

        _, seconds = timed(load)
        count, checksum = stored(cursor, schema)
        target = Path(folder) / "pieces_out.csv"
        with open(target, "w", encoding="utf-8", newline="") as handle:
            cursor.copy_expert(fill(COPY_OUT, schema), handle)
        connection.commit()
        with open(target, "r", encoding="utf-8", newline="") as handle:
            exported = [(int(number), doc, int(page), body) for number, doc, page, body in csv.reader(handle)]
    same_back = sorted(exported) == sorted(records)
    say("5. " + line("COPY from a file", count, seconds) + ". COPY TO wrote the table out again: " + str(len(exported)) + " records, equal to what went in: " + ("yes" if same_back else "NO") + ".")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records), "exported": len(exported), "same_back": same_back}


def step_6_indexes_after_the_load(connection, schema, say, found):
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    timings = {}
    for order in ("indexes first", "indexes after"):
        cursor.execute(fill(DROP_TABLE, schema, name="bulk_indexed"))
        cursor.execute(fill(CREATE_INDEXED, schema))
        started = time.perf_counter()
        if order == "indexes first":
            cursor.execute(fill(INDEX_DOC, schema))
            cursor.execute(fill(INDEX_PAGE, schema))
        cursor.copy_expert(fill(COPY_INDEXED, schema), csv_text(records))
        if order == "indexes after":
            cursor.execute(fill(INDEX_DOC, schema))
            cursor.execute(fill(INDEX_PAGE, schema))
        connection.commit()
        timings[order] = time.perf_counter() - started
    count, checksum = stored(cursor, schema, CHECKSUM_INDEXED)
    connection.commit()
    say("6. indexes: with the two indexes made before the load the whole job took " + format(timings["indexes first"], ".2f") + " seconds, with the indexes made after the load "
        + format(timings["indexes after"], ".2f") + " seconds. Both tables hold " + str(count) + " records and the checksum matches: " + ("yes" if checksum == expected_checksum(records) else "NO") + ".")
    return {"timings": timings, "records": count, "same": checksum == expected_checksum(records)}


def step_7_staging_and_upsert(connection, schema, say, found):
    cursor = connection.cursor()
    before = stored(cursor, schema, COUNT_PAGES)[0]  # step 5 left 20,000 records in lab.bulk_pages
    results = []
    for _ in range(2):
        empty(connection, schema, name="bulk_stage")
        staged = make_records(100, start=1, changed=True) + make_records(BULK_COUNT - 100, start=101) + make_records(100, start=BULK_COUNT + 1)
        cursor.copy_expert(fill(COPY_STAGE, schema), csv_text(staged))  # the stage has no rules, so a COPY into it cannot fail on a duplicate
        cursor.execute(fill(UPSERT, schema))
        touched = cursor.rowcount
        connection.commit()
        results.append((touched, stored(cursor, schema, COUNT_PAGES)[0]))
        connection.commit()
    first_touched, first_total = results[0]
    second_touched, second_total = results[1]
    inserted = first_total - before
    say("7. staging and ON CONFLICT: " + str(len(staged)) + " staged records, " + str(before) + " already in the table. The first upsert touched " + str(first_touched) + ": " + str(inserted) + " new, "
        + str(first_touched - inserted) + " changed, the rest left alone. The second upsert touched " + str(second_touched) + " (run it as often as you like). The table holds " + str(second_total) + " records.")
    return {"before": before, "first_touched": first_touched, "inserted": inserted, "second_touched": second_touched, "total": second_total}


STEPS = (step_1_one_by_one, step_2_executemany, step_3_execute_values, step_4_copy_from_memory,
         step_5_copy_with_a_file, step_6_indexes_after_the_load, step_7_staging_and_upsert)


def run(connection, schema=SCHEMA, say=print):
    """Run the seven steps. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    prepare(connection, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(connection, schema, say, found)
    return found


def clean(connection, schema=SCHEMA):
    """Drop the three tables of this lab. Nothing else."""
    check_schema(schema)
    cursor = connection.cursor()
    for name in TABLES:
        cursor.execute(fill(DROP_TABLE, schema, name=name))
    connection.commit()
    cursor.close()


def main(argv=None, connection=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Loading a lot of data fast, step by step, on three small tables in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.bulk_pages, lab.bulk_stage and lab.bulk_indexed")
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
            print("Dropped lab.bulk_pages, lab.bulk_stage and lab.bulk_indexed.")
            return 0
        run(connection)
        print("Done. Look at the data in the Supabase SQL Editor:  select count(*) from lab.bulk_pages;")
        print("Take the tables away again with:  python -m db.bulk_load_lab --clean")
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
