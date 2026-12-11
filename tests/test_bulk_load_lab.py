"""Tests for turn 12: loading a lot of data fast (python -m db.bulk_load_lab).

    python -m pytest -q tests\\test_bulk_load_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
It loads 20,000 made-up pieces in five ways (about 1 second). Only what cannot change from one run to the next is asserted: that the same bytes arrived, how many arrived and which
records an upsert touched. Times are printed by the lab and compared only where the gap is large and certain (a hundred single statements against twenty batches).
"""
import csv
import hashlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402


# ---------- 1. no database ----------

def test_the_made_up_records_hold_every_character_that_breaks_a_copy_written_by_hand():
    from db import bulk_load_lab

    records = bulk_load_lab.make_records(8)
    assert [item[0] for item in records] == list(range(1, 9)) and len({item[1] for item in bulk_load_lab.make_records(40)}) == 4
    for number, doc, page, body in records:
        assert doc in bulk_load_lab.DOCS and 1 <= page <= 300
        for wanted in (",", '"', "\t", "\\", "\n"):
            assert wanted in body, repr(wanted) + " is missing from record " + str(number)
    assert bulk_load_lab.make_records(3, start=50)[0][0] == 50 and bulk_load_lab.make_records(1, changed=True)[0][3].endswith("(changed)")
    assert len(bulk_load_lab.make_records(bulk_load_lab.BULK_COUNT)) == 20000 and bulk_load_lab.SLOW_COUNT == 100


def test_the_text_for_a_copy_reads_back_as_the_same_records_and_the_checksum_is_the_md5_of_the_database():
    from db import bulk_load_lab

    records = bulk_load_lab.make_records(25)
    back = [(int(number), doc, int(page), body) for number, doc, page, body in csv.reader(io.StringIO(bulk_load_lab.csv_text(records).read(), newline=""))]
    assert back == records, "comma, quotes, tab, backslash and the line break all survive the CSV text"
    assert bulk_load_lab.expected_checksum([(1, "a", 2, "b")]) == hashlib.md5(b"1|a|2|b").hexdigest()
    assert bulk_load_lab.expected_checksum([(2, "x", 1, "y"), (1, "a", 2, "b")]) == hashlib.md5(b"1|a|2|b\n2|x|1|y").hexdigest(), "the records are put in the order of their id, like the database does"


def test_the_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_uses_the_connection():
    pytest.importorskip("psycopg2")
    from db import bulk_load_lab

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            bulk_load_lab.run(None, schema=wrong, say=lambda line: None)
        with pytest.raises(ValueError):
            bulk_load_lab.clean(None, schema=wrong)
    assert len(bulk_load_lab.STEPS) == 7 and bulk_load_lab.TABLES == ("bulk_pages", "bulk_stage", "bulk_indexed")


def test_every_statement_is_a_fixed_text_that_names_the_schema_of_the_lab():
    pytest.importorskip("psycopg2")
    from psycopg2 import sql

    from db import bulk_load_lab, psycopg2_lab

    templates = {name: value for name, value in vars(bulk_load_lab).items() if name.isupper() and isinstance(value, str) and "{schema}" in value}
    assert len(templates) >= 14
    for name, text in templates.items():
        assert "public." not in text and "requests" not in text and "filing_chunks" not in text and "eval_runs" not in text, name
        made = psycopg2_lab.fill(text, "pytest_x_1", name="bulk_pages")
        assert isinstance(made, sql.Composed), name


def test_a_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("psycopg2")
    from db import bulk_load_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert bulk_load_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


def test_the_sentence_about_speed_follows_the_measurement_and_never_claims_more_than_it_shows():
    from db import bulk_load_lab

    compared = bulk_load_lab.compared
    assert compared(1.0, 100, 0.1, 1000) == "100 times faster than"  # 10 seconds for 1,000 records against 0.1
    assert compared(0.2, 100, 1.0, 1000) == "2.0 times faster than"
    assert compared(1.0, 100, 1.0, 100) == "about as fast as" and compared(1.0, 100, 1.2, 100) == "about as fast as" and compared(1.2, 100, 1.0, 100) == "about as fast as"
    assert compared(0.5, 100, 1.0, 100) == "2.0 times slower than" and compared(0.1, 100, 10.0, 100) == "100 times slower than"
    assert compared(1.0, 100, 0.0, 100).endswith("times faster than")  # a time of zero is not a division by zero


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_seven_steps_load_the_same_bytes_every_way_and_the_upsert_changes_only_what_changed():
    pytest.importorskip("psycopg2")
    import psycopg2

    from db import bulk_load_lab

    address = pgh.local_address()
    with pgh.schema_to_drop("bulk") as schema:
        connection = psycopg2.connect(address)
        try:
            messages = []
            found = bulk_load_lab.run(connection, schema=schema, say=messages.append)
            assert len(messages) == 7 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 8)]

            for key, count in (("step_1_one_by_one", 100), ("step_2_executemany", 100), ("step_3_execute_values", 20000), ("step_4_copy_from_memory", 20000), ("step_5_copy_with_a_file", 20000)):
                assert found[key]["records"] == count and found[key]["same"] is True, key + ": the checksum of the database is not the checksum of what was sent"
            assert found["step_5_copy_with_a_file"]["exported"] == 20000 and found["step_5_copy_with_a_file"]["same_back"] is True, "COPY TO gave back what went in"

            slow, batches = found["step_1_one_by_one"], found["step_3_execute_values"]
            assert batches["seconds"] / batches["records"] < slow["seconds"] / slow["records"], "a batch of 1,000 is faster for each record than one statement for each record"

            indexed = found["step_6_indexes_after_the_load"]
            assert indexed["records"] == 20000 and indexed["same"] is True and set(indexed["timings"]) == {"indexes first", "indexes after"}

            upsert = found["step_7_staging_and_upsert"]
            assert upsert == {"before": 20000, "first_touched": 200, "inserted": 100, "second_touched": 0, "total": 20100}, "100 new and 100 changed were touched, the rest was left alone, and a second run touched none"

            cursor = connection.cursor()
            cursor.execute("select table_name from information_schema.tables where table_schema = %s order by 1", (schema,))
            assert [item[0] for item in cursor.fetchall()] == ["bulk_indexed", "bulk_pages", "bulk_stage"]
            cursor.execute("select relpersistence from pg_class where oid = to_regclass(%s)", (schema + ".bulk_stage",))
            assert cursor.fetchone()[0] == "u", "the staging table is unlogged: it skips the write ahead log, so loading into it is faster"
            connection.rollback()

            bulk_load_lab.clean(connection, schema=schema)
            cursor.execute("select count(*) from information_schema.tables where table_schema = %s", (schema,))
            assert cursor.fetchone()[0] == 0
        finally:
            connection.close()


@needs_postgres
def test_a_copy_with_one_bad_record_loads_nothing_at_all():
    pytest.importorskip("psycopg2")
    import psycopg2
    from psycopg2 import errors

    from db import bulk_load_lab
    from db.psycopg2_lab import fill

    address = pgh.local_address()
    with pgh.schema_to_drop("bulkbad") as schema:
        connection = psycopg2.connect(address)
        try:
            bulk_load_lab.prepare(connection, schema)
            cursor = connection.cursor()
            records = bulk_load_lab.make_records(500) + bulk_load_lab.make_records(1, start=250)  # id 250 comes twice: the last record breaks the primary key
            with pytest.raises(errors.UniqueViolation):
                cursor.copy_expert(fill(bulk_load_lab.COPY_IN, schema), bulk_load_lab.csv_text(records))
            connection.rollback()
            cursor.execute(fill(bulk_load_lab.COUNT_PAGES, schema))
            assert cursor.fetchone()[0] == 0, "the 499 good records were not kept: a COPY is one statement, and a statement is all or nothing"
            connection.rollback()
        finally:
            connection.close()
