"""Tests for turn 12: transactions and locks (python -m db.transactions_lab).

    python -m pytest -q tests\\test_transactions_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
It runs the eight steps (about 3 seconds): a lost update, a lock that makes the second one wait, a deadlock, a write skew and the two time limits.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402


# ---------- 1. no database ----------

def test_the_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_connects():
    pytest.importorskip("psycopg2")
    from db import transactions_lab

    def must_not_connect():
        raise AssertionError("a connection was opened for a schema that is refused")

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            transactions_lab.run(must_not_connect, schema=wrong, say=lambda line: None)
        with pytest.raises(ValueError):
            transactions_lab.clean(must_not_connect, schema=wrong)
    assert len(transactions_lab.STEPS) == 8 and transactions_lab.TABLES == ("tx_accounts", "tx_jobs", "tx_duty")


def test_every_statement_is_a_fixed_text_that_names_the_schema_and_only_its_own_tables():
    pytest.importorskip("psycopg2")
    from db import transactions_lab

    templates = {name: value for name, value in vars(transactions_lab).items() if name.isupper() and isinstance(value, str) and "{schema}" in value}
    assert len(templates) >= 20
    for name, text in templates.items():
        lowered = text.lower()
        for target in re.findall(r"(?:insert into|(?<!for )update|delete from|drop table(?: if exists)?|create(?: unlogged)? table|truncate|from|join)\s+(\S+)", lowered):
            assert target.startswith("{schema}.") or target in ("generate_series(1,", "pg_sleep(2)"), name + ": " + target
        assert "public." not in lowered and "requests" not in lowered and "filing_chunks" not in lowered and "eval_runs" not in lowered, name


def test_a_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("psycopg2")
    from db import transactions_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert transactions_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_eight_steps_show_each_lesson_run_twice_and_leave_the_schema_clean():
    pytest.importorskip("psycopg2")
    import psycopg2

    from db import transactions_lab

    address = pgh.local_address()

    def connect():
        return psycopg2.connect(address)

    with pgh.schema_to_drop("tx") as schema:
        messages = []
        first = transactions_lab.run(connect, schema=schema, say=messages.append)
        second = transactions_lab.run(connect, schema=schema, say=lambda line: None)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]

        one = first["step_1_all_or_nothing"]
        assert one["kept"] == (7500, 7500) and one["inside"] == 7000 and one["after"] == (7500, 7500), "the rolled back transfer was given back"
        assert one["total_before"] == one["total_after"] == 15000, "money was neither made nor lost"

        levels = first["step_2_isolation_levels"]
        assert levels["READ COMMITTED"] == (10000, 10100, 10100), "it sees the new balance at the next statement"
        assert levels["REPEATABLE READ"] == (10000, 10000, 10100), "the same snapshot until the transaction ends"

        lost = first["step_3_lost_update"]
        assert lost == {"seen": 10000, "final": 10100, "lost": 100}, "two additions of 100, and one of them was lost"

        locked = first["step_4_for_update"]
        assert locked["seen_first"] == 10000 and locked["seen_second"] == 10100 and locked["final"] == 10200, "FOR UPDATE made the second one wait and read the new balance"
        assert 0.1 < locked["waited"] < transactions_lab.WAIT_SECONDS

        skip = first["step_5_nowait_and_skip_locked"]
        assert skip == {"refused": "LockNotAvailable", "one": [1, 2], "two": [3, 4], "left": 0}, "SKIP LOCKED gave each worker different jobs"

        cross = first["step_6_deadlock"]
        assert cross["crossed"] == ["deadlock", "done"], "Postgres stopped exactly one of the two and let the other finish"
        assert cross["ordered"] == ["done", "done"], "the same locks in the same order never deadlock"
        assert 0 < cross["seconds"] < transactions_lab.WAIT_SECONDS

        skew = first["step_7_write_skew"]
        assert skew["REPEATABLE READ"] == {"on_duty": 0, "stopped": False, "tries": 1}, "nobody is on duty: both went off duty on the same old snapshot"
        assert skew["SERIALIZABLE"] == {"on_duty": 1, "stopped": True, "tries": 2}, "SERIALIZABLE stopped one of them, and the retry saw the truth"

        guards = first["step_8_guards"]
        assert guards["statement_timeout"] == "QueryCanceled" and 0.1 < guards["statement_seconds"] < 1.5, "a slow statement is cut after 150 milliseconds"
        assert guards["lock_timeout"] == "LockNotAvailable" and 0.1 < guards["lock_seconds"] < 1.5, "a lock that is waited for too long is given up"
        assert guards["lock_one"] is True and guards["lock_two_while_held"] is False and guards["lock_two_after_commit"] is True, "an advisory lock is held until commit"

        for key in ("step_1_all_or_nothing", "step_2_isolation_levels", "step_3_lost_update", "step_5_nowait_and_skip_locked", "step_7_write_skew"):
            assert first[key] == second[key], key + " gave other facts the second time"

        connection = connect()
        try:
            cursor = connection.cursor()
            cursor.execute("select table_name from information_schema.tables where table_schema = %s order by 1", (schema,))
            assert [item[0] for item in cursor.fetchall()] == ["tx_accounts", "tx_duty", "tx_jobs"]
        finally:
            connection.close()
        transactions_lab.clean(connect, schema=schema)
        connection = connect()
        try:
            cursor = connection.cursor()
            cursor.execute("select count(*) from information_schema.tables where table_schema = %s", (schema,))
            assert cursor.fetchone()[0] == 0
        finally:
            connection.close()
