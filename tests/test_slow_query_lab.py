"""Tests for turn 12: hunting a slow query (python -m db.slow_query_lab).

    python -m pytest -q tests\\test_slow_query_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
It makes 100,000 events in a scratch schema (about 2 seconds) and reads the plans that Postgres gives. Only facts that cannot change from one run to the next are asserted:
the kind of scan, what was thrown away, how many pages were read. A time in milliseconds is printed by the lab but never asserted, because a busy computer would make the test fail for nothing.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402


# ---------- 1. no database ----------

def test_the_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_uses_the_engine():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import slow_query_lab

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            slow_query_lab.run(None, schema=wrong, say=lambda line: None)
        with pytest.raises(ValueError):
            slow_query_lab.clean(None, schema=wrong)
    assert len(slow_query_lab.STEPS) == 8 and slow_query_lab.DOCS * 500 == slow_query_lab.EVENTS


def test_explain_and_analyze_are_statements_that_compile_to_the_postgres_text():
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql

    from db import slow_query_lab

    explained = str(slow_query_lab.Explain(select(slow_query_lab.Doc.id)).compile(dialect=postgresql.dialect()))
    assert explained.startswith("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT") and "lab.sq_docs" in explained
    assert str(slow_query_lab.Analyze(slow_query_lab.Doc.__table__).compile(dialect=postgresql.dialect())) == "ANALYZE lab.sq_docs"


def test_the_plan_helpers_walk_every_node_and_tell_an_index_from_a_full_read():
    pytest.importorskip("sqlalchemy")
    from db import slow_query_lab

    plan = {"Node Type": "Aggregate", "Plans": [{"Node Type": "Bitmap Heap Scan", "Plans": [{"Node Type": "Bitmap Index Scan"}]}, {"Node Type": "Seq Scan"}]}
    assert [node["Node Type"] for node in slow_query_lab.walk(plan)] == ["Aggregate", "Bitmap Heap Scan", "Bitmap Index Scan", "Seq Scan"]
    assert slow_query_lab.uses_index({"types": ["Aggregate", "Bitmap Heap Scan", "Bitmap Index Scan"]})
    assert slow_query_lab.uses_index({"types": ["Aggregate", "Index Only Scan"]})
    assert not slow_query_lab.uses_index({"types": ["Aggregate", "Seq Scan"]})


def test_a_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import slow_query_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert slow_query_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_eight_steps_show_what_an_index_a_cast_and_old_statistics_do_to_a_plan():
    pytest.importorskip("psycopg2")
    from db import slow_query_lab

    engine = pgh.sync_engine()
    with pgh.schema_to_drop("sq") as schema:
        messages = []
        found = slow_query_lab.run(engine, schema=schema, say=messages.append)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
        assert found["step_1_build"] == {"docs": 200, "events": 100000}

        bare = found["step_2_without_an_index"]
        assert bare["scan"] == "Seq Scan" and bare["found"] == 500, "one filing has 500 events"
        assert bare["thrown_away"] == 100000 - 500, "without an index every other event was read and thrown away"
        assert bare["pages"] > 500

        indexed = found["step_3_with_an_index"]
        assert indexed["found"] == 500 and "Seq Scan" not in indexed["types"] and slow_query_lab.uses_index(indexed), "the index was used"
        assert indexed["thrown_away"] < 1000 and indexed["pages"] < bare["pages"], "far fewer pages were read and far fewer events thrown away"

        cast = found["step_4_a_function_defeats_the_index"]
        assert cast["cast"]["found"] == cast["range"]["found"] > 0, "both ways ask the same question"
        assert cast["cast"]["scan"] == "Seq Scan" and cast["cast"]["thrown_away"] > 90000, "a function on the column hid the index"
        assert cast["range"]["scan"] != "Seq Scan" and cast["range"]["thrown_away"] < 1000 and cast["range"]["pages"] < cast["cast"]["pages"], "a range on the bare column found it"

        stats = found["step_5_statistics"]
        assert stats["actual"] == 100 and stats["stale"] <= 5, "before ANALYZE the planner expected almost none"
        assert 30 <= stats["fresh"] <= 300, "after ANALYZE it expected about the right number (the sample is random, so only the size is asserted)"

        unused = found["step_6_unused_indexes"]
        assert unused["unused"] == ["sq_events_note_idx"], "the index that was never used and enforces no rule"
        assert unused["scans"]["sq_events_note_idx"] == 0 and unused["scans"]["sq_events_doc_idx"] >= 1 and unused["scans"]["sq_events_asked_idx"] >= 1
        assert "sq_events_pkey" in unused["scans"] and "sq_events_pkey" not in unused["unused"], "a primary key enforces a rule, so it is never called unused"

        statements = found["step_7_pg_stat_statements"]
        assert isinstance(statements["available"], bool) and statements["available"] == bool(statements["top"])

        plus_one = found["step_8_n_plus_one"]
        assert (plus_one["lazy"], plus_one["selectin"], plus_one["grouped"]) == (11, 2, 1), "11 statements, then 2, then 1, for the same totals"
        assert plus_one["totals"][0] == plus_one["totals"][1] == plus_one["totals"][2] > 0

        from sqlalchemy import text

        with engine.connect() as connection:
            names = [item[0] for item in connection.execute(text("select table_name from information_schema.tables where table_schema = :schema order by 1"), {"schema": schema})]
        assert names == ["sq_docs", "sq_events"]
        slow_query_lab.clean(engine, schema=schema)
        with engine.connect() as connection:
            assert connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema}).scalar() == 0
    engine.dispose()
