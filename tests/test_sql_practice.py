"""Turn 3: the 16 practice queries of db\\practice.sql (your old data_analyst_sql.sql, run on the request log).

The file checks need nothing. The result checks run on a real Postgres on this computer (TEST_DATABASE_URL, like tests\\test_db_views.py),
in a transaction that is rolled back, with ten made-up requests whose answers are worked out again here in plain Python.

    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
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
