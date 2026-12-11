"""Turn 2: the 11 SQL views, the read-only engine and the report command on a real Postgres.
Skipped unless TEST_DATABASE_URL points at a Postgres on this computer (a hosted database is never touched).

    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
    python -m pytest -q tests\\test_db_views.py

Nothing stays behind: most tests run inside one transaction that is rolled back, and the one that has to commit uses a schema that is
dropped again at the end. On GitHub the checks workflow starts a Postgres 16 and sets TEST_DATABASE_URL for it.
"""
import json
import os
import sys
import uuid
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402
from db import queries, sql_report, views  # noqa: E402
from monitor import charts, metrics  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

URL = os.getenv("TEST_DATABASE_URL", "")
SCHEMA = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")


def on_this_computer():
    return bool(URL) and (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS


pytestmark = pytest.mark.skipif(not on_this_computer(), reason="set TEST_DATABASE_URL to a Postgres on this computer to run the view tests")

DEFAULTS = {"source": "app", "role": "guest", "mode": "plain", "blocked": "", "cost_cents": 0, "seconds": 1, "tokens_in": 0, "tokens_out": 0,
            "calls": 1, "no_citation": False, "pii_hidden": False, "injection": False, "model": "m", "pieces": 3, "whole_pages": 0,
            "search_seconds": 0.5, "search_problem": ""}


def add(connection, **fields):
    record = dict(DEFAULTS, **fields)
    names = list(record)
    if "queries" in record:
        record["queries"] = json.dumps(record["queries"])
    marks = [("cast(:" + name + " as jsonb)") if name == "queries" else (":" + name) for name in names]
    connection.execute(text("insert into requests (" + ", ".join(names) + ") values (" + ", ".join(marks) + ")"), record)


def add_run(connection, tag, when, points, cost, questions=75, partial=False, key="correct"):
    connection.execute(text("insert into eval_runs (created_at, tag, split, partial, questions, scores, cost_cents) values (:when, :tag, 'test', :partial, :questions, cast(:scores as jsonb), :cost)"),
                       {"when": when, "tag": tag, "partial": partial, "questions": questions, "scores": json.dumps({key: {"points": points}}), "cost": cost})


def fetch(connection, name):
    assert name in views.VIEW_NAMES
    return [dict(item) for item in connection.execute(text("select * from " + name)).mappings().all()]


def sample_records():
    """Ten requests over three weeks, with a Sunday night, a Monday morning and a time zone that moves a request to the day before."""
    records = []

    def one(when, **fields):
        records.append(dict({"created_at": when, "source": "app", "mode": "plain", "blocked": "", "cost_cents": 1.0, "seconds": 2.0, "no_citation": False, "thumb": None}, **fields))

    one("2026-11-02T10:00:00+00:00", cost_cents=1.25, seconds=2.5)
    one("2026-11-03T10:00:00+00:00", cost_cents=0.75, seconds=3.5, no_citation=True, thumb=-1)
    one("2026-11-08T23:59:59+00:00", cost_cents=2.0, seconds=10.0, mode="agent", thumb=1)
    one("2026-11-09T03:00:00+05:00", cost_cents=1.0, seconds=4.0)  # 22:00 UTC on the Sunday: still the first week
    one("2026-11-09T00:00:00+00:00", cost_cents=3.0, seconds=6.0, no_citation=True)  # Monday: the second week
    one("2026-11-10T10:00:00+00:00", cost_cents=0.5, seconds=1.5, thumb=-1)
    one("2026-11-10T11:00:00+00:00", cost_cents=0.5, seconds=1.0, blocked="advice")  # blocked: not an answer
    one("2026-11-10T12:00:00+00:00", cost_cents=9.0, seconds=9.0, source="eval")  # not the public app
    one("2026-11-16T10:00:00+00:00", cost_cents=1.1, seconds=7.0, mode="agent", no_citation=True, thumb=1)
    one("2026-11-17T10:00:00+00:00", cost_cents=1.2, seconds=8.0)
    return records


def connect(prepare=None):
    engine = create_engine(dbe.normalize_url(URL))
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql("create schema pytest_views")
        connection.exec_driver_sql("set local search_path = pytest_views")
        if prepare:
            prepare(connection)
        connection.exec_driver_sql(SCHEMA)
    except BaseException:
        transaction.rollback()
        connection.close()
        engine.dispose()
        raise
    return engine, connection, transaction


def close(engine, connection, transaction):
    transaction.rollback()
    connection.close()
    engine.dispose()


@pytest.fixture
def pg():
    parts = connect()
    yield parts[1]
    close(*parts)


@pytest.fixture
def pg_api():
    """The same schema, with the two public API logins of Supabase and Supabase's habit of giving them every new table."""
    def prepare(connection):
        try:
            with connection.begin_nested():
                connection.exec_driver_sql("do $$ begin if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if; "
                                           "if not exists (select 1 from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if; end $$")
                connection.exec_driver_sql("alter default privileges in schema pytest_views grant select on tables to anon, authenticated")
        except sqlalchemy.exc.DBAPIError:
            pytest.skip("this database login may not create roles")

    parts = connect(prepare)
    yield parts[1]
    close(*parts)


# ---------- the views ----------

def test_the_schema_runs_twice_and_all_11_views_answer_on_empty_tables(pg):
    pg.exec_driver_sql(SCHEMA)  # the second run changes nothing and fails nowhere
    for name in views.VIEW_NAMES:
        assert fetch(pg, name) == [], name


def test_the_turn_2_block_refuses_to_run_before_the_turn_1_block():
    engine = create_engine(dbe.normalize_url(URL))
    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            connection.exec_driver_sql("create schema pytest_early")
            connection.exec_driver_sql("set local search_path = pytest_early")
            connection.exec_driver_sql(SCHEMA[: SCHEMA.index("-- ---------- Turn 1")])
            with pytest.raises(sqlalchemy.exc.DBAPIError) as problem:
                connection.exec_driver_sql(SCHEMA[SCHEMA.index("-- ---------- Turn 2"):])
            assert "Run the Turn 1 block" in str(problem.value)
            transaction.rollback()
    finally:
        engine.dispose()


def test_cost_per_task_is_by_day_and_mode_for_answered_app_requests_only(pg):
    for record in sample_records():
        add(pg, **record)
    found = {(str(item["day"]), item["mode"]): item for item in fetch(pg, "v_cost_per_task")}
    assert set(found) == {("2026-11-02", "plain"), ("2026-11-03", "plain"), ("2026-11-08", "agent"), ("2026-11-08", "plain"), ("2026-11-09", "plain"), ("2026-11-10", "plain"), ("2026-11-16", "agent"), ("2026-11-17", "plain")}
    assert float(found[("2026-11-10", "plain")]["avg_cents"]) == 0.5 and found[("2026-11-10", "plain")]["answers"] == 1, "the blocked request and the eval request are left out"
    expected = charts.cost_per_task(sample_records())
    assert [(str(item["day"]), item["mode"], item["answers"], float(item["avg_cents"]), float(item["total_cents"])) for item in sorted(fetch(pg, "v_cost_per_task"), key=lambda i: (str(i["day"]), i["mode"]))] == [
        (item["day"], item["mode"], item["answers"], item["avg_cents"], item["total_cents"]) for item in expected]


@pytest.mark.parametrize("count", [1, 2, 3, 19, 20, 21, 40, 57])
def test_p95_in_sql_is_the_same_number_as_the_slowest_one_in_20_of_the_dashboard(pg, count):
    times = [round(((index * 7919) % 1000) / 10, 1) for index in range(count)]
    for index, seconds in enumerate(times):
        add(pg, created_at="2026-11-02T10:00:00+00:00", seconds=seconds, mode="plain")
    found = fetch(pg, "v_latency_p95")
    assert len(found) == 1 and found[0]["answers"] == count
    assert float(found[0]["p95_seconds"]) == metrics.slowest_one_in_20(times)
    assert float(found[0]["max_seconds"]) == max(times)


def test_weekly_drift_in_sql_is_the_same_as_the_python_of_the_dashboard(pg):
    for record in sample_records():
        add(pg, **record)
    in_sql = sorted(fetch(pg, "v_weekly_drift"), key=lambda item: item["week"])
    in_python = charts.weekly_drift(sample_records())
    assert [str(item["week"]) for item in in_sql] == [item["week"] for item in in_python] == ["2026-11-02", "2026-11-09", "2026-11-16"]
    for found, wanted in zip(in_sql, in_python):
        for name in ("answers", "no_citation_per_100", "thumbs_down_per_100", "avg_cents", "p95_seconds", "no_citation_change", "p95_change", "avg_cents_change"):
            have = None if found[name] is None else float(found[name])
            assert have == wanted[name], (found["week"], name, have, wanted[name])
    assert in_python[0]["no_citation_change"] is None and in_python[1]["no_citation_change"] is not None


def test_the_other_live_views_count_what_they_say(pg):
    add(pg, created_at="2026-11-02T10:00:00+00:00", role="guest", blocked="advice", cost_cents=0)
    add(pg, created_at="2026-11-02T11:00:00+00:00", role="guest", blocked="advice", cost_cents=0)
    add(pg, created_at="2026-11-03T11:00:00+00:00", role="guest", blocked="too long " + "x" * 200)
    add(pg, created_at="2026-11-03T12:00:00+00:00", role="hr", mode="agent", cost_cents=2.0, pii_hidden=True, injection=True, failure_type="search missed", thumb=-1, no_citation=True)
    add(pg, created_at="2026-11-03T13:00:00+00:00", role="guest", cost_cents=1.0, search_problem="asked back", pieces=0, whole_pages=2, queries=["a", "b", "c"], search_seconds=1.0)
    add(pg, created_at="2026-11-03T14:00:00+00:00", role="guest", cost_cents=3.0, pieces=4, whole_pages=0, queries=["a"], search_seconds=0.5)
    add(pg, created_at="2026-11-03T15:00:00+00:00", role="guest", cost_cents=7.0, model=None)  # logged before turn 1: no model name
    add(pg, created_at="2026-11-03T16:00:00+00:00", source="check", role="guest", cost_cents=99)
    daily = {(str(item["day"]), item["source"]): item for item in fetch(pg, "v_daily_requests")}
    assert set(daily) == {("2026-11-02", "app"), ("2026-11-03", "app")}, "the write test (check) is left out"
    assert (daily[("2026-11-02", "app")]["requests"], daily[("2026-11-02", "app")]["blocked"], daily[("2026-11-03", "app")]["answered"]) == (2, 2, 4)
    reasons = {(str(item["week"]), item["reason"]): item["blocked_requests"] for item in fetch(pg, "v_block_reasons")}
    assert reasons[("2026-11-02", "advice")] == 2 and len([key for key in reasons if key[1].startswith("too long")]) == 1
    assert max(len(key[1]) for key in reasons) == 80, "a reason is cut to 80 characters"
    health = fetch(pg, "v_search_health")
    assert len(health) == 1, "the second day has only blocked requests, and the request logged before turn 1 has no model name"
    third = health[0]
    assert str(third["day"]) == "2026-11-03" and (third["answers"], third["with_problem"], third["no_pieces"]) == (3, 1, 1)
    assert (float(third["problem_per_100"]), float(third["avg_pieces"]), float(third["avg_whole_pages"]), float(third["avg_search_lines"]), float(third["avg_search_seconds"])) == (33.3, 2.33, 0.67, 1.33, 0.667)
    roles = {item["role"]: item for item in fetch(pg, "v_role_usage")}
    assert roles["guest"]["requests"] == 6 and roles["guest"]["blocked"] == 3 and float(roles["guest"]["blocked_per_100"]) == 50.0
    assert roles["hr"]["pii_hidden"] == 1 and roles["hr"]["injection_found"] == 1 and float(roles["hr"]["avg_cents"]) == 2.0
    failures = {item["failure_type"]: item for item in fetch(pg, "v_failure_types")}
    assert failures["search missed"]["thumbs_down"] == 1 and failures["search missed"]["no_citation"] == 1
    assert failures["(not written yet)"]["blocked"] == 3 and failures["(not written yet)"]["requests"] == 3


def test_the_eval_views_follow_the_scores_the_weeks_and_the_money(pg):
    add_run(pg, "base", "2026-11-03T10:00:00+00:00", 81.3, 9.5)
    add_run(pg, "part", "2026-11-04T10:00:00+00:00", 50.0, 1.2, questions=10, partial=True)
    add_run(pg, "nm", "2026-11-10T10:00:00+00:00", 70.0, 0.0, key="number_match")
    add_run(pg, "v2", "2026-11-11T10:00:00+00:00", 84.0, 9.9)
    history = {item["tag"]: item for item in fetch(pg, "v_eval_history")}
    assert [float(history[tag]["points"]) for tag in ("base", "part", "nm", "v2")] == [81.3, 50.0, 70.0, 84.0]
    drift = sorted(fetch(pg, "v_eval_drift"), key=lambda item: item["week"])
    assert [str(item["week"]) for item in drift] == ["2026-11-02", "2026-11-09"]
    assert float(drift[0]["avg_points"]) == 81.3, "the partial run is left out"
    assert float(drift[1]["avg_points"]) == 77.0 and drift[1]["runs"] == 2 and float(drift[1]["best_points"]) == 84.0
    assert float(drift[1]["change_vs_previous_week"]) == -4.3 and float(drift[1]["change_vs_first_week"]) == -4.3 and drift[0]["change_vs_previous_week"] is None
    cost = {item["tag"]: item for item in fetch(pg, "v_eval_cost")}
    assert float(cost["v2"]["cumulative_cents"]) == 20.6 and float(cost["base"]["cumulative_cents"]) == 9.5 and float(cost["part"]["cents_per_question"]) == 0.12


# ---------- who may read them ----------

def test_the_public_api_logins_cannot_read_the_views_although_every_new_table_is_open_to_them(pg_api):
    pg_api.exec_driver_sql("create table probe (x int)")
    assert pg_api.execute(text("select has_table_privilege('anon', 'pytest_views.probe', 'select')")).scalar() is True, "the setup copies Supabase: new tables are open"
    for name in views.VIEW_NAMES:
        for who in ("anon", "authenticated"):
            assert pg_api.execute(text("select has_table_privilege(:who, :view, 'select')"), {"who": who, "view": "pytest_views." + name}).scalar() is False, (name, who)


def optional_reader_sql():
    block = SCHEMA.split("-- optional-reader-start\n", 1)[1].split("-- optional-reader-end", 1)[0]
    return "\n".join(line[3:] if line.startswith("-- ") else line for line in block.splitlines()).replace("schema public", "schema pytest_views")


def test_the_optional_reader_login_can_read_the_views_and_nothing_else(pg):
    add(pg, created_at="2026-11-02T10:00:00+00:00", question="a private question", cost_cents=1.0)
    try:
        with pg.begin_nested():
            pg.exec_driver_sql(optional_reader_sql())
            pg.exec_driver_sql("set local role report_reader")
    except sqlalchemy.exc.DBAPIError:
        pytest.skip("this database login may not create roles or use them")
    assert len(fetch(pg, "v_cost_per_task")) == 1
    for statement in ("select question from requests", "select * from requests", "insert into requests (role) values ('x')", "delete from requests"):
        with pytest.raises(sqlalchemy.exc.DBAPIError) as refused:
            with pg.begin_nested():
                pg.execute(text(statement))
        assert "permission denied" in str(refused.value), statement
    pg.exec_driver_sql("reset role")


def test_the_read_only_engine_cannot_write_and_the_other_one_can():
    reader, writer = dbe.make_engine(URL), dbe.make_engine(URL, read_only=False)
    try:
        with reader.connect() as connection:
            assert connection.execute(text("select current_setting('transaction_read_only')")).scalar() == "on"
            with pytest.raises(sqlalchemy.exc.DBAPIError) as refused:
                connection.execute(text("create table pytest_readonly_should_fail (x int)"))
            assert "read-only" in str(refused.value)
        with writer.connect() as connection:
            assert connection.execute(text("select current_setting('transaction_read_only')")).scalar() == "off"
    finally:
        reader.dispose()
        writer.dispose()


def test_check_and_the_address_helpers_work_against_the_real_server():
    engine = dbe.make_engine(URL)
    try:
        ok, message = dbe.check(engine=engine)
        assert ok and message.startswith("connected (postgresql 1")
    finally:
        engine.dispose()
    broken = dbe.make_engine("postgresql+psycopg2://nobody@localhost:1/none")
    try:
        ok, message = dbe.check(engine=broken)
        assert not ok and "localhost" not in message and "nobody" not in message
    finally:
        broken.dispose()


# ---------- injection, once more, on Postgres ----------

PAYLOADS = ["'; drop table requests; --", "\" or 1=1 --", "admin' or '1'='1", "guest' union select id, answer from requests --", "1; select pg_sleep(5)", "%", "_", "\\", "\\' or 1=1 --"]


@pytest.mark.parametrize("payload", PAYLOADS)
def test_text_that_looks_like_sql_is_only_data_on_postgres(pg, payload):
    add(pg, created_at="2026-11-02T10:00:00+00:00", question="What is the dividend?")
    with Session(bind=pg, join_transaction_mode="create_savepoint") as session:
        for name in ("role", "mode", "source"):
            assert queries.recent_requests(session, **{name: payload}) == []
        assert queries.count_mentions(session, payload) == 0
        assert len(queries.recent_requests(session, role="guest")) == 1 and queries.count_mentions(session, "DIVIDEND") == 1
    assert pg.execute(text("select count(*) from requests")).scalar() == 1


# ---------- the command, end to end ----------

@pytest.fixture
def committed():
    name = "pytest_cli_" + uuid.uuid4().hex[:8]
    admin = create_engine(dbe.normalize_url(URL), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.exec_driver_sql("create schema " + name)
    seeded = create_engine(dbe.normalize_url(URL), connect_args={"options": "-c search_path=" + name})
    try:
        with seeded.begin() as connection:
            connection.exec_driver_sql(SCHEMA)
            for record in sample_records():
                add(connection, **record)
            add_run(connection, "base", "2026-11-03T10:00:00+00:00", 81.3, 9.5)
        yield name
    finally:
        seeded.dispose()
        with admin.connect() as connection:
            connection.exec_driver_sql("drop schema " + name + " cascade")
        admin.dispose()


def test_the_report_command_prints_the_views_from_a_real_postgres_in_read_only_transactions(committed, capsys):
    reader = create_engine(dbe.normalize_url(URL), connect_args={"options": "-c search_path=" + committed}, execution_options={"postgresql_readonly": True})
    try:
        assert sql_report.main([], engine=reader) == 0
        shown = capsys.readouterr().out
        assert all(name in shown for name in ("v_cost_per_task", "v_latency_p95", "v_weekly_drift", "v_eval_drift")) and "2026-11-16" in shown and "81.3" in shown
        assert sql_report.main(["--view", "v_role_usage"], engine=reader) == 0 and "guest" in capsys.readouterr().out
        assert sql_report.main(["--recent", "3", "--role", "guest"], engine=reader) == 0
        assert sql_report.main(["--mentions", "dividend"], engine=reader) == 0 and "0 logged questions" in capsys.readouterr().out
        for name in views.VIEW_NAMES:
            assert isinstance(sql_report.fetch_view(name, 5, engine=reader), list)
    finally:
        reader.dispose()
