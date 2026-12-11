"""Turn 2: the database layer on a throw-away SQLite database in memory. No network, no key, no Postgres. Needs sqlalchemy (skipped without it).

    python -m pytest -q tests\\test_db_layer.py
"""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from db import engine as dbe  # noqa: E402
from db import models, queries, sql_report, views  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def lite():
    engine = dbe.make_engine("sqlite://")
    models.Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


def add(engine, **fields):
    fields.setdefault("created_at", NOW)
    with Session(engine) as session:
        session.add(models.Request(**fields))
        session.commit()


# ---------- the address and the errors ----------

def test_addresses_are_changed_into_the_form_sqlalchemy_wants():
    assert dbe.normalize_url("postgres://u:p@h/db") == "postgresql+psycopg2://u:p@h/db"
    assert dbe.normalize_url("postgresql://u@h/db") == "postgresql+psycopg2://u@h/db"
    assert dbe.normalize_url("postgresql+psycopg2://u@h/db") == "postgresql+psycopg2://u@h/db"
    assert dbe.normalize_url("  sqlite://  ") == "sqlite://"
    assert dbe.normalize_url("") == "" and dbe.normalize_url(None) == ""


def test_the_password_is_hidden_when_the_address_is_shown():
    shown = dbe.safe_url("postgresql://me:Sup3rSecretWord@db.example.com:6543/postgres")
    assert "Sup3rSecretWord" not in shown and "me" in shown and "db.example.com" in shown
    assert dbe.safe_url("this is not an address") == "(not a valid database address)"


def test_a_failed_call_becomes_a_short_phrase_without_the_host_or_the_user():
    refused = 'connection to server at "db.example.com" (10.1.2.3), port 5432 failed: FATAL: password authentication failed for user "postgres.abcd"'
    slow = 'connection to server at "db.example.com" (10.1.2.3), port 5432 failed: timeout expired'
    for message in (refused, slow, "could not translate host name \"db.example.com\" to address: Name or service not known", "something odd at db.example.com"):
        phrase = dbe.describe_error(Exception(message))
        assert "example" not in phrase and "postgres.abcd" not in phrase and "10.1.2.3" not in phrase and len(phrase) < 120
    assert "refused" in dbe.describe_error(Exception(refused)) and "in time" in dbe.describe_error(Exception(slow))
    assert "missing" in dbe.describe_error(Exception('relation "v_cost_per_task" does not exist'))
    assert "Exception" in dbe.describe_error(Exception("odd"))


def test_a_database_that_is_not_on_this_computer_must_use_ssl():
    assert dbe.connect_arguments("postgresql+psycopg2://u@db.example.com/x")["sslmode"] == "require"
    assert "sslmode" not in dbe.connect_arguments("postgresql+psycopg2://u@localhost/x")
    assert "sslmode" not in dbe.connect_arguments("postgresql+psycopg2://u@127.0.0.1/x")
    assert "sslmode" not in dbe.connect_arguments("postgresql+psycopg2://u@db.example.com/x?sslmode=verify-full")
    assert dbe.connect_arguments("postgresql+psycopg2://u@h/x")["connect_timeout"] == dbe.CONNECT_SECONDS


def test_without_an_address_the_engine_says_how_to_set_it(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    with pytest.raises(dbe.DatabaseError) as problem:
        dbe.make_engine()
    assert "DATABASE_URL" in str(problem.value)
    assert dbe.check()[0] is False and "DATABASE_URL" in dbe.check()[1]


def test_an_engine_is_made_once_per_address_and_check_reports_it():
    first, second = dbe.get_engine("sqlite://"), dbe.get_engine("sqlite://")
    try:
        assert first is second and dbe.get_engine("sqlite://", read_only=False) is not first
        ok, message = dbe.check(engine=first)
        assert ok and message.startswith("connected (sqlite")
    finally:
        dbe.reset_engines()
    assert not dbe._ENGINES


# ---------- the models ----------

def schema_columns(table):
    text = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    block = re.search(r"create table if not exists " + table + r" \((.*?)\n\);", text, re.S).group(1)
    names = [line.split()[0] for line in block.splitlines() if line.strip() and not line.strip().startswith("--")]
    return set(names) | set(re.findall(r"alter table " + table + r" add column if not exists (\w+)", text))


def test_the_models_have_the_same_columns_as_schema_sql():
    assert set(models.Request.__table__.columns.keys()) == schema_columns("requests")
    assert set(models.EvalRun.__table__.columns.keys()) == schema_columns("eval_runs")


def test_a_request_keeps_its_lists_and_never_prints_what_the_visitor_typed(lite):
    add(lite, question="my private question about the dividend", answer="my private answer", queries=["a", "b"], citations=[{"doc": "X", "page": 3}])
    with dbe.session_scope(lite) as session:
        record = session.scalars(sqlalchemy.select(models.Request)).one()
        assert record.queries == ["a", "b"] and record.citations == [{"doc": "X", "page": 3}] and record.cost_cents == 0
        assert "private" not in repr(record) and "dividend" not in repr(record)


def test_the_session_never_commits(lite):
    with dbe.session_scope(lite) as session:
        session.add(models.Request(role="guest", created_at=NOW))
        session.flush()
    with dbe.session_scope(lite) as session:
        assert session.scalar(sqlalchemy.select(sqlalchemy.func.count()).select_from(models.Request)) == 0


# ---------- the reading helpers ----------

def test_recent_requests_filters_orders_and_limits_and_never_returns_words(lite):
    add(lite, role="guest", mode="plain", cost_cents=1.5, seconds=2.0, created_at=NOW)
    add(lite, role="guest", mode="agent", cost_cents=3.0, seconds=9.0, created_at=NOW.replace(hour=11), question="secret words")
    add(lite, role="hr", mode="agent", cost_cents=0.5, seconds=1.0, created_at=NOW.replace(hour=12), blocked="advice")
    with dbe.session_scope(lite) as session:
        found = queries.recent_requests(session)
        assert [item["role"] for item in found] == ["hr", "guest", "guest"]
        assert not ({"question", "answer", "steps", "citations"} & set(found[0]))
        assert [item["cost_cents"] for item in queries.recent_requests(session, order="cost_cents")] == [3.0, 1.5, 0.5]
        assert [item["cost_cents"] for item in queries.recent_requests(session, order="cost_cents", newest_first=False, limit=2)] == [0.5, 1.5]
        assert len(queries.recent_requests(session, role="guest")) == 2
        assert [item["role"] for item in queries.recent_requests(session, blocked=True)] == ["hr"]
        assert len(queries.recent_requests(session, blocked=False, mode="agent")) == 1
        assert len(queries.recent_requests(session, since=NOW.replace(hour=11, minute=30))) == 1
        assert found[0]["created_at"].startswith("2026-11-02T12:00")


def test_the_limit_is_always_a_small_whole_number():
    assert queries.clean_limit(5) == 5 and queries.clean_limit("7") == 7 and queries.clean_limit(-3) == 1
    assert queries.clean_limit(10 ** 9) == queries.LIMIT_MAX and queries.clean_limit(None) == 20
    assert queries.clean_limit("1; drop table requests") == 20


def test_count_mentions_gives_a_number_and_treats_wildcards_as_plain_characters(lite):
    for text in ("What is the Dividend?", "dividend policy", "revenue", "100% sure", "a_b"):
        add(lite, question=text)
    with dbe.session_scope(lite) as session:
        assert queries.count_mentions(session, "dividend") == 2 and queries.count_mentions(session, "  DIVIDEND ") == 2
        assert queries.count_mentions(session, "%") == 1 and queries.count_mentions(session, "_") == 1
        assert queries.count_mentions(session, "") == 0 and queries.count_mentions(session, None) == 0


def test_a_view_is_read_only_by_its_name_from_the_fixed_list(lite):
    with lite.begin() as connection:
        connection.exec_driver_sql("create table v_cost_per_task (day text, avg_cents real)")
        connection.exec_driver_sql("insert into v_cost_per_task values ('2026-11-02', 1.5), ('2026-11-03', 2.5), ('2026-11-04', 3.5)")
    with dbe.session_scope(lite) as session:
        assert queries.view_records(session, "v_cost_per_task", limit=2) == [{"day": "2026-11-02", "avg_cents": 1.5}, {"day": "2026-11-03", "avg_cents": 2.5}]
        for name in ("requests", "v_cost_per_task; drop table requests", "", "V_COST_PER_TASK"):
            with pytest.raises(ValueError):
                queries.view_records(session, name)


# ---------- the views file ----------

def test_the_schema_file_holds_11_views_each_with_a_note_and_none_with_visitor_words():
    sources = views.view_sources()
    assert tuple(sources) == views.VIEW_NAMES and len(sources) == 11
    for name, found in sources.items():
        assert found["note"] and found["sql"].startswith("create or replace view " + name + " as") and found["sql"].rstrip().endswith(";")
        assert not re.search(r"\b(question|answer|review_note|citations|steps|session)\b", found["sql"]), name + " must not show what visitors typed"


def test_the_turn_2_block_is_plain_ascii_and_the_file_has_no_percent_sign():
    text = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    assert "%" not in text, "psycopg2 reads a percent sign as a marker for a value"
    block = text[text.index("Turn 2: eleven views"):]
    assert block.isascii() and "optional-reader-start" in block and "optional-reader-end" in block


# ---------- the command ----------

def test_the_list_and_the_sql_need_no_database(capsys, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    assert sql_report.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in views.VIEW_NAMES) and "CLAUDE COST: 0 cents" in listed
    assert sql_report.main(["--sql", "v_weekly_drift"]) == 0
    assert "create or replace view v_weekly_drift as" in capsys.readouterr().out


def test_without_database_url_the_command_says_what_to_do(capsys, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    assert sql_report.main(["--view", "v_cost_per_task"]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


def test_the_command_prints_tables_from_an_engine(lite, capsys):
    add(lite, role="guest", mode="plain", cost_cents=1.5, seconds=2.25, question="dividend please")
    add(lite, role="hr", mode="agent", cost_cents=0.0, seconds=1.0)
    assert sql_report.main(["--recent", "5", "--role", "guest"], engine=lite) == 0
    shown = capsys.readouterr().out
    assert "guest" in shown and "hr" not in shown.split("\n", 1)[1].split() and "dividend" not in shown and "2.25" in shown
    assert sql_report.main(["--mentions", "Dividend"], engine=lite) == 0
    assert "1 logged questions contain that word." in capsys.readouterr().out
    assert sql_report.main(["--check"], engine=lite) == 0 and "OK: connected" in capsys.readouterr().out


def test_a_missing_view_gives_a_short_phrase_and_no_trace_of_the_address(lite, capsys):
    assert sql_report.main(["--view", "v_cost_per_task"], engine=lite) == 1
    shown = capsys.readouterr().out
    assert "PROBLEM: a table or a view is missing" in shown and "Traceback" not in shown
    with pytest.raises(dbe.DatabaseError):
        sql_report.fetch_view("v_cost_per_task", engine=lite)


def test_the_text_table_is_aligned_and_short_enough():
    lines = sql_report.format_table([{"day": "2026-11-02", "avg_cents": 1.5, "n": None, "ok": True}, {"day": "2026-11-03", "avg_cents": 0.123456789, "n": 3, "ok": False}])
    assert lines[0].split() == ["day", "avg_cents", "n", "ok"] and lines[2].split() == ["2026-11-02", "1.5", "-", "yes"] and "0.12346" in lines[3]
    assert sql_report.format_table([]) == ["(no records yet)"]
    assert sql_report.show("x" * 80).endswith("...") and len(sql_report.show("x" * 80)) == sql_report.MAX_WIDTH


# ---------- the files that go with it ----------

def test_the_new_setting_and_libraries_are_listed_everywhere():
    assert hasattr(config, "DATABASE_URL")
    assert "DATABASE_URL=" in (ROOT / "env.example").read_text(encoding="utf-8")
    for name in ("requirements.txt", "requirements-ci.txt"):
        listed = {line.strip().lower().split("==")[0] for line in (ROOT / name).read_text(encoding="utf-8").splitlines()}  # turn 13: requirements.txt has exact versions
        assert {"sqlalchemy", "psycopg2-binary"} <= listed, name


def test_the_checks_workflow_starts_a_postgres_16_for_the_view_tests():
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8"))["jobs"]["tests"]
    assert job["services"]["postgres"]["image"] == "postgres:16"
    assert job["env"]["TEST_DATABASE_URL"] == "postgresql+psycopg2://postgres@localhost:5432/postgres"
    assert job["services"]["postgres"]["env"] == {"POSTGRES_HOST_AUTH_METHOD": "trust"}, "a throw-away database for the checks: no password to keep"
