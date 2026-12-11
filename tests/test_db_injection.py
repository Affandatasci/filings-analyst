"""Turn 2: SQL injection tests. Text that looks like SQL is sent through every place of db\\ that takes text, and must stay data.
Runs on SQLite in memory (the same code on Postgres is tested in tests\\test_db_views.py). Needs sqlalchemy (skipped without it).

    python -m pytest -q tests\\test_db_injection.py
"""
import ast
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402
from db import models, queries, sql_report  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

PAYLOADS = [
    "'; drop table requests; --",
    "\" or 1=1 --",
    "admin' or '1'='1",
    "x'); delete from requests; --",
    "guest' union select id, answer from requests --",
    "1; select pg_sleep(5)",
    "Robert'); DROP TABLE requests;--",
    "\u02bc or 1=1 --",
    "%",
    "_",
    "\\",
    "\\' or 1=1 --",
]
LONG = [item for item in PAYLOADS if len(item) >= 5]


@pytest.fixture
def seeded():
    engine = dbe.make_engine("sqlite://")
    models.Base.metadata.create_all(engine)
    with Session(engine) as session:
        for index, (role, mode) in enumerate([("guest", "plain"), ("guest", "agent"), ("analyst", "plain"), ("hr", "agent"), ("guest", "plain")]):
            session.add(models.Request(role=role, mode=mode, source="app", question=f"What is the dividend {index}?", created_at=datetime(2026, 11, 2, 10 + index, tzinfo=timezone.utc)))
        session.commit()
    yield engine
    engine.dispose()


def count(engine):
    with dbe.session_scope(engine) as session:
        return session.scalar(sqlalchemy.select(sqlalchemy.func.count()).select_from(models.Request))


@pytest.mark.parametrize("payload", PAYLOADS)
def test_text_that_looks_like_sql_is_only_data(seeded, payload):
    statements = []
    sqlalchemy.event.listen(seeded, "before_cursor_execute", lambda connection, cursor, statement, parameters, context, many: statements.append(statement))
    with dbe.session_scope(seeded) as session:
        assert len(queries.recent_requests(session, role="guest")) == 3, "the same call with plain text does find records"
        for name in ("role", "mode", "source"):
            assert queries.recent_requests(session, **{name: payload}) == []
        assert queries.count_mentions(session, payload) == 0
    assert count(seeded) == 5, "no record was deleted or changed"
    if payload in LONG:
        assert not any(payload in statement for statement in statements), "the text must travel as a parameter, never inside the SQL"


@pytest.mark.parametrize("payload", PAYLOADS)
def test_a_column_or_a_view_name_that_is_not_on_the_list_is_refused_before_any_sql_runs(seeded, payload):
    statements = []
    sqlalchemy.event.listen(seeded, "before_cursor_execute", lambda connection, cursor, statement, parameters, context, many: statements.append(statement))
    with dbe.session_scope(seeded) as session:
        with pytest.raises(ValueError):
            queries.recent_requests(session, order=payload)
        with pytest.raises(ValueError):
            queries.view_records(session, payload)
    assert statements == []
    assert queries.clean_limit(payload) == 20


@pytest.mark.parametrize("payload", LONG)
def test_the_command_line_refuses_a_view_name_that_is_not_on_the_list(seeded, payload, capsys):
    for flag in ("--view", "--sql"):
        with pytest.raises(SystemExit) as stop:
            sql_report.main([flag, payload], engine=seeded)
        assert stop.value.code == 2
    assert count(seeded) == 5
    capsys.readouterr()


@pytest.mark.parametrize("payload", LONG)
def test_the_command_line_treats_a_word_and_a_role_as_plain_data(seeded, payload, capsys):
    assert sql_report.main(["--mentions", payload], engine=seeded) == 0
    assert "0 logged questions contain that word." in capsys.readouterr().out
    assert sql_report.main(["--recent", "5", "--role", payload], engine=seeded) == 0
    assert "(no records yet)" in capsys.readouterr().out
    assert count(seeded) == 5


def test_no_sql_text_in_the_db_folder_is_made_from_strings():
    """A static check. Every call of text(), execute() and exec_driver_sql() in db\\ takes a fixed text or a SQLAlchemy statement object, never an f-string, a sum of texts or a format call."""
    checked = 0
    for path in sorted((ROOT / "db").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in ("text", "execute", "exec_driver_sql") or not node.args:
                continue
            checked += 1
            first = node.args[0]
            assert not isinstance(first, (ast.JoinedStr, ast.BinOp)), f"{path.name} line {node.lineno}: SQL made from strings"
            assert not (isinstance(first, ast.Call) and getattr(first.func, "attr", "") in ("format", "join")), f"{path.name} line {node.lineno}: SQL made from strings"
    assert checked >= 3, "the check found nothing to look at"
