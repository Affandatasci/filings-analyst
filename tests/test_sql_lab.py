"""Turn 5: the SQL lab (six .sql files, db\\psycopg2_lab.py and db\\sqlalchemy_lab.py), the key check of the SQL report and the push list.

Three kinds of test:
  1. No database (always run): the lab files are plain text that only builds and changes the schema lab; the Python labs refuse any other
     schema; the push list can only run read only Git commands; the kinds of Supabase key are told apart and never shown.
  2. A real Postgres on this computer (TEST_DATABASE_URL, like tests\\test_db_views.py), without pgvector: labs 1, 2, 3 (part 1), 5 and 6 on nine
     made-up pieces, in a transaction that is rolled back; the two Python labs in a schema that is dropped again at the end.
  3. A real pgvector (for example the pgvector/pgvector image on GitHub): the similarity cut-off and the hybrid search.
A hosted database is never touched: the tests refuse any address that is not on this computer.

    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
    python -m pytest -q tests\\test_sql_lab.py
"""
import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
import push_list  # noqa: E402
from db import engine as dbe  # noqa: E402

LAB = ROOT / "db"
LAB_FILES = ("filings_lab.sql", "text_search_lab.sql", "functions_lab.sql", "hybrid_lab.sql", "jsonb_lab.sql", "write_lab.sql")
VECTOR_MARK = "-- ===== From here on: needs pgvector"
URL = os.getenv("TEST_DATABASE_URL", "")
REAL_TABLES = ("requests", "eval_runs", "filing_chunks")


def text_of(name):
    return (LAB / name).read_text(encoding="utf-8")


def code_of(name):
    """The file without its comments."""
    return "\n".join(line.split("--", 1)[0] for line in text_of(name).splitlines())


WRITES = (
    r"insert\s+into\s+(\S+)", r"delete\s+from\s+(\S+)", r"(?<![\w.])update\s+(?!set\b)(\S+)", r"truncate(?:\s+table)?\s+(\S+)",
    r"drop\s+(?:table|view|materialized\s+view|function|index|schema|type)(?:\s+if\s+exists)?\s+(\S+)",
    r"alter\s+table(?:\s+if\s+exists)?(?:\s+only)?\s+(\S+)",
    r"create\s+(?:or\s+replace\s+)?(?:unlogged\s+)?(?:table|view|materialized\s+view|function)(?:\s+if\s+not\s+exists)?\s+(\S+)",
    r"create\s+(?:unique\s+)?index(?:\s+concurrently)?(?:\s+if\s+not\s+exists)?\s+\S+\s+on\s+(?:only\s+)?(\S+)",
    r"refresh\s+materialized\s+view(?:\s+concurrently)?\s+(\S+)", r"create\s+schema(?:\s+if\s+not\s+exists)?\s+(\S+)",
)


def write_targets(name):
    found = []
    code = code_of(name).lower()
    for pattern in WRITES:
        for match in re.finditer(pattern, code):
            found.append(re.split(r"[\s;(,]", match.group(1))[0])
    return found


# ---------- 1. no database: the files ----------

def test_the_six_lab_files_are_there_in_order_and_each_says_what_it_needs_first():
    for number, name in enumerate(LAB_FILES, 1):
        head = text_of(name).split("\n\n", 1)[0]
        assert head.startswith(f"-- Turn 5, SQL lab {number} of 6:"), name
        assert "Safe to run twice" in head, name
        if number > 1:
            assert "Needs" in head or "needs" in head, name
    assert len(set(LAB_FILES)) == 6


def test_the_lab_files_are_plain_ascii_with_no_percent_sign_and_no_triple_quote():
    for name in LAB_FILES:
        text = text_of(name)
        assert chr(37) not in text, name  # the database driver reads a percent sign as a marker
        assert all(ord(character) < 128 for character in text), name
        assert "'''" not in text, name


def test_every_statement_that_writes_or_drops_something_names_the_schema_lab():
    for name in LAB_FILES:
        targets = write_targets(name)
        assert targets, name
        for target in targets:
            assert target == "lab" or target.startswith("lab."), name + ": " + target


def test_the_lab_files_never_change_the_real_tables_roles_or_settings():
    for name in LAB_FILES:
        code = code_of(name).lower()
        for table in REAL_TABLES:
            for pattern in WRITES:
                for match in re.finditer(pattern, code):
                    assert not match.group(1).startswith(table), name + ": " + match.group(0)
        assert not re.search(r"\b(grant|revoke|vacuum|copy|alter\s+system|(create|alter|drop)\s+role)\b", code), name


def test_the_lab_files_hold_the_lessons_they_promise():
    wanted = {
        "filings_lab.sql": ("references lab.companies", "unique", "foreign_key_violation", "rank() over", "explain analyze"),
        "text_search_lab.sql": ("ilike", "tsvector", "using gin", "websearch_to_tsquery", "ts_rank_cd", "ts_headline"),
        "functions_lab.sql": ("language sql", "language plpgsql", "materialized view", "lab.similar_pieces", "<=>"),
        "hybrid_lab.sql": ("full join", "1.0 / (rrf_constant", "returning id", "lab.hybrid_search"),
        "jsonb_lab.sql": ("jsonb_array_elements", "@>", "jsonb_path_ops", "jsonb_path_query_array", "lab.try_jsonb"),
        "write_lab.sql": ("on conflict", "returning", "on delete cascade", "check (", "truncate", "restart identity", "with moved as"),
    }
    for name, words in wanted.items():
        text = text_of(name).lower()
        for word in words:
            assert word in text, name + ": " + word


def test_the_vector_part_of_the_functions_lab_comes_after_one_clear_marker():
    text = text_of("functions_lab.sql")
    assert text.count(VECTOR_MARK) == 1
    before, after = text.split(VECTOR_MARK)
    code_before = "\n".join(line.split("--", 1)[0] for line in before.splitlines()).lower()
    assert "vector" not in code_before, "part 1 must run without pgvector"
    assert "create extension if not exists vector" in after


# ---------- 1. no database: the two Python labs ----------

def test_the_python_labs_refuse_every_schema_except_lab_and_the_test_schemas():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import psycopg2_lab, sqlalchemy_lab

    for module in (psycopg2_lab, sqlalchemy_lab):
        assert module.check_schema("lab") == "lab" and module.check_schema("pytest_something_1") == "pytest_something_1"
        for wrong in ("public", "practice", "information_schema", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
            with pytest.raises(ValueError):
                module.check_schema(wrong)
    assert len(psycopg2_lab.STEPS) == 8 and len(sqlalchemy_lab.STEPS) == 8


def test_the_python_labs_only_put_the_schema_into_a_statement_and_quote_it_as_an_identifier():
    pytest.importorskip("psycopg2")
    from psycopg2 import sql

    from db import psycopg2_lab

    statement = psycopg2_lab.fill("select count(*) from {schema}.py_notes where point_id = %s", "pytest_a_1")
    assert isinstance(statement, sql.Composed)
    assert [type(part).__name__ for part in statement.seq] == ["SQL", "Identifier", "SQL"], "the schema is the only part that is made into an identifier"
    assert statement.seq[1].strings == ("pytest_a_1",) and statement.seq[2].string.endswith("where point_id = %s")
    with pytest.raises(ValueError):
        psycopg2_lab.fill("select 1 from {schema}.py_notes", "public")


def test_a_python_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import psycopg2_lab, sqlalchemy_lab

    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    for module in (psycopg2_lab, sqlalchemy_lab):
        assert module.main([]) == 2
        out = capsys.readouterr().out
        assert "DATABASE_URL is not set" in out and out.startswith("COLAB: no")


def test_the_psycopg2_address_is_made_from_the_sqlalchemy_one(monkeypatch):
    pytest.importorskip("psycopg2")
    from db import psycopg2_lab

    seen = {}

    def fake_connect(address, **options):
        seen["address"], seen["options"] = address, options
        return object()

    import psycopg2

    monkeypatch.setattr(psycopg2, "connect", fake_connect)
    psycopg2_lab.connect("postgres://someone:pw@db.example.com:5432/postgres")
    assert seen["address"].startswith("postgresql://someone:pw@") and "+psycopg2" not in seen["address"]
    assert seen["options"]["connect_timeout"] == dbe.CONNECT_SECONDS and seen["options"]["sslmode"] == "require"


# ---------- 1. no database: the push list ----------

def test_the_push_list_can_only_run_read_only_git_commands():
    source = (ROOT / "scripts" / "push_list.py").read_text(encoding="utf-8")
    assert push_list.READ_ONLY_GIT == ("rev-parse", "status", "ls-files")
    assert not re.search(r"git\(\s*[\[(]\s*[\"'](add|commit|push|reset|checkout|clean|rm|stash|restore|rebase|merge|pull|fetch|tag|branch|mv|apply)[\"']", source)
    for forbidden in ("add", "commit", "push", "reset", "checkout", "clean", "rm", "stash", "restore", "branch"):
        with pytest.raises(ValueError):
            push_list.git([forbidden, "x"])
    with pytest.raises(ValueError):
        push_list.git([])


def test_the_push_list_cuts_long_git_add_lines_and_quotes_every_path():
    lines = push_list.add_lines([f"dir/file_{number:03d}.py" for number in range(120)])
    assert len(lines) > 1 and all(line.startswith("git add ") and len(line) < 900 for line in lines)
    assert push_list.add_lines(["a b/c.py"]) == ['git add "a b/c.py"']
    assert push_list.add_lines([]) == []


# ---------- 1. no database: the kind of the Supabase key ----------

def fake_jwt(role):
    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode("utf-8")).decode("ascii").rstrip("=")

    return ".".join([part({"alg": "HS256", "typ": "JWT"}), part({"iss": "supabase", "role": role}), "sig" + "n" * 20])


def test_the_kind_of_a_supabase_key_is_read_from_its_shape_and_the_key_is_never_returned():
    from db import sql_report

    assert sql_report.key_kind(fake_jwt("service_role")) == ("a service_role key", True)
    assert sql_report.key_kind(fake_jwt("anon")) == ("an anon key", False)
    assert sql_report.key_kind("sb_secret_" + "x" * 30) == ("a secret key", True)
    assert sql_report.key_kind("sb_publishable_" + "x" * 30) == ("a publishable key", False)
    assert sql_report.key_kind("") == ("not set", None) and sql_report.key_kind(None) == ("not set", None)
    assert sql_report.key_kind("just some text")[1] is None and sql_report.key_kind("a.b.c")[1] is None
    assert sql_report.key_kind(fake_jwt("authenticated"))[1] is None
    assert sql_report.key_kind("x." + base64.urlsafe_b64encode(b"[1, 2]").decode() + ".y")[1] is None  # a JSON list, not an object
    for key in (fake_jwt("anon"), "sb_secret_" + "x" * 30):
        assert key not in " ".join(str(item) for item in sql_report.key_kind(key))


def facts(key_bypasses, kind, tables=(), login_bypasses=True, postgres=True):
    return {"key_kind": kind, "key_bypasses": key_bypasses, "postgres": postgres, "login": "postgres" if postgres else None,
            "login_bypasses": login_bypasses if postgres else None, "tables": [dict(item) for item in tables]}


def test_the_verdict_says_when_switching_on_rls_is_safe_when_it_would_break_the_log_and_when_it_cannot_say():
    from db import sql_report

    open_table = {"table_name": "requests", "rls_on": False, "anon_can_read": True}
    closed_table = {"table_name": "eval_runs", "rls_on": True, "anon_can_read": False}
    safe = "\n".join(sql_report.security_lines(facts(True, "a service_role key", [open_table, closed_table])))
    assert "is safe for the app" in safe and "WARNING: requests can be read with the anon key" in safe and "eval_runs" in safe
    assert "WARNING: eval_runs" not in safe
    stop = "\n".join(sql_report.security_lines(facts(False, "an anon key", [open_table])))
    assert "Do NOT switch RLS on" in stop and "is safe for the app" not in stop
    unknown = "\n".join(sql_report.security_lines(facts(None, "a key of an unknown kind")))
    assert "cannot say" in unknown and "is safe for the app" not in unknown
    missing = "\n".join(sql_report.security_lines(facts(None, "not set")))
    assert "SUPABASE_KEY is not set" in missing and "local files" in missing
    sqlite = "\n".join(sql_report.security_lines(facts(True, "a secret key", postgres=False)))
    assert "not Postgres" in sqlite


def test_the_security_check_shows_the_kind_of_the_key_and_never_the_key(monkeypatch, capsys):
    from db import sql_report

    key = fake_jwt("anon")
    monkeypatch.setattr(config, "SUPABASE_KEY", key, raising=False)
    engine = dbe.make_engine("sqlite://")
    assert sql_report.main(["--security"], engine=engine) == 0
    out = capsys.readouterr().out
    assert out.startswith("COLAB: no") and "an anon key" in out and "Do NOT switch RLS on" in out
    assert key not in out and key.split(".")[1] not in out and key.split(".")[2] not in out


# ---------- 1. no database: the page and the README ----------

def test_the_sql_report_page_lists_the_lab_and_the_readme_names_every_new_file():
    page = (ROOT / "app" / "sql_report_page.py").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in LAB_FILES + ("psycopg2_lab.py", "sqlalchemy_lab.py"):
        assert name in page, name
    for name in ("filings_lab", "psycopg2_lab", "sqlalchemy_lab", "push_list", "rerank_test"):
        assert name in readme, name


# ---------- 2 and 3. a real Postgres on this computer ----------

def local_database():
    if not URL:
        return False
    from sqlalchemy.engine import make_url

    return (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS


needs_postgres = pytest.mark.skipif(not local_database(), reason="set TEST_DATABASE_URL to a Postgres on this computer to run the labs")


def fake_vector(seed, size=384):
    """A vector of 384 numbers. The same seed gives the same vector, and two seeds that differ give vectors that point in other directions."""
    return "[" + ",".join(format(math.sin((number + 1) * seed), ".6f") for number in range(size)) + "]"


PIECES = [  # point_id, doc, company, year, type, page, piece, text, access, seed of the vector
    ("p1", "3M_2018_10K", "3M", 2018, "10K", 59, 0, "Capital expenditures were 1,577 million in 2018 and the company expects capital expenditures to be higher next year.", "public", 1.0),
    ("p2", "3M_2018_10K", "3M", 2018, "10K", 60, 0, "Capital expenditures, also called purchases of property, plant and equipment, totaled 1,577 million. Capital expenditures matter.", "public", 2.0),
    ("p3", "3M_2018_10K", "3M", 2018, "10K", 60, 1, "Net income attributable to 3M was 5,349 million in 2018.", "public", 3.0),
    ("p4", "3M_2018_10K", "3M", 2018, "10K", 61, 0, "The board declared a dividend of 1.44 per share every quarter.", "public", 4.0),
    ("p5", "3M_2019_10K", "3M", 2019, "10K", 40, 0, "Net income was 4,570 million in 2019. Capital expenditures of 1,750 million were spent on new plants.", "public", 5.0),
    ("p6", "3M_2019_10K", "3M", 2019, "10K", 41, 0, "Restructuring charges reduced net operating income.", "public", 6.0),
    ("p7", "Apple_2020_10K", "Apple", 2020, "10K", 22, 0, "Net sales were 274,515 million. Capital expenditure for property and equipment was 7,309 million.", "public", 7.0),
    ("p8", "Apple_2020_10K", "Apple", 2020, "10K", 23, 0, "Services net sales increased.", "public", 8.0),
    ("p9", "HR_2020_policy", "Acme Internal", 2020, "policy", 1, 0, "Salary bands are confidential. Capital expenditures are not discussed here.", "hr", 9.0),
]
REQUESTS = [
    dict(role="guest", mode="plain", found=True, citations=[{"doc": "3M_2018_10K", "page": 60}, {"doc": "3M_2018_10K", "page": 59}], steps=[], cost_cents=1.2, blocked=""),
    dict(role="guest", mode="plain", found=True, citations=[{"doc": "3M_2018_10K", "page": 60}], steps=[], cost_cents=1.0, blocked=""),
    dict(role="staff", mode="agent", found=True, citations=[{"doc": "Apple_2020_10K", "page": 22}], steps=[{"tool": "search"}, {"tool": "calculate"}], cost_cents=3.0, blocked=""),
    dict(role="guest", mode="plain", found=False, citations=[], steps=[], cost_cents=0.5, blocked="advice"),
]


def vector_ready(connection):
    """True when this server has pgvector and it is on in the transaction of the test (switched on here, and rolled back at the end)."""
    from sqlalchemy import text

    if connection.execute(text("select count(*) from pg_extension where extname = 'vector'")).scalar():
        return True
    if not connection.execute(text("select count(*) from pg_available_extensions where name = 'vector'")).scalar():
        return False
    try:
        with connection.begin_nested():
            connection.exec_driver_sql("create extension vector")
        return True
    except Exception:  # noqa: BLE001 - the login may not create extensions: then the vector tests are skipped
        return False


@pytest.fixture
def pg():
    """An open transaction with the schema pytest_lab as first place of the search path, a stand-in filing_chunks and the real requests table. Rolled back at the end."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import create_engine, text

    engine = create_engine(dbe.normalize_url(URL))
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql("create schema pytest_lab")
        connection.exec_driver_sql("set local search_path = pytest_lab, public")
        connection.vector = vector_ready(connection)
        column = "embedding vector(384) not null" if connection.vector else "embedding text"
        connection.exec_driver_sql(
            "create table filing_chunks (point_id text primary key, doc text not null default '', company text not null default '', year integer not null default 0, "
            "period text not null default '', type text not null default '', page integer not null default 0, piece integer not null default 0, "
            "text text not null default '', source text not null default '', access text not null default '', " + column + ", copied_at timestamptz not null default now())")
        for point_id, doc, company, year, kind, page, piece, body, access, seed in PIECES:
            connection.execute(
                text("insert into filing_chunks (point_id, doc, company, year, period, type, page, piece, text, access, embedding) "
                     "values (:point_id, :doc, :company, :year, 'FY', :type, :page, :piece, :text, :access, " + ("cast(:embedding as vector)" if connection.vector else ":embedding") + ")"),
                dict(point_id=point_id, doc=doc, company=company, year=year, type=kind, page=page, piece=piece, text=body, access=access, embedding=fake_vector(seed)))
        connection.exec_driver_sql((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
        for record in REQUESTS:
            connection.execute(
                text("insert into requests (role, mode, found, citations, steps, cost_cents, blocked) "
                     "values (:role, :mode, :found, cast(:citations as jsonb), cast(:steps as jsonb), :cost_cents, :blocked)"),
                dict(record, citations=json.dumps(record["citations"]), steps=json.dumps(record["steps"])))
    except BaseException:
        transaction.rollback()
        connection.close()
        engine.dispose()
        raise
    yield connection
    transaction.rollback()
    connection.close()
    engine.dispose()


def run_lab(connection, name, vector=None):
    """Run one lab file. Without pgvector only the part before the vector marker runs."""
    script = text_of(name)
    if not connection.vector if vector is None else not vector:
        script = script.split(VECTOR_MARK)[0]
    connection.exec_driver_sql(script)


def build(connection, upto):
    """Run the labs in order up to and including the one named (the later labs need the earlier ones)."""
    for name in LAB_FILES[: LAB_FILES.index(upto) + 1]:
        if name == "hybrid_lab.sql" and not connection.vector:
            continue
        run_lab(connection, name)


def fetch(connection, sql, **params):
    from sqlalchemy import text

    return [dict(item) for item in connection.execute(text(sql), params).mappings().all()]


def need_vector(connection):
    if not connection.vector:
        pytest.skip("this Postgres has no pgvector (GitHub runs these in the job pgvector)")


@needs_postgres
def test_lab_1_builds_the_three_tables_with_their_keys_and_the_exercises_answer_as_worked_out_by_hand(pg):
    run_lab(pg, "filings_lab.sql")
    assert fetch(pg, "select (select count(*) from lab.companies) as c, (select count(*) from lab.filings) as f, (select count(*) from lab.pieces) as p") == [{"c": 3, "f": 4, "p": 9}]
    kinds = {item["contype"]: item["n"] for item in fetch(pg, "select c.contype, count(*) as n from pg_constraint c join pg_namespace s on s.oid = c.connamespace join pg_class t on t.oid = c.conrelid where s.nspname = 'lab' and t.relname in ('companies', 'filings', 'pieces', 'lesson_log') group by 1")}
    assert kinds["p"] == 3 and kinds["f"] == 2 and kinds["u"] == 2
    assert fetch(pg, "select company, pieces from (select c.name as company, count(*) as pieces from lab.companies c join lab.filings f on f.company_id = c.id join lab.pieces p on p.filing_id = f.id group by 1) x order by 2 desc, 1") == [
        {"company": "3M", "pieces": 6}, {"company": "Apple", "pieces": 2}, {"company": "Acme Internal", "pieces": 1}]
    assert fetch(pg, "select step, answer from lab.lesson_log order by step") == [
        {"step": 1, "answer": "refused: foreign key violation"}, {"step": 2, "answer": "refused: unique violation"}, {"step": 3, "answer": "refused: not null violation"}]
    assert fetch(pg, "select count(*) as n from lab.companies c where not exists (select 1 from lab.filings f where f.company_id = c.id)") == [{"n": 0}]
    run_lab(pg, "filings_lab.sql")  # safe to run twice
    assert fetch(pg, "select count(*) as p from lab.pieces") == [{"p": 9}]


@needs_postgres
def test_lab_1_leaves_the_real_tables_as_they_were(pg):
    before = {name: fetch(pg, "select count(*) as n from " + name)[0]["n"] for name in ("requests", "filing_chunks", "eval_runs")}
    columns = fetch(pg, "select column_name from information_schema.columns where table_schema = 'pytest_lab' and table_name = 'requests' order by ordinal_position")
    for name in LAB_FILES:
        if name == "hybrid_lab.sql" and not pg.vector:
            continue
        build(pg, name)
    after = {name: fetch(pg, "select count(*) as n from " + name)[0]["n"] for name in ("requests", "filing_chunks", "eval_runs")}
    assert before == after == {"requests": 4, "filing_chunks": 9, "eval_runs": 0}
    assert fetch(pg, "select column_name from information_schema.columns where table_schema = 'pytest_lab' and table_name = 'requests' order by ordinal_position") == columns


@needs_postgres
def test_a_lab_that_needs_the_first_lab_says_so_in_one_plain_sentence(pg):
    from sqlalchemy.exc import DBAPIError

    for name in ("text_search_lab.sql", "functions_lab.sql", "write_lab.sql"):
        with pytest.raises(DBAPIError) as caught:
            with pg.begin_nested():
                run_lab(pg, name)
        assert "Run db/filings_lab.sql first" in str(caught.value)
    with pytest.raises(DBAPIError) as caught:
        with pg.begin_nested():
            run_lab(pg, "jsonb_lab.sql")
    assert "filings_lab.sql first" in str(caught.value)


@needs_postgres
def test_lab_2_finds_the_same_pieces_with_ilike_and_with_full_text_search_and_ranks_them(pg):
    build(pg, "text_search_lab.sql")
    assert fetch(pg, "select count(*) as n from lab.pieces where text ilike chr(37) || 'capital expenditure' || chr(37)") == [{"n": 5}]
    assert fetch(pg, "select count(*) as n from lab.pieces where fts @@ websearch_to_tsquery('english', 'capital expenditures')") == [{"n": 5}]
    assert fetch(pg, "select count(*) as n from lab.pieces where fts @@ websearch_to_tsquery('english', 'the and of')") == [{"n": 0}]
    assert fetch(pg, "select (select count(*) from lab.pieces where fts @@ phraseto_tsquery('english', 'net income')) as phrase, "
                     "(select count(*) from lab.pieces where fts @@ to_tsquery('english', 'net <2> income')) as one_between, "
                     "(select count(*) from lab.pieces where fts @@ to_tsquery('english', 'net & income')) as both") == [{"phrase": 2, "one_between": 1, "both": 3}]
    top = fetch(pg, "select p.point_id from lab.pieces p where p.fts @@ websearch_to_tsquery('english', 'capital expenditures') "
                    "order by ts_rank_cd(p.fts, websearch_to_tsquery('english', 'capital expenditures')) desc, p.point_id limit 2")
    assert [item["point_id"] for item in top] == ["p1", "p2"], "the two pieces that say it twice come first"
    assert fetch(pg, "select count(*) as n from pg_indexes where schemaname = 'lab' and indexname = 'lab_pieces_fts_idx' and indexdef like '" + chr(37) + "gin" + chr(37) + "'") == [{"n": 1}]
    assert fetch(pg, "select is_generated from information_schema.columns where table_schema = 'lab' and table_name = 'pieces' and column_name = 'fts'") == [{"is_generated": "ALWAYS"}]


@needs_postgres
def test_lab_3_functions_return_what_the_page_reader_and_the_views_return(pg):
    from sqlalchemy.exc import DBAPIError

    build(pg, "functions_lab.sql")
    assert fetch(pg, "select lab.cite('3M_2018_10K', 60) as c") == [{"c": "[3M_2018_10K, page 60]"}]
    assert fetch(pg, "select * from lab.top_companies(2)") == [{"company": "3M", "filings": 2, "pieces": 6}, {"company": "Apple", "filings": 1, "pieces": 2}]
    assert len(fetch(pg, "select * from lab.top_companies()")) == 3
    assert fetch(pg, "select lab.page_text('3M_2018_10K', 60) as t")[0]["t"] == PIECES[1][7] + " " + PIECES[2][7]
    with pytest.raises(DBAPIError) as caught:
        with pg.begin_nested():
            pg.exec_driver_sql("select lab.page_text('3M_2018_10K', 999)")
    assert "no page 999 in the filing 3M_2018_10K" in str(caught.value)
    assert fetch(pg, "select lab.try_jsonb('not json') is null as bad, lab.try_jsonb('[1]') is not null as good") == [{"bad": True, "good": True}]
    assert len(fetch(pg, "select * from lab.filing_overview")) == 4
    assert fetch(pg, "select pieces from lab.company_totals where company = '3M'") == [{"pieces": 6}]


@needs_postgres
def test_lab_3_the_similarity_cut_off_gives_back_fewer_pieces_when_nothing_is_close(pg):
    need_vector(pg)
    build(pg, "functions_lab.sql")
    close = fetch(pg, "select point_id from lab.similar_pieces(cast(:q as vector), 0.99, 5)", q=fake_vector(2.0))
    assert close == [{"point_id": "p2"}], "only the piece with the very same vector passes a high cut-off"
    assert len(fetch(pg, "select point_id from lab.similar_pieces(cast(:q as vector), -1, 5)", q=fake_vector(2.0))) == 5, "with no cut-off the search always gives k pieces"
    assert fetch(pg, "select count(*) as n from lab.similar_pieces(cast(:q as vector), 0.99, 5)", q=fake_vector(123.456)) == [{"n": 0}]
    top = fetch(pg, "select point_id, similarity from lab.similar_pieces(cast(:q as vector), 0.5, 3)", q=fake_vector(5.0))
    assert top[0]["point_id"] == "p5" and abs(top[0]["similarity"] - 1.0) < 1e-6


@needs_postgres
def test_lab_4_the_hybrid_search_fuses_the_two_lists_and_a_piece_found_by_both_comes_first(pg):
    need_vector(pg)
    build(pg, "hybrid_lab.sql")
    assert fetch(pg, "select id, question from lab.query_vectors") == [{"id": 1, "question": "capital expenditures"}]
    records = fetch(pg, "select * from lab.hybrid_search('capital expenditures', cast(:q as vector), 5)", q=fake_vector(1.0))
    assert len(records) == 5 and records[0]["point_id"] == "p1" and records[0]["text_rank"] == 1 and records[0]["vector_rank"] == 1
    scores = [item["score"] for item in records]
    assert scores == sorted(scores, reverse=True) and abs(records[0]["score"] - 2.0 / 61) < 1e-9
    assert all(item["text_rank"] is not None or item["vector_rank"] is not None for item in records)
    wide = fetch(pg, "select point_id, text_rank, vector_rank from lab.hybrid_search('zzzz nothing', cast(:q as vector), 3)", q=fake_vector(7.0))
    assert [item["point_id"] for item in wide][0] == "p7" and all(item["text_rank"] is None for item in wide), "a question no word matches is still answered by meaning"


@needs_postgres
def test_lab_5_the_citations_in_the_log_are_counted_unpacked_and_joined_to_the_filings(pg):
    build(pg, "jsonb_lab.sql")
    assert fetch(pg, "select count(*) as n from lab.requests_copy") == [{"n": 4}]
    columns = {item["column_name"] for item in fetch(pg, "select column_name from information_schema.columns where table_schema = 'lab' and table_name = 'requests_copy'")}
    assert "question" not in columns and "answer" not in columns and "citations" in columns
    assert fetch(pg, "select jsonb_array_length(citations) as n, count(*) as answers from lab.requests_copy group by 1 order by 1") == [
        {"n": 0, "answers": 1}, {"n": 1, "answers": 2}, {"n": 2, "answers": 1}]
    cited = fetch(pg, "select c.item ->> 'doc' as doc, (c.item ->> 'page')::integer as page, count(*) as n from lab.requests_copy r, jsonb_array_elements(r.citations) as c(item) group by 1, 2 order by 3 desc, 1, 2")
    assert cited[0] == {"doc": "3M_2018_10K", "page": 60, "n": 2} and len(cited) == 3
    assert fetch(pg, "select co.name as company, count(*) as n from lab.requests_copy r, jsonb_array_elements(r.citations) as c(item) "
                     "join lab.filings f on f.doc = c.item ->> 'doc' join lab.companies co on co.id = f.company_id group by 1 order by 2 desc") == [
        {"company": "3M", "n": 3}, {"company": "Apple", "n": 1}]
    assert fetch(pg, "select count(*) as n from lab.requests_copy where citations @> '[{\"doc\": \"3M_2018_10K\"}]'::jsonb") == [{"n": 2}]
    assert fetch(pg, "select mode, round(avg(jsonb_array_length(steps)), 2)::float as steps from lab.requests_copy group by 1 order by 1") == [
        {"mode": "agent", "steps": 2.0}, {"mode": "plain", "steps": 0.0}]
    assert fetch(pg, "select count(*) as n from pg_indexes where schemaname = 'lab' and indexname = 'lab_requests_citations_gin'") == [{"n": 1}]


@needs_postgres
def test_lab_6_writes_only_into_its_own_tables_and_a_rolled_back_block_leaves_the_pieces_as_they_were(pg):
    build(pg, "write_lab.sql")
    assert fetch(pg, "select id, note from lab.piece_notes") == [{"id": 1, "note": "first note after the truncate"}], "the truncate restarted the ids"
    assert fetch(pg, "select point_id, kind from lab.archived_notes") == [{"point_id": "p1", "kind": "good_page"}], "the note moved by the data-modifying CTE"
    assert fetch(pg, "select step, answer from lab.write_log order by step") == [
        {"step": 1, "answer": "refused: check violation"}, {"step": 2, "answer": "refused: check violation"}, {"step": 3, "answer": "refused: foreign key violation"}]
    assert fetch(pg, "select step, notes, pieces from lab.rollback_log order by step") == [
        {"step": "1 before", "notes": 2, "pieces": 9}, {"step": "2 inside the block", "notes": 1, "pieces": 8}, {"step": "3 after the rollback", "notes": 2, "pieces": 9}]
    assert fetch(pg, "select count(*) as n from lab.pieces") == [{"n": 9}]
    run_lab(pg, "write_lab.sql")  # safe to run twice
    assert fetch(pg, "select count(*) as n from lab.piece_notes") == [{"n": 1}]


@needs_postgres
def test_the_psycopg2_lab_runs_its_eight_steps_twice_and_keeps_to_its_schema():
    pytest.importorskip("psycopg2")
    import psycopg2

    from db import psycopg2_lab

    address = dbe.normalize_url(URL).replace("postgresql+psycopg2://", "postgresql://", 1)
    schema = "pytest_pylab_" + str(os.getpid())
    connection = psycopg2.connect(address)
    messages = []
    try:
        first = psycopg2_lab.run(connection, schema=schema, say=messages.append)
        second = psycopg2_lab.run(connection, schema=schema, say=lambda text: None)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
        assert first["step_3_insert_returning"]["id"] == second["step_3_insert_returning"]["id"], "the upsert gives the same id the second time"
        assert first["step_2_identifier"]["hostile"].startswith('"x""')
        assert first["step_5_commit_and_rollback"]["after"] == first["step_5_commit_and_rollback"]["before"] and first["step_5_commit_and_rollback"]["inside"] == first["step_5_commit_and_rollback"]["before"] + 1
        assert first["step_6_errors"] == {"caught": ["UniqueViolation", "CheckViolation"], "still_works": True}
        assert first["step_7_server_side_cursor"] == {"records": 5000, "chunks": 5}
        assert first["step_8_hostile_text"]["same"] and first["step_8_hostile_text"]["notes"] == 102
        cursor = connection.cursor()
        cursor.execute("select table_name from information_schema.tables where table_schema = %s order by 1", (schema,))
        assert [item[0] for item in cursor.fetchall()] == ["py_notes", "py_pages"]
        psycopg2_lab.clean(connection, schema=schema)
        cursor.execute("select count(*) from information_schema.tables where table_schema = %s", (schema,))
        assert cursor.fetchone()[0] == 0
    finally:
        connection.rollback()
        connection.autocommit = True
        connection.cursor().execute("drop schema if exists " + schema + " cascade")
        connection.close()


@needs_postgres
def test_the_sqlalchemy_lab_runs_its_eight_steps_twice_and_keeps_to_its_schema():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import text

    from db import sqlalchemy_lab

    engine = dbe.make_engine(URL, read_only=False)
    schema = "pytest_salab_" + str(os.getpid())
    messages = []
    try:
        first = sqlalchemy_lab.run(engine, schema=schema, say=messages.append)
        second = sqlalchemy_lab.run(engine, schema=schema, say=lambda line: None)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
        assert first["step_1_create_and_inspect"]["columns"] == ["id", "point_id", "note", "kind", "created_at"]
        assert first["step_2_core_upsert_returning"]["id"] == second["step_2_core_upsert_returning"]["id"]
        assert first["step_3_what_is_sent"]["params"] == {"kind_1": "good_page"} and ":kind_1" in first["step_3_what_is_sent"]["sent"]
        assert first["step_5_queries"]["counts"] == {"good_page": 2, "other": 2} and first["step_6_unit_of_work"] == {"kind_after": "wrong_page", "left": 0}
        assert first["step_7_error_and_rollback"] == {"error": "UniqueViolation", "thrown_away": 0}
        assert first["step_8_two_ways"] == {"orm": 3, "core": 3}
        with engine.connect() as connection:
            assert connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema}).scalar() == 1
        sqlalchemy_lab.clean(engine, schema=schema)
        with engine.connect() as connection:
            assert connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema}).scalar() == 0
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql("drop schema if exists " + schema + " cascade")
        engine.dispose()


@needs_postgres
def test_the_security_facts_come_from_the_catalog_of_a_real_postgres(pg):
    from db import sql_report

    if fetch(pg, "select to_regclass('public.requests') is not null as there")[0]["there"]:
        pytest.skip("a public.requests table exists in this database already")
    pg.exec_driver_sql("create table public.requests (id integer)")
    found = sql_report.security_facts(pg)
    assert found["login_bypasses"] is True, "the test login is a superuser, which bypasses RLS"
    assert [item["table_name"] for item in found["tables"]] == ["requests"] and found["tables"][0]["rls_on"] is False
    pg.exec_driver_sql("alter table public.requests enable row level security")
    assert sql_report.security_facts(pg)["tables"][0]["rls_on"] is True
    if not fetch(pg, "select count(*) as n from pg_roles where rolname = 'anon'")[0]["n"]:
        assert found["tables"][0]["anon_can_read"] is False
        pg.exec_driver_sql("create role anon nologin")
        pg.exec_driver_sql("grant select on public.requests to anon")
        assert sql_report.security_facts(pg)["tables"][0]["anon_can_read"] is True


# ---------- the push list on a made-up repository ----------

def make_repo(tmp_path):
    """A small Git repository with one committed file, one changed file, new files that are fine and new files that the guard must stop."""
    if shutil.which("git") is None:
        pytest.skip("Git is not installed here")

    def run(*arguments):
        subprocess.run(["git"] + list(arguments), cwd=str(tmp_path), check=True, capture_output=True)

    run("init", "-q")
    run("config", "user.email", "test@example.com")
    run("config", "user.name", "Test")
    run("config", "commit.gpgsign", "false")  # a signing rule in your own Git settings must not stop the made-up commit
    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "gone.py").write_text("print(0)\n", encoding="utf-8")
    run("add", "a.py", "gone.py")
    run("commit", "-q", "-m", "first")
    (tmp_path / "a.py").write_text("print(2)\n", encoding="utf-8")
    (tmp_path / "gone.py").unlink()
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "new_lab.sql").write_text("select 1;\n", encoding="utf-8")
    (tmp_path / "scratch_practice.py").write_text("print(3)\n", encoding="utf-8")
    (tmp_path / ".env").write_text("A=1\n", encoding="utf-8")
    (tmp_path / "data" / "pdfs").mkdir(parents=True)
    (tmp_path / "data" / "pdfs" / "x.pdf").write_bytes(b"\x25PDF")
    (tmp_path / "patches").mkdir()
    (tmp_path / "patches" / "apply_turn1.py").write_text("TITLE = 'a made-up first turn'\n", encoding="utf-8")
    (tmp_path / ".patches_backup" / "turn1").mkdir(parents=True)
    (tmp_path / ".patches_backup" / "turn1" / "manifest.json").write_text(json.dumps({"modified": ["a.py"], "created": ["db/new_lab.sql"]}), encoding="utf-8")
    (tmp_path / ".patches_backup" / "turn1_undone_20260101_000000").mkdir()
    (tmp_path / ".patches_backup" / "turn1_undone_20260101_000000" / "manifest.json").write_text(json.dumps({"modified": ["gone.py"], "created": []}), encoding="utf-8")
    return tmp_path


def staged(tmp_path):
    return subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=str(tmp_path), capture_output=True, check=True).stdout.decode()


def test_the_push_list_groups_by_turn_marks_what_the_guard_stops_and_changes_nothing(tmp_path, capsys):
    repo = make_repo(tmp_path)
    assert push_list.main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("COLAB: no") and "Turn 1: a made-up first turn" in out
    section = out.split("Turn 1: a made-up first turn")[1].split("Other changes")[0]
    assert "a.py" in section and "db/new_lab.sql" in section and "gone.py" not in section
    assert re.search(r"new\s+STOP\s+\.env", out) and re.search(r"STOP\s+data/pdfs/x\.pdf", out)
    assert re.search(r"new\s+LOOK\s+scratch_practice\.py", out) and re.search(r"deleted\s+fine\s+gone\.py", out)
    assert "git add" not in out and "--commands" in out
    assert staged(repo) == "", "the list never adds anything"


def test_the_push_list_prints_commands_for_the_fine_files_only_and_never_runs_them(tmp_path, capsys):
    repo = make_repo(tmp_path)
    push_list.main(["--root", str(repo), "--commands"])
    out = capsys.readouterr().out
    assert 'git add "a.py" "db/new_lab.sql"' in out and 'git commit -m "Turn 1: a made-up first turn"' in out
    assert '".env"' not in out and "x.pdf" not in out.split("Commands you could run")[1] and "scratch_practice" not in out.split("Commands you could run")[1]
    assert "Push only when you have decided to" in out
    assert staged(repo) == "" and subprocess.run(["git", "log", "--oneline"], cwd=str(repo), capture_output=True).stdout.decode().count("\n") == 1


def test_the_push_list_refuses_to_describe_a_repository_above_the_project_folder(tmp_path, capsys):
    repo = make_repo(tmp_path)
    inner = repo / "inner_project"
    inner.mkdir()
    assert push_list.main(["--root", str(inner)]) == 2
    assert "not this project" in capsys.readouterr().out
    assert staged(repo) == ""


def test_the_push_list_says_when_the_readme_cost_is_not_the_ledger_cost(tmp_path, capsys):
    repo = make_repo(tmp_path)
    (repo / "data").mkdir(exist_ok=True)
    (repo / "data" / "ledger.json").write_text(json.dumps({"cents": 51.3, "calls": 5}), encoding="utf-8")
    (repo / "README.md").write_text("The whole project has cost 49.4 US cents of Claude calls so far.\n", encoding="utf-8")
    push_list.main(["--root", str(repo)])
    assert "The README says 49.4 US cents, the ledger says 51.3" in capsys.readouterr().out
    (repo / "README.md").write_text("The whole project has cost 51.3 US cents of Claude calls so far.\n", encoding="utf-8")
    push_list.main(["--root", str(repo)])
    assert "Number to fix" not in capsys.readouterr().out
