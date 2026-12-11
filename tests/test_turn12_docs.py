"""Turn 12: the README, the docs, the requirements, the CI file and the SQL report page all say the same as the files. No database, no library from requirements-evals.txt.

    python -m pytest -q tests\\test_turn12_docs.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PYTHON_LABS = ("alembic_lab", "transactions_lab", "slow_query_lab", "bulk_load_lab", "async_lab")
NEW_TESTS = ("test_alembic_lab", "test_transactions_lab", "test_slow_query_lab", "test_bulk_load_lab", "test_async_lab", "test_sql_gaps")
LIBRARIES = ("alembic", "asyncpg", "greenlet")
SERVER_LINES = ('scan["Plan ', 'scan["Actual ', " Removed by Filter")  # the three lines of the slow query lab that read a number out of a plan by the name Postgres itself gives it: the only place the short word for a line stays


def text_of(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


def test_the_readme_names_every_lab_and_the_three_libraries():
    readme = text_of("README.md")
    assert "## Databases in depth" in readme
    for name in PYTHON_LABS:
        assert f"python -m db.{name}" in readme, name
    for name in ("gaps_lab.sql", "async_engine", "docs\\database.md", "alembic.ini", "db\\migrations", "answer relevancy", "context precision", "context recall"):
        assert name in readme, name
    assert all(name in readme for name in LIBRARIES)


def test_the_readme_keeps_to_the_house_rules():
    section = text_of("README.md").split("## Databases in depth", 1)[1].split("\n## ", 1)[0]
    assert "%" not in section and "\u2014" not in section and not re.search(r"\brows?\b", section, re.IGNORECASE)
    assert section.isascii()


def test_the_database_doc_names_every_lab_every_flag_and_every_command_it_shows():
    doc = text_of("docs", "database.md")
    for name in PYTHON_LABS:
        assert f"python -m db.{name}" in doc, name
    for command in ("alembic upgrade head", "alembic current", "alembic history", "alembic check", "alembic downgrade -1", "alembic upgrade base:head --sql", "alembic revision -m"):
        assert command in doc, command
    for name in ("--clean", "--no-extra", "--fill", "TEST_DATABASE_URL", "gaps_lab.sql", "pg_helper", "MissingGreenlet", "expire_on_commit"):
        assert name in doc, name
    assert "%" not in doc and "\u2014" not in doc and doc.isascii() and not re.search(r"\brows?\b", doc, re.IGNORECASE)


def test_the_alembic_ini_lists_the_commands_the_docs_show_and_holds_no_address():
    commands = [line.split("#", 1)[1].strip().split("   ")[0].strip() for line in text_of("alembic.ini").splitlines() if line.startswith("#     alembic ")]
    assert commands == ["alembic upgrade head", "alembic current", "alembic history", "alembic check", "alembic downgrade -1", "alembic upgrade base:head --sql"]
    assert "script_location = db/migrations" in text_of("alembic.ini") and "sqlalchemy.url" not in text_of("alembic.ini")  # the address never sits in a file


def test_the_requirements_name_the_three_libraries_and_the_ci_file_too():
    for file in ("requirements.txt", "requirements-ci.txt"):
        names = {re.split(r"[<>=!~\[; ]", line.strip(), maxsplit=1)[0].lower() for line in text_of(file).splitlines() if line.strip() and not line.startswith("#")}
        assert set(LIBRARIES) <= names, file


def test_the_ci_database_job_runs_every_new_database_test():
    job = text_of(".github", "workflows", "checks.yml")
    for name in NEW_TESTS:
        assert f"tests/{name}.py" in job, name
    for name in NEW_TESTS + ("pg_helper", "test_ragas_more", "test_turn12_docs"):
        assert (ROOT / "tests" / f"{name}.py").is_file(), name


def test_the_sql_report_page_lists_the_labs_of_turn_12():
    page = text_of("app", "sql_report_page.py")
    for name in ("gaps_lab.sql", *(f"{lab}.py" for lab in PYTHON_LABS)):
        assert name in page, name
    for name in ("gaps_lab.sql", *(f"{lab}.py" for lab in PYTHON_LABS)):
        assert (ROOT / "db" / name).is_file(), name


def test_the_chain_of_revisions_is_the_one_the_docs_describe_and_the_labs_use_plain_words():
    revisions = sorted(path.name for path in (ROOT / "db" / "migrations" / "versions").glob("0*.py"))
    assert revisions == ["0001_create_notes.py", "0002_add_kind_and_index.py", "0003_backfill_and_check.py"]
    for name in PYTHON_LABS + ("async_engine",):
        source = text_of("db", f"{name}.py")
        source = "\n".join(line for line in source.splitlines() if not any(mark in line for mark in SERVER_LINES))
        assert "\u2014" not in source and not re.search(r"\brows?\b", source, re.IGNORECASE), name
