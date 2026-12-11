"""Tests for turn 12: Alembic (alembic.ini, the folder db\\migrations and  python -m db.alembic_lab ).

    python -m pytest -q tests\\test_alembic_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
Every database test works in a schema of its own that starts with pytest_ and drops it at the end.
"""
import argparse
import ast
import io
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402

ROOT = pgh.ROOT
MIGRATIONS = ROOT / "db" / "migrations"
CHAIN = ("0001_create_notes", "0002_add_kind_and_index", "0003_backfill_and_check")


def alembic_config(schema, tmp_script=None, asked_on_the_command_line=None):
    """An Alembic Config as the command line would make it. asked_on_the_command_line is what -x schema=... would give."""
    from alembic.config import Config

    settings = Config(str(ROOT / "alembic.ini"))
    settings.set_main_option("script_location", str(tmp_script or MIGRATIONS).replace(chr(37), chr(37) * 2))
    settings.attributes["quiet"] = True
    if asked_on_the_command_line is not None:
        settings.cmd_opts = argparse.Namespace(x=["schema=" + asked_on_the_command_line])
    else:
        settings.attributes["schema"] = schema
    return settings


# ---------- 1. no database: the files ----------

def test_the_ini_file_holds_no_address_and_names_the_folder_of_the_revisions():
    text = (ROOT / "alembic.ini").read_text(encoding="utf-8")
    assert "script_location = db/migrations" in text
    assert "sqlalchemy.url" not in text and "://" not in text and "password" not in text.lower()
    assert "[loggers]" not in text, "the logging of the command is set in env.py, and the lab switches it off"


def test_the_revisions_make_one_chain_from_nothing_and_each_one_can_be_undone():
    names = sorted(path.stem for path in (MIGRATIONS / "versions").glob("0*.py"))
    assert tuple(names) == CHAIN
    before = None
    for name in names:
        tree = ast.parse((MIGRATIONS / "versions" / (name + ".py")).read_text(encoding="utf-8"))
        constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)}
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert constants["revision"] == name and constants["down_revision"] == before, name
        assert {"upgrade", "downgrade"} <= functions, name
        before = name


def test_alembic_reads_the_same_chain_and_it_has_one_head():
    pytest.importorskip("alembic")
    from alembic.script import ScriptDirectory

    from db import alembic_lab

    script = ScriptDirectory.from_config(alembic_config("lab"))
    assert script.get_heads() == [CHAIN[-1]] and script.get_bases() == [CHAIN[0]]
    listed = alembic_lab.revisions("lab")
    assert [item[0] for item in listed] == list(CHAIN) and [item[1] for item in listed] == [None, CHAIN[0], CHAIN[1]]
    assert all(item[2] for item in listed), "every revision has a sentence that says what it does"


def test_sql_only_mode_writes_the_sql_and_needs_no_database(monkeypatch):
    pytest.importorskip("alembic")
    from alembic import command

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    settings = alembic_config("lab")
    settings.output_buffer = io.StringIO()
    command.upgrade(settings, "base:head", sql=True)
    text = settings.output_buffer.getvalue()
    assert "CREATE TABLE lab.al_notes" in text and "lab.alembic_version" in text and "INSERT INTO lab.alembic_version" in text
    assert "public." not in text and "requests" not in text and "filing_chunks" not in text and "eval_runs" not in text


def test_the_environment_refuses_every_schema_except_lab_and_the_test_schemas():
    pytest.importorskip("alembic")
    from alembic import command
    from alembic.util import CommandError

    for wrong in ("public", "practice", "lab; drop schema lab", "Lab", "pytest_"):
        settings = alembic_config("lab", asked_on_the_command_line=wrong)
        settings.output_buffer = io.StringIO()
        with pytest.raises(CommandError, match="only lab, or a schema that starts with pytest_"):
            command.upgrade(settings, "base:head", sql=True)
        assert settings.output_buffer.getvalue() == "", "nothing was written before the schema was refused"
    settings = alembic_config("lab", asked_on_the_command_line="pytest_try_1")
    settings.output_buffer = io.StringIO()
    command.upgrade(settings, "base:head", sql=True)
    text = settings.output_buffer.getvalue()
    assert "CREATE TABLE pytest_try_1.al_notes" in text and "lab.al_notes" not in text


def test_a_missing_address_and_a_dead_address_are_plain_sentences_and_never_show_the_host_or_the_user(monkeypatch):
    pytest.importorskip("alembic")
    pytest.importorskip("psycopg2")
    from alembic import command
    from alembic.util import CommandError

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    with pytest.raises(CommandError, match="DATABASE_URL is not set"):
        command.upgrade(alembic_config("lab"), "head")
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://secret_user:secret_word@localhost:1/nothing_here", raising=False)  # port 1: nothing listens there
    with pytest.raises(CommandError) as problem:
        command.upgrade(alembic_config("lab"), "head")
    message = str(problem.value)
    assert "secret_user" not in message and "secret_word" not in message and "nothing_here" not in message and "localhost" not in message
    assert "could not be reached" in message


def test_the_lab_without_the_library_says_how_to_install_it_and_without_an_address_says_so(monkeypatch, capsys):
    from db import alembic_lab

    monkeypatch.setitem(sys.modules, "alembic", None)  # an import of alembic now fails, as on a computer that does not have it
    assert alembic_lab.main([]) == 1
    assert "pip install alembic" in capsys.readouterr().out
    monkeypatch.undo()
    pytest.importorskip("alembic")
    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert alembic_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


def test_the_lab_keeps_to_the_schema_lab_and_the_test_schemas():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import alembic_lab

    assert alembic_lab.check_schema("lab") == "lab" and alembic_lab.check_schema("pytest_al_1") == "pytest_al_1"
    for wrong in ("public", "practice", "information_schema", "", None, "Lab"):
        with pytest.raises(ValueError):
            alembic_lab.check_schema(wrong)
    assert len(alembic_lab.STEPS) == 8
    names = [table.name for table in alembic_lab.model_metadata("lab").tables.values()]
    assert names == ["al_notes"], "the model knows one table: the others of the schema are not its business"


# ---------- 2. a real Postgres on this computer ----------

def tables_of(engine, schema):
    from sqlalchemy import text

    with engine.connect() as connection:
        return [item[0] for item in connection.execute(text("select table_name from information_schema.tables where table_schema = :schema order by 1"), {"schema": schema})]


def exists(engine, name):
    from sqlalchemy import text

    with engine.connect() as connection:
        return connection.execute(text("select to_regclass(:name)"), {"name": name}).scalar() is not None


@needs_postgres
def test_the_eight_steps_run_twice_give_the_same_facts_and_keep_to_their_schema():
    pytest.importorskip("alembic")
    from db import alembic_lab

    engine = pgh.sync_engine()
    with pgh.schema_to_drop("al") as schema:
        before = (exists(engine, "public.alembic_version"), exists(engine, "public.al_notes"))
        messages = []
        first = alembic_lab.run(engine, schema=schema, say=messages.append)
        second = alembic_lab.run(engine, schema=schema, say=lambda line: None)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
        assert first == second
        assert first["step_1_history"] == {"revisions": list(CHAIN), "chain": [None, CHAIN[0], CHAIN[1]]}
        assert first["step_2_first_revision"] == {"columns": ["id", "point_id", "note", "created_at"], "current": CHAIN[0]}
        head = first["step_3_upgrade_to_head"]
        assert head["current"] == CHAIN[-1] and head["columns"] == ["id", "point_id", "note", "created_at", "kind"] and head["indexes"] == ["al_notes_kind_idx"]
        assert head["rules"] == ["al_notes_kind_values", "al_notes_note_length"]
        assert head["kinds"] == {"right page for the capex question": "good_page", "wrong page: this is the notes section": "wrong_page", "page looked fine to me": "other"}
        assert first["step_4_check_for_drift"] == {"agree": [], "drift": ["remove_column scratch"], "after": []}
        down = first["step_5_downgrade_one"]
        assert down["current"] == CHAIN[1] and down["rules"] == ["al_notes_note_length"] and down["kinds"] == head["kinds"], "the rule goes, the data stays"
        assert first["step_6_round_trip"] == {"table_gone": True, "notes": 0, "current_at_base": None, "current": CHAIN[-1]}
        assert first["step_7_sql_only"]["has_create"] and first["step_7_sql_only"]["writes_version"] and first["step_7_sql_only"]["statements"] > 5
        assert first["step_8_stamp"] == {"unknown": None, "refused": "DuplicateTable", "current": CHAIN[-1], "table_kept": True}
        assert tables_of(engine, schema) == ["al_notes", "alembic_version"]
        assert (exists(engine, "public.alembic_version"), exists(engine, "public.al_notes")) == before, "nothing was made outside the test schema"
        alembic_lab.clean(engine, schema)
        assert tables_of(engine, schema) == []
    engine.dispose()


@needs_postgres
def test_the_command_line_way_upgrades_and_downgrades_one_schema_and_commits(monkeypatch):
    pytest.importorskip("alembic")
    from alembic import command

    from db import alembic_lab

    monkeypatch.setattr(config, "DATABASE_URL", pgh.URL, raising=False)
    engine = pgh.sync_engine()
    with pgh.schema_to_drop("alcli") as schema:
        settings = alembic_config(schema, asked_on_the_command_line=schema)
        command.upgrade(settings, "head")
        assert alembic_lab.current(engine, schema) == CHAIN[-1], "env.py made the schema, ran the revisions and committed"
        assert tables_of(engine, schema) == ["al_notes", "alembic_version"]
        command.downgrade(settings, "base")
        assert alembic_lab.current(engine, schema) is None and tables_of(engine, schema) == ["alembic_version"]
    engine.dispose()


@needs_postgres
def test_a_revision_that_fails_leaves_nothing_behind_because_postgres_can_undo_a_change_of_shape(monkeypatch, tmp_path):
    pytest.importorskip("alembic")
    from alembic import command
    from sqlalchemy.exc import DBAPIError

    from db import alembic_lab

    folder = tmp_path / "migrations"
    shutil.copytree(MIGRATIONS, folder, ignore=shutil.ignore_patterns("__pycache__"))
    (folder / "versions" / "0004_breaks_on_purpose.py").write_text(
        '"""makes a table and then divides by zero"""\n'
        "import sqlalchemy as sa\nfrom alembic import op\n\n"
        'revision = "0004_breaks_on_purpose"\ndown_revision = "' + CHAIN[-1] + '"\nbranch_labels = None\ndepends_on = None\n\n\n'
        "def upgrade():\n"
        '    op.create_table("al_broken", sa.Column("id", sa.Integer, primary_key=True), schema=op.get_context().version_table_schema)\n'
        '    op.execute("select 1 / 0")\n\n\n'
        "def downgrade():\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "DATABASE_URL", pgh.URL, raising=False)
    engine = pgh.sync_engine()
    with pgh.schema_to_drop("alfail") as schema:
        good = alembic_config(schema, asked_on_the_command_line=schema)
        command.upgrade(good, CHAIN[-1])
        broken = alembic_config(schema, tmp_script=folder, asked_on_the_command_line=schema)
        with pytest.raises(DBAPIError):
            command.upgrade(broken, "head")
        assert alembic_lab.current(engine, schema) == CHAIN[-1], "the database is still at the last good revision"
        assert "al_broken" not in tables_of(engine, schema), "the table that the broken revision made was undone with it"
    engine.dispose()
