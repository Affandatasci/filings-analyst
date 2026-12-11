"""Turn 3: the pgvector module, the 8-option lab and the command line texts.

Three kinds of test:
  1. No database at all (always run): the vector text, the fixed SQL, the lab SQL file, the copy loop on an in-memory Qdrant, the lab on stand-in backends.
  2. A real Postgres on this computer, with a stand-in for the vector type (TEST_DATABASE_URL, like tests\\test_db_views.py): the copy, the search and
     its filters, the cut-off of the two API logins. The stand-in checks the SQL and the plumbing, not the vector maths.
  3. A real pgvector (only where the server offers the extension, for example the pgvector/pgvector image on GitHub): the self test, HNSW and IVFFlat, the lab.
Nothing stays behind in a database: part 2 rolls back, part 3 uses a schema that is dropped again.

    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
    python -m pytest -q tests\\test_pgvector.py
"""
import math
import os
import re
import sys
import types
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from db import engine as dbe  # noqa: E402
from db import pgvector  # noqa: E402
from evals import pg_lab  # noqa: E402

LAB_SQL = (ROOT / "db" / "pgvector_lab.sql").read_text(encoding="utf-8")
URL = os.getenv("TEST_DATABASE_URL", "")


# ---------- 1. no database ----------

def test_vector_text_is_what_pgvector_reads_and_refuses_what_pgvector_refuses():
    assert pgvector.vector_text([0.1, 0.25, -3]) == "[0.1,0.25,-3]"
    assert pgvector.vector_text((1, 2)) == "[1,2]"
    numpy = pytest.importorskip("numpy")
    assert pgvector.vector_text(numpy.array([0.5, 1.5], dtype="float32")) == "[0.5,1.5]"
    for bad in ([], [float("nan")], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            pgvector.vector_text(bad)


def test_only_whole_numbers_get_into_the_two_sql_texts_that_take_a_number():
    assert "vector(384)" in pgvector.create_table_sql(384)
    assert "vector(" + str(config.EMBED_DIM) + ")" in pgvector.create_table_sql()
    assert "lists = 11" in pgvector.ivfflat_sql(11) and "vector_cosine_ops" in pgvector.ivfflat_sql(11)
    with pytest.raises(ValueError):
        pgvector.create_table_sql("3); drop table requests; --")
    with pytest.raises(ValueError):
        pgvector.ivfflat_sql("2); drop table requests; --")
    assert pgvector.lists_for(11164) == 11 and pgvector.lists_for(10) == 1


def test_the_search_text_is_made_of_fixed_pieces_only():
    plain = pgvector.search_sql()
    assert " where " not in plain and plain.endswith("order by embedding <=> cast(:q as vector) limit :k")
    full = pgvector.search_sql(True, True, True)
    for piece in ("company = any(:companies)", "year = any(:years)", "access = any(:access)"):
        assert piece in full
    assert full.count(" and ") == 2 and "1 - (embedding <=> cast(:q as vector)) as score" in full


def active_statements(sql):
    return "\n".join(line for line in sql.splitlines() if not line.strip().startswith("--"))


def test_every_index_in_the_lab_sql_has_a_query_of_the_matching_operator():
    body = active_statements(LAB_SQL)
    operators = {"vector_cosine_ops": "<=>", "vector_l2_ops": "<->", "vector_ip_ops": "<#>"}
    classes = re.findall(r"using (?:hnsw|ivfflat) \(embedding (vector_\w+_ops)\)", body)
    assert len(classes) >= 2
    for name in classes:
        assert "order by embedding " + operators[name] in body, name
    assert set(classes) == {"vector_cosine_ops"}  # the app asks by cosine
    assert "vector_l2_ops" in LAB_SQL and "vector_l2_ops" not in body  # the old slip is shown in a comment and never run


def test_the_lab_sql_and_the_python_use_the_same_names_and_settings():
    for text in (pgvector.HNSW_INDEX, pgvector.IVFFLAT_INDEX, "m = 16, ef_construction = 64", "using hnsw (embedding vector_cosine_ops)"):
        assert text in LAB_SQL, text
    assert "m = 16, ef_construction = 64" in pgvector.HNSW_SQL and pgvector.HNSW_INDEX in pgvector.HNSW_SQL
    assert pgvector.IVFFLAT_INDEX in pgvector.ivfflat_sql(5)


def test_the_lab_sql_has_no_percent_sign_and_is_plain_ascii():
    assert chr(37) not in LAB_SQL
    assert all(ord(character) < 128 for character in LAB_SQL)


def test_the_table_in_the_lab_sql_has_the_same_columns_as_the_python_text():
    def columns(sql):
        block = sql[sql.index("create table if not exists filing_chunks"):]
        block = block[block.index("(") + 1:]
        found = []
        for line in block.splitlines():
            line = line.strip()
            if line.startswith(")"):
                break
            if line:
                found.append(" ".join(line.rstrip(",").split()))
        return found

    assert columns(LAB_SQL) == columns(pgvector.create_table_sql(384))
    assert len(columns(LAB_SQL)) == 13


def point(identifier, vector, **payload):
    return types.SimpleNamespace(id=identifier, vector=vector, payload=payload)


def test_a_piece_record_follows_the_order_of_the_insert_text():
    full = point("u1", [0.5, 0.25, 0.125], doc="3M_2018_10K", company="3M", year="2018", period="FY", type="10K", page=60, piece=2,
                 text="hello", source="real", access="public", sha="x", context="c")
    assert pgvector.piece_record(full, 3) == ("u1", "3M_2018_10K", "3M", 2018, "FY", "10K", 60, 2, "hello", "real", "public", "[0.5,0.25,0.125]")
    names = re.search(r"\(point_id, (.*?), embedding\)", pgvector.INSERT_SQL).group(1).split(", ")
    assert tuple(names) == pgvector.FIELDS


def test_a_missing_access_label_stays_empty_so_no_role_can_read_the_piece():
    record = pgvector.piece_record(point("u2", [1, 2, 3], doc="d"), 3)
    assert record[pgvector.FIELDS.index("access") + 1] == ""
    assert record[pgvector.FIELDS.index("year") + 1] == 0


def test_a_vector_of_the_wrong_size_or_no_vector_is_refused_and_a_named_vector_is_read():
    with pytest.raises(pgvector.VectorError, match="2 numbers"):
        pgvector.piece_record(point("u", [1, 2]), 3)
    with pytest.raises(pgvector.VectorError):
        pgvector.piece_record(point("u", None), 3)
    assert pgvector.piece_record(point("u", {"dense": [1, 2, 3]}), 3)[-1] == "[1,2,3]"


def new_qdrant(name, count, dim=3, vectors=None):
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    client.create_collection(collection_name=name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, "turn3/" + name + "/" + str(number))) for number in range(count)]
    points = [
        models.PointStruct(id=identifier, vector=(vectors[number] if vectors else [1.0 + number, 2.0, 3.0][:dim]),
                           payload={"doc": "D" + str(number), "company": "C", "year": 2018, "page": number + 1, "piece": 1, "text": "t" + str(number), "access": "public"})
        for number, identifier in enumerate(ids)
    ]
    if points:
        client.upsert(collection_name=name, points=points)
    return client, ids


def test_the_copy_loop_reads_every_point_in_batches_and_stops_at_the_limit(monkeypatch):
    client, ids = new_qdrant("c", 7)
    seen = {"batches": [], "ensured": [], "sql": [], "commits": 0, "progress": []}
    monkeypatch.setattr(pgvector, "ensure_table", lambda connection, dim=None: seen["ensured"].append(dim))
    monkeypatch.setattr(pgvector, "_insert", lambda connection, records: seen["batches"].append([record[0] for record in records]))

    class Fake:
        def exec_driver_sql(self, sql):
            seen["sql"].append(sql)

        def commit(self):
            seen["commits"] += 1

    assert pgvector.copy_collection(client, "c", Fake(), batch=3, progress=seen["progress"].append) == 7
    assert [len(batch) for batch in seen["batches"]] == [3, 3, 1] and seen["ensured"] == [3]
    assert sorted(item for batch in seen["batches"] for item in batch) == sorted(ids)
    assert pgvector.ANALYZE_SQL in seen["sql"] and seen["progress"] == [3, 6, 7] and seen["commits"] >= 3

    seen.update(batches=[], ensured=[], sql=[], progress=[])
    assert pgvector.copy_collection(client, "c", Fake(), batch=3, limit=5, replace=True) == 5
    assert [len(batch) for batch in seen["batches"]] == [3, 2] and seen["sql"][0] == pgvector.DROP_TABLE_SQL

    seen.update(batches=[], ensured=[], sql=[])
    empty, _ = new_qdrant("empty", 0)
    assert pgvector.copy_collection(empty, "empty", Fake()) == 0 and seen["batches"] == [] and seen["sql"] == []


@pytest.mark.parametrize("command", [pgvector, pg_lab])
def test_the_commands_say_plainly_when_there_is_no_database_address(monkeypatch, capsys, command):
    monkeypatch.setattr(dbe, "database_url", lambda: "")
    assert command.main(["status"] if command is pgvector else []) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- the lab on stand-in backends ----------

class Fake:
    def __init__(self, answers, used=None, info=None):
        self.answers, self.used, self.info = answers, used, info or {}

    def prepare(self, option):
        return self.info

    def search(self, option, query_id, k):
        return self.answers[query_id][:k]

    def index_used(self, option, query_id):
        return self.used


def test_there_are_eight_options_and_the_exact_one_is_first_and_qdrant_last():
    assert len(pg_lab.OPTIONS) == 8 and len({option.key for option in pg_lab.OPTIONS}) == 8
    assert pg_lab.OPTIONS[0].kind == "exact" and pg_lab.OPTIONS[-1].kind == "qdrant"
    assert sorted({option.kind for option in pg_lab.OPTIONS}) == ["exact", "hnsw", "ivfflat", "qdrant"]


def test_the_lab_scores_each_option_by_how_many_of_the_exact_best_it_finds():
    ids = ["q1", "q2", "q3", "q4"]
    truth = {name: [name + "a", name + "b", name + "c"] for name in ids}
    partial = {name: [name + "a", name + "b", name + "x"] for name in ids}
    ticks = iter(range(1000))
    results = pg_lab.run_lab({"exact": Fake(truth), "hnsw": Fake(partial, used=True, info={"build_seconds": 1.5, "index_mb": 2.0})},
                             pg_lab.OPTIONS[:2], ids, k=3, clock=lambda: next(ticks) * 0.001)
    assert results[0]["found_average"] == 3.0 and results[0]["index_used"] is None
    assert results[1]["found_average"] == 2.0 and results[1]["found_worst"] == 2
    assert results[1]["index_used"] is True and results[1]["build_seconds"] == 1.5 and results[1]["index_mb"] == 2.0
    assert results[1]["p50_ms"] == 1.0 and results[1]["p95_ms"] == 1.0


def test_the_lab_needs_questions_and_the_exact_option_first():
    with pytest.raises(ValueError):
        pg_lab.run_lab({}, pg_lab.OPTIONS, [], k=3)
    with pytest.raises(ValueError):
        pg_lab.run_lab({}, pg_lab.OPTIONS[1:], ["q"], k=3)


def test_the_report_names_all_eight_options_and_has_no_percent_sign(tmp_path):
    ids = ["q1", "q2"]
    truth = {name: [name + "a", name + "b"] for name in ids}
    backends = {kind: Fake(truth, used=True if kind in ("hnsw", "ivfflat") else None) for kind in ("exact", "hnsw", "ivfflat", "qdrant")}
    results = pg_lab.run_lab(backends, pg_lab.OPTIONS, ids, k=2)
    report = pg_lab.format_report(results, 2, len(ids), 11164)
    for option in pg_lab.OPTIONS:
        assert option.label in report
    assert chr(37) not in report and "yardstick" in report and "11164 pieces" in report
    target = pg_lab.save_results(results, {"queries": 2}, folder=tmp_path / "pg_lab")
    assert target.exists() and target.name.startswith("pg_lab_") and target.suffix == ".json"


def test_nearest_rank_is_the_rule_of_the_dashboard():
    from monitor import metrics

    values = [3.0, 1.0, 2.0, 10.0, 7.0, 4.0, 9.0]
    assert pg_lab.nearest_rank(values, 0.95) == metrics.slowest_one_in_20(values) == 10.0
    assert pg_lab.nearest_rank(values, 0.5) == 4.0 and pg_lab.nearest_rank([], 0.5) == 0.0


# ---------- 2. a real Postgres on this computer, with a stand-in for the vector type ----------

def local_database():
    if not URL:
        return False
    from sqlalchemy.engine import make_url

    return (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS


needs_postgres = pytest.mark.skipif(not local_database(), reason="set TEST_DATABASE_URL to a Postgres on this computer")

STAND_IN = """
create schema pytest_vector;
set local search_path = pytest_vector;
create domain vector as text;
create function vector_dims(v text) returns integer language sql immutable as $$
  select cardinality(string_to_array(trim(both '[]' from v), ','))
$$;
create function cosine_distance(a text, b text) returns double precision language sql immutable as $$
  select 1 - sum(p.v * q.v) / (sqrt(sum(p.v * p.v)) * sqrt(sum(q.v * q.v)))
  from unnest(string_to_array(trim(both '[]' from a), ',')::float8[]) with ordinality as p(v, i)
  join unnest(string_to_array(trim(both '[]' from b), ',')::float8[]) with ordinality as q(v, i) using (i)
$$;
create operator <=> (leftarg = text, rightarg = text, function = cosine_distance);
"""


class KeepOpen:
    """A connection whose commit does nothing, so the test can roll everything back at the end."""

    def __init__(self, connection):
        self._connection = connection

    def __getattr__(self, name):
        return getattr(self._connection, name)

    def commit(self):
        pass


def open_stand_in(prepare=None):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import create_engine

    engine = create_engine(dbe.normalize_url(URL))
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql(STAND_IN)
        if prepare:
            prepare(connection)
    except BaseException:
        transaction.rollback()
        connection.close()
        engine.dispose()
        raise
    return engine, connection, transaction


def close_stand_in(engine, connection, transaction):
    transaction.rollback()
    connection.close()
    engine.dispose()


@pytest.fixture
def standin(monkeypatch):
    parts = open_stand_in()
    real = pgvector.create_table_sql
    monkeypatch.setattr(pgvector, "extension_info", lambda connection: ("0.0-stand-in", None))
    monkeypatch.setattr(pgvector, "create_table_sql", lambda dim=None: real(dim).replace("vector(" + str(int(dim)) + ")", "vector"))
    yield KeepOpen(parts[1])
    close_stand_in(*parts)


@pytest.fixture
def plain():
    parts = open_stand_in()
    yield KeepOpen(parts[1])
    close_stand_in(*parts)


SPREAD = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.9, 0.1], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0]]


def spread_collection():
    client, ids = new_qdrant("spread", 6, vectors=SPREAD)
    from qdrant_client import models

    shape = [("A", 2018, "public"), ("A", 2019, "public"), ("B", 2018, "internal"), ("B", 2019, "public"), ("A", 2018, "hr"), ("B", 2018, None)]
    for identifier, (company, year, access) in zip(ids, shape):
        client.set_payload(collection_name="spread", payload={"company": company, "year": year, "access": access or "public"}, points=[identifier])
        if not access:  # this piece has no access label at all
            client.delete_payload(collection_name="spread", keys=["access"], points=[identifier])
    return client, ids


@needs_postgres
def test_without_the_extension_the_table_is_refused_with_a_plain_sentence(plain):
    installed, _ = pgvector.extension_info(plain)
    if installed:
        pytest.skip("this server has pgvector on")
    with pytest.raises(pgvector.VectorError, match="vector extension"):
        pgvector.ensure_table(plain, 3)
    assert pgvector.status(plain)["table"] is False
    results = pgvector.selftest(plain)
    assert results and results[0][1] is False


@needs_postgres
def test_the_copy_is_safe_to_repeat_and_the_search_filters_by_company_year_and_access(standin):
    from sqlalchemy import text

    client, ids = spread_collection()
    assert pgvector.copy_collection(client, "spread", standin, batch=4) == 6
    assert pgvector.copy_collection(client, "spread", standin, batch=4) == 6  # again: the same 6 records
    found = pgvector.status(standin)
    assert found["table"] is True and found["pieces"] == 6

    top = pgvector.search(standin, [1, 0, 0], k=3)
    assert [item["point_id"] for item in top] == [ids[0], ids[1], ids[5]]
    assert top[0]["score"] == pytest.approx(1.0) and top[1]["score"] == pytest.approx(0.9 / math.sqrt(0.82))
    assert set(top[0]) >= {"point_id", "score", "doc", "company", "year", "period", "type", "page", "piece", "text", "source", "access"}
    assert top[0]["doc"] == "D0" and top[0]["text"] == "t0" and top[0]["page"] == 1

    public = pgvector.search(standin, [1, 0, 0], k=3, access=["public"])  # the piece with no access label is invisible here
    assert [item["point_id"] for item in public][:2] == [ids[0], ids[1]] and ids[5] not in [item["point_id"] for item in public]
    assert {item["access"] for item in public} == {"public"}
    mixed = pgvector.search(standin, [1, 0, 0], k=5, companies="B", years=[2018])
    assert [item["point_id"] for item in mixed] == [ids[5], ids[2]]
    assert pgvector.search(standin, [1, 0, 0], k=3, companies=["A", "B"], years=2019, access=["public", "internal"])[0]["point_id"] == ids[1]
    assert pgvector.search(standin, [1, 0, 0], k=3, companies="nobody") == []

    client.set_payload(collection_name="spread", payload={"text": "changed"}, points=[ids[0]])
    pgvector.copy_collection(client, "spread", standin)
    assert standin.execute(text("select text from filing_chunks where point_id = :p"), {"p": ids[0]}).scalar() == "changed"
    assert pgvector.copy_collection(client, "spread", standin, limit=2, replace=True) == 2
    assert pgvector.status(standin)["pieces"] == 2


@needs_postgres
def test_the_two_api_logins_of_supabase_cannot_read_the_pieces(monkeypatch):
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    def prepare(connection):
        try:
            with connection.begin_nested():
                connection.exec_driver_sql("do $$ begin if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if; "
                                           "if not exists (select 1 from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if; end $$")
                connection.exec_driver_sql("alter default privileges in schema pytest_vector grant select on tables to anon, authenticated")
        except DBAPIError:
            pytest.skip("this database login may not create roles")

    parts = open_stand_in(prepare)
    try:
        real = pgvector.create_table_sql
        monkeypatch.setattr(pgvector, "extension_info", lambda connection: ("0.0-stand-in", None))
        monkeypatch.setattr(pgvector, "create_table_sql", lambda dim=None: real(dim).replace("vector(" + str(int(dim)) + ")", "vector"))
        connection = KeepOpen(parts[1])
        pgvector.ensure_table(connection, 3)
        for who in ("anon", "authenticated"):
            assert connection.execute(text("select has_table_privilege(:who, 'filing_chunks', 'select')"), {"who": who}).scalar() is False, who
        assert connection.execute(text("select relrowsecurity from pg_class where oid = to_regclass('filing_chunks')")).scalar() is True
    finally:
        close_stand_in(*parts)


# ---------- 3. a real pgvector ----------

def vector_available():
    if not local_database():
        return False
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(dbe.normalize_url(URL))
        with engine.connect() as connection:
            found = connection.execute(text("select count(*) from pg_available_extensions where name = 'vector'")).scalar() > 0
        engine.dispose()
        return found
    except Exception:  # noqa: BLE001
        return False


needs_pgvector = pytest.mark.skipif(not vector_available(), reason="this Postgres has no pgvector (on GitHub the pgvector job has it)")


@pytest.fixture
def real_vector():
    from sqlalchemy import create_engine

    engine = create_engine(dbe.normalize_url(URL), connect_args={"options": "-csearch_path=pytest_pgvector,public"})
    with engine.begin() as connection:
        connection.exec_driver_sql("drop schema if exists pytest_pgvector cascade")
        connection.exec_driver_sql("create schema pytest_pgvector")
        connection.exec_driver_sql("create extension if not exists vector schema pytest_pgvector")
    yield engine
    with engine.begin() as connection:
        connection.exec_driver_sql("drop schema if exists pytest_pgvector cascade")
    engine.dispose()


@needs_pgvector
def test_the_selftest_passes_on_a_real_pgvector(real_vector):
    with real_vector.connect() as connection:
        results = pgvector.selftest(connection)
        connection.rollback()
    failed = [(name, detail) for name, ok, detail in results if not ok]
    assert not failed, failed
    assert len(results) == 7


@needs_pgvector
def test_copy_search_and_the_lab_work_on_a_real_pgvector(real_vector):
    pytest.importorskip("numpy")
    import numpy

    generator = numpy.random.default_rng(3)
    vectors = generator.normal(size=(300, 8)).tolist()
    client, ids = new_qdrant("real", 300, dim=8, vectors=vectors)
    with real_vector.connect() as connection:
        assert pgvector.copy_collection(client, "real", connection, batch=100) == 300
        top = pgvector.search(connection, vectors[7], k=3)
        connection.rollback()
        assert top[0]["point_id"] == ids[7] and top[0]["score"] == pytest.approx(1.0, abs=1e-5)
        backend = pg_lab.PgBackend(connection)
        backend.start()
        questions = backend.pick(20, 3)
        options = [option for option in pg_lab.OPTIONS if option.kind != "qdrant"]
        results = {item["key"]: item for item in pg_lab.run_lab({"exact": backend, "hnsw": backend, "ivfflat": backend}, options, questions, k=3)}
        backend.finish()
        names = pgvector.status(connection)["indexes"]
        connection.rollback()
    assert len(results) == 7 and results["exact"]["found_average"] == 3.0
    assert results["ivfflat_all"]["found_average"] == 3.0 and results["hnsw_200"]["found_average"] >= 2.5
    assert all(results[key]["index_used"] is True for key in ("hnsw_10", "hnsw_40", "hnsw_200", "ivfflat_1", "ivfflat_3", "ivfflat_all"))
    assert pgvector.HNSW_INDEX not in names and pgvector.IVFFLAT_INDEX not in names
