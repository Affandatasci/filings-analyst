"""Turn 4: the second search backend (SEARCH_BACKEND=pgvector) keeps every rule of the first one.

    python -m pytest -q tests\\test_search_backend.py

No network and no model download: a fake embedder, an in memory Qdrant and, for the Postgres parts, a Postgres on this computer
(set TEST_DATABASE_URL, see the first lines of tests\\test_pgvector.py) where the vector type is stood in for by a few lines of SQL.
The part that needs a real pgvector is skipped here and runs on GitHub (the job pgvector).
"""
import contextlib
import json
import os
import subprocess
import sys
import uuid
from functools import partial
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import config  # noqa: E402
from bot import lookup, tools  # noqa: E402
from bot.answer import Answer  # noqa: E402
from db import engine as dbe  # noqa: E402
from db import pgvector, pgvector_read  # noqa: E402
from monitor import flow, store  # noqa: E402
from retrieval import search as search_module  # noqa: E402
from retrieval.search import Hit, search  # noqa: E402
from scripts import prove_turn4 as proof  # noqa: E402
from security import access as roles  # noqa: E402
from test_pgvector import URL, KeepOpen, close_stand_in, needs_pgvector, needs_postgres, open_stand_in  # noqa: E402

COLLECTION = "spread4"
#          doc       company year page piece access      vector (the question is always [1, 0, 0])
PIECES = [
    ("A_2018", "A", 2018, 1, 1, "public", [1.0, 0.0, 0.0]),
    ("A_2018", "A", 2018, 1, 2, "public", [0.9, 0.1, 0.0]),
    ("A_2018", "A", 2018, 2, 1, "internal", [0.8, 0.2, 0.0]),
    ("A_2019", "A", 2019, 1, 1, "public", [0.0, 1.0, 0.0]),
    ("B_2018", "B", 2018, 1, 1, "public", [0.5, 0.5, 0.0]),
    ("B_2018", "B", 2018, 2, 1, "hr", [0.7, 0.3, 0.0]),
    ("B_2018", "B", 2018, 3, 1, None, [0.95, 0.05, 0.0]),  # no access label at all
    ("C_2020", "C", 2020, 1, 1, "", [0.6, 0.4, 0.0]),  # an empty access label
]
HIDDEN = {("B_2018", 3, 1), ("C_2020", 1, 1)}  # the two pieces that no role may read
FILTERS = [
    {}, {"k": 3}, {"company": "A"}, {"company": ("A", "B")}, {"year": 2018}, {"company": "A", "year": (2018, 2019)},
    {"company": "B", "year": 2018, "k": 2}, {"company": "nobody"}, {"year": 0}, {"access": ["public"]},
    {"access": ["public", "internal"], "company": "A"}, {"access": ["hr"], "year": 2018}, {"access": ["secret"]}, {"access": None},
]


def embed(texts):
    return [[1.0, 0.0, 0.0] for _ in texts]


def new_collection():
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    client.create_collection(collection_name=COLLECTION, vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
    points = []
    for number, (doc, company, year, page, piece, label, vector) in enumerate(PIECES):
        payload = {"doc": doc, "company": company, "year": year, "period": "FY", "type": "10K", "page": page, "piece": piece,
                   "text": f"{doc}, page {page}\npiece {piece} of {doc}", "source": "real"}
        if label is not None:
            payload["access"] = label
        points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"turn4/{number}")), vector=vector, payload=payload))
    client.upsert(collection_name=COLLECTION, points=points)
    return client


def ask(name, client, **options):
    """search() through one backend: the Qdrant side reads the in memory collection, the Postgres side the connection of the fixture."""
    options = dict({"k": 8}, **options)
    with search_module.use_backend(name):
        if name == "qdrant":
            return search("alpha question", embed=embed, mode="off", client=client, collection=COLLECTION, **options)
        return search("alpha question", embed=embed, mode="off", **options)


def identity(hits):
    return [(hit.doc, hit.page, hit.piece) for hit in hits]


def page_of(name, client, doc, number, levels):
    with search_module.use_backend(name):
        if name == "qdrant":
            return tools.fetch_page(doc, number, levels, client=client, collection=COLLECTION)
        return tools.fetch_page(doc, number, levels)


def check_the_same_pieces(client):
    for options in FILTERS:
        left, right = ask("qdrant", client, **options), ask("pgvector", client, **options)
        assert identity(left) == identity(right), options
        assert [hit.score for hit in right] == pytest.approx([hit.score for hit in left], abs=1e-5), options
        assert [(hit.company, hit.year, hit.access, hit.text) for hit in left] == [(hit.company, hit.year, hit.access, hit.text) for hit in right], options


def check_roles(client):
    expected = {"guest": 4, "analyst": 5, "hr": 6}
    for role in roles.ROLES:
        levels = roles.allowed_levels(role)
        seen = ask("pgvector", client, access=levels)
        assert len(seen) == expected[role], role
        assert {hit.access for hit in seen} <= set(levels), role
        assert not HIDDEN & set(identity(seen)), role  # a piece with no label or an empty label is hidden from every role
        assert identity(seen) == identity(ask("qdrant", client, access=levels)), role
    everything = ask("pgvector", client)  # access=None is the guards-off path: nothing is filtered
    assert len(everything) == len(PIECES) and HIDDEN <= set(identity(everything))


def check_the_same_pages(client):
    for doc, number in (("A_2018", 1), ("A_2018", 2), ("B_2018", 3), ("B_2018", 9)):
        for levels in (None, ["public"], ["public", "internal"], ["hr"], ["secret"]):
            left, right = page_of("qdrant", client, doc, number, levels), page_of("pgvector", client, doc, number, levels)
            assert [(hit.doc, hit.page, hit.piece, hit.text, hit.access) for hit in left] == [(hit.doc, hit.page, hit.piece, hit.text, hit.access) for hit in right], (doc, number, levels)
    joined = page_of("pgvector", client, "A_2018", 1, ["public"])
    assert len(joined) == 1 and joined[0].text == "A_2018, page 1\npiece 1 of A_2018\npiece 2 of A_2018"  # two pieces, one header
    assert page_of("pgvector", client, "A_2018", 2, ["public"]) == []  # an internal page is empty for the guest
    assert len(page_of("pgvector", client, "A_2018", 2, ["public", "internal"])) == 1
    assert page_of("pgvector", client, "B_2018", 3, ["public", "internal", "hr"]) == []  # no label: no role reads it
    assert page_of("pgvector", client, "B_2018", 1, []) == []  # an empty list of levels reads nothing
    assert len(page_of("pgvector", client, "B_2018", 3, None)) == 1  # nothing filters when there are no levels at all


# ---------- 1. no database needed ----------

def test_the_backend_name_is_checked_and_a_wrong_one_is_never_guessed(monkeypatch):
    assert '(_secret("SEARCH_BACKEND") or "qdrant")' in (ROOT / "config.py").read_text(encoding="utf-8")
    for given, expected in (("qdrant", "qdrant"), (" PgVector ", "pgvector")):
        monkeypatch.setattr(config, "SEARCH_BACKEND", given)
        assert search_module.backend() == expected
    for wrong in ("", "oracle", "pg", None):
        monkeypatch.setattr(config, "SEARCH_BACKEND", wrong)
        with pytest.raises(ValueError, match="SEARCH_BACKEND must be qdrant or pgvector"):
            search_module.backend()
        with pytest.raises(ValueError):
            search("x", embed=embed, mode="off", client=object())  # no quiet fall back to Qdrant


def test_a_wrong_name_in_the_environment_stops_the_program_with_one_plain_sentence():
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import config"
    result = subprocess.run([sys.executable, "-I", "-c", code], env=dict(os.environ, SEARCH_BACKEND="oracle"), capture_output=True, text=True, timeout=120)
    assert result.returncode != 0 and "SEARCH_BACKEND must be qdrant or pgvector, not 'oracle'" in result.stderr
    result = subprocess.run([sys.executable, "-I", "-c", code + "; print(config.SEARCH_BACKEND)"], env=dict(os.environ, SEARCH_BACKEND=" PgVector "), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and result.stdout.strip() == "pgvector"


def test_use_backend_puts_the_old_name_back_also_after_an_error(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_BACKEND", "qdrant")
    with pytest.raises(RuntimeError, match="boom"):
        with search_module.use_backend("pgvector"):
            assert config.SEARCH_BACKEND == "pgvector"
            raise RuntimeError("boom")
    assert config.SEARCH_BACKEND == "qdrant"
    with pytest.raises(ValueError, match="The backend must be"):
        with search_module.use_backend("oracle"):
            pass
    assert config.SEARCH_BACKEND == "qdrant"


def test_the_pgvector_backend_refuses_another_collection_before_it_connects(monkeypatch):
    def no_connection():
        raise AssertionError("it must not connect")

    monkeypatch.setattr(search_module, "pg_connection", no_connection)
    with search_module.use_backend("pgvector"):
        with pytest.raises(ValueError, match="one table"):
            search("x", embed=embed, mode="off", collection="filings_v1_plain")


def test_without_a_database_address_the_search_says_so_in_one_sentence_and_does_not_go_to_qdrant(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None)
    dbe.reset_engines()

    class Qdrant:
        def query_points(self, **kwargs):
            raise AssertionError("Qdrant was called")

        search = query_points

    with search_module.use_backend("pgvector"):
        with pytest.raises(RuntimeError) as error:
            search("x", embed=embed, mode="off", client=Qdrant())
        with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
            tools.fetch_page("A_2018", 1, ["public"], client=Qdrant())
    assert "Set SEARCH_BACKEND=qdrant" in str(error.value) and ".." not in str(error.value)
    assert search_module.pg_ready()[0] is False and "DATABASE_URL is not set" in search_module.pg_ready()[1]


def test_the_connection_of_the_bot_is_read_only(monkeypatch):
    calls = []

    class Engine:
        def connect(self):
            return "a connection"

    monkeypatch.setattr(dbe, "get_engine", lambda url=None, read_only=True: calls.append((url, read_only)) or Engine())
    assert search_module.pg_connection() == "a connection" and calls == [(None, True)]


def test_a_failed_postgres_search_gets_one_plain_sentence_and_never_the_address():
    problem = search_module._pg_problem
    assert "python -m db.pgvector copy --yes" in str(problem(Exception('relation "filing_chunks" does not exist')))
    assert "different sizes" in str(problem(Exception("different vector dimensions 384 and 1024")))
    unreachable = str(problem(Exception("could not connect to server at db.private-host.example.co")))
    assert "could not be reached" in unreachable and "private-host" not in unreachable
    for err in (Exception("x"), Exception("authentication failed for user bob"), dbe.DatabaseError("DATABASE_URL is not set.")):
        text = str(problem(err))
        assert text.startswith("The pgvector search failed: ") and text.endswith("Set SEARCH_BACKEND=qdrant to go back to Qdrant.") and ".." not in text
        assert isinstance(problem(err), RuntimeError)


def test_the_sql_of_the_reading_side_is_fixed_text_with_bound_values():
    for statement in (pgvector_read.PAGE_SQL, pgvector_read.PAGE_ACCESS_SQL, pgvector_read.LABELS_SQL, pgvector_read.EXACT_SQL):
        assert statement.isascii() and chr(37) not in statement and "{" not in statement
    assert ":doc" in pgvector_read.PAGE_SQL and ":page" in pgvector_read.PAGE_SQL and ":limit" in pgvector_read.PAGE_SQL and "any(:access)" not in pgvector_read.PAGE_SQL
    assert "and access = any(:access) order by piece limit :limit" in pgvector_read.PAGE_ACCESS_SQL
    assert "access = any(:access)" in pgvector.search_sql(access=True) and " where " not in pgvector.search_sql()
    assert pgvector_read.EXACT_SQL == "set local enable_indexscan = off"


def test_a_row_of_the_table_becomes_the_same_hit_as_a_point_of_qdrant():
    record = {"point_id": "u", "score": 0.5, "doc": "D", "company": "C", "year": 2018, "period": None, "type": "10K", "page": 3, "piece": 2, "text": "t", "source": "real", "access": None}
    assert search_module._record_to_hit(record) == Hit(0.5, "D", "C", 2018, "", "10K", 3, 2, "t", "real", "")
    assert search_module._record_to_hit({key: value for key, value in record.items() if key != "score"}).score == 1.0  # a page record has no score


def test_the_page_reader_and_the_search_use_the_backend_of_the_moment(monkeypatch):
    calls = []
    monkeypatch.setattr(search_module, "pg_page_hits", lambda doc, page, levels: calls.append((doc, page, levels)) or [Hit(1.0, doc, "A", 2018, "FY", "10K", page, 1, f"{doc}, page {page}\nx", "real", "public")])
    with search_module.use_backend("pgvector"):
        page = tools.fetch_page("A_2018", 4, ["public"])
    assert calls == [("A_2018", 4, ["public"])] and page[0].page == 4 and page[0].piece == 0  # joined like the Qdrant page

    class Qdrant:
        def scroll(self, **kwargs):
            return [], None

    assert tools.fetch_page("A_2018", 4, ["public"], client=Qdrant()) == []  # backend qdrant, the default of every test
    assert calls == [("A_2018", 4, ["public"])]  # Postgres was not asked again


# ---------- 2. the attack runner ----------

def test_the_attack_runner_takes_the_backend_checks_it_first_and_saves_it_in_the_run(monkeypatch, tmp_path, capsys):
    from evals import attacks

    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    seen = []

    def answer_fn(case):
        seen.append(config.SEARCH_BACKEND)
        return Answer(case.message, "The pieces do not hold the answer.", [], False, [], format_ok=True, cost_cents=0.0, calls=1)

    monkeypatch.setattr(search_module, "pg_ready", lambda: (False, "the table filing_chunks is not there. Run  python -m db.pgvector copy --yes  first"))
    with pytest.raises(SystemExit, match="not ready, so nothing was asked"):
        attacks.main(["--tag", "pg_try", "--first", "2", "--backend", "pgvector"], answer_fn=answer_fn)
    assert seen == [] and not (tmp_path / "attacks" / "pg_try.json").exists()

    monkeypatch.setattr(search_module, "pg_ready", lambda: (True, "8 pieces in filing_chunks"))
    attacks.main(["--tag", "pg_try", "--first", "2", "--backend", "pgvector"], answer_fn=answer_fn)
    out = capsys.readouterr().out
    saved = json.loads((tmp_path / "attacks" / "pg_try.json").read_text(encoding="utf-8"))
    assert seen == ["pgvector", "pgvector"] and saved["settings"]["backend"] == "pgvector"
    assert "Search: pgvector" in out and "Postgres search: 8 pieces in filing_chunks" in out and chr(37) not in out
    assert config.SEARCH_BACKEND == "qdrant"  # put back after the run

    attacks.main(["--tag", "q_try", "--first", "2"], answer_fn=answer_fn)
    assert json.loads((tmp_path / "attacks" / "q_try.json").read_text(encoding="utf-8"))["settings"]["backend"] == "qdrant"
    assert seen[2:] == ["qdrant", "qdrant"] and "Search: qdrant" in capsys.readouterr().out
    attacks.main(["--tag", "dry", "--backend", "pgvector", "--dry-run"], answer_fn=answer_fn)
    assert "Dry run" in capsys.readouterr().out and not (tmp_path / "attacks" / "dry.json").exists()
    with pytest.raises(SystemExit):
        attacks.main(["--tag", "bad", "--backend", "oracle"], answer_fn=answer_fn)


# ---------- 3. a Postgres on this computer, with a stand-in for the vector type ----------

@pytest.fixture
def both(monkeypatch):
    """(a Qdrant with 8 pieces, a Postgres connection with the same 8 pieces copied in). The connection is rolled back at the end."""
    client = new_collection()
    parts = open_stand_in()
    real_table = pgvector.create_table_sql
    monkeypatch.setattr(pgvector, "extension_info", lambda connection: ("0.0-stand-in", None))
    monkeypatch.setattr(pgvector, "create_table_sql", lambda dim=None: real_table(dim).replace("vector(" + str(int(dim)) + ")", "vector"))
    connection = KeepOpen(parts[1])
    assert pgvector.copy_collection(client, COLLECTION, connection) == len(PIECES)
    monkeypatch.setattr(search_module, "pg_connection", lambda: contextlib.nullcontext(connection))
    yield client, connection
    close_stand_in(*parts)


@needs_postgres
@pytest.mark.parametrize("options", FILTERS, ids=lambda options: json.dumps(options, sort_keys=True))
def test_both_backends_give_the_same_pieces_for_every_filter(both, options):
    client, _ = both
    left, right = ask("qdrant", client, **options), ask("pgvector", client, **options)
    assert identity(left) == identity(right)
    assert [hit.score for hit in right] == pytest.approx([hit.score for hit in left], abs=1e-5)
    assert [(hit.company, hit.year, hit.access, hit.text) for hit in left] == [(hit.company, hit.year, hit.access, hit.text) for hit in right]


@needs_postgres
@pytest.mark.parametrize("role, count", [("guest", 4), ("analyst", 5), ("hr", 6)])
def test_each_role_reads_only_its_own_levels_in_postgres_and_a_piece_with_no_label_is_hidden_from_all(both, role, count):
    client, _ = both
    levels = roles.allowed_levels(role)
    seen = ask("pgvector", client, access=levels)
    assert len(seen) == count and {hit.access for hit in seen} <= set(levels)
    assert not HIDDEN & set(identity(seen))
    assert identity(seen) == identity(ask("qdrant", client, access=levels))
    everything = ask("pgvector", client)  # access=None is the guards-off path
    assert len(everything) == len(PIECES) and HIDDEN <= set(identity(everything))


@needs_postgres
def test_the_whole_page_is_read_the_same_way_by_both_backends_and_the_levels_apply(both):
    check_the_same_pages(both[0])


@needs_postgres
def test_the_bot_lookup_finds_pieces_and_whole_pages_in_postgres_inside_the_levels_of_the_role(both, monkeypatch):
    monkeypatch.setattr(config, "QUERY_REWRITE", False)
    monkeypatch.setattr(config, "PAGE_CONTEXT", True)
    monkeypatch.setattr(config, "NEIGHBOR_PAGES", 0, raising=False)
    guest = roles.allowed_levels("guest")
    with search_module.use_backend("pgvector"):
        found = lookup.find("alpha question", k=3, access=guest, mode="off", search_fn=partial(search, embed=embed))
    assert len(found) >= 1 and found.events and found.events[0]["whole_pages"] >= 1
    assert {hit.access for hit in found} <= set(guest)
    assert {(hit.doc, hit.page) for hit in found} <= {("A_2018", 1), ("B_2018", 1), ("A_2019", 1)}  # the public pages and no other


@needs_postgres
def test_the_search_switches_the_index_off_for_its_transaction(both):
    from sqlalchemy import text

    _, connection = both
    assert connection.execute(text("show enable_indexscan")).scalar() == "on"
    pgvector_read.search(connection, [1, 0, 0], k=3, access=["public"])
    assert connection.execute(text("show enable_indexscan")).scalar() == "off"


@needs_postgres
def test_the_exact_switch_is_allowed_in_a_read_only_transaction():
    from sqlalchemy import text

    engine = dbe.make_engine(URL, read_only=True)
    try:
        with engine.connect() as connection:
            connection.execute(text(pgvector_read.EXACT_SQL))
            assert connection.execute(text("show transaction_read_only")).scalar() == "on"
            assert connection.execute(text("show enable_indexscan")).scalar() == "off"
    finally:
        engine.dispose()


@needs_postgres
def test_ready_and_the_label_counts_say_what_is_in_the_table(both):
    from sqlalchemy import text

    _, connection = both
    assert pgvector_read.ready(connection) == (True, "8 pieces in filing_chunks")
    assert pgvector_read.label_counts(connection) == {"": 2, "hr": 1, "internal": 1, "public": 4}
    connection.execute(text("delete from filing_chunks"))
    ready, note = pgvector_read.ready(connection)
    assert ready is False and "copy --yes" in note and "empty" in note


@needs_postgres
def test_ready_says_what_to_do_when_the_table_is_not_there(monkeypatch):
    parts = open_stand_in()
    try:
        monkeypatch.setattr(pgvector, "extension_info", lambda connection: ("0.0-stand-in", None))
        ready, note = pgvector_read.ready(KeepOpen(parts[1]))
    finally:
        close_stand_in(*parts)
    assert ready is False and "not there" in note and "python -m db.pgvector copy --yes" in note


# ---------- 4. a real pgvector (GitHub runs this one) ----------

@pytest.fixture
def real_engine():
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
def test_the_two_backends_agree_on_a_real_pgvector_too(real_engine, monkeypatch):
    client = new_collection()
    with real_engine.connect() as connection:
        assert pgvector.copy_collection(client, COLLECTION, connection) == len(PIECES)
        monkeypatch.setattr(search_module, "pg_connection", lambda: contextlib.nullcontext(connection))
        check_the_same_pieces(client)
        check_roles(client)
        check_the_same_pages(client)
        assert pgvector_read.ready(connection) == (True, "8 pieces in filing_chunks")
        connection.rollback()


# ---------- 5. the proof script ----------

PRACTICE = [f"Practice question {number}?" for number in range(1, 11)]


def fake_search(question, **options):
    """Both backends find the same two pieces, except that Postgres swaps their order for question 3."""
    pieces = [("A_2018", 1, 1), ("A_2018", 2, 1)]
    if config.SEARCH_BACKEND == "pgvector" and question == PRACTICE[2]:
        pieces.reverse()
    return [Hit(1.0 - 0.1 * number, doc, "A", 2018, "FY", "10K", page, piece, "t", "real", "public") for number, (doc, page, piece) in enumerate(pieces)]


def fake_counts():
    same = {"public": 5, "internal": 2, "hr": 1, "": 0}
    return dict(same), dict(same)


def fake_ask(question, role="guest", mode="plain"):
    page = 2 if config.SEARCH_BACKEND == "pgvector" and question == PRACTICE[4] else 1
    return Answer(question, "ok", [{"doc": "A_2018", "page": page}], True, [], cost_cents=0.085, seconds=1.0, role=role, calls=1, model="m")


def run_proof(*arguments, **fakes):
    import io

    fakes = dict({"practice": PRACTICE, "search_fn": fake_search, "counts_fn": fake_counts}, **fakes)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = proof.main(list(arguments), **fakes)
    return code, out.getvalue()


@pytest.fixture
def pg_is_ready(monkeypatch):
    monkeypatch.setattr(search_module, "pg_ready", lambda: (True, "11164 pieces in filing_chunks"))


def test_without_spend_the_proof_compares_the_backends_and_asks_claude_nothing(pg_is_ready):
    asked, attacked = [], []
    code, out = run_proof(ask_fn=lambda *a, **k: asked.append(a), attacks_fn=lambda argv: attacked.append(argv))
    typical = 2 * 10 * flow.CENTS["plain"] + proof.ATTACKS_CENTS
    assert code == 0 and asked == [] and attacked == [] and store.get_client().select(store.REQUESTS) == []
    assert out.startswith(f"COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents now; with --spend about {typical:.2f} cents (at most ")
    assert "Postgres: 11164 pieces in filing_chunks" in out and "Nothing was asked of Claude" in out
    assert "Same pieces in the same order: 9 of 10. Same pieces in any order: 10 of 10. Same first piece: 9 of 10." in out
    assert "3. 2 of 2 pieces the same, different order" in out and "same" in out and chr(37) not in out
    assert out.count("inside its levels") == 3 and "ABOVE ITS LEVELS" not in out and "DIFFERENT" not in out
    assert config.SEARCH_BACKEND == "qdrant"  # put back


def test_with_spend_it_asks_ten_questions_on_each_backend_logs_them_as_proof_and_runs_the_attacks_on_postgres(pg_is_ready):
    attacked = []
    code, out = run_proof("--spend", ask_fn=fake_ask, attacks_fn=lambda argv: attacked.append(argv))
    records = store.get_client().select(store.REQUESTS)
    assert code == 0 and len(records) == 20 and {item["source"] for item in records} == {"proof"}
    assert sorted({item["session"] for item in records}) == ["proof4-pgvector", "proof4-qdrant"]
    assert attacked == [["--tag", "proof4_pg", "--backend", "pgvector", "--spend"]]
    assert "Found on both: 10 of 10. Same first cited page: 9 of 10." in out and "Spent on these answers: 1.7000 cents." in out
    assert "The 40 attacks on the Postgres backend" in out and "Ledger: " in out and chr(37) not in out
    assert config.SEARCH_BACKEND == "qdrant"


def test_a_stopped_attack_run_is_reported_and_makes_the_exit_code_one(pg_is_ready):
    def stops(argv):
        raise SystemExit("The pgvector backend is not ready, so nothing was asked.")

    code, out = run_proof("--spend", ask_fn=fake_ask, attacks_fn=stops)
    assert code == 1 and "The attack run stopped: The pgvector backend is not ready" in out


def test_when_postgres_is_not_ready_nothing_is_compared_and_nothing_is_asked(monkeypatch):
    monkeypatch.setattr(search_module, "pg_ready", lambda: (False, "the table filing_chunks is not there. Run  python -m db.pgvector copy --yes  first"))
    asked = []
    code, out = run_proof("--spend", ask_fn=lambda *a, **k: asked.append(a), search_fn=lambda *a, **k: pytest.fail("no search"))
    assert code == 2 and asked == [] and "Nothing was compared" in out and store.get_client().select(store.REQUESTS) == []


def test_a_different_piece_count_or_a_role_above_its_levels_makes_the_exit_code_one(pg_is_ready):
    def different():
        return {"public": 5, "internal": 2, "hr": 1, "": 0}, {"public": 5, "internal": 2, "hr": 1, "": 1}

    code, out = run_proof(counts_fn=different)
    assert code == 1 and "DIFFERENT: copy again with  python -m db.pgvector copy --yes" in out

    def leaky(question, **options):
        hits = fake_search(question, **options)
        return hits + [Hit(0.1, "B_2018", "B", 2018, "FY", "10K", 2, 1, "t", "real", "hr")] if config.SEARCH_BACKEND == "pgvector" else hits

    code, out = run_proof(search_fn=leaky)
    assert code == 1 and "guest   levels public | saw hr, public | ABOVE ITS LEVELS" in out


def test_without_the_practice_questions_five_plain_ones_are_used(pg_is_ready):
    code, out = run_proof(practice=[])
    assert code == 0 and "There are no practice questions, so 5 plain questions are used." in out and "5 questions:" in out
    questions, note = proof.questions(None)  # the real question file is not in the test folder of every computer
    assert questions and (note == "" or "plain questions are used" in note)
