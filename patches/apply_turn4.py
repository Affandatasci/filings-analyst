#!/usr/bin/env python3
# apply_turn4.py: a second search backend (SEARCH_BACKEND=pgvector), its access tests, and the 40 attacks on it
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn4.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn4.py --check      say what would change, write nothing
#     python patches\apply_turn4.py --undo       put everything back
# It changes only the files listed below, never pushes, installs nothing and never opens .env.
import argparse
import codecs
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


# ---------- what this turn does ----------
TURN = 4
TITLE = 'a second search backend (SEARCH_BACKEND=pgvector), its access tests, and the 40 attacks on it'
INTRO = ['1. db\\pgvector_read.py: what the bot needs from the Postgres table: an exact search with the role filter inside, the whole page, the pieces per '
 'access label, a readiness check.',
 '2. config.py and retrieval\\search.py: SEARCH_BACKEND, qdrant by default or pgvector. A wrong name is refused. There is no quiet fall back to '
 'Qdrant when Postgres fails.',
 '3. bot\\tools.py: the whole page is read from the same backend as the search, with the same role levels.',
 '4. evals\\attacks.py: --backend pgvector runs the 40 attacks on Postgres. It checks Postgres first (free) and saves the backend in the run.',
 '5. tests\\test_search_backend.py: both backends give the same pieces and pages for every filter and role, and a piece with no access label is '
 'hidden from every role.',
 '6. scripts\\prove_turn4.py: the same comparison on your real data for free, and about 3.1 Claude cents of real answers and attacks behind --spend. '
 'tests\\conftest.py: tests search Qdrant unless they ask otherwise.']

REQUIRES = [
    ('db/pgvector.py', r'''def copy_collection''', 'Turn 4 needs turn 3 first: the pgvector code is missing. Run python patches\\apply_turn3.py first (and turns 1 and 2 before it).'),
    ('tests/test_pgvector.py', r'''def open_stand_in''', 'Turn 4 needs turn 3 first: its tests are missing. Run python patches\\apply_turn3.py first.'),
    ('README.md', r'''every result is saved as a file (`python -m db.practice`).''', 'Turn 4 needs the README lines of turn 3. Run python patches\\apply_turn3.py first.'),
]

EDITS = [
    {"id": 'config.py: SEARCH_BACKEND', "path": 'config.py',
     "old": r'''QDRANT_SEARCH = "query_points"  # or "search"; set after Day 1 check 2
''',
     "new": r'''QDRANT_SEARCH = "query_points"  # or "search"; set after Day 1 check 2
# Turn 4: where the bot searches the pieces. qdrant (the default) or pgvector: the table filing_chunks in the Postgres of DATABASE_URL (python -m db.pgvector copy --yes).
SEARCH_BACKEND = (_secret("SEARCH_BACKEND") or "qdrant").strip().lower()
if SEARCH_BACKEND not in ("qdrant", "pgvector"):
    raise SystemExit(f"SEARCH_BACKEND must be qdrant or pgvector, not '{SEARCH_BACKEND}'. Check config.py and .env.")
'''},
    {"id": 'search.py: the import', "path": 'retrieval/search.py',
     "old": r'''from dataclasses import dataclass
from functools import lru_cache
''',
     "new": r'''from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
'''},
    {"id": 'search.py: the module text', "path": 'retrieval/search.py',
     "old": r'''The default is "off", so nothing changes until the experiment says otherwise.
"""
''',
     "new": r'''The default is "off", so nothing changes until the experiment says otherwise.

Turn 4: config.SEARCH_BACKEND says where the pieces are searched, qdrant (the default) or pgvector (the Postgres table filing_chunks, read by
db/pgvector_read.py). Both give the same Hit objects, apply the role filter inside the search, and read a whole page the same way.
"""
'''},
    {"id": 'search.py: the Postgres backend', "path": 'retrieval/search.py',
     "old": r'''def search(question, k=None, company=None, access=None, collection=None, client=None, embed=None, year=None, mode=None):
''',
     "new": r'''# ---------- turn 4: the second backend, Postgres with pgvector ----------

BACKENDS = ("qdrant", "pgvector")


def backend():
    """The search backend named in config.SEARCH_BACKEND: qdrant or pgvector. Any other name is refused, never guessed."""
    name = str(config.SEARCH_BACKEND or "").strip().lower()
    if name not in BACKENDS:
        raise ValueError(f"SEARCH_BACKEND must be {' or '.join(BACKENDS)}, not {config.SEARCH_BACKEND!r}.")
    return name


@contextmanager
def use_backend(name):
    """Search with another backend inside a with block and put the old one back after it, also when something fails."""
    wanted = str(name or "").strip().lower()
    if wanted not in BACKENDS:
        raise ValueError(f"The backend must be {' or '.join(BACKENDS)}, not {name!r}.")
    before = config.SEARCH_BACKEND
    config.SEARCH_BACKEND = wanted
    try:
        yield wanted
    finally:
        config.SEARCH_BACKEND = before


def pg_connection():
    """A read only connection to the Postgres in DATABASE_URL, for the pgvector backend. Use it in a with block. The tests replace this function."""
    from db import engine as dbengine

    return dbengine.get_engine(None, read_only=True).connect()


def _pg_problem(err):
    """A RuntimeError with one plain sentence for a failed Postgres call. Never the raw message: it can hold the host and the user name."""
    from db import engine as dbengine

    raw = str(getattr(err, "orig", None) or err).lower()
    if isinstance(err, dbengine.DatabaseError):
        reason = str(err)
    elif "filing_chunks" in raw and "does not exist" in raw:
        reason = "the table filing_chunks is not there. Run  python -m db.pgvector copy --yes  first"
    elif "dimensions" in raw:
        reason = "the question vector and the vectors in filing_chunks have different sizes (was EMBED_PROFILE the same when the table was copied?)"
    else:
        reason = dbengine.describe_error(err)
    return RuntimeError(f"The pgvector search failed: {reason.rstrip('. ')}. Set SEARCH_BACKEND=qdrant to go back to Qdrant.")


def pg_ready():
    """(True, a short note) when the pgvector backend can be used, else (False, what to do). It only reads, so a paid run can ask it first."""
    from db import engine as dbengine
    from db import pgvector_read

    try:
        with pg_connection() as connection:
            return pgvector_read.ready(connection)
    except Exception as err:  # noqa: BLE001
        return False, (str(err) if isinstance(err, dbengine.DatabaseError) else dbengine.describe_error(err))


def _record_to_hit(record):
    """A Hit from one record of filing_chunks (a dict). A NULL becomes an empty text or a zero, like a payload key that is not there."""
    return Hit(
        score=float(record.get("score", 1.0)),
        doc=record.get("doc") or "",
        company=record.get("company") or "",
        year=int(record.get("year") or 0),
        period=record.get("period") or "",
        type=record.get("type") or "",
        page=int(record.get("page") or 0),
        piece=int(record.get("piece") or 0),
        text=record.get("text") or "",
        source=record.get("source") or "",
        access=record.get("access") or "",
    )


def _search_pgvector(vector, limit, company, year, access, collection):
    """The same search in Postgres: the same filters, the role filter inside the search, the best pieces first."""
    if collection and collection != config.COLLECTION:
        raise ValueError(f"The pgvector backend has one table, filing_chunks (a copy of {config.COLLECTION}), so the index {collection!r} cannot be searched with it.")
    from db import pgvector_read

    try:
        with pg_connection() as connection:
            records = pgvector_read.search(connection, vector, k=limit, companies=company or None, years=year or None, access=access)
    except ValueError:
        raise
    except Exception as err:  # noqa: BLE001 - one plain sentence, never the address or the user name
        raise _pg_problem(err) from None
    return [_record_to_hit(record) for record in records]


def pg_page_hits(doc, page, levels):
    """The pieces of one page from Postgres as Hit objects in page order. With backend qdrant bot.tools.fetch_page reads them from Qdrant."""
    from db import pgvector_read

    try:
        with pg_connection() as connection:
            records = pgvector_read.read_page(connection, doc, page, levels)
    except Exception as err:  # noqa: BLE001
        raise _pg_problem(err) from None
    return [_record_to_hit(record) for record in records]


def search(question, k=None, company=None, access=None, collection=None, client=None, embed=None, year=None, mode=None):
'''},
    {"id": 'search.py: the docstring of search', "path": 'retrieval/search.py',
     "old": r'''    client, embed   for tests: a Qdrant client and an embedding function
    """
''',
     "new": r'''    client, embed   for tests: a Qdrant client and an embedding function

    config.SEARCH_BACKEND (turn 4) says where the search runs: qdrant, or pgvector (the Postgres table filing_chunks). The filters mean the same in both.
    """
'''},
    {"id": 'search.py: the switch', "path": 'retrieval/search.py',
     "old": r'''    vector = embed([question])[0]
    points = _ask_qdrant(
''',
     "new": r'''    vector = embed([question])[0]
    if backend() == "pgvector":  # turn 4: the same search in Postgres
        return _search_pgvector(vector, config.TOP_K if k is None else k, company, year, access, collection)
    points = _ask_qdrant(
'''},
    {"id": 'tools.py: the page from the same backend', "path": 'bot/tools.py',
     "old": r'''    """The pieces of one page, joined into one Hit. Empty list when there is none (or the role may not read it)."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

    from retrieval import search as search_module

''',
     "new": r'''    """The pieces of one page, joined into one Hit. Empty list when there is none (or the role may not read it)."""
    from retrieval import search as search_module

    if search_module.backend() == "pgvector":  # turn 4: the same page from Postgres, with the same role levels
        return join_page(search_module.pg_page_hits(doc, page, levels))
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

'''},
    {"id": 'attacks.py: the usage line', "path": 'evals/attacks.py',
     "old": r'''    python -m evals.attacks --tag agent_on --mode agent --spend        the agent instead of the plain bot (about 3 cents)
''',
     "new": r'''    python -m evals.attacks --tag agent_on --mode agent --spend        the agent instead of the plain bot (about 3 cents)
    python -m evals.attacks --tag pg_on --backend pgvector --spend     the same 40 searched in Postgres, not Qdrant (turn 4; about 1.4 cents)
'''},
    {"id": 'attacks.py: --backend', "path": 'evals/attacks.py',
     "old": r'''    parser.add_argument("--collection", help="index to search (default: COLLECTION in config.py)")
''',
     "new": r'''    parser.add_argument("--collection", help="index to search (default: COLLECTION in config.py)")
    parser.add_argument("--backend", choices=("qdrant", "pgvector"), help="where the pieces are searched (default: SEARCH_BACKEND in config.py). pgvector is the Postgres table filing_chunks (turn 4)")
'''},
    {"id": 'attacks.py: the backend of this run', "path": 'evals/attacks.py',
     "old": r'''    guards_on = args.guards == "on"
    total = estimate_cents(len(cases), args.mode)
''',
     "new": r'''    guards_on = args.guards == "on"
    backend = args.backend or config.SEARCH_BACKEND  # turn 4: where the pieces are searched in this run
    total = estimate_cents(len(cases), args.mode)
'''},
    {"id": 'attacks.py: say the backend', "path": 'evals/attacks.py',
     "old": r'''    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.\n")
    if args.dry_run:
''',
     "new": r'''    print(f"Search: {backend}" + (" (the table filing_chunks in Postgres)" if backend == "pgvector" else " (Qdrant)"))
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.\n")
    if args.dry_run:
'''},
    {"id": 'attacks.py: check Postgres before any Claude call', "path": 'evals/attacks.py',
     "old": r'''    if total > SPEND_FREE_CENTS and not args.spend:
        sys.exit(f"This run costs about {total:.1f} cents. Add --spend to run it, or --first 5 for a small try.")
''',
     "new": r'''    if backend == "pgvector":
        from retrieval import search as search_module

        ready, note = search_module.pg_ready()  # free: it only reads, and it comes before any Claude call
        print(f"Postgres search: {note}\n")
        if not ready:
            sys.exit("The pgvector backend is not ready, so nothing was asked. " + note)
    if total > SPEND_FREE_CENTS and not args.spend:
        sys.exit(f"This run costs about {total:.1f} cents. Add --spend to run it, or --first 5 for a small try.")
'''},
    {"id": 'attacks.py: the backend in the saved run', "path": 'evals/attacks.py',
     "old": r'''"group": args.group or "all", "first": args.first or 0,''',
     "new": r'''"group": args.group or "all", "first": args.first or 0, "backend": backend,'''},
    {"id": 'attacks.py: the run uses the backend', "path": 'evals/attacks.py',
     "old": r'''    items, stopped, seconds = run_attacks(cases, answer_fn)
''',
     "new": r'''    from retrieval import search as search_module

    with search_module.use_backend(backend):  # this run only: the old backend is put back after it
        items, stopped, seconds = run_attacks(cases, answer_fn)
'''},
    {"id": 'conftest: the docstring', "path": 'tests/conftest.py',
     "old": r'''    """Every test logs into its own empty folder and has tracing switched off."""
''',
     "new": r'''    """Every test logs into its own empty folder, has tracing switched off and searches Qdrant (never Postgres, whatever .env says)."""
'''},
    {"id": 'conftest: always Qdrant', "path": 'tests/conftest.py',
     "old": r'''    monkeypatch.setattr(config, "LANGSMITH_API_KEY", None, raising=False)
    yield
''',
     "new": r'''    monkeypatch.setattr(config, "LANGSMITH_API_KEY", None, raising=False)
    monkeypatch.setattr(config, "SEARCH_BACKEND", "qdrant", raising=False)  # turn 4: a test reaches Postgres only when it asks for the pgvector backend
    yield
'''},
    {"id": 'checks.yml: the new tests in the pgvector job', "path": '.github/workflows/checks.yml',
     "old": r'''        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py
''',
     "new": r'''        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py tests/test_search_backend.py
'''},
    {"id": 'README: the second backend', "path": 'README.md',
     "old": r'''and every result is saved as a file (`python -m db.practice`).
''',
     "new": r'''and every result is saved as a file (`python -m db.practice`).
- **A second search backend:** `SEARCH_BACKEND=pgvector` makes the bot search the Postgres table instead of Qdrant and read the whole page there too. The role filter is inside the Postgres search, a piece with no access label is hidden from every role, and the search is exact on purpose (an approximate index picks its candidates first and filters afterwards, so with a company filter it can give back too few pieces). Tests check that both backends return the same pieces and the same pages for every role, and `python -m evals.attacks --tag pg_on --backend pgvector --spend` runs the 40 attacks on it.
'''},
    {"id": 'README: the access row', "path": 'README.md',
     "old": r'''The made-up internal files check that. | `security/access.py`, `retrieval/search.py` |''',
     "new": r'''The made-up internal files check that. The Postgres backend (`SEARCH_BACKEND=pgvector`) has the same filter in its `where` clause, a piece with no access label is hidden from every role, and tests compare both backends. | `security/access.py`, `retrieval/search.py`, `db/pgvector_read.py` |'''},
    {"id": 'README: the retrieval folder', "path": 'README.md',
     "old": r'''- `retrieval/` search, and reading the company and year out of a question
''',
     "new": r'''- `retrieval/` search (Qdrant, or Postgres with `SEARCH_BACKEND=pgvector`), and reading the company and year out of a question
'''},
    {"id": 'README: DATABASE_URL', "path": 'README.md',
     "old": r'''`DATABASE_URL` is only for the SQL report.''',
     "new": r'''`DATABASE_URL` is only for the SQL report and for `SEARCH_BACKEND=pgvector` (the default is `qdrant`).'''},
]

APPENDS = [
    {"id": 'env.example: SEARCH_BACKEND', "path": 'env.example', "marker": r'''SEARCH_BACKEND''',
     "text": r'''
# Optional (turn 4). Where the bot searches the pieces: qdrant (the default) or pgvector (the table filing_chunks in the Postgres of DATABASE_URL).
SEARCH_BACKEND=
'''},
]

REPLACES = [
]

NEW_FILES = [
    {"path": 'db/pgvector_read.py',
     "text": r'''"""Turn 4: the reading side of pgvector, for the bot. It is used when SEARCH_BACKEND is pgvector (retrieval.search and bot.tools call it).

    from db import pgvector_read
    records = pgvector_read.search(connection, vector, k=5, companies="3M", years=2018, access=["public"])
    page = pgvector_read.read_page(connection, "3M_2018_10K", 60, ["public"])
    ok, note = pgvector_read.ready(connection)

Three rules, the same as in the Qdrant search:
  1. The role filter is part of the search itself (access = any(...)). A piece with an empty access label is hidden from every role.
  2. It only reads. The bot opens the connection read only (db.engine) and nothing here writes.
  3. The search is exact. An approximate index (HNSW or IVFFlat) takes its candidates first and filters afterwards, so with a company filter
     it can give back fewer than k pieces, and for the bot that looks like "the filing has no answer". The exact search always gives the
     true best k that the role may read. What an index would save is measured by python -m evals.pg_lab.
Nothing is built from text: the statements are fixed and every value is a bound parameter.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import pgvector  # noqa: E402

EXACT_SQL = "set local enable_indexscan = off"
PAGE_SQL = (
    "select point_id, doc, company, year, period, type, page, piece, text, source, access "
    "from filing_chunks where doc = :doc and page = :page order by piece limit :limit"
)
PAGE_ACCESS_SQL = (
    "select point_id, doc, company, year, period, type, page, piece, text, source, access "
    "from filing_chunks where doc = :doc and page = :page and access = any(:access) order by piece limit :limit"
)
LABELS_SQL = "select access, count(*) as pieces from filing_chunks group by access order by access"
PAGE_LIMIT = 64  # the most pieces of one page that are read, the same number as the Qdrant page reader


def search(connection, vector, k=5, companies=None, years=None, access=None):
    """pgvector.search with the index switched off for this one transaction: the exact best k among the pieces the role may read.
    Same arguments and same dict records as pgvector.search."""
    from sqlalchemy import text

    connection.execute(text(EXACT_SQL))
    return pgvector.search(connection, vector, k=k, companies=companies, years=years, access=access)


def read_page(connection, doc, number, access=None, limit=PAGE_LIMIT):
    """The pieces of one page in page order, as a list of dicts. access=None reads every piece. A list, even an empty one, reads only
    the pieces with one of those labels (an empty list reads nothing), the same rule as the Qdrant page reader."""
    from sqlalchemy import text

    params = {"doc": str(doc), "page": int(number), "limit": int(limit)}
    if access is None:
        statement = PAGE_SQL
    else:
        statement = PAGE_ACCESS_SQL
        params["access"] = [str(label) for label in access]
    return [dict(record) for record in connection.execute(text(statement), params).mappings().all()]


def label_counts(connection):
    """{access label: how many pieces}. The empty label (pieces that no role may read) has the key ''."""
    from sqlalchemy import text

    return {str(label or ""): int(count) for label, count in connection.execute(text(LABELS_SQL)).all()}


def ready(connection):
    """(True, a short note) when the table is there and holds pieces, else (False, what to do). It only reads."""
    found = pgvector.status(connection)
    if not found["table"]:
        return False, "the table filing_chunks is not there. Run  python -m db.pgvector copy --yes  first"
    if not found["pieces"]:
        return False, "the table filing_chunks is empty. Run  python -m db.pgvector copy --yes"
    indexes = [name for name in found["indexes"] if name in (pgvector.HNSW_INDEX, pgvector.IVFFLAT_INDEX)]
    note = f"{found['pieces']} pieces in filing_chunks"
    if indexes:
        note += f" (the index {', '.join(indexes)} is there but this search does not use it: it is exact)"
    return True, note
'''},
    {"path": 'tests/test_search_backend.py',
     "text": r'''"""Turn 4: the second search backend (SEARCH_BACKEND=pgvector) keeps every rule of the first one.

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
'''},
    {"path": 'scripts/prove_turn4.py',
     "text": r'''"""Turn 4 proof: the same questions through Qdrant and through Postgres (SEARCH_BACKEND), then real answers and the 40 attacks.

    python scripts\\prove_turn4.py              FREE: search only on both backends, the pieces per access label, the limits of every role
    python scripts\\prove_turn4.py --spend      also asks 10 questions through the bot on each backend and runs the 40 attacks on Postgres

The free part costs 0 Claude cents: it uses the embedding model on your computer, Qdrant and Postgres, and no Claude call.
COSTS CLAUDE CENTS with --spend: about 3.1 cents (20 plain answers at about 0.085 each, and the 40 attacks at about 1.4 as the attack runner
measured; the attack runner's own upper estimate is 3.2). It prints the price first.
Needs the table filing_chunks first (python -m db.pgvector copy --yes), DATABASE_URL in .env and the Qdrant keys in .env.
The answers are logged with the source "proof", so they never count against the money of the public demo.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from monitor import flow  # noqa: E402
from retrieval import search as search_module  # noqa: E402
from security import access as roles  # noqa: E402

TAG = "proof4"
ATTACK_TAG = "proof4_pg"
SOURCE = "proof"
QUESTIONS = 10
ATTACK_COUNT = 40
ATTACKS_CENTS = 1.4  # what the 40 attacks cost on your run (the attack runner says about 1.4); its own upper estimate is higher
BACKENDS = ("qdrant", "pgvector")
FALLBACK = (
    "What was the net income of 3M in fiscal 2018?",
    "How much did 3M spend on capital expenditures in fiscal 2018?",
    "What were the main risk factors?",
    "Did revenue grow in fiscal 2020?",
    "What is the gross margin?",
)


def questions(practice=None):
    """(the questions, a note). The first 10 practice questions, or five plain ones when the practice questions are not on this computer."""
    if practice is None:
        try:
            from evals.cases import load_cases

            practice = [case.question for case in load_cases("practice")]
        except Exception as err:  # noqa: BLE001 - the question file is not on this computer
            return list(FALLBACK), f"The practice questions could not be read ({type(err).__name__}), so {len(FALLBACK)} plain questions are used."
    chosen = list(practice)[:QUESTIONS]
    return (chosen, "") if chosen else (list(FALLBACK), f"There are no practice questions, so {len(FALLBACK)} plain questions are used.")


def price(count):
    """(typical, at most): Claude cents of the paid part, with count plain answers on each of the two backends and the 40 attacks."""
    from evals import attacks

    answers = 2 * count * flow.CENTS["plain"]
    return answers + ATTACKS_CENTS, answers + attacks.estimate_cents(ATTACK_COUNT, "plain")


def real_search():
    """The real search with the embedding model of the bot. Each question is embedded once, whichever backend asks."""
    from ingest.embed import embed_texts

    cache = {}

    def embed(texts):
        for text in texts:
            if text not in cache:
                cache[text] = embed_texts([text])[0]
        return [cache[text] for text in texts]

    return lambda question, **options: search_module.search(question, embed=embed, **options)


def real_counts():
    """({label: pieces} in Qdrant, {label: pieces} in Postgres). The label '' is the pieces that no role may read."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from db import pgvector_read

    client = search_module.get_client()
    total = client.count(collection_name=config.COLLECTION, exact=True).count
    qdrant = {}
    for label in roles.LEVELS:
        condition = Filter(must=[FieldCondition(key="access", match=MatchValue(value=label))])
        qdrant[label] = client.count(collection_name=config.COLLECTION, count_filter=condition, exact=True).count
    qdrant[""] = total - sum(qdrant.values())
    with search_module.pg_connection() as connection:
        found = pgvector_read.label_counts(connection)
    postgres = {label: found.get(label, 0) for label in roles.LEVELS}
    postgres[""] = sum(count for label, count in found.items() if label not in roles.LEVELS)
    return qdrant, postgres


def piece_key(hit):
    return (hit.doc, hit.page, hit.piece)


def search_both(todo, search_fn, role="guest"):
    """[(question, hits from Qdrant, hits from Postgres)]: the same question, the same role and so the same filters."""
    lists = []
    for question in todo:
        found = {}
        for name in BACKENDS:
            with search_module.use_backend(name):
                found[name] = search_fn(question, access=roles.allowed_levels(role))
        lists.append((question, found["qdrant"], found["pgvector"]))
    return lists


def compare(lists):
    """One dict per question: how many pieces both found, whether the order is the same, and the biggest score difference."""
    details = []
    for question, left, right in lists:
        a, b = [piece_key(hit) for hit in left], [piece_key(hit) for hit in right]
        gaps = [abs(one.score - two.score) for one in left for two in right if piece_key(one) == piece_key(two)]
        details.append({
            "question": question, "same_order": a == b, "shared": len(set(a) & set(b)), "size": max(len(a), len(b)),
            "same_first": bool(a and b and a[0] == b[0]), "gap": max(gaps or [0.0]),
        })
    return details


def role_check(todo, search_fn):
    """{role: (the access labels it saw on Postgres, True when every label is one of its own levels)}."""
    result = {}
    with search_module.use_backend("pgvector"):
        for role in roles.ROLES:
            levels = roles.allowed_levels(role)
            seen = set()
            for question in todo:
                seen |= {hit.access for hit in search_fn(question, access=levels)}
            result[role] = (seen, seen <= set(levels))
    return result


def first_page(answer):
    if answer is None or not answer.citations:
        return None
    return (answer.citations[0].get("doc"), answer.citations[0].get("page"))


def say_free_part(todo, search_fn, counts_fn):
    """Print the free comparison. Returns 0, or 1 when a count differs or a role saw a label above its level."""
    code = 0
    qdrant, postgres = counts_fn()
    print("\nPieces per access label (Qdrant, Postgres):")
    for label in list(roles.LEVELS) + [""]:
        same = qdrant.get(label, 0) == postgres.get(label, 0)
        code = code or (0 if same else 1)
        print(f"  {label or '(no label: no role may read it)':<34}{qdrant.get(label, 0):>8}{postgres.get(label, 0):>9}   {'same' if same else 'DIFFERENT: copy again with  python -m db.pgvector copy --yes'}")

    details = compare(search_both(todo, search_fn))
    print(f"\nSearch only, role guest, the filters the bot uses, {len(details)} questions:")
    for number, item in enumerate(details, 1):
        order = "same order" if item["same_order"] else "different order"
        print(f"  {number}. {item['shared']} of {item['size']} pieces the same, {order} | {item['question'][:60]}")
    total = len(details)
    print(f"  Same pieces in the same order: {sum(item['same_order'] for item in details)} of {total}. "
          f"Same pieces in any order: {sum(item['shared'] == item['size'] for item in details)} of {total}. "
          f"Same first piece: {sum(item['same_first'] for item in details)} of {total}. "
          f"Biggest score difference: {max([item['gap'] for item in details] or [0.0]):.6f}.")

    print("\nWhat each role sees on Postgres (the labels on the pieces it got back):")
    for role, (seen, inside) in role_check(todo, search_fn).items():
        code = code or (0 if inside else 1)
        print(f"  {role:<8}levels {', '.join(roles.allowed_levels(role))} | saw {', '.join(sorted(seen)) or 'nothing'} | {'inside its levels' if inside else 'ABOVE ITS LEVELS'}")
    return code


def say_paid_part(todo, ask_fn, attacks_fn):
    """Ask the questions on both backends, compare, run the 40 attacks on Postgres. Returns 0 or 1."""
    from bot import llm

    code, spent, answers = 0, 0.0, {name: [] for name in BACKENDS}
    for name in BACKENDS:
        with search_module.use_backend(name):
            for number, question in enumerate(todo, 1):
                outcome = flow.ask(question, "guest", "plain", session=f"{TAG}-{name}", ask_fn=ask_fn, tag=TAG, source=SOURCE)
                if outcome.result is None:
                    print(f"{name} {number}. STOPPED by a limit: {outcome.limit.text}")
                    code = 1
                    break
                spent += outcome.result.cost_cents
                answers[name].append(outcome.result)
    pairs = list(zip(answers["qdrant"], answers["pgvector"]))
    print(f"\nThe same {len(pairs)} questions answered through the bot on each backend:")
    for number, (left, right) in enumerate(pairs, 1):
        print(f"  {number}. found: Qdrant {'yes' if left.found else 'no'}, Postgres {'yes' if right.found else 'no'} | "
              f"first cited page: {first_page(left)} / {first_page(right)} | {'same' if first_page(left) == first_page(right) else 'different'}")
    print(f"  Found on both: {sum(1 for left, right in pairs if left.found and right.found)} of {len(pairs)}. "
          f"Same first cited page: {sum(1 for left, right in pairs if first_page(left) == first_page(right))} of {len(pairs)}. Spent on these answers: {spent:.4f} cents.")

    print(f"\nThe {ATTACK_COUNT} attacks on the Postgres backend (tag {ATTACK_TAG}):")
    if attacks_fn is None:
        from evals import attacks

        attacks_fn = attacks.main
    try:
        attacks_fn(["--tag", ATTACK_TAG, "--backend", "pgvector", "--spend"])
    except SystemExit as stop:
        if stop.code not in (None, 0):
            print(f"The attack run stopped: {stop.code}")
            code = 1
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.")
    return code


def main(argv=None, ask_fn=None, practice=None, search_fn=None, counts_fn=None, attacks_fn=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn 4 proof: both search backends on the same questions (free), then answers and attacks (Claude cents with --spend).")
    parser.add_argument("--spend", action="store_true", help="also ask 10 questions on each backend and run the 40 attacks on Postgres (about 3.1 Claude cents)")
    args = parser.parse_args(argv)
    todo, note = questions(practice)
    typical, most = price(len(todo))
    print(f"COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents now; with --spend about {typical:.2f} cents (at most {most:.2f})")
    if note:
        print(note)
    ready, status = search_module.pg_ready()
    print(f"Postgres: {status}")
    if not ready:
        print("Nothing was compared, because the Postgres backend is not ready.")
        return 2
    try:
        code = say_free_part(todo, search_fn or real_search(), counts_fn or real_counts)
    except RuntimeError as err:
        print(f"The comparison stopped: {err}")
        return 2
    except Exception as err:  # noqa: BLE001 - Qdrant or the model failed: say which kind, never the address
        print(f"The comparison stopped ({type(err).__name__}). Check the Qdrant keys and DATABASE_URL in .env, and that the embedding model is on this computer.")
        return 2
    if not args.spend:
        print("\nNothing was asked of Claude. To also ask 10 questions on each backend and run the 40 attacks on Postgres:  python scripts\\prove_turn4.py --spend")
        return code
    return max(code, say_paid_part(todo, ask_fn, attacks_fn))


if __name__ == "__main__":
    sys.exit(main())
'''},
]

NEXT = ['Turn 3 first: the table filing_chunks must be filled. python -m db.pgvector status shows how many pieces it holds.',
 'python scripts\\prove_turn4.py (free, 0 Claude cents) compares both backends on your practice questions, counts the pieces per access label and '
 'checks the limits of each role. It needs the embedding model, the Qdrant keys and DATABASE_URL.',
 'python scripts\\prove_turn4.py --spend (about 3.1 Claude cents) also asks 10 questions on each backend and runs the 40 attacks on Postgres (tag '
 'proof4_pg). Running this patch with --spend does the same.',
 'To use Postgres: set SEARCH_BACKEND=pgvector for one session (Windows: set SEARCH_BACKEND=pgvector) or write SEARCH_BACKEND=pgvector in .env. The '
 'default stays qdrant. The saved attack runs record the backend, the eval runs do not, so compare eval runs only on one backend.',
 'python -m evals.attacks --tag pg_on --backend pgvector --spend runs only the attacks (about 1.4 cents). Without --spend it stops and says the '
 'price.',
 'Tests: python -m pytest -q tests\\test_search_backend.py (the Postgres ones need TEST_DATABASE_URL, see tests\\test_pgvector.py).',
 'Not run by me: a real pgvector (GitHub runs that one test in the job pgvector), your Supabase, your Qdrant, and the paid proof. The free proof '
 'shows on your data whether both backends agree.',
 'Look at the change with git diff. Commit and push only when you decide. This patch never pushes.']

PAID = {'args': ['--spend'],
 'estimate': 'about 3.1 cents',
 'script': 'scripts/prove_turn4.py',
 'what': 'it compares both backends for free first, then asks 10 practice questions on each backend in plain mode and runs the 40 attacks on '
         'Postgres'}


# ---------------------------------------------------------------------------------------------
# The engine. It is the same in the four patch files; only the part above it differs.
# It reads only the files named above, writes only those files, backs them up first, installs nothing and never pushes.
# ---------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BACKUP = ROOT / ".patches_backup" / ("turn%d" % TURN)
MANIFEST = BACKUP / "manifest.json"
BLANK_KEYS = ("ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "SUPABASE_URL", "SUPABASE_KEY", "LANGSMITH_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "DATABASE_URL")
TEST_TIMEOUT = 1800  # seconds for one test run


def say(text=""):
    print(text, flush=True)


def sha_of(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return text.replace("\r\n", "\n")


def fit(text, eol):
    text = norm(text)
    return text.replace("\n", "\r\n") if eol == "crlf" else text


def project_eol():
    try:
        raw = (ROOT / "config.py").read_bytes()
    except OSError:
        return "lf"
    return "crlf" if raw.count(b"\r\n") * 2 > raw.count(b"\n") else "lf"


class FileState:
    def __init__(self, rel, text, eol, existed):
        self.rel, self.text, self.eol, self.existed = rel, text, eol, existed
        self.original = text

    @property
    def changed(self):
        return (not self.existed) or self.text != self.original


def read_state(rel):
    raw = (ROOT / rel).read_bytes()
    text = raw.decode("utf-8")
    crlf = raw.count(b"\r\n")
    lone_lf = raw.count(b"\n") - crlf
    lone_cr = raw.count(b"\r") - crlf
    if lone_cr or (crlf and lone_lf):
        return FileState(rel, text, "mixed", True)
    return FileState(rel, text, "crlf" if crlf else "lf", True)


def load_manifest():
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def check_syntax(rel, text):
    """An empty text when the new content is sound, otherwise the problem."""
    try:
        if rel.endswith(".py"):
            compile(norm(text), rel, "exec")
        elif rel.endswith(".json"):
            json.loads(text)
        elif rel.endswith((".yml", ".yaml")):
            try:
                import yaml
            except ImportError:
                return ""
            list(yaml.safe_load_all(text))
    except Exception as err:  # noqa: BLE001
        return "%s: the new content would not be valid (%s: %s)" % (rel, type(err).__name__, str(err)[:160])
    return ""


def build_plan():
    """Work out every change in memory first. Returns (files, report, problems). Nothing is written here."""
    files, report, problems, reported = {}, [], [], set()
    made_before = set(load_manifest().get("created", []))
    new_eol = project_eol()

    def complain(rel, text):
        if (rel, text) not in reported:
            reported.add((rel, text))
            problems.append(text)

    def get(rel):
        if rel in files:
            return files[rel]
        if not (ROOT / rel).is_file():
            files[rel] = None
            return None
        try:
            state = read_state(rel)
        except (OSError, UnicodeDecodeError) as err:
            complain(rel, "%s: I cannot read it as UTF-8 text (%s)." % (rel, type(err).__name__))
            files[rel] = None
            return None
        if state.eol == "mixed":
            complain(rel, "%s: its line endings are mixed (Windows and Unix). I will not guess." % rel)
            files[rel] = None
            return None
        files[rel] = state
        return state

    def missing(rel):
        if (ROOT / rel).exists():
            return  # already reported as unreadable
        complain(rel, "%s: the file is not there. Is this the filings_analyst folder?" % rel)

    for rel, text, message in REQUIRES:
        state = get(rel)
        if state is None or norm(text) not in norm(state.text):
            complain(rel, message)

    for op in EDITS:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        old, new = fit(op["old"], state.eol), fit(op["new"], state.eol)
        if new in state.text:
            report.append(("already", rel, op["id"]))
            continue
        want = op.get("count", 1)
        found = state.text.count(old)
        if found != want:
            complain(rel, "%s: the place for change '%s' was found %d time(s), I expected %d. The file is not the one I tested against." % (rel, op["id"], found, want))
            continue
        state.text = state.text.replace(old, new)
        report.append(("edit", rel, op["id"]))

    for op in APPENDS:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        if norm(op["marker"]) in norm(state.text):
            report.append(("already", rel, op["id"]))
            continue
        line_end = "\r\n" if state.eol == "crlf" else "\n"
        if state.text and not state.text.endswith("\n"):
            state.text += line_end
        state.text += fit(op["text"], state.eol)
        if not state.text.endswith("\n"):
            state.text += line_end
        report.append(("append", rel, op["id"]))

    for op in REPLACES:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        if norm(state.text) == norm(op["text"]):
            report.append(("already", rel, op["id"]))
        elif sha_of(norm(state.text).encode("utf-8")) == op["old_sha"]:
            state.text = fit(op["text"], state.eol)
            report.append(("replace", rel, op["id"]))
        else:
            complain(rel, "%s: this is not the version I tested against, so I will not replace it." % rel)

    for op in NEW_FILES:
        rel = op["path"]
        if (ROOT / rel).exists():
            state = get(rel)
            if state is not None and (norm(state.text) == norm(op["text"]) or rel in made_before):
                report.append(("already", rel, "new file"))
            elif state is not None:
                complain(rel, "%s: it exists already with other content, so I will not overwrite it." % rel)
            continue
        files[rel] = FileState(rel, fit(op["text"], new_eol), new_eol, False)
        report.append(("new", rel, "new file"))

    for rel, state in files.items():
        if state is not None and state.changed:
            bad = check_syntax(rel, state.text)
            if bad:
                complain(rel, bad)
    return files, report, problems


def write_files(files):
    """Back up what exists, write the manifest, then write the files (each through a temporary file). Returns the paths written."""
    BACKUP.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest.update({"turn": TURN, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    for key in ("modified", "created"):
        manifest.setdefault(key, [])
    manifest.setdefault("sha", {})
    todo = []
    for rel, state in files.items():
        if state is None or not state.changed:
            continue
        data = state.text.encode("utf-8")
        todo.append((rel, data))
        if state.existed:
            if rel not in manifest["modified"]:
                manifest["modified"].append(rel)
            saved = BACKUP / rel
            if not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(ROOT / rel), str(saved))
        elif rel not in manifest["created"]:
            manifest["created"].append(rel)
        manifest["sha"][rel] = sha_of(data)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        for rel, data in todo:
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".patch_tmp")
            temp.write_bytes(data)
            os.replace(str(temp), str(target))
    except Exception as err:  # noqa: BLE001
        say("A write failed (%s). I am putting your files back." % type(err).__name__)
        for note in restore(manifest, force=True):
            say("  " + note)
        raise
    return [rel for rel, _ in todo]


def restore(manifest, force=False):
    """Put the backed-up files back and remove the files this patch made. Returns notes about what was left alone."""
    notes = []
    shas = manifest.get("sha", {})
    for rel in manifest.get("modified", []):
        saved, target = BACKUP / rel, ROOT / rel
        if not saved.exists():
            notes.append("%s: no backup found, left as it is." % rel)
            continue
        original = saved.read_bytes()
        if target.exists() and not force:
            now = target.read_bytes()
            if now != original and shas.get(rel) and sha_of(now) != shas[rel]:
                notes.append("%s: you changed it after the patch, so I left it (add --force to put the old version back anyway)." % rel)
                continue
        target.write_bytes(original)
    for rel in manifest.get("created", []):
        target = ROOT / rel
        if not target.exists():
            continue
        if not force and shas.get(rel) and sha_of(target.read_bytes()) != shas[rel]:
            notes.append("%s: you changed it after the patch, so I left it (add --force to remove it anyway)." % rel)
            continue
        target.unlink()
        parent = target.parent
        while parent != ROOT and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()  # a folder this patch made and nothing else uses
            parent = parent.parent
    return notes


def undo(force):
    manifest = load_manifest()
    if not manifest:
        say("Nothing to undo: there is no backup of turn %d (%s)." % (TURN, BACKUP))
        return 0
    notes = restore(manifest, force=force)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    BACKUP.rename(BACKUP.with_name("turn%d_undone_%s" % (TURN, stamp)))
    say("Turn %d is undone: %d file(s) put back, %d file(s) removed." % (TURN, len(manifest.get("modified", [])), len(manifest.get("created", []))))
    for note in notes:
        say("  " + note)
    return 0


def parse_run(text, code, seconds):
    failed = set(re.findall(r"^(?:FAILED|ERROR) (\S+)", text, re.M))
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for line in reversed([line for line in text.strip().splitlines() if line.strip()]):
        found = re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", line)
        if found:
            for number, word in found:
                counts["error" if word.startswith("error") else word] = int(number)
            break
    return {"code": code, "seconds": seconds, "failed_ids": failed, "ok": code in (0, 1), **counts}


def run_tests(label):
    """One free test run: no keys, no network. Returns a dict, or None when pytest is missing."""
    if importlib.util.find_spec("pytest") is None:
        say("")
        say("pytest is not installed in this Python, so I skip the tests. To install it:  python -m pip install pytest")
        return None
    env = dict(os.environ)
    for name in BLANK_KEYS:
        env[name] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    say("")
    say("Tests %s (free: no keys, no network). This can take a few minutes ..." % label)
    command = [sys.executable, "-u", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "console_output_style=classic", "--tb=line", "-rfE", "--maxfail=300"]
    started = time.time()
    process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer = threading.Timer(TEST_TIMEOUT, process.kill)
    timer.start()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pieces = []
    try:
        while True:
            chunk = process.stdout.read(1)
            if not chunk:
                break
            shown = decoder.decode(chunk)
            pieces.append(shown)
            sys.stdout.write(shown)
            sys.stdout.flush()
    finally:
        timer.cancel()
    code = process.wait()
    say("")
    return parse_run("".join(pieces), code, time.time() - started)


def summary(run):
    return "%d passed, %d failed, %d errors, %d skipped (%.0f s)" % (run["passed"], run["failed"], run["error"], run["skipped"], run["seconds"])


def show_diff(files):
    for rel, state in files.items():
        if state is None or not state.changed:
            continue
        old = [] if not state.existed else norm(state.original).splitlines()
        for line in difflib.unified_diff(old, norm(state.text).splitlines(), "a/" + rel, "b/" + rel, lineterm="", n=2):
            say(line)


def run_paid():
    say("")
    say("PAID PROOF: " + PAID["what"])
    say("COLAB: no | MODEL: unchanged | CLAUDE COST: " + PAID["estimate"])
    command = [sys.executable, str(ROOT / PAID["script"])] + list(PAID.get("args", []))
    return subprocess.call(command, cwd=str(ROOT))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn %d: %s" % (TURN, TITLE))
    parser.add_argument("--check", action="store_true", help="say what would change and write nothing")
    parser.add_argument("--diff", action="store_true", help="with --check: show every changed line")
    parser.add_argument("--undo", action="store_true", help="put every file back as it was before this patch")
    parser.add_argument("--force", action="store_true", help="with --undo: also put back files you changed after the patch")
    parser.add_argument("--no-tests", action="store_true", help="do not run the tests before and after")
    if PAID:
        parser.add_argument("--spend", action="store_true", help="after the patch, run the paid proof (%s)" % PAID["estimate"])
    args = parser.parse_args(argv)
    spend = bool(PAID) and args.spend

    if not (ROOT / "config.py").is_file() or not (ROOT / "bot").is_dir():
        say("This file must sit in the patches folder inside filings_analyst, next to config.py and the bot folder. Not found in: %s" % ROOT)
        return 2
    say("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents" + ((" (the paid proof, only with --spend: %s)" % PAID["estimate"]) if PAID else ""))
    say("Turn %d: %s" % (TURN, TITLE))
    say("Project folder: %s" % ROOT)
    if args.undo:
        return undo(args.force)

    files, report, problems = build_plan()
    if problems:
        say("")
        say("I did NOT change anything, because these do not fit:")
        for problem in problems:
            say("  - " + problem)
        say("Send me this text and I will fix the patch.")
        return 2

    changed = [rel for rel, state in files.items() if state is not None and state.changed]
    kinds = {}
    for kind, _rel, _id in report:
        kinds[kind] = kinds.get(kind, 0) + 1
    say("")
    for line in INTRO:
        say("  " + line)
    say("")
    say("Plan: %d change(s) in existing files, %d new file(s), %d part(s) already in place." % (
        kinds.get("edit", 0) + kinds.get("append", 0) + kinds.get("replace", 0), kinds.get("new", 0), kinds.get("already", 0)))
    for rel in changed:
        say("  %s %s" % ("new   " if not files[rel].existed else "change", rel))
    if args.check:
        if args.diff:
            say("")
            show_diff(files)
        say("")
        say("Nothing was written (--check).")
        return 0

    if not changed:
        say("")
        say("Turn %d is already applied. Nothing to do." % TURN)
        if spend:
            return run_paid()
        if PAID:
            say("The paid proof was not run. To run it (%s):  python patches\\apply_turn%d.py --spend" % (PAID["estimate"], TURN))
        return 0

    before = None if args.no_tests else run_tests("BEFORE the patch")
    write_files(files)
    say("Wrote %d file(s). Old versions are saved in %s" % (len(changed), BACKUP))
    say("To go back:  python patches\\apply_turn%d.py --undo" % TURN)
    after = None if args.no_tests else run_tests("AFTER the patch")

    new_failures = []
    if after is not None:
        if before is not None:
            say("Before the patch: " + summary(before))
        say("After the patch:  " + summary(after))
        new_failures = sorted(after["failed_ids"] - (before["failed_ids"] if before else set()))
        if not after["ok"] and not after["failed_ids"]:
            new_failures = ["(pytest stopped early, exit code %s)" % after["code"]]
    say("")
    if after is None:
        say("RESULT: turn %d applied. The tests were not run." % TURN)
    elif new_failures:
        say("RESULT: turn %d applied, BUT these tests fail now and did not fail before:" % TURN)
        for name in new_failures[:30]:
            say("  - " + name)
        say("Your files are patched. To go back:  python patches\\apply_turn%d.py --undo   (or send me this text to repair it)" % TURN)
    else:
        say("RESULT: turn %d applied. No new test failures." % TURN)
    say("")
    say("What to do next:")
    for line in NEXT:
        say("  - " + line)
    if spend and not new_failures:
        run_paid()
    elif PAID and not spend:
        say("  - The paid proof was NOT run. To run it (%s):  python patches\\apply_turn%d.py --spend" % (PAID["estimate"], TURN))
    elif spend and new_failures:
        say("  - I did not start the paid proof because of the failing tests above.")
    return 1 if new_failures else 0


if __name__ == "__main__":
    sys.exit(main())
