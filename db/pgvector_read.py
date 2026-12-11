"""Turn 4: the reading side of pgvector, for the bot. It is used when SEARCH_BACKEND is pgvector (retrieval.search and bot.tools call it).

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
