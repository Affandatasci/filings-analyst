"""Step 1.5: search the index.

    from retrieval.search import search
    hits = search("What was the net income of 3M in FY2018?")      # the top 5 pieces

The question is embedded with the same function and the same model as the pieces
(ingest/embed.py). Every hit is a plain Hit object, so the bot, the tests and the demo
never touch Qdrant types.

Turn 6 (experiment 4): with mode "company" or "company+year" (or config.FILTER_MODE) the company
and the year are read out of the question (retrieval/reader.py) and used as a filter.
The default is "off", so nothing changes until the experiment says otherwise.

Turn 4: config.SEARCH_BACKEND says where the pieces are searched, qdrant (the default) or pgvector (the Postgres table filing_chunks, read by
db/pgvector_read.py). Both give the same Hit objects, apply the role filter inside the search, and read a whole page the same way.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

import config


@dataclass(frozen=True)
class Hit:
    score: float  # cosine similarity: higher is closer
    doc: str  # for example 3M_2018_10K
    company: str
    year: int
    period: str  # FY, Q1 to Q4, or empty for an 8K
    type: str  # 10K, 10Q, 8K or EARNINGS
    page: int  # starts at 1
    piece: int  # 1, 2, 3 ... inside the page
    text: str  # starts with the header line
    source: str  # real or fake
    access: str  # public, or a role label later

    @property
    def label(self):
        """How to point at this piece, for example '3M_2018_10K, page 60'."""
        return f"{self.doc}, page {self.page}"


@lru_cache(maxsize=1)
def get_client():
    """One Qdrant client for the whole program."""
    return QdrantClient(url=config.need("QDRANT_URL"), api_key=config.need("QDRANT_API_KEY"), timeout=60)


def _one_or_many(key, value):
    """One value matches exactly. A list or tuple of values matches any of them."""
    if isinstance(value, (list, tuple, set, frozenset)):
        values = sorted(value)
        if len(values) > 1:
            return FieldCondition(key=key, match=MatchAny(any=values))
        value = values[0]
    return FieldCondition(key=key, match=MatchValue(value=value))


def _make_filter(company, access, year=None):
    must = []
    if company:
        must.append(_one_or_many("company", company))
    if year:
        must.append(_one_or_many("year", year))
    if access:
        must.append(FieldCondition(key="access", match=MatchAny(any=list(access))))
    return Filter(must=must) if must else None


def _ask_qdrant(client, collection, vector, limit, query_filter):
    """Run the vector search with the method named in config.QDRANT_SEARCH. If that fails, try the other one."""
    methods = ["query_points", "search"]
    if config.QDRANT_SEARCH == "search":
        methods.reverse()
    problems = []
    for method in methods:
        if not hasattr(client, method):
            continue  # newer qdrant-client versions have no search()
        try:
            if method == "query_points":
                reply = client.query_points(
                    collection_name=collection, query=vector, query_filter=query_filter, limit=limit, with_payload=True
                )
                return reply.points
            return client.search(
                collection_name=collection, query_vector=vector, query_filter=query_filter, limit=limit, with_payload=True
            )
        except Exception as err:
            problems.append(f"{method}: {type(err).__name__}: {str(err)[:200]}")
    raise RuntimeError("Qdrant search failed.\n  " + ("\n  ".join(problems) or "this qdrant-client has no search method"))


def _to_hit(point):
    payload = point.payload or {}
    return Hit(
        score=float(point.score),
        doc=payload.get("doc", ""),
        company=payload.get("company", ""),
        year=int(payload.get("year", 0)),
        period=payload.get("period", ""),
        type=payload.get("type", ""),
        page=int(payload.get("page", 0)),
        piece=int(payload.get("piece", 0)),
        text=payload.get("text", ""),
        source=payload.get("source", ""),
        access=payload.get("access", ""),
    )


# ---------- turn 4: the second backend, Postgres with pgvector ----------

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
    """Return the k best pieces for the question, best first.

    k           how many pieces (default config.TOP_K)
    company     only pieces of this company (experiment 4), for example "3M" or ("3M", "Adobe")
    year        only pieces of this filing year, for example 2018 or (2018, 2019)
    mode        off, company or company+year: read the company and year out of the question and
                filter by them (default config.FILTER_MODE). Ignored when company or year is given.
    access      only pieces whose access label is in this list, for example ["public"]
    collection  another index, for example "filings_v1_plain" (experiment 3)
    client, embed   for tests: a Qdrant client and an embedding function

    config.SEARCH_BACKEND (turn 4) says where the search runs: qdrant, or pgvector (the Postgres table filing_chunks). The filters mean the same in both.
    """
    if not question or not question.strip():
        raise ValueError("The question is empty.")
    mode = config.FILTER_MODE if mode is None else mode
    if company is None and year is None and mode != "off":
        from retrieval.reader import read_question  # the reader checks the mode name

        reading = read_question(question, mode=mode)
        company, year = reading.company_filter, reading.year_filter
    if embed is None:
        from ingest.embed import embed_texts as embed  # loads the model the first time
    vector = embed([question])[0]
    if backend() == "pgvector":  # turn 4: the same search in Postgres
        return _search_pgvector(vector, config.TOP_K if k is None else k, company, year, access, collection)
    points = _ask_qdrant(
        client or get_client(),
        collection or config.COLLECTION,
        vector,
        config.TOP_K if k is None else k,
        _make_filter(company, access, year),
    )
    return [_to_hit(point) for point in points]
