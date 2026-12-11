"""Turn 2: the reading helpers. Every value goes in as a bound parameter. No SQL text is made by joining strings.

    from db import queries
    from db.engine import session_scope

    with session_scope() as session:
        queries.recent_requests(session, role="guest", mode="agent", limit=10)
        queries.count_mentions(session, "dividend")
        queries.view_records(session, "v_cost_per_task")

What comes back is plain data (words, numbers and times) and never holds a question or an answer. The one helper that looks inside
the questions, count_mentions, gives back a number only.
"""
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import func, literal_column, select, table

from db.models import Request
from db.views import VIEW_NAMES

LIMIT_MAX = 500
SORT_COLUMNS = {"created_at": Request.created_at, "cost_cents": Request.cost_cents, "seconds": Request.seconds, "id": Request.id}


def clean_limit(limit, default=20):
    """A whole number from 1 to LIMIT_MAX. Anything that is not a number gives the default."""
    try:
        number = int(limit)
    except (TypeError, ValueError):
        number = default
    return max(1, min(number, LIMIT_MAX))


def plain(value):
    """A Decimal as a float and a time as an ISO text, so the data can go straight into a table or a chart."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    return value


def recent_requests(session, role=None, mode=None, source=None, blocked=None, since=None, order="created_at", newest_first=True, limit=20):
    """The latest requests as plain dicts: time, role, mode, cents, seconds and the flags. Never the question or the answer.

    role, mode and source are compared as text with a bound parameter. blocked is True (only blocked), False (only answered) or None.
    order must be one of SORT_COLUMNS, otherwise ValueError (a column name is the one thing that cannot be a bound parameter)."""
    if order not in SORT_COLUMNS:
        raise ValueError("order must be one of: " + ", ".join(SORT_COLUMNS))
    column = SORT_COLUMNS[order]
    statement = select(Request.id, Request.created_at, Request.source, Request.role, Request.mode, Request.found, Request.cost_cents,
                       Request.seconds, Request.blocked, Request.no_citation, Request.thumb)
    if role is not None:
        statement = statement.where(Request.role == str(role))
    if mode is not None:
        statement = statement.where(Request.mode == str(mode))
    if source is not None:
        statement = statement.where(Request.source == str(source))
    if blocked is True:
        statement = statement.where(Request.blocked != "")
    elif blocked is False:
        statement = statement.where(Request.blocked == "")
    if since is not None:
        statement = statement.where(Request.created_at >= since)
    statement = statement.order_by(column.desc() if newest_first else column.asc(), Request.id.desc() if newest_first else Request.id.asc())
    statement = statement.limit(clean_limit(limit))
    return [{key: plain(value) for key, value in record.items()} for record in session.execute(statement).mappings().all()]


def count_mentions(session, text):
    """How many logged questions contain this text, whatever the capital letters. A number, never the questions.
    A percent sign or an underscore in the text means itself (autoescape), not "anything"."""
    needle = str(text or "").strip().lower()
    if not needle:
        return 0
    statement = select(func.count()).select_from(Request).where(func.lower(Request.question).contains(needle, autoescape=True))
    return int(session.execute(statement).scalar() or 0)


def view_records(session, name, limit=60):
    """The first lines of one of the 11 views as plain dicts. The name must be on the fixed list (db\\views.py), otherwise ValueError."""
    if name not in VIEW_NAMES:
        raise ValueError("unknown view: pick one of " + ", ".join(VIEW_NAMES))
    statement = select(literal_column("*")).select_from(table(name)).limit(clean_limit(limit, 60))
    return [{key: plain(value) for key, value in record.items()} for record in session.execute(statement).mappings().all()]
