"""Turn 2: the SQL report page. It reads the 11 Postgres views of db\\schema.sql (Turn 2 block) with SQLAlchemy and psycopg2.

    streamlit run app\\sql_report_page.py          alone, or as the third page of app\\streamlit_app.py

It needs DATABASE_URL (the Secrets box online, .env on the laptop). Without it the page still shows the SQL of every view.
Counts and averages only: no question and no answer is ever shown here, and the database is only read (db\\engine.py).
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db.engine import DatabaseError  # noqa: E402
from db.views import EVAL_VIEWS, LIVE_VIEWS, TITLES, view_sources  # noqa: E402
from monitor import charts  # noqa: E402

SHOWN = 60  # lines read from one view


def _reader():
    """db.sql_report, or None when sqlalchemy or psycopg2 is not installed."""
    try:
        import psycopg2  # noqa: F401

        from db import sql_report

        return sql_report
    except ImportError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def load(name):
    """One view as (records, problem). Cached for five minutes so a busy page does not keep asking the database. problem is a short safe phrase, or empty."""
    reader = _reader()
    if reader is None:
        return [], "sqlalchemy or psycopg2 is not installed (pip install -r requirements.txt)"
    try:
        return reader.fetch_view(name, SHOWN), ""
    except DatabaseError as err:
        return [], str(err)
    except Exception as err:  # noqa: BLE001 - only the kind of failure is shown
        return [], "the database call failed (" + type(err).__name__ + ")"


def sql_only(sources):
    for name, _ in LIVE_VIEWS + EVAL_VIEWS:
        found = sources.get(name)
        if found:
            with st.expander(f"{name}: {found['title']}"):
                st.write(found["note"])
                st.code(found["sql"], language="sql")


def view_block(name, sources):
    records, problem = load(name)
    found = sources.get(name, {})
    st.subheader(TITLES[name])
    if found.get("note"):
        st.caption(found["note"])
    if problem:
        st.caption("Not available: " + problem)
    elif records:
        st.dataframe(records, hide_index=True)
    else:
        st.caption("No records yet.")
    if found.get("sql"):
        with st.expander("The SQL"):
            st.code(found["sql"], language="sql")


def tiles(cost, latency, drift, evals):
    columns = st.columns(4)
    day = [item for item in cost if item["day"] == cost[0]["day"]] if cost else []
    answers = sum(item["answers"] for item in day)
    average = sum(item["avg_cents"] * item["answers"] for item in day) / answers if answers else None
    columns[0].metric("Cost per answer, latest day (cents)", "-" if average is None else f"{average:.4f}")
    slow = [item["p95_seconds"] for item in latency if item["day"] == latency[0]["day"]] if latency else []
    columns[1].metric("Slowest 1 in 20, latest day (seconds)", f"{max(slow):.1f}" if slow else "-")
    week = drift[0] if drift else None
    columns[2].metric("No citation, out of 100, latest week", "-" if not week else week["no_citation_per_100"],
                      delta=None if not week or week.get("no_citation_change") is None else f"{week['no_citation_change']:+.1f}", delta_color="inverse")
    scores = evals[0] if evals else None
    columns[3].metric("Average score, latest week (points)", "-" if not scores else scores["avg_points"],
                      delta=None if not scores or scores.get("change_vs_previous_week") is None else f"{scores['change_vs_previous_week']:+.1f}")


def draw_charts(cost, latency, drift, evals):
    if cost:
        data = charts.wide(cost, "day", "mode", "avg_cents")
        st.subheader("Cost per answer by day (cents)")
        st.bar_chart(data, x="day", y=[name for name in data if name != "day"])
    if latency:
        data = charts.wide(latency, "day", "mode", "p95_seconds")
        st.subheader("Slowest 1 in 20 by day (seconds)")
        st.line_chart(data, x="day", y=[name for name in data if name != "day"])
    if drift:
        oldest_first = list(reversed(drift))
        data = {"week": [item["week"] for item in oldest_first], "No citation": [item["no_citation_per_100"] for item in oldest_first]}
        if any(item["thumbs_down_per_100"] is not None for item in oldest_first):  # a chart column with nothing in it makes Streamlit complain
            data["Thumbs down"] = [item["thumbs_down_per_100"] for item in oldest_first]
        st.subheader("Weekly drift of the live answers (out of 100)")
        st.line_chart(data, x="week", y=[name for name in data if name != "week"])
    if evals:
        oldest_first = list(reversed(evals))
        st.subheader("Weekly drift of the eval scores (points)")
        st.line_chart({"week": [item["week"] for item in oldest_first], "Average score": [item["avg_points"] for item in oldest_first]}, x="week", y=["Average score"])


def page():
    st.title("SQL report")
    st.caption("11 Postgres views, read with SQLAlchemy and psycopg2 in read-only transactions. Counts and averages only: no question and no answer is shown on this page.")
    sources = view_sources()
    if not config.DATABASE_URL:
        st.info("DATABASE_URL is not set here, so there are no numbers. The SQL of the 11 views is below. Set DATABASE_URL in .env (laptop) or in the app Secrets (online) to see the numbers.")
        sql_only(sources)
        return
    cost, problem = load("v_cost_per_task")
    if problem:
        st.warning("The database could not be read: " + problem)
        sql_only(sources)
        return
    latency, drift, evals = (load(name)[0] for name in ("v_latency_p95", "v_weekly_drift", "v_eval_drift"))
    tiles(cost, latency, drift, evals)
    draw_charts(cost, latency, drift, evals)
    live, graded = st.tabs([f"Live requests ({len(LIVE_VIEWS)} views)", f"Eval runs ({len(EVAL_VIEWS)} views)"])
    with live:
        for name, _ in LIVE_VIEWS:
            view_block(name, sources)
    with graded:
        for name, _ in EVAL_VIEWS:
            view_block(name, sources)


LAB = (  # turn 5: the SQL lab, in the order to run it
    ("db/filings_lab.sql", "three linked tables with keys, joins, grouping, ranks and EXPLAIN"),
    ("db/text_search_lab.sql", "ILIKE against full text search, ranking and a GIN index"),
    ("db/functions_lab.sql", "functions, a view and a materialized view, and a similarity cut-off (needs pgvector)"),
    ("db/hybrid_lab.sql", "keyword search and meaning search fused into one list (needs pgvector)"),
    ("db/jsonb_lab.sql", "the citations in the request log: count, unpack, join and index JSON"),
    ("db/write_lab.sql", "upsert, RETURNING, constraints, cascades, truncate and a rolled back transaction"),
    ("db/psycopg2_lab.py", "the same ideas from Python with psycopg2: bound values, cursors, errors, commit and rollback"),
    ("db/sqlalchemy_lab.py", "the same ideas with SQLAlchemy: Core, the ORM, what is sent to the database, the unit of work"),
    ("db/gaps_lab.sql", "cross-sell, month on month growth and weighted text search with setweight (turn 12)"),
    ("db/alembic_lab.py", "Alembic migrations: upgrade, downgrade, a drift check, the SQL on its own, stamp (turn 12)"),
    ("db/transactions_lab.py", "transactions and locks: a lost update, FOR UPDATE, a deadlock, a write skew, time limits (turn 12)"),
    ("db/slow_query_lab.py", "EXPLAIN ANALYZE, indexes, statistics, an unused index and the N plus 1 problem (turn 12)"),
    ("db/bulk_load_lab.py", "loading fast: execute_values, COPY, a staging table and an upsert (turn 12)"),
    ("db/async_lab.py", "async SQLAlchemy over asyncpg: gather, the traps, streaming and time limits (turn 12)"),
)


def lab_list():
    """Turn 5: the SQL lab as a plain list below the report. Static text: it reads nothing and shows no number."""
    st.subheader("The SQL lab")
    st.caption("Seven SQL files and seven Python files that I wrote to learn Postgres on my own filings. They build and change only a schema called lab, never the real tables.")
    st.markdown("\n".join(f"- `{name}`: {what}" for name, what in LAB))


if __name__ == "__main__":  # a Streamlit page runs as __main__; an import (the tests) does not start the page
    page()
    lab_list()
