"""Turn 2: the SQL report page, and the trend tiles and charts that were added to the dashboard, run headless with Streamlit's own test runner.
No network and no key. Needs streamlit and sqlalchemy (each test is skipped without them).

    python -m pytest -q tests\\test_sql_pages.py
"""
import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("sqlalchemy")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import streamlit as st  # noqa: E402
from db import sql_report  # noqa: E402
from db.engine import DatabaseError  # noqa: E402
from db.views import LIVE_VIEWS, VIEW_NAMES  # noqa: E402
from monitor import store  # noqa: E402

PAGE, BOARD = str(ROOT / "app" / "sql_report_page.py"), str(ROOT / "app" / "dashboard.py")

try:
    import psycopg2  # noqa: F401

    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False
needs_psycopg2 = pytest.mark.skipif(not HAS_PSYCOPG2, reason="psycopg2 is not installed (pip install -r requirements.txt)")

FAKE = {
    "v_cost_per_task": [{"day": "2026-11-09", "mode": "plain", "answers": 2, "avg_cents": 2.0}, {"day": "2026-11-09", "mode": "agent", "answers": 2, "avg_cents": 4.0},
                        {"day": "2026-11-02", "mode": "plain", "answers": 3, "avg_cents": 1.5}],
    "v_latency_p95": [{"day": "2026-11-09", "mode": "plain", "p95_seconds": 5.5}, {"day": "2026-11-09", "mode": "agent", "p95_seconds": 12.0}, {"day": "2026-11-02", "mode": "plain", "p95_seconds": 4.0}],
    "v_weekly_drift": [{"week": "2026-11-09", "no_citation_per_100": 10.0, "thumbs_down_per_100": None, "no_citation_change": -5.0}, {"week": "2026-11-02", "no_citation_per_100": 15.0, "thumbs_down_per_100": 20.0, "no_citation_change": None}],
    "v_eval_drift": [{"week": "2026-11-09", "avg_points": 84.0, "change_vs_previous_week": 2.7}, {"week": "2026-11-02", "avg_points": 81.3, "change_vs_previous_week": None}],
}


@pytest.fixture(autouse=True)
def fresh_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_page():
    return AppTest.from_file(PAGE, default_timeout=30).run()


def test_without_database_url_the_page_still_shows_the_sql_of_all_11_views(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    at = run_page()
    assert not at.exception and "DATABASE_URL is not set" in at.info[0].value
    assert len(at.expander) == 11 and not at.metric and not at.dataframe
    assert "create or replace view v_daily_requests as" in at.expander[0].code[0].value


@needs_psycopg2
def test_with_data_the_page_shows_four_tiles_the_charts_and_a_table_and_the_sql_for_every_view(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://x@localhost/x", raising=False)
    monkeypatch.setattr(sql_report, "fetch_view", lambda name, limit=60, engine=None: FAKE.get(name, [{"a": 1}]))
    at = run_page()
    assert not at.exception and not at.warning
    assert [item.label for item in at.metric][0].startswith("Cost per answer") and len(at.metric) == 4
    assert at.metric[0].value == "3.0000", "two plain answers at 2 cents and two agent answers at 4 cents on the latest day"
    assert at.metric[1].value == "12.0" and at.metric[2].value == "10.0" and at.metric[2].delta == "-5.0" and at.metric[3].value == "84.0"
    assert len(at.tabs) == 2 and len(at.dataframe) == 11 and len(at.expander) == 11
    assert len([item for item in at.main if "chart" in item.type]) == 4


@needs_psycopg2
def test_a_database_problem_is_shown_as_a_short_phrase_and_the_sql_is_still_there(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://x@db.example.com/x", raising=False)

    def broken(name, limit=60, engine=None):
        raise DatabaseError("the database did not answer in time")

    monkeypatch.setattr(sql_report, "fetch_view", broken)
    at = run_page()
    assert not at.exception and "the database did not answer in time" in at.warning[0].value
    assert "example" not in at.warning[0].value and len(at.expander) == 11 and not at.metric


def test_the_app_lists_the_page_third_and_every_view_has_a_title():
    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert source.index("dashboard.py") < source.index("sql_report_page.py") and 'title="SQL report"' in source
    assert (ROOT / "app" / "sql_report_page.py").is_file() and len(VIEW_NAMES) == 11 and len(LIVE_VIEWS) == 8


def test_the_dashboard_shows_trend_tiles_and_charts_when_the_log_has_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "empty")
    client = store.get_client()
    now = store.now_utc()
    for index, (days_ago, cents, seconds, no_citation) in enumerate([(2, 1.0, 3.0, False), (3, 2.0, 5.0, True), (9, 1.0, 2.0, False), (10, 3.0, 4.0, False), (16, 2.0, 6.0, True)]):
        client.insert(store.REQUESTS, {"source": "app", "role": "guest", "mode": "agent" if index % 2 else "plain", "blocked": "", "cost_cents": cents, "seconds": seconds,
                                       "no_citation": no_citation, "created_at": store.iso(now - timedelta(days=days_ago, minutes=index))})
    at = AppTest.from_file(BOARD, default_timeout=30).run()
    assert not at.exception
    assert "Trends (last 8 weeks, UTC)" in [item.value for item in at.subheader]
    labels = [item.label for item in at.metric]
    assert any(label.startswith("Cost per answer, latest week") for label in labels) and any(label.startswith("Slowest 1 in 20, latest week") for label in labels)
    assert len([item for item in at.main if "chart" in item.type]) == 3


def test_the_dashboard_without_a_log_has_no_trend_section(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "empty")
    at = AppTest.from_file(BOARD, default_timeout=30).run()
    assert not at.exception and "Trends (last 8 weeks, UTC)" not in [item.value for item in at.subheader]
