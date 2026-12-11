"""Turn 1: the log and the trace keep what the search did. No network, no key, no model.

    python -m pytest -q tests\\test_log_facts.py
"""
import contextlib
import io
import logging
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bot.answer import Answer
from monitor import flow, metrics, store, tracing

ROOT = Path(__file__).resolve().parent.parent
LOOKUP = {"stage": "lookup", "queries": ["3M 2018 net income", "3M 2018 revenue"], "whole_pages": 2}


def answer(events=None, hits=None, text="Revenue was 100."):
    return Answer("What was revenue?", text, [{"doc": "A_2022_10K", "page": 3}], True, hits or [], tokens_in=900, tokens_out=60, cost_cents=0.05,
                  seconds=2.0, search_seconds=0.7, calls=1, model="claude-test", role="guest", events=events or [])


@pytest.fixture(autouse=True)
def fresh_warning():
    store._WARNED.clear()


class OldTable:
    """A Supabase table made before turn 1: it refuses a record that has a column it does not know."""

    def __init__(self, reason=None):
        self.reason, self.saved, self.calls = reason, [], 0

    def insert(self, table, record):
        self.calls += 1
        if self.reason:
            raise store.StoreError(self.reason)
        unknown = [name for name in record if name in store.NEW_COLUMNS]
        if unknown:
            raise store.StoreError("HTTP 400: Could not find the '%s' column of 'requests' in the schema cache" % unknown[0])
        self.saved.append(record)
        return {"id": 5}

    def select(self, table, filters=None, order=None, limit=None, columns="*"):
        return []


def test_the_facts_come_from_the_lookup_events_and_the_agent_steps():
    events = [
        LOOKUP,
        {"stage": "agent", "step": 1, "tool": "search_filings", "args": {"query": "3M 2018 capex"}},
        {"stage": "agent", "step": 2, "tool": "read_page", "args": {"doc": "X", "page": 3}},
        {"stage": "lookup", "queries": ["3M 2018 net income"], "whole_pages": 1, "problem": "RuntimeError: x"},
    ]
    facts = store.search_facts(answer(events=events))
    assert facts["queries"] == ["3M 2018 net income", "3M 2018 revenue", "3M 2018 capex"]
    assert facts["whole_pages"] == 3 and facts["search_problem"] == "RuntimeError: x"


def test_the_facts_never_fail_whatever_the_answer_looks_like():
    assert store.search_facts(NS()) == {"queries": [], "whole_pages": 0, "search_problem": ""}
    assert store.search_facts(NS(events=["junk", 3]))["queries"] == []
    assert store.search_facts(NS(events=[{"stage": "lookup", "queries": None, "whole_pages": None}]))["whole_pages"] == 0


def test_at_most_six_search_lines_are_kept_and_each_is_cut():
    events = [{"stage": "lookup", "queries": ["line %d %s" % (number, "x" * 400) for number in range(10)], "whole_pages": 0}]
    facts = store.search_facts(answer(events=events))
    assert len(facts["queries"]) == store.KEEP_QUERIES == 6 and all(len(line) < 310 for line in facts["queries"])


def test_the_request_record_has_the_new_columns():
    saved = store.request_record(answer(events=[LOOKUP], hits=[NS(doc="A", page=1)] * 4))
    assert saved["queries"] == LOOKUP["queries"] and saved["whole_pages"] == 2 and saved["pieces"] == 4
    assert saved["model"] == "claude-test" and saved["calls"] == 1 and saved["search_seconds"] == 0.7 and saved["search_problem"] == ""
    assert set(store.NEW_COLUMNS) <= set(saved)
    assert "RAW" not in str(saved)


def test_a_record_of_a_failed_request_still_has_every_column():
    failed = Answer("q", "Something went wrong.", [], False, [], role="guest", blocked="error:RuntimeError")
    assert set(store.NEW_COLUMNS) <= set(store.request_record(failed))


def test_a_table_without_the_new_columns_still_gets_the_old_ones(caplog):
    table = OldTable()
    with caplog.at_level(logging.WARNING, logger="monitor.store"):
        assert store.log_request(answer(events=[LOOKUP]), client=table) == 5
    assert table.calls == 2 and not set(store.NEW_COLUMNS) & set(table.saved[0]) and table.saved[0]["question"]
    assert "db\\schema.sql" in caplog.text


def test_that_warning_is_said_once():
    table = OldTable()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logging.getLogger("monitor.store").addHandler(handler)
    try:
        store.log_request(answer(), client=table)
        store.log_request(answer(), client=table)
    finally:
        logging.getLogger("monitor.store").removeHandler(handler)
    assert stream.getvalue().count("search columns") == 1


def test_any_other_error_is_not_retried():
    table = OldTable(reason="HTTP 403: permission denied for table requests")
    assert store.log_request(answer(), client=table) is None and table.calls == 1


def test_a_table_with_the_new_columns_gets_everything_in_one_call():
    saved = []

    class NewTable(OldTable):
        def insert(self, table, record):
            self.calls += 1
            saved.append(record)
            return {"id": 9}

    table = NewTable()
    assert store.log_request(answer(events=[LOOKUP]), client=table) == 9 and table.calls == 1 and set(store.NEW_COLUMNS) <= set(saved[0])


def test_the_trace_carries_the_search_lines(monkeypatch):
    seen = {}

    class Run:
        def add_outputs(self, outputs):
            seen["outputs"] = outputs

    @contextlib.contextmanager
    def fake_trace(name, **options):
        yield Run()

    @contextlib.contextmanager
    def fake_context(**options):
        yield

    monkeypatch.setitem(sys.modules, "langsmith", types.SimpleNamespace(trace=fake_trace, tracing_context=fake_context))
    monkeypatch.setattr(tracing, "enabled", lambda: True)
    with tracing.trace(role="guest", mode="plain", question="q", source="eval", tag="t") as span:
        span.finish(answer(events=[LOOKUP]))
    assert seen["outputs"]["queries"] == LOOKUP["queries"] and seen["outputs"]["whole_pages"] == 2
    assert seen["outputs"]["model"] == "claude-test" and seen["outputs"]["calls"] == 1 and seen["outputs"]["cost_cents"] == 0.05


def test_the_command_line_shows_the_search_line_and_no_percent_sign():
    def ask_fn(question, role="guest", mode="plain"):
        return answer(events=[{**LOOKUP, "problem": "the rewrite asked a question back; that line was not searched"}])

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert flow.main(["What was revenue?"], ask_fn=ask_fn) == 0
    text = out.getvalue()
    assert "searched: 3M 2018 net income | 3M 2018 revenue" in text and "asked a question back" in text and "%" not in text


def test_the_weekly_review_shows_what_was_searched():
    item = {"id": 1, "created_at": "2026-11-23T12:00:00+00:00", "role": "guest", "mode": "plain", "why": "random", "question": "q", "answer": "a",
            "citations": [], "seconds": 1, "cost_cents": 0.05}
    assert "Searched: not recorded" in metrics.review_lines([item])
    shown = metrics.review_lines([{**item, "queries": ["3M 2018 net income"], "search_problem": "RuntimeError: x"}])
    assert "Searched: 3M 2018 net income (RuntimeError: x)" in shown


def test_the_schema_adds_every_new_column_and_reloads_the_schema_cache():
    sql = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    for column in store.NEW_COLUMNS:
        assert re.search(r"add column if not exists\s+%s\b" % column, sql), column
    assert "reload schema" in sql
