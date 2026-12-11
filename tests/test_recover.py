"""Tests for turn 7: failure recovery. What kind of failure is it, what a visitor reads, and the search that is tried again.

No network, no key, no model: fake searches and fake Claude errors stand in. Run from the project folder:
    python -m pytest -q tests\\test_recover.py
"""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from bot import llm, lookup, recover  # noqa: E402
from bot.tools import Tools  # noqa: E402
from monitor import flow  # noqa: E402
from retrieval.search import Hit  # noqa: E402

LOST = RuntimeError("Qdrant search failed.\n  query_points: ResponseHandlingException: timed out")
MISSING = RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 404 Not Found")
BUSY = RuntimeError("Claude did not answer after 4 tries (APIConnectionError, status None). Try again in a few minutes.")
GENERIC = "Something went wrong on our side. Please try again later."


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Nothing in these tests really waits; the waits that were asked for are collected."""
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    return waits


def hit(page=1):
    return Hit(score=0.5, doc="3M_2018_10K", company="3M", year=2018, period="FY", type="10K", page=page, piece=1, text="Capex was 1,577 million.", source="real", access="public")


class Flaky:
    """A search that fails with the given errors one after another, then answers."""

    def __init__(self, *errors):
        self.errors, self.calls = list(errors), 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return [hit()]


# ---------- the kind of a failure ----------

@pytest.mark.parametrize("error, kind", [
    (llm.BudgetStop("Spend fuse: 90.1 cents are used and the limit is 90."), "budget"),
    (BUSY, "claude_busy"),
    (RuntimeError("Claude refused the key (401). Check ANTHROPIC_API_KEY in .env."), "claude_setup"),
    (RuntimeError("Claude does not know the model x (404). Check CLAUDE_MODEL in config.py."), "claude_setup"),
    (LOST, "search"),
    (RuntimeError("The pgvector search failed: the database did not answer. Set SEARCH_BACKEND=qdrant to go back to Qdrant."), "search"),
    (ValueError("boom"), "other"),
    (RuntimeError("something else"), "other"),
])
def test_kind_of(error, kind):
    assert recover.kind_of(error) == kind


def test_a_budget_stop_is_a_budget_whatever_its_text_says():
    assert recover.kind_of(llm.BudgetStop("Qdrant search failed")) == "budget"


def test_the_visitor_sentences():
    assert recover.visitor_text(llm.BudgetStop("x")) == "The project's Claude budget is used up, so the demo is paused."
    assert recover.visitor_text(ValueError("boom")) == GENERIC
    assert recover.visitor_text(BUSY).startswith("Claude is busy right now")
    assert recover.visitor_text(LOST).startswith("The search of the filings is not answering")
    assert recover.visitor_text("search") == recover.SAYS["search"]
    assert set(recover.SAYS) == set(recover.KINDS)


@pytest.mark.parametrize("error", [
    RuntimeError("Claude refused the key (401). Check ANTHROPIC_API_KEY in .env."),
    RuntimeError("login failed for sk-ant-api03-SECRET at db.example.internal"),
    LOST,
    BUSY,
])
def test_a_visitor_never_reads_a_key_a_host_or_a_raw_error(error):
    text = recover.visitor_text(error)
    for leak in ("401", "ANTHROPIC_API_KEY", "sk-ant", "db.example", "Qdrant", "ResponseHandling", "APIConnectionError", "Traceback"):
        assert leak not in text


# ---------- what deserves another try ----------

@pytest.mark.parametrize("error, again", [
    (LOST, True),
    (RuntimeError("Qdrant search failed.\n  search: ConnectError: [Errno 111] Connection refused"), True),
    (RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 503 Service Unavailable"), True),
    (RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 429 Too Many Requests"), True),
    (ConnectionError("reset"), True),
    (TimeoutError("slow"), True),
    (MISSING, False),
    (RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 403 Forbidden"), False),
    (RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 401 Unauthorized"), False),
    (RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 400 Bad Request: Wrong input: Vector dimension error"), False),
    (RuntimeError("Qdrant search failed.\n  query_points: ResponseHandlingException: 404 timed out"), False),  # a permanent word wins
    (ValueError("boom"), False),
    (llm.BudgetStop("Spend fuse: timed out"), False),
    (KeyboardInterrupt(), False),
])
def test_is_transient(error, again):
    assert recover.is_transient(error) is again


# ---------- retrying ----------

def test_a_search_that_works_is_called_once_and_nothing_waits(no_waiting):
    search = Flaky()
    assert recover.retrying(search)("q") == [hit()] and search.calls == 1 and no_waiting == []


def test_a_lost_connection_is_tried_again_with_waits(no_waiting):
    search = Flaky(LOST, LOST)
    assert recover.retrying(search)("q", k=3) == [hit()]
    assert search.calls == 3 and no_waiting == list(recover.WAITS)


def test_a_search_that_stays_down_fails_after_three_tries_with_the_last_error(no_waiting):
    search = Flaky(LOST, LOST, LOST, LOST)
    with pytest.raises(RuntimeError, match="Qdrant search failed"):
        recover.retrying(search)("q")
    assert search.calls == recover.TRIES == 3 and len(no_waiting) == 2


@pytest.mark.parametrize("error", [MISSING, ValueError("bad"), llm.BudgetStop("Spend fuse: made up")])
def test_a_failure_that_cannot_pass_is_raised_at_once(error, no_waiting):
    search = Flaky(error, error)
    with pytest.raises(type(error)):
        recover.retrying(search)("q")
    assert search.calls == 1 and no_waiting == []


def test_a_ctrl_c_is_never_swallowed():
    search = Flaky(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        recover.retrying(search)("q")
    assert search.calls == 1


def test_the_tries_and_waits_can_be_set_and_the_name_is_kept():
    def named_search(query):
        raise LOST

    waits = []
    wrapped = recover.retrying(named_search, tries=2, waits=(0.5,), sleep=waits.append)
    with pytest.raises(RuntimeError):
        wrapped("q")
    assert waits == [0.5] and wrapped.__name__ == "named_search"
    once = Flaky(LOST)
    with pytest.raises(RuntimeError):
        recover.retrying(once, tries=1)("q")
    assert once.calls == 1


# ---------- where the retry is wired in ----------

def test_lookup_find_tries_the_default_search_again(monkeypatch, no_waiting):
    search = Flaky(LOST, LOST)
    monkeypatch.setattr("retrieval.search.search", search)
    monkeypatch.setattr(config, "QUERY_REWRITE", False)
    monkeypatch.setattr(config, "PAGE_CONTEXT", False)
    found = lookup.find("What was the capex?", mode="off")
    assert [item.page for item in found] == [1] and search.calls == 3 and no_waiting == list(recover.WAITS)


def test_lookup_find_still_raises_when_the_search_stays_down(monkeypatch):
    search = Flaky(LOST, LOST, LOST)
    monkeypatch.setattr("retrieval.search.search", search)
    monkeypatch.setattr(config, "QUERY_REWRITE", False)
    monkeypatch.setattr(config, "PAGE_CONTEXT", False)
    with pytest.raises(RuntimeError, match="Qdrant search failed"):
        lookup.find("What was the capex?", mode="off")
    assert search.calls == 3


def test_a_search_function_given_by_the_caller_is_not_wrapped(monkeypatch):
    search = Flaky(LOST)
    monkeypatch.setattr(config, "QUERY_REWRITE", False)
    monkeypatch.setattr(config, "PAGE_CONTEXT", False)
    with pytest.raises(RuntimeError):
        lookup.find("What was the capex?", mode="off", search_fn=search)
    assert search.calls == 1


def test_the_agent_search_tool_tries_again_too(monkeypatch, no_waiting):
    search = Flaky(LOST)
    monkeypatch.setattr("retrieval.search.search", search)
    result = Tools("guest").run("search_filings", {"query": "capex"})
    assert result.ok and len(result.hits) == 1 and search.calls == 2 and no_waiting == [recover.WAITS[0]]


# ---------- what the visitor reads ----------

@pytest.mark.parametrize("error, text", [
    (llm.BudgetStop("Spend fuse: made up"), "The project's Claude budget is used up, so the demo is paused."),
    (ValueError("boom"), GENERIC),
    (RuntimeError("Claude refused the key (401). Check ANTHROPIC_API_KEY in .env."), GENERIC),
    (BUSY, recover.SAYS["claude_busy"]),
    (LOST, recover.SAYS["search"]),
])
def test_failed_answer_gives_one_plain_sentence_and_keeps_the_error_name(error, text):
    answer = flow.failed_answer("q", "guest", error)
    assert answer.answer == text and answer.blocked == "error:" + type(error).__name__
    assert answer.skipped_reason == "error" and answer.format_ok and not answer.found and answer.citations == []


def test_a_crash_inside_the_flow_is_still_logged_and_never_raised():
    def broken(question, role="guest", mode="plain"):
        raise LOST

    outcome = flow.ask("What was 3M revenue in FY2018?", ask_fn=broken)
    assert outcome.result.answer == recover.SAYS["search"] and outcome.request_id is not None
