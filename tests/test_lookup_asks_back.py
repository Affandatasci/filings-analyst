"""Turn 1: a search line that asks you something back is never searched.

A question that names no company used to make the rewrite reply with a sentence such as "Which company do you mean?", and that
sentence became the search line. No network, no key, no model: a fake Claude stands in. Run from the project folder:
    python -m pytest -q tests\\test_lookup_asks_back.py
"""
import hashlib
from types import SimpleNamespace

import pytest

import config
from bot import lookup

QUESTION = "What was the net income last year?"
ASK_BACK = [
    "I need to know which company you are asking about.",
    "Please provide the company name and the year.",
    "The question does not name a company, so I cannot write a search query.",
    "Which company do you mean?",
    "Could you tell me which company this is about?",
    "Unfortunately, there is no company mentioned in the question.",
    "I'm unable to write a query without a company.",
    "To write a good search query I would need the company and the year.",
    "Sorry, which filing do you mean?",
    "- Please clarify which company.",
]
SEARCH_LINES = [
    "3M consolidated statements of income net income 2018",
    "Activision Blizzard FY2019 capital expenditures cash flow statement",
    "Part I Item 1A risk factors Apple 2021",
    "What was the net income of 3M in fiscal 2018?",
    "Note 12 commitments and contingencies Costco 2020",
    "net sales segment information Costco FY2021",
    "Google Search revenue Alphabet 2019",
]


class FakeAsk:
    """Stands in for llm.ask: always the same reply text."""

    def __init__(self, text, cents=0.004):
        self.text, self.cents, self.calls = text, cents, []

    def __call__(self, system, user, max_tokens=500):
        self.calls.append((system, user, max_tokens))
        return SimpleNamespace(text=self.text, cost_cents=self.cents, tokens_in=700, tokens_out=20)


class DictCache:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value


def cache_key(question, count=1, hints=True):
    version = getattr(config, "REWRITE_PROMPT", lookup.REWRITE_VERSION)
    system = lookup.rewrite_system(count, hints, version)
    return hashlib.sha256("\n".join((version, config.CLAUDE_MODEL, system, question)).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("line", ASK_BACK)
def test_a_line_that_asks_back_is_found(line):
    assert lookup.asks_back(line)


@pytest.mark.parametrize("line", SEARCH_LINES)
def test_a_real_search_line_is_not_taken_for_a_question_back(line):
    assert not lookup.asks_back(line)


def test_the_clarification_is_dropped_and_the_question_is_searched():
    text = "I need to know which company you are asking about.\nPlease provide the company name."
    assert lookup.clean_queries(text, QUESTION, 1) == [QUESTION]
    assert lookup.clean_queries(text, QUESTION, 3, deep=True) == [QUESTION]


def test_a_good_line_next_to_a_clarification_is_kept():
    text = "3M net income 2018 consolidated statement of income\nCould you tell me which company you mean?"
    assert lookup.clean_queries(text, QUESTION, 2) == ["3M net income 2018 consolidated statement of income"]


def test_a_bulleted_clarification_is_dropped_too():
    assert lookup.clean_queries("- Sorry, I cannot tell which company.", QUESTION, 1) == [QUESTION]


def test_make_queries_says_why_the_question_was_used():
    ask = FakeAsk("Which company do you mean? Please tell me.")
    made = lookup.make_queries(QUESTION, ask_fn=ask)
    assert made.queries == [QUESTION] and made.problem == lookup.ASKED_BACK and made.cents == 0.004 and len(ask.calls) == 1


def test_a_normal_rewrite_has_no_problem():
    made = lookup.make_queries("What was the net income of 3M in 2018?", ask_fn=FakeAsk("3M net income 2018"))
    assert made.queries == ["3M net income 2018"] and made.problem == ""


def test_an_old_cache_line_that_asks_back_is_not_searched():
    cache = DictCache()
    cache.put(cache_key(QUESTION), {"queries": ["Which company do you mean?"]})
    ask = FakeAsk("never used")
    made = lookup.make_queries(QUESTION, ask_fn=ask, cache=cache)
    assert made.queries == [QUESTION] and made.problem == lookup.ASKED_BACK and ask.calls == []


def test_a_good_cache_line_is_used_as_it_was():
    cache = DictCache()
    cache.put(cache_key(QUESTION), {"queries": ["3M net income 2018"]})
    made = lookup.make_queries(QUESTION, ask_fn=FakeAsk("never used"), cache=cache)
    assert made.queries == ["3M net income 2018"] and made.problem == ""


def test_find_puts_the_problem_in_the_lookup_event(monkeypatch):
    monkeypatch.setattr(config, "FILTER_MODE", "off")
    monkeypatch.setattr(config, "QUERY_REWRITE", True)
    monkeypatch.setattr(config, "QUERY_COUNT", 1)
    monkeypatch.setattr(config, "PAGE_CONTEXT", False)
    monkeypatch.setattr(config, "REWRITE_CACHE", None)
    lookup._caches.clear()
    searched = []

    def fake_search(query, **options):
        searched.append(query)
        return []

    found = lookup.find(QUESTION, search_fn=fake_search, ask_fn=FakeAsk("Which company do you mean?"))
    assert searched == [QUESTION]
    assert found.events[0]["queries"] == [QUESTION] and found.events[0]["problem"] == lookup.ASKED_BACK
