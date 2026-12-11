"""Turn 1: the proof script asks nothing without --spend, and with it logs real-looking records with the source "proof". No network.

    python -m pytest -q tests\\test_prove_turn1.py
"""
import contextlib
import io

from bot.answer import Answer
from monitor import store
from scripts import prove_turn1 as proof

PRACTICE = ["Practice question %d?" % number for number in range(1, 11)]
ASKED_BACK = "the rewrite asked a question back; that line was not searched"


def fake_ask(question, role="guest", mode="plain"):
    events = [{"stage": "lookup", "queries": ["3M 2018 net income"], "whole_pages": 2}]
    if question == proof.NO_COMPANY[0]:
        events = [{"stage": "lookup", "queries": [question], "whole_pages": 0, "problem": ASKED_BACK}]
    return Answer(question, "ok", [{"doc": "A", "page": 1}], True, [], cost_cents=0.05, seconds=1.0, role=role, events=events, model="m", calls=1)


def run(*args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = proof.main(list(args), **kwargs)
    return code, out.getvalue()


def test_without_spend_it_says_the_price_and_asks_nothing():
    code, out = run(ask_fn=fake_ask, practice=PRACTICE)
    assert code == 0 and "Nothing was asked" in out and out.startswith("COLAB: no | MODEL: unchanged | CLAUDE COST: about 1.75 cents")
    assert "5 plain and 3 agent" not in out and "10 plain and 3 agent questions" in out
    assert store.get_client().select(store.REQUESTS) == [] and "%" not in out


def test_with_spend_it_asks_13_questions_logs_them_as_proof_and_reads_them_back():
    code, out = run("--spend", ask_fn=fake_ask, practice=PRACTICE)
    records = store.get_client().select(store.REQUESTS)
    assert code == 0 and len(records) == 13 and {item["source"] for item in records} == {"proof"}
    assert sum(1 for item in records if item["mode"] == "agent") == 3
    assert "The log keeps the new columns: 13 of 13" in out and "none. The fix holds on these questions." in out
    assert "note: " + ASKED_BACK in out and "%" not in out


def test_without_the_practice_questions_only_the_five_without_a_company_are_asked():
    code, out = run("--spend", ask_fn=fake_ask, practice=[])
    assert code == 0 and len(store.get_client().select(store.REQUESTS)) == 5


def test_a_search_line_that_asks_back_is_reported():
    def bad(question, role="guest", mode="plain"):
        return Answer(question, "ok", [], True, [], role=role, events=[{"stage": "lookup", "queries": ["Which company do you mean?"], "whole_pages": 0}])

    code, out = run("--spend", ask_fn=bad, practice=[])
    assert "Search lines that read like a question or an apology: 5." in out
