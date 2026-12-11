"""Tests for turn 6: agreement beyond luck (kappa), and the kappa lines of the judge check (python -m evals.calibrate_judge).

No network, no key, no model: a fake Claude and a fake Groq stand in. Run from the project folder:
    python -m pytest -q tests\\test_agreement.py
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import config  # noqa: E402
from bot import llm  # noqa: E402
from evals import agreement as ag  # noqa: E402
from evals import calibrate_judge as cal  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402

YES = '{"verdict": "yes", "reason": "same facts"}'
NO = '{"verdict": "no", "reason": "wrong number"}'
KNOWN = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15  # the textbook example: kappa 0.4


# ---------- the numbers ----------

def test_kappa_of_a_known_example():
    assert ag.kappa_points(KNOWN) == 40 and ag.luck_points(KNOWN) == 50
    assert ag.compare(KNOWN) == {"n": 50, "agreement": 70, "kappa": 40, "luck": 50, "catch": 60, "false_alarm": 20, "reference_fails": 25}
    assert round(ag.cohen_kappa(KNOWN), 6) == 0.4


def test_a_judge_that_passes_everything_agrees_70_but_has_kappa_zero():
    lazy = [(True, True)] * 14 + [(False, True)] * 6
    stats = ag.compare(lazy)
    assert stats["agreement"] == 70 and stats["kappa"] == 0 and stats["luck"] == 70 and stats["catch"] == 0 and stats["false_alarm"] == 0
    assert ag.kappa_word(0) == "no better than luck"
    always_fail = [(True, False)] * 14 + [(False, False)] * 6
    assert ag.compare(always_fail)["kappa"] == 0 and ag.compare(always_fail)["agreement"] == 30


def test_kappa_cannot_be_told_when_nothing_varies_or_there_is_nothing():
    assert ag.cohen_kappa([]) is None and ag.kappa_points([]) is None and ag.luck(()) is None
    assert ag.cohen_kappa([(True, True)] * 3) is None and ag.kappa_points([(False, False)] * 2) is None
    assert ag.kappa_word(None) == "cannot be told" and ag.compare([])["agreement"] is None


def test_opposite_marks_are_worse_than_luck_and_equal_marks_give_100():
    assert ag.kappa_points([(True, False), (False, True)]) == -100
    assert ag.kappa_points([(True, True), (False, False), (True, True)]) == 100
    assert ag.kappa_word(-5) == "worse than luck" and ag.kappa_word(100) == "almost perfect"


def test_the_words_follow_the_bands():
    values = (1, 20, 21, 40, 41, 60, 61, 80, 81)
    assert [ag.kappa_word(value) for value in values] == ["slight", "slight", "fair", "fair", "moderate", "moderate", "substantial", "substantial", "almost perfect"]


def test_marks_other_than_booleans_are_read_as_pass_or_fail():
    assert ag.kappa_points([(1, 1), (0, 0), (1, 1), (0, 1)]) == ag.kappa_points([(True, True), (False, False), (True, True), (False, True)])


def test_the_kappa_lines_name_every_judge_and_say_what_beats_luck():
    good = [(True, True)] * 14 + [(False, False)] * 6
    lazy = [(True, True)] * 14 + [(False, True)] * 6
    lines = ag.kappa_lines([("claude", lazy), ("groq", good)])
    text = "\n".join(lines)
    claude = next(line for line in lines if line.strip().startswith("claude"))
    groq = next(line for line in lines if line.strip().startswith("groq"))
    assert claude.split()[:3] == ["claude", "kappa", "0"] and "no better than luck" in claude and "agreement 70 out of 100" in claude
    assert groq.split()[:3] == ["groq", "kappa", "100"] and "almost perfect" in groq
    assert "Best beyond luck: groq (kappa 100)" in text and f"Aim: kappa {ag.AIM_KAPPA}" in text and "%" not in text
    assert "No judge is better than luck" in "\n".join(ag.kappa_lines([("claude", lazy)]))
    assert ag.kappa_lines([]) == [] and ag.kappa_lines([("x", [])]) == []


def test_the_table_compares_each_checker_with_the_reference():
    lines = ag.table_lines("Title", [("one", KNOWN), ("two", [])], reference="the judge")
    mark_line = next(line for line in lines if line.startswith("one"))
    assert mark_line.split()[1:] == ["50", "70", "40", "60", "20"]
    two = next(line for line in lines if line.startswith("two"))
    assert two.split()[1:] == ["0", "-", "-", "-", "-"]
    assert lines[0] == "Title" and "the judge" in lines[-1] and "%" not in "\n".join(lines)


# ---------- the judge check prints kappa ----------

def make_cases(count=20):
    return [
        Case(id=f"financebench_id_{number:05d}", split="practice" if number <= 10 else "test", company="3M", doc="3M_2018_10K", doc_type="10K",
             question_type="metrics-generated", reasoning_type="Numerical reasoning", question=f"question {number}", answer=f"reference {number}",
             justification="", evidence=(Evidence(page=1, text="evidence"),))
        for number in range(1, count + 1)
    ]


@pytest.fixture
def judge_check(tmp_path, monkeypatch):
    """The saved 20 answers and 20 hand marks (the first 6 are fails) of a judge check, in an empty data folder."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    cases = make_cases()
    monkeypatch.setattr(cal, "load_cases", lambda: cases)
    ids = [case.id for case in cases]
    cal.folder().mkdir(parents=True)
    answers = {case_id: {"source": "practice", "k": 5, "answer": f"bot answer {number}", "citations": [], "found": True, "pieces": [], "cost_cents": 0.0}
               for number, case_id in enumerate(ids, start=1)}
    cal.answers_path().write_text(json.dumps({"seed": 1, "ids": ids, "answers": answers}), encoding="utf-8")
    with cal.marks_path().open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "mark", "note"])
        for number, case_id in enumerate(ids):
            writer.writerow([case_id, "fail" if number < 6 else "pass", ""])
    return ids


def lazy_ask(system, user, max_tokens=500):
    return llm.Reply(YES, 1000, 50, 0.01, 0.1, "claude-test", "end_turn", 1)


def careful_post(url, headers, body, service):
    """A judge that agrees with the hand marks: no for bot answers 1 to 6, yes for the others."""
    number = int(re.search(r"<bot_answer>\s*bot answer (\d+)", body["messages"][1]["content"]).group(1))
    return {"choices": [{"message": {"content": NO if number <= 6 else YES}}], "usage": {}}


def test_the_judge_check_prints_kappa_beside_agreement(judge_check, monkeypatch, capsys):
    monkeypatch.setattr(cal, "available_models", lambda: (["claude", "groq"], []))
    monkeypatch.setattr(config, "GROQ_API_KEY", "k")
    cal.calibrate(argparse.Namespace(judge="all"), ask_fn=lazy_ask, post_fn=careful_post)
    out = capsys.readouterr().out
    claude = next(line for line in out.splitlines() if line.startswith("claude"))
    groq = next(line for line in out.splitlines() if line.startswith("groq"))
    assert claude.split()[1:4] == ["70", "0", "0"] and groq.split()[1:4] == ["100", "100", "0"]  # the old table is unchanged
    assert "Agrees most with you: claude (70 out of 100)" in out or "Agrees most with you: groq (100 out of 100)" in out
    assert "Beyond luck (kappa" in out
    assert any(line.split()[:3] == ["claude", "kappa", "0"] for line in out.splitlines()) and any(line.split()[:3] == ["groq", "kappa", "100"] for line in out.splitlines())
    assert "Best beyond luck: groq (kappa 100)" in out and "WARNING" not in out and "%" not in out


def test_a_judge_that_says_yes_to_everything_is_shown_as_no_better_than_luck(judge_check, monkeypatch, capsys):
    cal.calibrate(argparse.Namespace(judge="claude"), ask_fn=lazy_ask)
    out = capsys.readouterr().out
    assert "Agrees most with you: claude (70 out of 100)" in out  # the old line stays
    assert "kappa    0 (no better than luck)" in out and "No judge is better than luck" in out


def test_noun_is_plural_except_for_one():
    assert ag.noun(1, "answer") == "answer" and ag.noun(0, "answer") == "answers" and ag.noun(3, "question") == "questions"


def test_the_table_widens_for_a_long_name_so_the_columns_stay_in_line():
    lines = ag.table_lines("Title", [("a very long name of a checker (supported)", KNOWN), ("short", KNOWN)])
    assert len(lines[1]) == len(lines[2]) == len(lines[3])
