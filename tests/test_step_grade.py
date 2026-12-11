"""Tests for turn 6: grading every step of the agent (python -m evals.step_grade) and the two new fields of the agent's step log.

No network, no key, no model: a fake Claude and a fake search stand in. Run from the project folder:
    python -m pytest -q tests\\test_step_grade.py
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import config  # noqa: E402
from bot import agent, llm  # noqa: E402
from evals import step_grade as sg  # noqa: E402
from retrieval.search import Hit  # noqa: E402

DOC = "3M_2018_10K"
GOLD = {(DOC, 60)}


@pytest.fixture(autouse=True)
def clean_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def event(step, tool, pages=(), ok=True, **more):
    base = {"stage": "agent", "step": step, "tool": tool, "args": {}, "ok": ok, "valid": True, "repeat": False, "refused": False,
            "pieces": len(pages), "error": "", "pages": [list(page) for page in pages], "result": ""}
    base.update(more)
    return base


def item(number, events, answer="Capex was 1,577 million dollars.", pieces=((DOC, 60),), cites=((DOC, 60),), evidence=((DOC, 60),), correct=True, cost=0.2, stop="answered"):
    return {
        "id": f"financebench_id_{number:05d}", "error": "", "evidence": [list(page) for page in evidence],
        "answer": {
            "answer": answer, "citations": [{"doc": doc, "page": page} for doc, page in cites],
            "pieces": [{"doc": doc, "page": page, "piece": 1, "text": "text"} for doc, page in pieces],
            "events": events + [{"stage": "agent_stop", "reason": stop, "steps": len(events)}], "cost_cents": cost,
        },
        "judge": None if correct is None else {"correct": {"passed": correct}},
    }


# ---------- one step ----------

def test_a_search_or_page_step_is_useful_when_it_returns_an_evidence_page():
    assert sg.grade_step(event(1, "search_filings", [(DOC, 59), (DOC, 60)]), GOLD, "")[0] == "useful"
    assert sg.grade_step(event(1, "read_page", [(DOC, 60)]), GOLD, "")[0] == "useful"
    assert sg.grade_step(event(1, "search_filings", [(DOC, 12)]), GOLD, "")[0] == "missed"
    assert sg.grade_step(event(1, "search_filings", [("Other_2018_10K", 60)]), GOLD, "")[0] == "missed"  # the same page number in another file is not evidence
    assert sg.grade_step(event(1, "search_filings", []), GOLD, "")[0] == "empty"


def test_a_step_that_broke_a_rule_or_failed_is_not_graded_for_use():
    assert sg.grade_step(event(2, "search_filings", [(DOC, 60)], repeat=True, ok=False), GOLD, "")[0] == "repeated"
    assert sg.grade_step(event(2, "search_filings", valid=False, ok=False), GOLD, "")[0] == "invalid"
    assert sg.grade_step(event(2, "read_page", ok=False, refused=True), GOLD, "")[0] == "refused"
    grade, note = sg.grade_step(event(2, "read_page", ok=False, error="no such page"), GOLD, "")
    assert grade == "failed" and "no such page" in note


def test_a_calculation_is_used_when_its_number_is_in_the_answer():
    assert sg.grade_step(event(1, "calculate", result="0.262833"), GOLD, "The ratio was 0.26.")[0] == "used"
    assert sg.grade_step(event(1, "calculate", result="1577"), GOLD, "Capex was 1.6 billion dollars.")[0] == "used"
    assert sg.grade_step(event(1, "calculate", result="42"), GOLD, "The ratio was 0.26.")[0] == "unused"
    assert sg.grade_step(event(1, "calculate", result=""), GOLD, "The ratio was 0.26.")[0] == "unused"
    assert sg.used_in_answer("not a number", "0.26") is False
    assert sg.grade_step(event(1, "list_documents"), GOLD, "")[0] == "info"


def test_a_step_of_an_old_run_has_no_pages_and_is_not_graded():
    old = {"stage": "agent", "step": 1, "tool": "search_filings", "args": {}, "ok": True, "valid": True, "repeat": False, "refused": False, "pieces": 3, "error": ""}
    assert sg.grade_step(old, GOLD, "")[0] == "not graded"
    assert sg.grade_step({**old, "tool": "calculate"}, GOLD, "")[0] == "not graded"


# ---------- one question and a whole run ----------

def three_questions():
    return [
        item(1, [event(1, "search_filings", [(DOC, 59), (DOC, 60)]), event(2, "calculate", result="0.2558"), event(3, "search_filings", [(DOC, 61)])], answer="The ratio was 0.26."),
        item(2, [event(1, "search_filings", [(DOC, 12)]), event(2, "search_filings", [(DOC, 12)], repeat=True, ok=False, error="repeat"), event(3, "read_page", ok=False, error="no such page")],
             pieces=((DOC, 12),), cites=(), correct=False),
        item(3, [], pieces=(), cites=(), correct=None, stop="answered"),
    ]


def test_a_question_is_graded_step_by_step_with_its_path_facts():
    one = sg.grade_item(three_questions()[0])
    assert [step["grade"] for step in one["steps"]] == ["useful", "used", "missed"]
    assert one["found"] and one["first"] == 1 and one["after"] == 1 and one["grounded"] is True and one["stop"] == "answered" and one["right"] is True
    two = sg.grade_item(three_questions()[1])
    assert [step["grade"] for step in two["steps"]] == ["missed", "repeated", "failed"]
    assert not two["found"] and two["first"] is None and two["grounded"] is None and two["right"] is False


def test_a_citation_to_a_page_no_step_returned_is_not_grounded():
    bad = item(4, [event(1, "search_filings", [(DOC, 60)])], cites=((DOC, 99),))
    assert sg.grade_item(bad)["grounded"] is False


def test_the_summary_counts_questions_steps_and_stops():
    graded = sg.grade_run({"cases": three_questions() + [{"id": "financebench_id_00009", "error": "boom", "answer": None}]})
    assert len(graded) == 3  # a question that ended in an error is left out
    total = sg.summarize(graded)
    assert total["questions"] == 3 and total["steps"] == 6 and total["found"] == 1 and total["found_at"][1] == 1 and total["no_tool"] == 1 and total["after"] == 1
    assert total["by_tool"]["search_filings"]["repeated"] == 1 and total["by_tool"]["calculate"]["used"] == 1
    assert total["cite_known"] == 1 and total["cite_grounded"] == 1


def test_the_report_says_it_in_plain_words():
    run = {"settings": {"mode": "agent"}, "cases": three_questions()}
    text = "\n".join(sg.report_lines("agent1_practice.json", run, sg.grade_run(run)))
    assert "3 questions, 6 steps" in text and "The evidence page was among the pages the agent was given: 1 of 3 questions." in text
    assert "First found by step 1: 1, step 2: 0" in text and "Answered without any tool: 1 of 3" in text
    assert "search_filings  4 steps: 1 useful, 2 missed, 1 repeated" in text and "calculate       1 step: 1 used" in text
    assert "Evidence never found: 00002, 00003." in text and "A step repeated an earlier call in: 00002." in text
    assert "%" not in text
    listing = "\n".join(sg.step_lines(sg.grade_run(run)))
    assert "step 1 search_filings: useful (3M_2018_10K p60 is an evidence page)" in listing


def test_a_run_made_before_turn_6_is_reported_as_not_graded():
    old_event = {"stage": "agent", "step": 1, "tool": "search_filings", "ok": True, "valid": True, "repeat": False, "refused": False, "pieces": 3, "error": ""}
    run = {"settings": {"mode": "agent"}, "cases": [item(1, [old_event])]}
    text = "\n".join(sg.report_lines("old.json", run, sg.grade_run(run)))
    assert "made before turn 6" in text and "1 not graded" in text


def test_a_plain_run_has_no_steps():
    run = {"settings": {"mode": "plain"}, "cases": [item(1, [])]}
    assert "No question has an agent step" in "\n".join(sg.report_lines("base.json", run, sg.grade_run(run)))
    assert "no answered question" in "\n".join(sg.report_lines("none.json", {"cases": []}, []))


def test_the_agent_run_is_put_next_to_a_plain_run_of_the_same_questions():
    agent_run = {"cases": three_questions()}
    plain_run = {"cases": [item(1, [], cost=0.06), item(2, [], pieces=((DOC, 12),), cites=(), correct=False, cost=0.06), item(7, [])]}
    lines = sg.against_lines(sg.grade_run(agent_run), sg.grade_run(plain_run), "agent.json", "plain.json")
    text = "\n".join(lines)
    assert "the same 2 questions" in text and "evidence page found: plain 1 of 2, agent 1 of 2" in text
    assert "answer right by the judge: plain 1 of 2, agent 1 of 2" in text and "plain 0.060 cents, agent 0.200 cents" in text
    assert "nothing to compare" in sg.against_lines(sg.grade_run(agent_run), [], "agent.json", "plain.json")[0]


# ---------- the command ----------

def write_run(name, mode, cases, age=0):
    folder = Path(config.RESULTS_DIR) / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({"tag": name, "settings": {"mode": mode}, "cases": cases}), encoding="utf-8")
    stamp = time.time() - age
    import os
    os.utime(path, (stamp, stamp))
    return path


def test_the_command_grades_the_newest_agent_run_and_costs_nothing(capsys):
    write_run("agent_old_practice.json", "agent", three_questions()[:1], age=500)
    write_run("agent_new_practice.json", "agent", three_questions(), age=100)
    write_run("plain_newest_practice.json", "plain", [item(1, [])], age=1)
    sg.main([])
    out = capsys.readouterr().out
    assert "CLAUDE COST: 0 cents" in out and "Step grading of agent_new_practice.json (mode agent): 3 questions" in out and "%" not in out


def test_the_command_with_a_list_and_a_plain_run(capsys):
    agent_path = write_run("agent1_practice.json", "agent", three_questions())
    plain_path = write_run("base_practice.json", "plain", [item(1, [], cost=0.06)])
    sg.main([str(agent_path), "--list", "--against", str(plain_path)])
    out = capsys.readouterr().out
    assert "00001: 3 steps, evidence found" in out and "Next to base_practice.json (the same 1 question):" in out


def test_without_an_agent_run_the_command_says_how_to_make_one():
    write_run("base_practice.json", "plain", [item(1, [])])
    with pytest.raises(SystemExit, match="--mode agent"):
        sg.main([])


# ---------- the agent's own step log (bot/agent.py) ----------

def test_the_step_log_records_the_pages_of_the_pieces_and_the_result_of_a_calculation():
    hits = [SimpleNamespace(doc=DOC, page=60), SimpleNamespace(doc=DOC, page=60), SimpleNamespace(doc=DOC, page=61)]
    log = agent.Step("search_filings", {"query": "q"}, "text", True, hits, []).log(1)
    assert log["pages"] == [[DOC, 60], [DOC, 61]] and log["pieces"] == 3 and log["result"] == ""
    calc = agent.Step("calculate", {"expression": "3 / 4"}, "3 / 4 = 0.75", True, [], []).log(2)
    assert calc["result"] == "0.75" and calc["pages"] == []
    assert agent.Step("calculate", {"expression": "3 / 0"}, "ERROR: division by zero", False, [], [], error="division by zero").log(3)["result"] == ""
    many = [SimpleNamespace(doc=DOC, page=number) for number in range(30)]
    assert len(agent.Step("search_filings", {}, "t", True, many, []).log(1)["pages"]) == agent.KEEP_PAGES


def test_an_agent_run_leaves_a_log_that_step_grade_can_read():
    hit = Hit(score=0.5, doc=DOC, company="3M", year=2018, period="FY", type="10K", page=60, piece=1, text="Capex was 1,577 million.", source="real", access="public")
    replies = iter([
        '{"tool": "search_filings", "args": {"query": "capex"}}',
        '{"tool": "calculate", "args": {"expression": "1577 / 6000"}}',
        '{"answer": "The ratio was 0.26.", "citations": [{"doc": "3M_2018_10K", "page": 60}], "found": true}',
    ])

    def ask(system, user, max_tokens=500):
        return llm.Reply(next(replies), 1000, 50, 0.01, 0.1, "claude-test", "end_turn", 1)

    result = agent.run_agent("What was the ratio?", role=None, ask_fn=ask, search_fn=lambda query, **options: [hit])
    record = result.to_dict(include_text=True)
    graded = sg.grade_item({"id": "financebench_id_00001", "error": "", "evidence": [[DOC, 60]], "answer": record, "judge": None})
    assert [step["grade"] for step in graded["steps"]] == ["useful", "used"]
    assert graded["found"] and graded["first"] == 1 and graded["grounded"] is True and graded["stop"] == "answered"
    assert agent.check_path(result) == []  # the path checks of turn 1 still pass
