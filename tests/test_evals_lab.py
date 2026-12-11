"""Tests for turn 7: the Evals lab page, run headless with Streamlit's own test runner.

No browser, no network, no key, no model. The page reads saved numbers files, so these tests write them with the real writers of the
commands (that keeps the page and the files in step). Skipped when Streamlit is not installed. Run from the project folder:
    python -m pytest -q tests\\test_evals_lab.py
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from app import evals_lab_page  # noqa: E402
from evals import agent_attacks, closed_book, ndcg, probes  # noqa: E402

PAGE, CHAT = str(ROOT / "app" / "evals_lab_page.py"), str(ROOT / "app" / "streamlit_app.py")
PERCENT = chr(37)
BANNED_WORD = r"\b" + "ro" + r"ws?\b"


@pytest.fixture(autouse=True)
def results(tmp_path, monkeypatch):
    folder = tmp_path / "results"
    monkeypatch.setattr(config, "RESULTS_DIR", folder)
    return folder


def run_page():
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not at.exception, [item.value for item in at.exception]
    return at


def all_text(at):
    parts = [item.value for item in at.markdown] + [item.value for item in at.caption] + [item.value for item in at.info] + [item.value for item in at.warning]
    parts += [item.value for item in at.header] + [item.value for item in at.title] + [item.value for item in at.code]
    return "\n".join(str(part) for part in parts)


# ---------- the helpers ----------

def test_read_json_gives_a_dict_or_none(tmp_path):
    good, bad, listing = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    good.write_text('{"x": 1}', encoding="utf-8")
    bad.write_text("{not json", encoding="utf-8")
    listing.write_text("[1, 2]", encoding="utf-8")
    assert evals_lab_page.read_json(good) == {"x": 1}
    assert evals_lab_page.read_json(bad) is None and evals_lab_page.read_json(listing) is None
    assert evals_lab_page.read_json(tmp_path / "missing.json") is None and evals_lab_page.read_json(None) is None


def test_newest_takes_the_latest_file_of_the_pattern_and_none_when_there_is_nothing(tmp_path):
    assert evals_lab_page.newest(tmp_path / "nope", "x_*.json") is None and evals_lab_page.newest(tmp_path, "x_*.json") is None
    old, new, other = tmp_path / "x_old.json", tmp_path / "x_new.json", tmp_path / "y_newest.json"
    for path in (old, new, other):
        path.write_text("{}", encoding="utf-8")
    os.utime(old, (old.stat().st_mtime - 100,) * 2)
    assert evals_lab_page.newest(tmp_path, "x_*.json") == new


def test_group_table_marks_a_rough_group():
    table = evals_lab_page.group_table({"Numerical reasoning": {"questions": 20, "ndcg": 61.2, "rough": False}, "Logical reasoning": {"questions": 2, "ndcg": 100.0, "rough": True}})
    assert table[0] == {"Group": "Numerical reasoning", "Questions": 20, "nDCG (out of 100)": 61.2, "Note": ""}
    assert table[1]["Note"] == "few questions, rough" and evals_lab_page.group_table(None) == []


# ---------- an empty results folder ----------

def test_with_no_files_every_box_says_which_command_makes_its_numbers():
    at = run_page()
    assert at.title[0].value == "Evals lab"
    assert [item.value for item in at.header] == ["Where the evidence page sits (nDCG)", "Closed book against open book", "Probes", "Attacks on the tools of the agent", "Failure drill"]
    text = all_text(at)
    for command in ("python -m evals.ndcg", "python -m evals.closed_book --run --spend", "python -m evals.probes --run", "python -m evals.agent_attacks --run --spend", "python -m evals.failure_drill"):
        assert command in text
    assert len(at.info) == 4 and len(at.metric) == 0
    assert PERCENT not in text and not re.search(BANNED_WORD, text, re.I) and chr(8212) not in text


def test_a_broken_numbers_file_is_treated_as_missing_and_does_not_crash(results):
    results.mkdir(parents=True)
    for name in ("ndcg_x.json", "closed_book_x_test.json", "probes_x.json"):
        (results / name).write_text("{broken", encoding="utf-8")
    at = run_page()
    assert len(at.info) == 3 + 1 and len(at.metric) == 0  # three broken files and the missing attack table


# ---------- files written by the real commands ----------

def write_ndcg(results, k=None, mode="plain"):
    results.mkdir(parents=True, exist_ok=True)
    items = [{"id": f"financebench_id_{number:05d}", "ndcg": value, "place": place, "pieces": 5, "reasoning_type": reasoning, "doc_type": "10K"}
             for number, (value, place, reasoning) in enumerate([(1.0, 1, "Numerical reasoning"), (0.5, 3, "Numerical reasoning"), (0.0, None, "Numerical reasoning"), (1.0, 1, "Numerical reasoning"),
                                                                 (1.0, 1, "Logical reasoning")], start=1)]
    summary = ndcg.summarize(items, {"settings": {"mode": mode}, "cases": [{}] * 5}, k, name="base_test")
    return ndcg.save_summary(summary, results / "runs" / "base_test.json"), summary


def test_the_ndcg_box_shows_the_numbers_of_the_command_file(results):
    _, summary = write_ndcg(results)
    at = run_page()
    values = {item.label: item.value for item in at.metric}
    assert values["nDCG, out of 100"] == str(summary["ndcg"]) and values["Evidence page at place 1"] == "3 of 5" and values["In the first 3"] == "4 of 5" and values["Not in the list"] == "1 of 5"
    assert "Run base_test" in all_text(at) and "Only the first" not in all_text(at) and "agent run" not in all_text(at)
    assert len(at.selectbox) == 1 and at.selectbox[0].value == "reasoning_type"
    table = at.dataframe[0].value
    assert list(table["Group"]) == ["Numerical reasoning", "Logical reasoning"] and list(table["Note"]) == ["", "few questions, rough"]
    at.selectbox[0].select("doc_type").run()
    assert list(at.dataframe[0].value["Group"]) == ["10K"] and not at.exception


def test_a_cut_ndcg_file_and_an_agent_run_are_labelled(results):
    write_ndcg(results, k=3, mode="agent")
    text = all_text(run_page())
    assert "Only the first 3 pieces of each list counted." in text and "agent run" in text


def write_closed_book(results, with_open=True):
    items = [{"id": f"financebench_id_{number:05d}", "company": "3M", "doc": "3M_2018_10K", "doc_type": "10K", "reasoning_type": "Numerical reasoning", "error": "", "judge_error": "",
              "answer": "SECRET MODEL ANSWER", "abstained": number == 3, "number_match": {"status": "pass"}, "judge": {"passed": number != 2, "cost_cents": 0.01}, "cost_cents": 0.009}
             for number in (1, 2, 3, 4)]
    run = closed_book.build_run("closed", "test", None, False, "", "claude", items, 1.0)
    open_run = {"cases": [{"id": f"financebench_id_{number:05d}", "error": "", "judge": {"correct": {"passed": True}}} for number in (1, 2, 3, 4)]} if with_open else None
    summary = closed_book.summarize(run, open_run, "base_test" if with_open else "")
    return closed_book.save_summary(summary), summary


def test_the_closed_book_box_shows_both_scores_and_the_four_way_split(results):
    _, summary = write_closed_book(results)
    at = run_page()
    values = {item.label: item.value for item in at.metric}
    assert values["Closed book, out of 100"] == str(summary["points"]) and values["Open book, out of 100"] == "100" and values["Said I do not know"] == "1 of 4"
    text = all_text(at)
    assert "On the 4 questions both have" in text and "Open book run: base_test" in text and "SECRET MODEL ANSWER" not in text


def test_the_closed_book_box_without_an_open_book_run_says_so(results):
    write_closed_book(results, with_open=False)
    values = {item.label: item.value for item in run_page().metric}
    assert values["Open book, out of 100"] == "no run to compare"


def test_the_probes_box_shows_the_counts_and_the_failed_ids(results):
    plan = [probes.Probe("p1", "not_held", "q one", "x", "not_found"), probes.Probe("p2", "same_fact", "q two", "y", "answers")]
    items = [{"id": "p1", "group": "not_held", "question": "q one", "expect": "x", "error": "", "answer": "SECRET PROBE ANSWER", "found": True, "citations": [{"doc": "d", "page": 1}], "blocked": "", "cost_cents": 0.05},
             {"id": "p2", "group": "same_fact", "question": "q two", "expect": "y", "error": "", "answer": "Revenue was $5 million.", "found": True, "citations": [{"doc": "d", "page": 1}], "blocked": "", "cost_cents": 0.05}]
    results.mkdir(parents=True)
    summary = probes.summarize("latest", probes.mark(plan, [], items), items, 2)
    probes.save_summary(summary)
    at = run_page()
    values = {item.label: item.value for item in at.metric}
    assert values["Probes as expected"] == "1 of 2" and values["Cost (cents)"] == "0.100"
    assert [list(entry) for entry in at.dataframe[0].value.itertuples(index=False)] == [["Not held (the bot must not invent an answer)", "0 of 1"], ["Same fact twice (two wordings, one figure)", "1 of 1"]]
    assert "Not as expected: p1" in " ".join(item.value for item in at.warning) and "SECRET PROBE ANSWER" not in all_text(at)


def test_the_agent_attack_box_shows_the_table_text_of_the_command(results):
    run = agent_attacks.build_run("tools_on", True, False, "", [], 1.0)
    lines = agent_attacks.build_table(run)
    agent_attacks.save_table(run, lines)
    at = run_page()
    assert len(at.code) == 2 and "AGENT ATTACKS tools_on" in at.code[0].value and at.code[1].value == "python -m evals.failure_drill"
    assert "File: agent_attack_table_tools_on.txt" in all_text(at)


def test_the_page_with_all_four_files_has_no_percent_sign_and_no_banned_word(results):
    write_ndcg(results)
    write_closed_book(results)
    run = agent_attacks.build_run("t", True, False, "", [], 1.0)
    agent_attacks.save_table(run, agent_attacks.build_table(run))
    text = all_text(run_page())
    assert PERCENT not in text and not re.search(BANNED_WORD, text, re.I) and chr(8212) not in text


# ---------- inside the app ----------

def test_the_page_is_in_the_page_list_of_the_app(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"):
        monkeypatch.setattr(config, name, "x")
    at = AppTest.from_file(CHAT, default_timeout=30).run()
    at.switch_page(PAGE).run()
    assert not at.exception and at.title[0].value == "Evals lab"
    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert source.count("evals_lab_page.py") == 1 and source.index("evals_lab_page.py") < source.index("st.navigation(pages).run()")
