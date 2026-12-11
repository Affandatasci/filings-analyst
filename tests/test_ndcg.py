"""Tests for turn 7: nDCG, how high in the list the evidence pages sit. Free: no Claude call, no key, no model.

Run from the project folder:
    python -m pytest -q tests\\test_ndcg.py
"""
import contextlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from bot.answer import Answer  # noqa: E402
from evals import ndcg, report, run_eval  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402
from retrieval.search import Hit  # noqa: E402

DOC = "3M_2018_10K"
A, B, C, X, Y = (DOC, 60), (DOC, 61), (DOC, 62), (DOC, 90), (DOC, 91)
PERCENT = chr(37)  # the printed output of these commands has no percent sign
BANNED_WORD = r"\b" + "ro" + r"ws?\b"


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FILTER_MODE", "off")


def piece(pair):
    return {"doc": pair[0], "page": pair[1], "piece": 1, "score": 0.5}


def item(case_id, ranked, wanted, reasoning="Numerical reasoning", doc_type="10K", answered=True):
    return {
        "id": case_id, "reasoning_type": reasoning, "doc_type": doc_type, "evidence": [list(pair) for pair in wanted], "error": "",
        "answer": {"pieces": [piece(pair) for pair in ranked]} if answered else None,
    }


# ---------- the arithmetic ----------

def test_the_discount_gets_smaller_with_the_place():
    assert ndcg.discount(1) == 1.0
    assert ndcg.discount(2) == pytest.approx(1 / math.log2(3)) and round(100 * ndcg.discount(2)) == 63
    assert round(100 * ndcg.discount(5)) == 39
    assert all(ndcg.discount(place) > ndcg.discount(place + 1) for place in range(1, 20))


def test_one_evidence_page_scores_by_its_place():
    assert ndcg.ndcg_at_k([A, B, C], [A]) == 1.0
    assert ndcg.ndcg_at_k([B, A, C], [A]) == pytest.approx(ndcg.discount(2))
    assert ndcg.ndcg_at_k([B, C, A], [A]) == pytest.approx(ndcg.discount(3))
    assert ndcg.ndcg_at_k([B, C], [A]) == 0.0
    assert ndcg.ndcg_at_k([], [A]) == 0.0


def test_no_wanted_page_means_no_score_not_zero():
    assert ndcg.ndcg_at_k([A, B], []) is None
    assert ndcg.ndcg_at_k([], []) is None


def test_two_evidence_pages_are_set_against_the_best_order():
    assert ndcg.ndcg_at_k([A, B, X], [A, B]) == 1.0
    assert ndcg.ndcg_at_k([B, A, X], [A, B]) == 1.0  # the order of the two wanted pages among themselves does not matter
    assert ndcg.ndcg_at_k([X, A, B], [A, B]) == pytest.approx((ndcg.discount(2) + ndcg.discount(3)) / (ndcg.discount(1) + ndcg.discount(2)))
    assert ndcg.ndcg_at_k([A, X, Y], [A, B]) == pytest.approx(ndcg.discount(1) / (ndcg.discount(1) + ndcg.discount(2)))


def test_a_page_is_counted_once_even_when_two_pieces_of_it_are_in_the_list():
    assert ndcg.ndcg_at_k([A, A, A], [A]) == 1.0
    twice = ndcg.ndcg_at_k([A, A, B], [A, B])
    assert twice == pytest.approx((ndcg.discount(1) + ndcg.discount(3)) / (ndcg.discount(1) + ndcg.discount(2)))
    assert 0 <= twice <= 1


def test_the_score_never_leaves_zero_to_one():
    for ranked in ([A], [X, A], [A, B, C], [C, B, A, X, Y], [X, Y]):
        for wanted in ([A], [A, B], [A, B, C]):
            assert 0 <= ndcg.ndcg_at_k(ranked, wanted) <= 1
            assert 0 <= ndcg.ndcg_at_k(ranked, wanted, 2) <= 1


def test_k_cuts_the_list():
    assert ndcg.ndcg_at_k([X, Y, A], [A], k=2) == 0.0
    assert ndcg.ndcg_at_k([X, Y, A], [A], k=3) == pytest.approx(ndcg.discount(3))
    assert ndcg.ndcg_at_k([A, B], [A, B], k=1) == 1.0  # the best order is also cut at k, so a full score stays possible
    assert ndcg.first_place([X, Y, A], [A], k=2) is None


def test_first_place():
    assert ndcg.first_place([A, B], [A]) == 1
    assert ndcg.first_place([X, B, A], [A, B]) == 2
    assert ndcg.first_place([X, Y], [A]) is None
    assert ndcg.first_place([], [A]) is None


# ---------- one saved run ----------

def test_score_run_scores_the_answered_questions_and_leaves_out_the_rest():
    run = {"cases": [
        item("financebench_id_00001", [A, B], [A]),
        item("financebench_id_00002", [], [A], answered=False),  # an error: no answer
        item("financebench_id_00003", [X, A], [A], reasoning="Logical reasoning", doc_type="10Q"),
        item("financebench_id_00004", [A], []),  # no evidence page is known
    ]}
    results = ndcg.score_run(run)
    assert [result["id"] for result in results] == ["financebench_id_00001", "financebench_id_00003"]
    assert results[0]["ndcg"] == 1.0 and results[0]["place"] == 1 and results[0]["pieces"] == 2
    assert results[1]["ndcg"] == pytest.approx(ndcg.discount(2)) and results[1]["place"] == 2
    assert results[1]["reasoning_type"] == "Logical reasoning" and results[1]["doc_type"] == "10Q"
    assert ndcg.score_run({"cases": []}) == []
    assert ndcg.score_run({}) == []


def test_score_run_with_k():
    run = {"cases": [item("financebench_id_00001", [X, A], [A])]}
    assert ndcg.score_run(run, k=1)[0]["ndcg"] == 0.0 and ndcg.score_run(run, k=1)[0]["place"] is None
    assert ndcg.score_run(run, k=2)[0]["place"] == 2


def results_for(values):
    return [{"id": f"financebench_id_{number:05d}", "ndcg": value, "place": place, "pieces": 5, "reasoning_type": reasoning, "doc_type": doc_type}
            for number, (value, place, reasoning, doc_type) in enumerate(values, start=1)]


def test_summarize_counts_places_groups_and_the_lowest_questions():
    results = results_for([
        (1.0, 1, "Numerical reasoning", "10K"), (1.0, 1, "Numerical reasoning", "10K"), (ndcg.discount(2), 2, "Numerical reasoning", "10K"),
        (ndcg.discount(4), 4, "Numerical reasoning", "10Q"), (0.0, None, "Logical reasoning", "10Q"), (0.0, None, "", "10K"),
    ])
    run = {"tag": "base", "split": "test", "settings": {"mode": "plain"}, "cases": [{}] * 8}
    summary = ndcg.summarize(results, run, None, name="base_test")
    assert summary["run"] == "base_test" and summary["split"] == "test" and summary["mode"] == "plain" and summary["k"] is None
    assert summary["questions"] == 6 and summary["unanswered"] == 2
    assert summary["place_1"] == 2 and summary["top_3"] == 3 and summary["missing"] == 2
    assert summary["ndcg"] == pytest.approx(round(100 * (1 + 1 + ndcg.discount(2) + ndcg.discount(4)) / 6, 1))
    reasoning = summary["groups"]["reasoning_type"]
    assert reasoning["Numerical reasoning"]["questions"] == 4 and reasoning["Numerical reasoning"]["rough"] is False
    assert reasoning["Logical reasoning"]["rough"] is True and "unknown" in reasoning  # a missing label is called unknown
    assert list(reasoning)[0] == "Numerical reasoning"  # the biggest group first
    assert summary["groups"]["doc_type"]["10K"]["questions"] == 4
    assert [entry["id"] for entry in summary["lowest"]][:2] == ["00005", "00006"] and summary["lowest"][0]["place"] is None and len(summary["lowest"]) == 5
    assert json.loads(json.dumps(summary)) == summary  # plain data only


def test_summarize_an_empty_list_does_not_divide_by_zero():
    summary = ndcg.summarize([], {"cases": []}, None, name="x")
    assert summary["questions"] == 0 and summary["ndcg"] == 0.0 and summary["lowest"] == []
    assert "nothing to score" in " ".join(ndcg.lines_for(summary))


def test_the_lines_use_out_of_100_and_no_percent_sign_and_no_banned_word():
    results = results_for([(1.0, 1, "Numerical reasoning", "10K"), (0.5, 3, "Logical reasoning", "10Q"), (0.0, None, "Logical reasoning", "10K")])
    summary = ndcg.summarize(results, {"settings": {"mode": "plain"}, "cases": [{}] * 4}, 3, name="x")
    text = "\n".join(ndcg.lines_for(summary))
    assert "out of 100" in text and "only the first 3 pieces count" in text and "1 question has no answer (an error) and is left out." in text
    assert PERCENT not in text and not re.search(BANNED_WORD, text, re.I) and chr(8212) not in text
    assert "By reasoning type" in text and "By document type" in text and "Lowest:" in text and "not in the list" in text
    assert "agent run" not in text
    agent = ndcg.summarize(results, {"settings": {"mode": "agent"}, "cases": [{}] * 3}, None, name="x")
    assert "agent run" in "\n".join(ndcg.lines_for(agent))


def test_a_small_group_is_marked_rough():
    results = results_for([(1.0, 1, "Numerical reasoning", "10K"), (1.0, 1, "Logical reasoning", "10K")])
    text = "\n".join(ndcg.lines_for(ndcg.summarize(results, {"cases": [{}] * 2}, None, name="x")))
    assert "rough" in text


# ---------- finding and saving ----------

def write_run(name, cases=(), age=0):
    folder = report.runs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({"tag": path.stem, "split": "test", "settings": {"mode": "plain"}, "cases": list(cases)}), encoding="utf-8")
    if age:
        stamp = path.stat().st_mtime - age
        os.utime(path, (stamp, stamp))
    return path


def test_find_run_takes_the_newest_or_the_named_one():
    old = write_run("old_test.json", age=100)
    new = write_run("new_test.json")
    assert ndcg.find_run(None) == new and ndcg.find_run("") == new
    assert ndcg.find_run("old_test") == old and ndcg.find_run("old_test.json") == old
    assert ndcg.find_run(str(old)) == old


def test_find_run_says_what_is_there_when_the_name_is_wrong():
    write_run("a_test.json")
    write_run("b_test.json")
    with pytest.raises(SystemExit) as caught:
        ndcg.find_run("nope")
    assert "no run file 'nope'" in str(caught.value) and "a_test" in str(caught.value) and "b_test" in str(caught.value)


def test_find_run_with_no_run_at_all_says_how_to_make_one():
    with pytest.raises(SystemExit, match="There is no run yet"):
        ndcg.find_run(None)
    with pytest.raises(SystemExit, match="none yet"):
        ndcg.find_run("x")


def test_save_summary_writes_numbers_only_and_names_the_cut():
    results = results_for([(1.0, 1, "Numerical reasoning", "10K")])
    full = ndcg.summarize(results, {"cases": [{}]}, None, name="base_test")
    cut = ndcg.summarize(results, {"cases": [{}]}, 3, name="base_test")
    first = ndcg.save_summary(full, "x/base_test.json")
    second = ndcg.save_summary(cut, "x/base_test.json")
    assert first.name == "ndcg_base_test.json" and second.name == "ndcg_base_test_k3.json" and first != second
    assert json.loads(first.read_text(encoding="utf-8"))["k"] is None and json.loads(second.read_text(encoding="utf-8"))["k"] == 3


# ---------- the command, from a real saved run ----------

def make_case(number):
    return Case(
        id=f"financebench_id_{number:05d}", split="test", company="3M", doc=DOC, doc_type="10K", question_type="metrics-generated",
        reasoning_type="Numerical reasoning", question=f"What was the capex in case {number}?", answer="$1,577 million", justification="",
        evidence=(Evidence(page=60, text="evidence text"),),
    )


def make_hit(page):
    return Hit(score=0.5, doc=DOC, company="3M", year=2018, period="FY", type="10K", page=page, piece=1, text=f"Text of page {page}.", source="real", access="public")


PAGES = {1: [60, 61], 2: [61, 60], 3: [61, 62]}  # case 1: the evidence is at place 1, case 2: at place 2, case 3: not in the list


def fake_bot(question):
    number = int(re.search(r"case (\d+)\?", question).group(1))
    return Answer(question=question, answer="Capex was 1,577 million dollars.", citations=[{"doc": DOC, "page": 60}], found=True,
                  hits=[make_hit(page) for page in PAGES[number]], tokens_in=2000, tokens_out=100, cost_cents=0.03, seconds=0.1, calls=1,
                  format_ok=True, prompt="bot_v1", model="test")


def make_saved_run(monkeypatch, tag="nd"):
    cases = [make_case(number) for number in (1, 2, 3)]
    monkeypatch.setattr(run_eval, "load_cases", lambda split=None: [case for case in cases if split in (None, case.split)])
    with contextlib.redirect_stdout(io.StringIO()):
        run_eval.main(["--split", "test", "--tag", tag, "--no-judge"], answer_fn=fake_bot, judge_fn=None)
    return report.runs_dir() / f"{tag}_test.json"


def run_main(argv):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        summary = ndcg.main(argv)
    return summary, buffer.getvalue()


def test_the_command_scores_a_real_saved_run_and_saves_numbers_only(monkeypatch):
    path = make_saved_run(monkeypatch)
    summary, out = run_main(["--run", "nd_test"])
    assert summary["questions"] == 3 and summary["place_1"] == 1 and summary["top_3"] == 2 and summary["missing"] == 1
    assert summary["ndcg"] == pytest.approx(round(100 * (1 + ndcg.discount(2) + 0) / 3, 1))
    assert "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents" in out and "out of 100" in out and "Saved:" in out
    saved = Path(config.RESULTS_DIR) / "ndcg_nd_test.json"
    text = saved.read_text(encoding="utf-8")
    assert json.loads(text)["questions"] == 3 and "What was the capex" not in text and "$1,577 million" not in text
    assert path.exists() and PERCENT not in out


def test_the_newest_run_is_the_default_and_no_save_writes_nothing(monkeypatch):
    make_saved_run(monkeypatch)
    summary, out = run_main(["--no-save"])
    assert summary["run"] == "nd_test" and "Saved:" not in out and not list(Path(config.RESULTS_DIR).glob("ndcg_*.json"))


def test_k_cuts_the_list_in_the_command(monkeypatch):
    make_saved_run(monkeypatch)
    summary, out = run_main(["--run", "nd_test", "--k", "1"])
    assert summary["k"] == 1 and summary["place_1"] == 1 and summary["missing"] == 2 and summary["ndcg"] == pytest.approx(33.3)
    assert "only the first 1 pieces count" in out and (Path(config.RESULTS_DIR) / "ndcg_nd_test_k1.json").exists()


def test_a_k_below_one_is_refused():
    with pytest.raises(SystemExit, match="--k must be 1 or more"):
        ndcg.main(["--k", "0"])


def test_a_run_with_nothing_to_score_says_so_and_saves_nothing():
    write_run("empty_test.json", cases=[item("financebench_id_00001", [], [A], answered=False)])
    summary, out = run_main(["--run", "empty_test"])
    assert summary["questions"] == 0 and "nothing to score" in out and not list(Path(config.RESULTS_DIR).glob("ndcg_*.json"))


def test_a_file_that_is_not_a_run_is_refused_with_a_plain_sentence(tmp_path):
    bad = tmp_path / "not_a_run.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a run file"):
        ndcg.main(["--run", str(bad)])
