"""Tests for turn 7: the closed-book test (the same questions with no filing text).

No network, no key, no model: a fake Claude and a fake judge stand in. Run from the project folder:
    python -m pytest -q tests\\test_closed_book.py
"""
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from bot import llm  # noqa: E402
from evals import closed_book, judge, report, run_eval  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402

DOC = "3M_2018_10K"
PERCENT = chr(37)
BANNED_WORD = r"\b" + "ro" + r"ws?\b"
RIGHT = "Capex was 1,577 million dollars."
WRONG = "Capex was 900 million dollars."
UNSURE = "I do not know."


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "JUDGE_MODEL", "claude", raising=False)


def make_case(number, split="test"):
    return Case(
        id=f"financebench_id_{number:05d}", split=split, company="3M", doc=DOC, doc_type="10K", question_type="metrics-generated",
        reasoning_type="Numerical reasoning", question=f"What was the capex in case {number}?", answer="$1,577 million", justification="",
        evidence=(Evidence(page=60, text="evidence text"),),
    )


def patch_cases(monkeypatch, count=3, split="test"):
    cases = [make_case(number, split) for number in range(1, count + 1)]
    monkeypatch.setattr(closed_book, "load_cases", lambda name: [case for case in cases if case.split == name])
    return cases


def reply(text, cost=0.009):
    return llm.Reply(text=text, tokens_in=300, tokens_out=20, cost_cents=cost, seconds=0.1, model="test", stop_reason="end_turn", tries=1)


class Asker:
    """A fake llm.ask: it answers by the number in the question from a dict, and keeps every call."""

    def __init__(self, texts=None, default=RIGHT, errors=None, stop_at=None, stop_with=None):
        self.texts, self.default, self.errors, self.stop_at, self.stop_with, self.calls = texts or {}, default, errors or {}, stop_at, stop_with, []

    def __call__(self, system, user, max_tokens=500):
        self.calls.append((system, user, max_tokens))
        number = int(re.search(r"case (\d+)\?", user).group(1))
        if self.stop_at == len(self.calls):
            raise self.stop_with
        if number in self.errors:
            raise self.errors[number]
        return reply(self.texts.get(number, self.default))


def verdict(passed, cost=0.01):
    return judge.Verdict("correct", "correct_v2", "claude", passed, "made up", cost_cents=cost)


class Judge:
    """A fake judge_correct: right when the answer holds 1,577."""

    def __init__(self, error=None):
        self.calls, self.error = [], error

    def __call__(self, question, reference, answer, **options):
        self.calls.append((question, reference, answer, options))
        if self.error:
            raise self.error
        return verdict("1,577" in answer)


def main(argv, ask_fn=None, judge_fn=None):
    """closed_book.main with its printing captured. Returns (result, exit code or None, output, exit message)."""
    buffer, code, message, result = io.StringIO(), None, "", None
    with contextlib.redirect_stdout(buffer):
        try:
            result = closed_book.main(argv, ask_fn=ask_fn, judge_fn=judge_fn)
        except SystemExit as err:
            code = err.code if isinstance(err.code, int) else 1
            message = err.code if isinstance(err.code, str) else ""
    return result, code, buffer.getvalue(), message


# ---------- the price ----------

def test_the_estimate_adds_the_answer_and_the_judge_and_a_free_judge_costs_nothing():
    total, bot, judged = closed_book.estimate_cents(10, "claude")
    assert total == pytest.approx(bot + judged) and bot == pytest.approx(10 * llm.cost_cents(*closed_book.CLOSED_TOKENS))
    assert judged == pytest.approx(10 * llm.cost_cents(*run_eval.JUDGE_CORRECT_TOKENS))
    assert closed_book.estimate_cents(10, "groq")[2] == 0 and closed_book.estimate_cents(10, None)[2] == 0
    assert closed_book.estimate_cents(0, "claude")[0] == 0


def test_the_75_test_questions_cost_about_one_and_a_half_cents_and_need_spend():
    total = closed_book.estimate_cents(75, "claude")[0]
    assert 0.5 < total < 3 and total > run_eval.SPEND_FREE_CENTS


# ---------- reading an answer ----------

@pytest.mark.parametrize("text, expected", [
    ("I do not know.", True), ("I do not know", True), ("  i don't know", True), ("I dont know.", True), ("I don" + chr(8217) + "t know", True),
    ("Capex was 1,577 million dollars.", False), ("", False), (None, False), ("I do know it: 5 million.", False), ("Unknown", False),
])
def test_is_dont_know(text, expected):
    assert closed_book.is_dont_know(text) is expected


def test_right_of_the_order_of_trust():
    assert closed_book.right_of({"error": "RuntimeError: x"}) is None
    assert closed_book.right_of({"error": "", "abstained": True, "judge": {"passed": True}}) is False  # an "I do not know" is wrong
    assert closed_book.right_of({"error": "", "abstained": False, "judge": {"passed": True}, "number_match": {"status": "fail"}}) is True
    assert closed_book.right_of({"error": "", "abstained": False, "judge": {"passed": False}, "number_match": {"status": "pass"}}) is False
    assert closed_book.right_of({"error": "", "abstained": False, "judge": None, "number_match": {"status": "pass"}}) is True
    assert closed_book.right_of({"error": "", "abstained": False, "judge": None, "number_match": {"status": "fail"}}) is False
    assert closed_book.right_of({"error": "", "abstained": False, "judge": None, "number_match": {"status": "skip"}}) is None
    assert closed_book.right_of({"error": "", "abstained": False, "judge": None, "number_match": None}) is None


# ---------- the loop ----------

def test_run_closed_asks_with_no_filing_text_and_judges_the_answers():
    cases = [make_case(1), make_case(2)]
    asker, judging, lines = Asker(texts={2: WRONG}), Judge(), []
    items, stopped, _ = closed_book.run_closed(cases, "claude", say=lines.append, ask_fn=asker, judge_fn=judging)
    assert stopped == "" and [item["id"] for item in items] == [case.id for case in cases]
    assert [call[1] for call in asker.calls] == [case.question for case in cases]  # the question only, nothing else
    assert all(call[0] == closed_book.SYSTEM and call[2] == closed_book.MAX_TOKENS for call in asker.calls)
    assert "answer from memory only" in closed_book.SYSTEM and "I do not know" in closed_book.SYSTEM
    assert items[0]["judge"]["passed"] is True and items[1]["judge"]["passed"] is False
    assert items[0]["number_match"]["status"] == "pass" and items[1]["number_match"]["status"] == "fail"
    assert items[0]["cost_cents"] == pytest.approx(0.009) and len(judging.calls) == 2 and judging.calls[0][3] == {"model": "claude"}
    assert judging.calls[0][1] == "$1,577 million" and judging.calls[0][2] == RIGHT
    assert "right" in lines[0] and "wrong" in lines[1]


def test_an_i_do_not_know_is_not_judged_and_counts_as_wrong():
    asker, judging = Asker(default=UNSURE), Judge()
    items, _, _ = closed_book.run_closed([make_case(1)], "claude", say=lambda text: None, ask_fn=asker, judge_fn=judging)
    assert items[0]["abstained"] is True and items[0]["judge"] is None and judging.calls == []
    assert closed_book.right_of(items[0]) is False


def test_with_no_judge_the_number_check_decides_and_no_judge_call_is_made():
    judging = Judge()
    items, _, _ = closed_book.run_closed([make_case(1), make_case(2)], None, say=lambda text: None, ask_fn=Asker(texts={2: WRONG}), judge_fn=judging)
    assert judging.calls == [] and [closed_book.right_of(item) for item in items] == [True, False]


def test_a_failed_question_is_kept_with_its_error_and_the_run_goes_on():
    asker = Asker(errors={2: RuntimeError("Claude did not answer after 4 tries")})
    items, stopped, _ = closed_book.run_closed([make_case(number) for number in (1, 2, 3)], "claude", say=lambda text: None, ask_fn=asker, judge_fn=Judge())
    assert stopped == "" and items[1]["error"].startswith("RuntimeError: Claude did not answer") and items[1]["answer"] == ""
    assert closed_book.right_of(items[1]) is None and closed_book.right_of(items[2]) is True


def test_three_errors_one_after_another_stop_the_run_but_one_in_between_does_not():
    boom = RuntimeError("no key")
    items, stopped, _ = closed_book.run_closed([make_case(number) for number in range(1, 6)], "claude", say=lambda text: None,
                                               ask_fn=Asker(errors={1: boom, 2: boom, 3: boom}), judge_fn=Judge())
    assert len(items) == 3 and "3 errors one after another" in stopped
    items, stopped, _ = closed_book.run_closed([make_case(number) for number in range(1, 6)], "claude", say=lambda text: None,
                                               ask_fn=Asker(errors={1: boom, 2: boom, 4: boom}), judge_fn=Judge())
    assert len(items) == 5 and stopped == ""


def test_the_spend_fuse_on_a_question_stops_the_run_and_keeps_the_finished_ones():
    fuse = llm.BudgetStop("Spend fuse: made up")
    items, stopped, _ = closed_book.run_closed([make_case(number) for number in range(1, 5)], "claude", say=lambda text: None,
                                               ask_fn=Asker(stop_at=3, stop_with=fuse), judge_fn=Judge())
    assert len(items) == 2 and stopped == "Spend fuse: made up"


def test_the_spend_fuse_on_the_judge_keeps_the_answer_and_stops():
    items, stopped, _ = closed_book.run_closed([make_case(number) for number in range(1, 4)], "claude", say=lambda text: None,
                                               ask_fn=Asker(), judge_fn=Judge(error=llm.BudgetStop("Spend fuse: made up")))
    assert len(items) == 1 and items[0]["answer"] == RIGHT and items[0]["judge"] is None and stopped == "Spend fuse: made up"


def test_a_judge_that_fails_keeps_the_answer_and_the_run_goes_on():
    items, stopped, _ = closed_book.run_closed([make_case(1), make_case(2)], "claude", say=lambda text: None, ask_fn=Asker(),
                                               judge_fn=Judge(error=judge.JudgeError("the judge did not answer")))
    assert stopped == "" and len(items) == 2 and items[0]["judge_error"].startswith("JudgeError") and items[0]["answer"] == RIGHT
    assert closed_book.right_of(items[0]) is True  # the number check is still there


def test_ctrl_c_keeps_the_finished_questions():
    items, stopped, _ = closed_book.run_closed([make_case(number) for number in range(1, 5)], "claude", say=lambda text: None,
                                               ask_fn=Asker(stop_at=3, stop_with=KeyboardInterrupt()), judge_fn=Judge())
    assert len(items) == 2 and "Ctrl+C" in stopped


# ---------- the numbers ----------

def run_of(items, **settings):
    return closed_book.build_run("closed", "test", settings.get("limit"), settings.get("partial", False), "", settings.get("judge", "claude"), items, 1.0)


def item_of(case, text, passed=None, error="", abstained=False, status="pass"):
    return {
        "id": case.id, "company": case.company, "doc": case.doc, "doc_type": case.doc_type, "reasoning_type": case.reasoning_type, "error": error, "judge_error": "",
        "answer": text, "abstained": abstained, "number_match": {"status": status}, "judge": None if passed is None else verdict(passed).to_dict(), "cost_cents": 0.009,
    }


def open_case(case, right):
    return {"id": case.id, "error": "", "judge": {"correct": {"passed": right}}}


def test_summarize_counts_and_costs():
    cases = [make_case(number) for number in range(1, 6)]
    items = [item_of(cases[0], RIGHT, True), item_of(cases[1], WRONG, False), item_of(cases[2], UNSURE, abstained=True), item_of(cases[3], "", error="RuntimeError: x"),
             item_of(cases[4], RIGHT, True)]
    summary = closed_book.summarize(run_of(items))
    assert summary["questions"] == 5 and summary["errors"] == 1 and summary["of"] == 4 and summary["right"] == 2 and summary["points"] == 50
    assert summary["abstained"] == 1 and summary["open"] is None and summary["cost_cents"] == pytest.approx(5 * 0.009 + 3 * 0.01)
    assert json.loads(json.dumps(summary)) == summary


def test_the_comparison_with_an_open_book_run_splits_the_questions_four_ways():
    cases = [make_case(number) for number in range(1, 5)]
    items = [item_of(cases[0], RIGHT, True), item_of(cases[1], UNSURE, abstained=True), item_of(cases[2], RIGHT, True), item_of(cases[3], WRONG, False)]
    open_run = {"cases": [open_case(cases[0], True), open_case(cases[1], True), open_case(cases[2], False), open_case(cases[3], False)]}
    other = closed_book.summarize(run_of(items), open_run, "base_test")["open"]
    assert other["run"] == "base_test" and other["shared"] == 4 and other["both"] == 1 and other["only_open"] == 1 and other["only_closed"] == 1 and other["neither"] == 1
    assert other["open_right"] == 2 and other["closed_right"] == 2 and other["open_points"] == 50 and other["closed_points"] == 50


def test_a_question_that_failed_on_either_side_is_left_out_of_the_comparison():
    cases = [make_case(number) for number in range(1, 4)]
    items = [item_of(cases[0], RIGHT, True), item_of(cases[1], "", error="RuntimeError: x"), item_of(cases[2], RIGHT, True)]
    open_run = {"cases": [open_case(cases[0], True), open_case(cases[1], True), {"id": cases[2].id, "error": "RuntimeError: y"}]}
    assert closed_book.summarize(run_of(items), open_run, "x")["open"]["shared"] == 1


def text_of(summary):
    return "\n".join(closed_book.lines_for(summary))


def test_the_lines_say_what_the_gap_means():
    cases = [make_case(number) for number in range(1, 11)]
    mine = [item_of(case, RIGHT, True) for case in cases[:9]] + [item_of(cases[9], WRONG, False)]

    def lines(open_right, closed_items=mine):
        open_run = {"cases": [open_case(case, number < open_right) for number, case in enumerate(cases)]}
        return text_of(closed_book.summarize(run_of(closed_items), open_run, "base_test"))

    assert "The two scores are close" in lines(9)  # 9 of 10 open and 9 of 10 closed: no gap
    assert "The filings add something" in lines(10)  # 10 of 10 open and 9 of 10 closed: a gap of 10 points is not "close" any more
    far = lines(10, [item_of(case, UNSURE, abstained=True) for case in cases])
    assert "The filings add a lot" in far and "FinanceBench is public" in far


def test_a_question_right_from_memory_and_wrong_with_the_filings_is_pointed_out():
    cases = [make_case(1), make_case(2)]
    items = [item_of(cases[0], RIGHT, True), item_of(cases[1], RIGHT, True)]
    open_run = {"cases": [open_case(cases[0], False), open_case(cases[1], True)]}
    text = text_of(closed_book.summarize(run_of(items), open_run, "base_test"))
    assert "1 question was right from memory and wrong with the filings: read it," in text


def test_without_an_open_run_the_lines_say_how_to_make_one():
    text = text_of(closed_book.summarize(run_of([item_of(make_case(1), RIGHT, True)])))
    assert "no open-book run of this split" in text and "run_eval --split test" in text


def test_no_line_has_a_percent_sign_a_banned_word_or_an_em_dash():
    cases = [make_case(1), make_case(2)]
    items = [item_of(cases[0], RIGHT, True), item_of(cases[1], "", error="RuntimeError: x")]
    open_run = {"cases": [open_case(cases[0], True), open_case(cases[1], True)]}
    text = text_of(closed_book.summarize(run_of(items, partial=True), open_run, "base_test"))
    assert PERCENT not in text and not re.search(BANNED_WORD, text, re.I) and chr(8212) not in text and "(partial)" in text and "failed with an error" in text


def test_newest_open_run_takes_the_newest_file_of_the_split_and_skips_the_rest():
    folder = report.runs_dir()
    folder.mkdir(parents=True)
    for name, split, age in (("old_test.json", "test", 300), ("new_test.json", "test", 100), ("newest_practice.json", "practice", 0)):
        path = folder / name
        path.write_text(json.dumps({"split": split, "cases": []}), encoding="utf-8")
        os.utime(path, (path.stat().st_mtime - age,) * 2)
    (folder / "broken.json").write_text("{not json", encoding="utf-8")
    (folder / "other.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")  # no cases: not a run
    assert closed_book.newest_open_run("test")[0].name == "new_test.json"
    assert closed_book.newest_open_run("practice")[0].name == "newest_practice.json"
    assert closed_book.newest_open_run("holdout") == (None, None)
    assert closed_book.newest_open_run("test", "old_test")[0].name == "old_test.json"
    assert closed_book.newest_open_run("test", "missing") == (None, None)


def test_newest_open_run_with_no_folder_is_none():
    assert closed_book.newest_open_run("test") == (None, None)


# ---------- the command ----------

def test_without_run_it_prints_the_plan_and_the_price_and_asks_nothing(monkeypatch):
    patch_cases(monkeypatch)
    asker = Asker()
    result, code, out, _ = main(["--split", "test"], ask_fn=asker, judge_fn=Judge())
    assert result is None and code is None and asker.calls == []
    assert "COLAB: no | MODEL: unchanged" in out and "CLAUDE COST: about" in out and "Plan only: no question was asked" in out
    assert not (Path(config.RESULTS_DIR) / "closed_book").exists()


def test_a_run_that_costs_more_than_one_cent_needs_spend(monkeypatch):
    patch_cases(monkeypatch)
    monkeypatch.setattr(run_eval, "SPEND_FREE_CENTS", 0.01)
    asker = Asker()
    _, code, out, message = main(["--split", "test", "--run"], ask_fn=asker, judge_fn=Judge())
    assert code == 1 and "--spend" in message and asker.calls == []
    _, _, plan, _ = main(["--split", "test"], ask_fn=asker, judge_fn=Judge())
    assert "and --spend" in plan
    result, code, _, _ = main(["--split", "test", "--run", "--spend"], ask_fn=asker, judge_fn=Judge())
    assert code is None and result["questions"] == 3 and len(asker.calls) == 3


def test_a_small_run_saves_the_private_answers_and_the_counts_only_summary(monkeypatch):
    patch_cases(monkeypatch)
    result, code, out, _ = main(["--split", "test", "--run", "--limit", "2"], ask_fn=Asker(texts={2: WRONG}), judge_fn=Judge())
    assert code is None and result["questions"] == 2 and result["right"] == 1 and result["partial"] is True
    private = Path(config.RESULTS_DIR) / "closed_book" / "closed_test.json"
    counts = Path(config.RESULTS_DIR) / "closed_book_closed_test.json"
    assert (private.parent / ".gitignore").read_text(encoding="utf-8").startswith("*")  # the model's answers stay out of Git
    run = json.loads(private.read_text(encoding="utf-8"))
    assert run["kind"] == "closed_book" and run["settings"]["prompt"] == "closed_v1" and run["limit"] == 2 and len(run["cases"]) == 2
    assert run["cases"][0]["answer"] == RIGHT
    for path in (private, counts):
        assert "What was the capex" not in path.read_text(encoding="utf-8")  # the question text is not saved
    assert RIGHT not in counts.read_text(encoding="utf-8") and WRONG not in counts.read_text(encoding="utf-8")
    assert json.loads(counts.read_text(encoding="utf-8"))["right"] == 1
    assert "Saved:" in out and "Counts only:" in out and "Ledger:" in out and PERCENT not in out


def test_a_run_is_compared_with_the_newest_open_book_run_of_the_same_split(monkeypatch):
    cases = patch_cases(monkeypatch)
    folder = report.runs_dir()
    folder.mkdir(parents=True)
    (folder / "base_test.json").write_text(json.dumps({"split": "test", "cases": [open_case(case, True) for case in cases]}), encoding="utf-8")
    result, _, out, _ = main(["--split", "test", "--run", "--limit", "3"], ask_fn=Asker(default=UNSURE), judge_fn=Judge())
    assert result["open"]["run"] == "base_test" and result["open"]["only_open"] == 3 and "The filings add a lot" in out
    result, _, _, _ = main(["--split", "test", "--run", "--limit", "3", "--tag", "again", "--against", "base_test"], ask_fn=Asker(), judge_fn=Judge())
    assert result["open"]["both"] == 3


def test_no_judge_flag_makes_no_judge_call(monkeypatch):
    patch_cases(monkeypatch, count=2)
    judging = Judge()
    result, _, out, _ = main(["--split", "test", "--run", "--no-judge"], ask_fn=Asker(), judge_fn=judging)
    assert judging.calls == [] and result["judge"] == "none" and "number check only" in out and "judge 0.00" in out


def test_the_practice_split_works_and_the_holdout_stays_closed(monkeypatch):
    patch_cases(monkeypatch, count=2, split="practice")
    result, _, _, _ = main(["--split", "practice", "--run", "--tag", "p"], ask_fn=Asker(), judge_fn=Judge())
    assert result["split"] == "practice" and (Path(config.RESULTS_DIR) / "closed_book" / "p_practice.json").exists()
    with pytest.raises(SystemExit) as caught:
        closed_book.main(["--split", "holdout", "--run"], ask_fn=Asker(), judge_fn=Judge())
    assert caught.value.code == 2


def test_a_bad_tag_a_bad_limit_and_a_missing_split_are_refused_with_a_sentence(monkeypatch):
    patch_cases(monkeypatch, count=0)
    assert "tag may only hold" in main(["--tag", "a b"])[3]
    assert "--limit must be 1 or more" in main(["--limit", "0"])[3]
    monkeypatch.setattr(closed_book, "load_cases", lambda name: (_ for _ in ()).throw(closed_book.CaseError("The cases file is missing.")))
    assert main(["--split", "test"])[3] == "The cases file is missing."


def test_three_errors_stop_the_command_with_a_nonzero_exit_but_the_result_is_saved(monkeypatch):
    patch_cases(monkeypatch, count=5)
    boom = RuntimeError("no key")
    _, code, out, _ = main(["--split", "test", "--run"], ask_fn=Asker(errors={1: boom, 2: boom, 3: boom}), judge_fn=Judge())
    run = json.loads((Path(config.RESULTS_DIR) / "closed_book" / "closed_test.json").read_text(encoding="utf-8"))
    assert code == 1 and run["partial"] is True and "3 errors one after another" in run["stopped"] and run["totals"]["errors"] == 3 and "STOP:" in out


def test_report_reads_the_saved_result_for_free_and_says_when_there_is_none(monkeypatch):
    patch_cases(monkeypatch, count=2)
    assert "no saved closed-book result closed_test.json" in main(["--report"])[3]
    main(["--split", "test", "--run"], ask_fn=Asker(), judge_fn=Judge())
    asker = Asker()
    result, code, out, _ = main(["--report"], ask_fn=asker, judge_fn=Judge())
    assert code is None and result["right"] == 2 and asker.calls == [] and "CLAUDE COST: 0 cents" in out and "Right with no filing text at all: 2 of 2" in out
