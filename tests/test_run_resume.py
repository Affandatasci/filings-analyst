"""Tests for turn 7: a paid run that is cut short keeps what it finished, and --resume asks only the missing questions.

No network, no key, no model: a fake bot and a fake judge stand in. Run from the project folder:
    python -m pytest -q tests\\test_run_resume.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from bot import llm  # noqa: E402
from bot.answer import Answer  # noqa: E402
from evals import judge, report, run_eval  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402
from retrieval.search import Hit  # noqa: E402

DOC = "3M_2018_10K"
BASE = ["--split", "test", "--tag", "cut", "--no-judge"]


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FILTER_MODE", "off")


def make_case(number=1, split="test"):
    return Case(
        id=f"financebench_id_{number:05d}", split=split, company="3M", doc=DOC, doc_type="10K", question_type="metrics-generated",
        reasoning_type="Numerical reasoning", question=f"What was the capex in case {number}?", answer="$1,577 million", justification="",
        evidence=(Evidence(page=60, text="evidence text"),),
    )


def make_answer(question="q"):
    hit = Hit(score=0.5, doc=DOC, company="3M", year=2018, period="FY", type="10K", page=60, piece=1, text="Capex was 1,577 million.", source="real", access="public")
    return Answer(question=question, answer="Capex was 1,577 million dollars.", citations=[{"doc": DOC, "page": 60}], found=True, hits=[hit], tokens_in=2000,
                  tokens_out=100, cost_cents=0.03, seconds=0.1, search_seconds=0.05, calls=1, format_ok=True, prompt="bot_v1", model="test")


def patch_cases(monkeypatch, count=5, split="test"):
    cases = [make_case(number, split) for number in range(1, count + 1)]
    monkeypatch.setattr(run_eval, "load_cases", lambda split_name=None: [case for case in cases if split_name in (None, case.split)])
    return cases


def counting(stop_at=None, error=None, fail_for=()):
    """A fake bot. At call number stop_at it raises error; for the question numbers in fail_for it raises a ValueError."""
    state = {"calls": 0, "questions": []}

    def answer_fn(question):
        state["calls"] += 1
        state["questions"].append(question)
        if stop_at is not None and state["calls"] == stop_at:
            raise error
        if any(f"case {number}?" in question for number in fail_for):
            raise ValueError("made up failure")
        return make_answer(question)

    answer_fn.state = state
    return answer_fn


def main(argv, answer_fn=None, judge_fn=None):
    """run_eval.main with its printing captured. Returns (exit code or None, output text, exit message)."""
    buffer, code, message = io.StringIO(), None, ""
    with contextlib.redirect_stdout(buffer):
        try:
            run_eval.main(argv, answer_fn=answer_fn, judge_fn=judge_fn)
        except SystemExit as err:
            code = err.code if isinstance(err.code, int) else 1
            message = err.code if isinstance(err.code, str) else ""
    return code, buffer.getvalue(), message


def saved(name="cut_test.json"):
    path = report.runs_dir() / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def progress(name="cut_test.progress.jsonl"):
    return report.runs_dir() / name


# ---------- the progress file ----------

def test_the_progress_file_sits_next_to_the_run_file_and_no_glob_of_the_project_takes_it_for_a_run(tmp_path):
    path = report.runs_dir() / "base_test_first10.json"
    assert run_eval.progress_path(path).name == "base_test_first10.progress.jsonl"
    folder = tmp_path / "runs"
    folder.mkdir()
    for name in ("x_holdout.progress.jsonl", "y_test.progress.jsonl"):
        (folder / name).write_text("{}\n", encoding="utf-8")
    assert list(folder.glob("*.json")) == [] and list(folder.glob("*_holdout*.json")) == []


def test_a_progress_file_round_trips_and_the_last_entry_of_a_question_wins(tmp_path):
    path = tmp_path / "runs" / "a_test.progress.jsonl"
    cases = [make_case(1), make_case(2)]
    assert run_eval.start_progress(path, {"k": 5}, cases) is True
    assert (path.parent / ".gitignore").read_text(encoding="utf-8").startswith("*")  # the folder keeps it out of Git
    assert run_eval.add_progress(path, {"id": cases[0].id, "error": "boom"}) and run_eval.add_progress(path, {"id": cases[0].id, "error": ""})
    assert run_eval.add_progress(path, {"id": cases[1].id, "error": ""})
    header, items = run_eval.read_progress(path)
    assert header["settings"] == {"k": 5} and header["ids"] == [case.id for case in cases]
    assert [item["id"] for item in items] == [cases[0].id, cases[1].id] and items[0]["error"] == ""
    assert run_eval.count_progress(path) == 3
    run_eval.remove_progress(path)
    run_eval.remove_progress(path)  # a second time is not an error
    assert not path.exists() and run_eval.count_progress(path) == 0


def test_a_line_cut_off_by_a_crash_is_skipped_and_a_missing_or_headless_file_exits_with_a_plain_sentence(tmp_path):
    path = tmp_path / "a_test.progress.jsonl"
    run_eval.start_progress(path, {}, [make_case(1)])
    run_eval.add_progress(path, {"id": "financebench_id_00001"})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"item": {"id": "financebench_id_0000')  # the power went out in the middle of a line
    _, items = run_eval.read_progress(path)
    assert [item["id"] for item in items] == ["financebench_id_00001"]
    with pytest.raises(SystemExit, match="no saved progress to resume"):
        run_eval.read_progress(tmp_path / "nope.progress.jsonl")
    headless = tmp_path / "b_test.progress.jsonl"
    headless.write_text('{"item": {"id": "x"}}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="no header line"):
        run_eval.read_progress(headless)


def test_add_progress_and_start_progress_report_false_when_the_disk_says_no(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    path = blocker / "runs" / "a_test.progress.jsonl"
    assert run_eval.start_progress(path, {}, [make_case(1)]) is False
    assert run_eval.add_progress(path, {"id": "x"}) is False


def test_finished_keeps_good_answers_and_asks_failed_ones_again():
    assert run_eval.finished({"error": "", "judge": None, "judge_error": ""}, judging=False) is True
    assert run_eval.finished({"error": "ValueError: x", "judge": None, "judge_error": ""}, judging=False) is False
    assert run_eval.finished({"error": "", "judge": None, "judge_error": ""}, judging=True) is False  # the spend fuse cut the judge off
    assert run_eval.finished({"error": "", "judge": None, "judge_error": "JudgeError: x"}, judging=True) is True  # asking again would pay for the answer twice
    assert run_eval.finished({"error": "", "judge": {"correct": {}}, "judge_error": ""}, judging=True) is True


def test_resume_problem_names_what_changed():
    cases = [make_case(1), make_case(2)]
    header = {"settings": {"k": 5, "filter": "off", "mode": "plain"}, "ids": [case.id for case in cases]}
    assert run_eval.resume_problem(header, {"k": 5, "filter": "off", "mode": "plain"}, cases, "a.progress.jsonl") == ""
    changed = run_eval.resume_problem(header, {"k": 3, "filter": "off", "mode": "plain"}, cases, "a.progress.jsonl")
    assert "other settings" in changed and "k: 5 then, 3 now" in changed and "a.progress.jsonl" in changed
    added = run_eval.resume_problem(header, {"k": 5, "filter": "off", "mode": "plain", "judge": "claude"}, cases, "a.progress.jsonl")
    assert "judge: None then, claude now" in added
    assert "other questions" in run_eval.resume_problem(header, header["settings"], cases[:1], "a.progress.jsonl")


# ---------- run_cases ----------

def test_run_cases_skips_kept_questions_calls_on_item_for_new_ones_and_keeps_the_order():
    cases = [make_case(number) for number in (1, 2, 3)]
    kept = {cases[1].id: {"id": cases[1].id, "marker": "from an earlier try"}}
    bot, seen, lines = counting(), [], []
    items, stopped, _ = run_eval.run_cases(cases, bot, None, say=lines.append, kept=kept, on_item=seen.append)
    assert [item["id"] for item in items] == [case.id for case in cases] and items[1]["marker"] == "from an earlier try"
    assert bot.state["calls"] == 2 and [item["id"] for item in seen] == [cases[0].id, cases[2].id] and stopped == ""
    assert any("kept from the saved progress" in line for line in lines)


def test_run_cases_keeps_the_finished_questions_when_ctrl_c_comes():
    cases = [make_case(number) for number in range(1, 6)]
    seen = []
    items, stopped, _ = run_eval.run_cases(cases, counting(stop_at=3, error=KeyboardInterrupt()), None, say=lambda text: None, on_item=seen.append)
    assert [item["id"] for item in items] == [case.id for case in cases[:2]] and len(seen) == 2
    assert "Ctrl+C" in stopped and "kept" in stopped


def test_an_error_item_is_passed_to_on_item_too():
    cases = [make_case(1), make_case(2)]
    seen = []
    items, _, _ = run_eval.run_cases(cases, counting(fail_for=(1,)), None, say=lambda text: None, on_item=seen.append)
    assert items[0]["error"].startswith("ValueError") and len(seen) == 2


def test_run_cases_works_as_before_without_the_new_arguments():
    items, stopped, _ = run_eval.run_cases([make_case(1), make_case(2)], counting(), None, say=lambda text: None)
    assert len(items) == 2 and stopped == ""


# ---------- main: cut, resume ----------

def test_a_run_cut_by_ctrl_c_is_saved_and_resume_asks_only_the_missing_questions(monkeypatch):
    patch_cases(monkeypatch)
    code, out, _ = main(BASE, counting(stop_at=4, error=KeyboardInterrupt()))
    cut = saved()
    assert code == 1 and cut["partial"] is True and len(cut["cases"]) == 3 and "Ctrl+C" in cut["stopped"]
    assert run_eval.count_progress(progress()) == 3 and "--resume" in out and "cut_test.progress.jsonl" in out

    second = counting()
    code, out, _ = main(BASE + ["--resume"], second)
    done = saved()
    assert code is None and second.state["calls"] == 2 and "finished questions kept 3, asked now 2" in out
    assert [item["id"] for item in done["cases"]] == [f"financebench_id_{number:05d}" for number in range(1, 6)]
    assert done["partial"] is False and done["stopped"] == "" and done["resumed"] == 3 and done["totals"]["questions"] == 5
    assert not progress().exists()  # a complete run leaves no progress file


def test_the_pay_for_a_resumed_run_counts_every_question_once(monkeypatch):
    patch_cases(monkeypatch)
    main(BASE, counting(stop_at=3, error=KeyboardInterrupt()))
    main(BASE + ["--resume"], counting())
    done = saved()
    assert done["totals"]["cost_cents"] == pytest.approx(5 * 0.03)


def test_the_estimate_of_a_resume_counts_only_the_missing_questions(monkeypatch):
    patch_cases(monkeypatch)
    _, first, _ = main(BASE + ["--dry-run"])
    main(BASE, counting(stop_at=4, error=KeyboardInterrupt()))
    _, again, _ = main(BASE + ["--resume", "--dry-run"])
    cost = lambda text: float(text.split("CLAUDE COST: about ")[1].split(" cents")[0])  # noqa: E731
    assert cost(again) == pytest.approx(cost(first) * 2 / 5, abs=0.006) and "finished questions kept 3, asked now 2" in again


def test_the_spend_fuse_stops_the_run_and_resume_finishes_it(monkeypatch):
    patch_cases(monkeypatch)
    code, _, _ = main(BASE, counting(stop_at=3, error=llm.BudgetStop("Spend fuse: made up")))
    assert code == 1 and len(saved()["cases"]) == 2 and run_eval.count_progress(progress()) == 2
    second = counting()
    code, _, _ = main(BASE + ["--resume"], second)
    assert code is None and second.state["calls"] == 3 and len(saved()["cases"]) == 5


def test_a_question_whose_answer_failed_is_asked_again_by_resume(monkeypatch):
    patch_cases(monkeypatch)
    code, _, _ = main(BASE, counting(fail_for=(2, 3, 4)))  # three errors one after another stop the run
    assert code == 1 and len(saved()["cases"]) == 4
    second = counting()
    code, _, _ = main(BASE + ["--resume"], second)
    done = saved()
    assert code is None and second.state["calls"] == 4 and [item["error"] for item in done["cases"]] == [""] * 5
    assert "case 1?" not in " ".join(second.state["questions"])


def test_a_judge_that_was_cut_off_by_the_fuse_is_done_again_by_resume(monkeypatch):
    patch_cases(monkeypatch, count=4)
    verdicts = {"correct": judge.Verdict("correct", "correct_v2", "claude", True, "ok", cost_cents=0.01), "supported": judge.Verdict("supported", "supported_v2", "claude", True, "ok", cost_cents=0.01)}
    calls = {"n": 0}

    def fuse_judge(case, record):
        calls["n"] += 1
        if calls["n"] == 2:
            raise llm.BudgetStop("Spend fuse: made up")
        return verdicts

    argv = ["--split", "test", "--tag", "cut", "--judge", "claude"]
    code, _, _ = main(argv, counting(), fuse_judge)
    first = saved()
    assert code == 1 and len(first["cases"]) == 2 and first["cases"][1]["judge"] is None
    second = counting()
    code, _, _ = main(argv + ["--resume"], second, lambda case, record: verdicts)
    done = saved()
    assert code is None and second.state["calls"] == 3 and len(done["cases"]) == 4 and all(item["judge"] for item in done["cases"])


# ---------- main: the guards around it ----------

def test_the_same_command_without_resume_does_not_throw_the_saved_work_away(monkeypatch):
    patch_cases(monkeypatch)
    main(BASE, counting(stop_at=3, error=KeyboardInterrupt()))
    fresh = counting()
    code, _, message = main(BASE, fresh)
    assert code == 1 and fresh.state["calls"] == 0 and "--resume" in message and "Finished questions kept in cut_test.progress.jsonl: 2" in message and "Remove-Item" in message
    assert run_eval.count_progress(progress()) == 2  # untouched


def test_resume_with_other_settings_or_other_questions_is_refused_and_asks_nothing(monkeypatch):
    patch_cases(monkeypatch)
    main(BASE, counting(stop_at=3, error=KeyboardInterrupt()))
    other = counting()
    code, _, message = main(BASE + ["--k", "3", "--resume"], other)
    assert code == 1 and other.state["calls"] == 0 and "other settings" in message and "k: 5 then, 3 now" in message
    assert run_eval.count_progress(progress()) == 2


def test_resume_with_other_ids_of_the_same_count_is_refused(monkeypatch):
    patch_cases(monkeypatch)
    argv = ["--split", "test", "--tag", "cut", "--no-judge", "--ids"]
    main(argv + ["00001,00002,00003"], counting(stop_at=2, error=KeyboardInterrupt()))
    other = counting()
    code, _, message = main(argv + ["00003,00004,00005", "--resume"], other)
    assert code == 1 and other.state["calls"] == 0 and "other questions" in message


def test_resume_with_nothing_to_resume_says_so(monkeypatch):
    patch_cases(monkeypatch)
    code, _, message = main(BASE + ["--resume"], counting())
    assert code == 1 and "no saved progress to resume" in message


def test_a_complete_run_that_was_never_cut_is_unchanged_and_leaves_no_progress_file(monkeypatch):
    patch_cases(monkeypatch, count=3)
    bot = counting()
    code, out, _ = main(BASE, bot)
    done = saved()
    assert code is None and bot.state["calls"] == 3 and "resumed" not in done and not progress().exists() and "Resuming" not in out


def test_a_limit_run_that_finishes_leaves_no_progress_file(monkeypatch):
    patch_cases(monkeypatch)
    code, _, _ = main(BASE + ["--limit", "2"], counting())
    assert code is None and saved("cut_test_first2.json")["partial"] is True and not progress("cut_test_first2.progress.jsonl").exists()


def test_a_dry_run_makes_no_folder_and_no_progress_file(monkeypatch):
    patch_cases(monkeypatch)
    main(BASE + ["--dry-run"], counting())
    assert not report.runs_dir().exists()


def test_a_progress_file_that_cannot_be_written_only_warns(monkeypatch):
    patch_cases(monkeypatch, count=2)
    monkeypatch.setattr(run_eval, "start_progress", lambda *args, **kwargs: False)
    monkeypatch.setattr(run_eval, "add_progress", lambda *args, **kwargs: False)
    code, out, _ = main(BASE, counting())
    assert code is None and len(saved()["cases"]) == 2 and out.count("could not be written") == 1


def test_the_holdout_opens_once_and_a_cut_holdout_run_can_be_resumed(monkeypatch):
    patch_cases(monkeypatch, count=4, split="holdout")
    argv = ["--split", "holdout", "--tag", "h", "--no-judge", "--final"]
    code, _, _ = main(argv, counting(stop_at=3, error=KeyboardInterrupt()))
    assert code == 1 and len(saved("h_holdout.json")["cases"]) == 2
    second = counting()
    code, _, _ = main(argv + ["--resume"], second)
    assert code is None and second.state["calls"] == 2 and len(saved("h_holdout.json")["cases"]) == 4
    code, _, message = main(argv + ["--resume"], counting())  # nothing is left to resume
    assert code == 1 and "no saved progress" in message
    code, _, message = main(argv, counting())  # and the holdout is not opened a second time
    assert code == 1 and "already opened" in message


def test_the_progress_file_holds_the_pieces_so_it_stays_in_the_private_folder(monkeypatch):
    patch_cases(monkeypatch)
    main(BASE, counting(stop_at=3, error=KeyboardInterrupt()))
    folder = report.runs_dir()
    assert (folder / ".gitignore").read_text(encoding="utf-8").startswith("*")
    text = progress().read_text(encoding="utf-8")
    assert "What was the capex" not in text and "1,577 million." in text  # the pieces are in it, the question text is not
