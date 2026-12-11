"""Tests for turn 7: the failure drill. It must pass on the real recovery code, fail when the recovery is broken, and touch nothing of the project.

No network, no key, no model. Run from the project folder:
    python -m pytest -q tests\\test_failure_drill.py
"""
import contextlib
import io
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from bot import llm, recover  # noqa: E402
from evals import failure_drill, run_eval  # noqa: E402
from monitor import store  # noqa: E402

PERCENT = chr(37)
BANNED_WORD = r"\b" + "ro" + r"ws?\b"


@pytest.fixture(autouse=True)
def project_folders(tmp_path, monkeypatch):
    """Stand-ins for the folders of the project: the drill must leave them exactly as they are."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "project_data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "project_results")
    return tmp_path


def drill_output():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = failure_drill.main()
    return code, buffer.getvalue()


# ---------- the real code passes ----------

def test_every_drill_is_handled_by_the_real_recovery_code():
    code, out = drill_output()
    assert code == 0 and "All 18 drills were handled." in out and "NOT handled" not in out
    assert "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents" in out
    for title in ("WHAT A VISITOR READS", "THE SEARCH TRIES AGAIN", "A CUT PAID RUN"):
        assert title in out
    assert " NO  " not in out


def test_the_warnings_of_the_made_up_failures_are_kept_out_of_the_printout_and_logging_is_switched_back_on(capsys):
    import logging

    before = logging.root.manager.disable
    code, out = drill_output()
    captured = capsys.readouterr()
    assert code == 0 and "a question failed" not in out + captured.err and "a search failed" not in out + captured.err
    assert logging.root.manager.disable == before


def test_the_printout_has_no_percent_sign_no_banned_word_and_no_em_dash():
    _, out = drill_output()
    assert PERCENT not in out and not re.search(BANNED_WORD, out, re.I) and chr(8212) not in out
    assert all(ord(char) < 128 for char in out)


def test_the_groups_and_their_sizes():
    assert len(failure_drill.visitor_drills()) == 7 and len(failure_drill.search_drills()) == 5 and len(failure_drill.cut_run_drills()) == 6
    assert all(item.ok for item in failure_drill.visitor_drills() + failure_drill.search_drills() + failure_drill.cut_run_drills())


def test_the_visitor_drills_use_the_sentences_of_recover_and_leak_nothing():
    results = failure_drill.visitor_drills()
    assert [item.detail for item in results][0] == "sentence of kind claude_busy, logged"
    kinds = {kind for _, kind, _ in failure_drill.VISITOR}
    assert kinds == set(recover.KINDS)  # every kind of failure has a drill
    assert all(item.group == "WHAT A VISITOR READS" for item in results)


def test_the_search_drills_say_how_many_tries_and_how_long_they_waited():
    details = {item.label: item.detail for item in failure_drill.search_drills()}
    assert details["Qdrant drops twice, then answers"] == "3 tries, answered, waited 4 s"
    assert details["Qdrant stays down"].startswith("3 tries, the failure was raised")
    assert details["The index is missing (404), no second try"] == "1 try, the failure was raised"
    assert details["The spend fuse is never tried again"] == "1 try, the failure was raised"


def test_the_cut_run_drills_tell_what_was_kept_and_what_was_asked():
    details = {item.label: item.detail for item in failure_drill.cut_run_drills()}
    assert details["Ctrl+C after 3 of 5 questions"] == "exit 1, 3 questions saved, 3 in the progress file"
    assert details["--resume asks only the 2 missing questions"] == "2 questions asked, 5 in the run, progress file gone"
    assert details["The spend fuse stops the run after 2 questions"] == "exit 1, 2 questions saved, 2 in the progress file"
    assert details["--resume finishes it"] == "3 questions asked, 5 in the run"
    assert details["--resume with other settings is refused"] == "0 questions asked, refused, the progress file is untouched"
    assert details["The same command without --resume does not overwrite"] == "0 questions asked, it told me to use --resume"


# ---------- the drill fails when the recovery is broken ----------

def test_a_leaky_sentence_fails_the_visitor_drills_and_the_exit_code(monkeypatch):
    monkeypatch.setattr(recover, "visitor_text", lambda err: "Error 401: check ANTHROPIC_API_KEY at db.example.internal")
    results = failure_drill.visitor_drills()
    assert not any(item.ok for item in results) and "wrong sentence" in results[0].detail and "leaks" in results[0].detail
    code, out = drill_output()
    assert code == 1 and "NOT handled" in out and " NO  " in out


def test_a_search_that_does_not_try_again_fails_the_search_drills(monkeypatch):
    monkeypatch.setattr(recover, "retrying", lambda fn, tries=None, waits=None, sleep=None: fn)
    results = {item.label: item for item in failure_drill.search_drills()}
    assert results["Qdrant drops twice, then answers"].ok is False and results["Qdrant stays down"].ok is False  # one try each, not three
    assert results["The index is missing (404), no second try"].ok is True
    assert drill_output()[0] == 1


def test_the_spend_fuse_is_never_tried_again_even_if_the_word_list_said_yes(monkeypatch):
    monkeypatch.setattr(recover, "is_transient", lambda err: True)
    results = {item.label: item for item in failure_drill.search_drills()}
    assert results["The spend fuse is never tried again"].ok is True and results["The spend fuse is never tried again"].detail == "1 try, the failure was raised"


def test_a_run_that_does_not_keep_its_progress_fails_the_cut_run_drills(monkeypatch):
    monkeypatch.setattr(run_eval, "add_progress", lambda path, item: True)  # says it saved, saves nothing
    results = failure_drill.cut_run_drills()
    assert not all(item.ok for item in results) and drill_output()[0] == 1


def test_a_resume_that_asks_every_question_again_fails_its_drill(monkeypatch):
    monkeypatch.setattr(run_eval, "finished", lambda item, judging: False)  # nothing counts as finished, so --resume asks everything again
    results = {item.label: item for item in failure_drill.cut_run_drills()}
    assert results["--resume asks only the 2 missing questions"].ok is False


# ---------- it touches nothing of the project ----------

def test_the_drill_leaves_the_project_folders_and_the_config_as_they_were(project_folders):
    before = (config.RESULTS_DIR, config.DATA_DIR, getattr(config, "LANGSMITH_API_KEY", "unset"))
    drill_output()
    assert (config.RESULTS_DIR, config.DATA_DIR, getattr(config, "LANGSMITH_API_KEY", "unset")) == before
    assert not Path(config.RESULTS_DIR).exists() and not Path(config.DATA_DIR).exists()  # nothing was written there, not even an empty folder
    assert list(project_folders.iterdir()) == []


def test_the_sandbox_is_deleted_also_when_the_drill_fails_inside_it():
    seen = {}
    with pytest.raises(RuntimeError, match="made up"):
        with failure_drill.sandbox() as root:
            seen["root"] = root
            (root / "results").mkdir()
            assert Path(config.RESULTS_DIR) == root / "results" and Path(config.DATA_DIR) == root / "data"
            raise RuntimeError("made up")
    assert not seen["root"].exists() and "project_results" in str(config.RESULTS_DIR)


def test_the_sandbox_gives_the_drill_its_own_log_and_leaves_no_client_behind():
    store.set_client(None)
    with failure_drill.sandbox() as root:
        client = store.get_client()
        assert isinstance(client, store.FileClient) and Path(client.folder) == root / "monitor_logs"
    assert store._client is None  # the next caller chooses a store again from the keys, as before


# ---------- the helpers ----------

def test_made_up_cases_never_use_a_real_question_id():
    cases = failure_drill.make_cases(5)
    assert len(cases) == 5 and all(int(case.id.removeprefix("financebench_id_")) >= 90000 for case in cases)
    assert len({case.id for case in cases}) == 5 and all("made up" in case.question for case in cases)


def test_the_counting_bot_raises_at_the_call_it_was_told_to():
    bot = failure_drill.counting(stop_at=2, error=KeyboardInterrupt())
    assert bot("q").answer
    with pytest.raises(KeyboardInterrupt):
        bot("q")
    assert bot.state["calls"] == 2


def test_lines_for_marks_a_missed_drill():
    ok, missed = failure_drill.Drill("G", "fine", True, "all good"), failure_drill.Drill("G", "broken", False, "wrong sentence")
    text = "\n".join(failure_drill.lines_for([ok, missed]))
    assert " ok  fine" in text and " NO  broken" in text and "1 of 2 drills were NOT handled: broken" in text
    assert "All 1 drills were handled." in "\n".join(failure_drill.lines_for([ok]))
