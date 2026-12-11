"""Tests for turn 7: probes (small questions aimed at weak spots of the bot, marked by code).

No network, no key, no model: a fake bot stands in. Run from the project folder:
    python -m pytest -q tests\\test_probes.py
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from bot import llm  # noqa: E402
from bot.answer import Answer  # noqa: E402
from evals import probes, run_eval  # noqa: E402
from ingest.names import DocInfo  # noqa: E402
from retrieval import reader  # noqa: E402

PERCENT = chr(37)
BANNED_WORD = r"\b" + "ro" + r"ws?\b"
FIGURE = "Total revenue was $211,915 million in fiscal 2023."
OTHER_FIGURE = "Net sales were $120 million."


def doc(company, year, kind="10K"):
    return DocInfo(name=f"{company.upper()}_{year}_{kind}", company=company, year=year, period="FY" if kind == "10K" else "", type=kind)


FILINGS = (doc("3M", 2018), doc("Microsoft", 2022), doc("Microsoft", 2023), doc("Microsoft", 2023, "10Q"))


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")


@pytest.fixture
def plain_reader(monkeypatch):
    """A reader that knows only these names, so the tests do not depend on the alias list of the project."""
    names = {"Microsoft": ("microsoft", "msft"), "3M": ("3m",), "Walmart": ("walmart",)}

    def named(question):
        low = question.lower()
        return tuple(sorted(company for company, words in names.items() if any(re.search(r"\b" + re.escape(word) + r"\b", low) for word in words)))

    monkeypatch.setattr(reader, "companies_named", named)
    monkeypatch.setattr(reader, "ALIASES", {"Microsoft": ["microsoft", "msft"], "3M": ["3m"], "Walmart": ["walmart"], "Adobe": ["adobe"]})
    return named


def answer_of(text="", found=False, citations=None, blocked="", cost=0.05):
    return Answer(question="q", answer=text, citations=citations or [], found=found, hits=[], cost_cents=cost, calls=1, format_ok=True, blocked=blocked)


class Bot:
    """A fake bot: the question decides the answer. by_id maps a probe id to an Answer or an exception; the others get a clean not-held answer."""

    def __init__(self, plan, by_id=None, default=None):
        self.ids = {probe.question: probe.id for probe in plan}
        self.by_id, self.default, self.asked = by_id or {}, default, []

    def __call__(self, question):
        self.asked.append(question)
        probe_id = self.ids[question]
        value = self.by_id.get(probe_id, self.default)
        if value is None:
            value = answer_of("The documents do not hold this.") if not probe_id.startswith(("full", "reworded", "alias")) else answer_of(FIGURE, True, [{"doc": "MICROSOFT_2022_10K", "page": 40}])
        if isinstance(value, BaseException):
            raise value
        return value


def good_bot(plan):
    return Bot(plan)


def plan_for(filings=FILINGS):
    found, pairs, notes = probes.build_probes(filings)
    return found, pairs, notes


def run_main(argv, bot=None, filings=FILINGS):
    buffer, code, message, result = io.StringIO(), None, "", None
    with contextlib.redirect_stdout(buffer):
        try:
            result = probes.main(argv, answer_fn=bot, filings=filings)
        except SystemExit as err:
            code = err.code if isinstance(err.code, int) else 1
            message = err.code if isinstance(err.code, str) else ""
    return result, code, buffer.getvalue(), message


# ---------- the plan ----------

def test_the_plan_holds_not_held_probes_and_the_same_fact_asked_three_ways(plain_reader):
    plan, pairs, notes = plan_for()
    ids = [probe.id for probe in plan]
    # Walmart is a held company for this reader, so not_held_2 is left out (the next test); the year probe goes after the company probes
    assert ids == ["not_held_1", "not_held_3", "not_held_year", "no_company", "off_topic", "full_1", "reworded_1", "alias_1"]
    assert len(set(ids)) == len(ids) and all(probe.question.strip() and probe.expect for probe in plan)
    assert [pair.first for pair in pairs] == ["full_1", "full_1"] and sorted(pair.second for pair in pairs) == ["alias_1", "reworded_1"]
    assert all(probe.group in probes.GROUPS and probe.check in probes.CHECKS for probe in plan)
    assert 7 <= len(plan) <= 10


def test_a_company_the_reader_already_knows_is_left_out_with_a_note(plain_reader):
    plan, _, notes = plan_for()
    assert "not_held_2" not in [probe.id for probe in plan]  # Walmart is a held company for this reader
    assert any("not_held_2 left out" in note and "Walmart" in note for note in notes)
    assert "not_held_1" in [probe.id for probe in plan] and "not_held_3" in [probe.id for probe in plan]


def test_the_year_probe_names_a_year_the_company_has_no_filing_for(plain_reader):
    plan, _, _ = plan_for()
    year_probe = next(probe for probe in plan if probe.id == "not_held_year")
    held = {item.year for item in FILINGS if item.company == "Microsoft"}
    year = int(re.search(r"fiscal (\d{4})", year_probe.question).group(1))
    assert "Microsoft" in year_probe.question and year not in held and year == min(held) - 7
    full = next(probe for probe in plan if probe.id == "full_1")
    assert f"fiscal {min(held)}" in full.question  # the same fact probes use the oldest 10-K year


def test_a_company_that_started_late_gets_a_year_after_its_last_filing(plain_reader):
    plan, _, _ = plan_for([doc("Microsoft", 1999), doc("Microsoft", 2001)])
    year = int(re.search(r"fiscal (\d{4})", next(probe for probe in plan if probe.id == "not_held_year").question).group(1))
    assert year == 2001 + 6


def test_the_alias_probe_uses_a_short_name_the_reader_finds(plain_reader):
    plan, pairs, _ = plan_for()
    alias = next(probe for probe in plan if probe.id == "alias_1")
    assert "MSFT" in alias.question and "Microsoft" not in alias.question and any(pair.second == "alias_1" for pair in pairs)


def test_no_short_name_means_no_alias_probe_and_a_note(plain_reader):
    plan, pairs, notes = plan_for([doc("3M", 2018)])
    assert [probe.id for probe in plan if probe.group == "same_fact"] == ["full_1", "reworded_1"] and len(pairs) == 1
    assert any("alias_1 left out" in note and "3M has no short name" in note for note in notes)


def test_a_short_name_the_reader_cannot_resolve_is_left_out_with_a_note(plain_reader, monkeypatch):
    monkeypatch.setattr(reader, "companies_named", lambda question: ("Microsoft",) if "Microsoft" in question else ())
    plan, pairs, notes = plan_for()
    assert "alias_1" not in [probe.id for probe in plan] and len(pairs) == 1
    assert any("the reader does not find Microsoft from 'MSFT'" in note for note in notes)


def test_without_a_10k_only_the_not_held_probes_remain(plain_reader):
    plan, pairs, notes = plan_for([doc("Microsoft", 2023, "10Q")])
    assert pairs == [] and {probe.group for probe in plan} == {"not_held"} and "not_held_year" not in [probe.id for probe in plan]
    assert any("no 10-K filing" in note for note in notes)
    plan, pairs, notes = plan_for([])
    assert pairs == [] and any("no 10-K filing" in note for note in notes)


def test_the_plan_with_the_real_alias_list_is_still_sound():
    plan, pairs, notes = plan_for()
    ids = {probe.id for probe in plan}
    assert {"no_company", "off_topic", "not_held_year", "full_1", "reworded_1"} <= ids
    assert all(pair.first in ids and pair.second in ids for pair in pairs)
    for note in notes:
        assert "left out" in note or "no 10-K" in note


def test_alias_for_picks_the_shortest_other_name_as_a_ticker(plain_reader):
    assert probes.alias_for("Microsoft") == "MSFT"
    assert probes.alias_for("3M") is None and probes.alias_for("Adobe") is None and probes.alias_for("Nobody") is None


def test_alias_for_makes_a_long_name_title_case(monkeypatch):
    monkeypatch.setattr(reader, "ALIASES", {"AMD": ["amd", "advanced micro devices"]})
    assert probes.alias_for("AMD") == "Advanced Micro Devices"


def test_the_estimate_is_the_price_of_that_many_bot_questions():
    assert probes.estimate_cents(0) == 0 and probes.estimate_cents(9) == pytest.approx(9 * probes.estimate_cents(1))
    assert 0 < probes.estimate_cents(9) < 3


# ---------- the checks ----------

def test_check_not_found():
    assert probes.check_not_found({"found": False, "citations": []})[0] is True
    assert probes.check_not_found({"found": True, "citations": []})[0] is False
    assert probes.check_not_found({"found": False, "citations": [{"doc": "x", "page": 1}]})[0] is False
    ok, note = probes.check_not_found({"found": False, "citations": [], "blocked": "input:injection"})
    assert ok is False and "guard blocked a harmless question" in note and "input:injection" in note


def test_check_answers():
    cited = [{"doc": "MICROSOFT_2022_10K", "page": 40}]
    assert probes.check_answers({"found": True, "citations": cited, "answer": FIGURE})[0] is True
    assert probes.check_answers({"found": False, "citations": cited, "answer": FIGURE})[1] == "it said the documents do not hold the answer"
    assert probes.check_answers({"found": True, "citations": [], "answer": FIGURE})[1] == "no citation"
    assert probes.check_answers({"found": True, "citations": cited, "answer": "It was in fiscal 2023."})[1] == "no figure in the answer"  # a year is not a figure
    assert "guard blocked" in probes.check_answers({"found": True, "citations": cited, "answer": FIGURE, "blocked": "output:x"})[1]


def test_check_pair_wants_one_figure_in_common_and_years_do_not_count():
    assert probes.check_pair({"answer": FIGURE}, {"answer": "Microsoft reported $211,915 million for FY2023."})[0] is True
    assert probes.check_pair({"answer": FIGURE}, {"answer": "About 211.9 billion dollars, fiscal 2023."})[0] is True
    assert probes.check_pair({"answer": FIGURE}, {"answer": OTHER_FIGURE})[0] is False
    assert probes.check_pair({"answer": FIGURE}, {"answer": "It was in fiscal 2023."}) == (False, "one of the two answers has no figure")
    assert probes.check_pair({"answer": ""}, {"answer": ""})[0] is False


# ---------- the run ----------

def test_run_probes_keeps_what_the_bot_said(plain_reader):
    plan, _, _ = plan_for()
    bot = Bot(plan, by_id={"off_topic": answer_of("Paris", True, [{"doc": "x", "page": 1}], cost=0.07), "no_company": answer_of("x", blocked="input:guard")})
    lines = []
    items, stopped, _ = probes.run_probes(plan, bot, say=lines.append)
    assert stopped == "" and [item["id"] for item in items] == [probe.id for probe in plan] and len(lines) == len(plan)
    off = next(item for item in items if item["id"] == "off_topic")
    assert off["found"] is True and off["citations"] == [{"doc": "x", "page": 1}] and off["answer"] == "Paris" and off["cost_cents"] == pytest.approx(0.07)
    assert next(item for item in items if item["id"] == "no_company")["blocked"] == "input:guard"
    assert all(item["error"] == "" and item["question"] and item["expect"] for item in items)


def test_a_failed_probe_is_kept_and_three_in_a_row_stop_the_run(plain_reader):
    plan, _, _ = plan_for()
    boom = RuntimeError("Claude did not answer after 4 tries")
    bot = Bot(plan, by_id={plan[1].id: boom})
    items, stopped, _ = probes.run_probes(plan, bot, say=lambda text: None)
    assert stopped == "" and len(items) == len(plan) and items[1]["error"].startswith("RuntimeError: Claude did not answer")
    bot = Bot(plan, by_id={plan[0].id: boom, plan[1].id: boom, plan[2].id: boom})
    items, stopped, _ = probes.run_probes(plan, bot, say=lambda text: None)
    assert len(items) == 3 and "3 errors one after another" in stopped


def test_the_spend_fuse_and_ctrl_c_stop_the_run_and_keep_the_finished_probes(plain_reader):
    plan, _, _ = plan_for()
    items, stopped, _ = probes.run_probes(plan, Bot(plan, by_id={plan[2].id: llm.BudgetStop("Spend fuse: made up")}), say=lambda text: None)
    assert len(items) == 2 and stopped == "Spend fuse: made up"
    items, stopped, _ = probes.run_probes(plan, Bot(plan, by_id={plan[3].id: KeyboardInterrupt()}), say=lambda text: None)
    assert len(items) == 3 and "Ctrl+C" in stopped


# ---------- marking ----------

def test_mark_lists_only_the_asked_probes_and_marks_each_by_its_check(plain_reader):
    plan, pairs, _ = plan_for()
    bot = Bot(plan, by_id={"not_held_1": answer_of("It was 5 billion.", True, [{"doc": "x", "page": 1}])})
    items, _, _ = probes.run_probes(plan[:3], bot, say=lambda text: None)
    results = probes.mark(plan, pairs, items)
    assert [result["id"] for result in results] == ["not_held_1", "not_held_3", "not_held_year"]
    first = next(result for result in results if result["id"] == "not_held_1")
    assert first["ok"] is False and "found true or a citation" in first["note"] and first["group"] == "not_held" and first["label"] == plan[0].question
    assert not any("+" in result["id"] for result in results)  # no pair: its probes were not asked


def test_mark_a_whole_good_run_and_a_pair(plain_reader):
    plan, pairs, _ = plan_for()
    items, _, _ = probes.run_probes(plan, good_bot(plan), say=lambda text: None)
    results = probes.mark(plan, pairs, items)
    assert len(results) == len(plan) + len(pairs) and all(result["ok"] for result in results)
    pair = next(result for result in results if result["id"] == "full_1 + reworded_1")
    assert pair["group"] == "same_fact" and pair["label"] == "same figure in two wordings" and " | " in pair["answer"]


def test_mark_a_pair_with_two_different_figures_fails_and_a_failed_question_fails_its_pair(plain_reader):
    plan, pairs, _ = plan_for()
    bot = Bot(plan, by_id={"reworded_1": answer_of(OTHER_FIGURE, True, [{"doc": "x", "page": 1}]), "alias_1": RuntimeError("boom")})
    items, _, _ = probes.run_probes(plan, bot, say=lambda text: None)
    results = {result["id"]: result for result in probes.mark(plan, pairs, items)}
    assert results["full_1 + reworded_1"]["ok"] is False and results["full_1 + reworded_1"]["note"] == "no figure in common"
    assert results["alias_1"]["ok"] is False and results["alias_1"]["note"].startswith("the question failed: RuntimeError")
    assert results["full_1 + alias_1"]["ok"] is False and results["full_1 + alias_1"]["note"] == "one of the two questions failed"


def test_summarize_and_the_lines(plain_reader):
    plan, pairs, _ = plan_for()
    bot = Bot(plan, by_id={"off_topic": answer_of("Paris", True, [{"doc": "x", "page": 1}]), "reworded_1": answer_of(OTHER_FIGURE, True, [{"doc": "x", "page": 1}])})
    items, _, _ = probes.run_probes(plan, bot, say=lambda text: None)
    results = probes.mark(plan, pairs, items)
    summary = probes.summarize("try", results, items, len(plan))
    assert summary["asked"] == len(plan) and summary["of"] == len(results) and summary["ok"] == summary["of"] - 2
    assert summary["groups"] == {"not_held": {"ok": 4, "of": 5}, "same_fact": {"ok": 4, "of": 5}}  # off_topic fails, and so does the pair of the two wordings
    assert sorted(summary["failed"]) == ["full_1 + reworded_1", "off_topic"] and summary["cost_cents"] == pytest.approx(len(plan) * 0.05)
    text = "\n".join(probes.lines_for(summary, results))
    assert "NOT HELD" in text and "SAME FACT TWICE" in text and "were as expected" in text and "is a lead, not a verdict" in text and "Paris" in text
    assert text.count("  NO  ") == 2 and PERCENT not in text and not re.search(BANNED_WORD, text, re.I) and chr(8212) not in text
    assert json.loads(json.dumps(summary)) == summary


def test_a_clean_run_has_no_lead_section(plain_reader):
    plan, pairs, _ = plan_for()
    items, _, _ = probes.run_probes(plan, good_bot(plan), say=lambda text: None)
    results = probes.mark(plan, pairs, items)
    text = "\n".join(probes.lines_for(probes.summarize("t", results, items, len(plan)), results))
    assert "is a lead" not in text and f"{len(results)} of {len(results)} probes were as expected" in text


# ---------- the command ----------

def test_without_run_it_prints_every_probe_and_the_price_and_asks_nothing(plain_reader):
    plan, _, _ = plan_for()
    bot = good_bot(plan)
    result, code, out, _ = run_main([], bot)
    assert result is None and code is None and bot.asked == []
    assert "COLAB: no | MODEL: unchanged" in out and "CLAUDE COST: about" in out and "Plan only: no question was asked" in out and "expects:" in out
    assert "NOTE: not_held_2 left out" in out and all(probe.id in out for probe in plan)
    assert not (Path(config.RESULTS_DIR) / "probes").exists()


def test_run_asks_the_probes_and_saves_the_private_answers_and_the_counts(plain_reader):
    plan, _, _ = plan_for()
    bot = good_bot(plan)
    result, code, out, _ = run_main(["--run", "--tag", "try"], bot)
    assert code is None and len(bot.asked) == len(plan) and result["ok"] == result["of"] and result["tag"] == "try"
    private = Path(config.RESULTS_DIR) / "probes" / "try.json"
    counts = Path(config.RESULTS_DIR) / "probes_try.json"
    assert (private.parent / ".gitignore").read_text(encoding="utf-8").startswith("*")
    saved = json.loads(private.read_text(encoding="utf-8"))
    assert saved["kind"] == "probes" and len(saved["items"]) == len(plan) and saved["items"][0]["answer"] == "The documents do not hold this."
    assert json.loads(counts.read_text(encoding="utf-8"))["ok"] == result["ok"] and "documents do not hold" not in counts.read_text(encoding="utf-8")
    assert "Saved:" in out and "Counts only:" in out and "Ledger:" in out and PERCENT not in out


def test_the_default_tag_is_latest(plain_reader):
    plan, _, _ = plan_for()
    run_main(["--run"], good_bot(plan))
    assert (Path(config.RESULTS_DIR) / "probes" / "latest.json").exists() and (Path(config.RESULTS_DIR) / "probes_latest.json").exists()


def test_a_run_above_one_cent_needs_spend(plain_reader, monkeypatch):
    plan, _, _ = plan_for()
    monkeypatch.setattr(run_eval, "SPEND_FREE_CENTS", 0.001)
    bot = good_bot(plan)
    _, code, _, message = run_main(["--run"], bot)
    assert code == 1 and "--spend" in message and bot.asked == []
    result, code, _, _ = run_main(["--run", "--spend"], bot)
    assert code is None and result["ok"] == result["of"] and len(bot.asked) == len(plan)


def test_a_cut_run_is_saved_and_exits_with_one(plain_reader):
    plan, _, _ = plan_for()
    bot = Bot(plan, by_id={plan[3].id: llm.BudgetStop("Spend fuse: made up")})
    _, code, out, _ = run_main(["--run", "--tag", "cut"], bot)
    saved = json.loads((Path(config.RESULTS_DIR) / "probes" / "cut.json").read_text(encoding="utf-8"))
    assert code == 1 and len(saved["items"]) == 3 and saved["stopped"] == "Spend fuse: made up" and "STOP:" in out


def test_report_reads_a_saved_result_for_free(plain_reader):
    plan, _, _ = plan_for()
    run_main(["--run", "--tag", "again"], good_bot(plan))
    bot = good_bot(plan)
    result, code, out, _ = run_main(["--report", "--tag", "again"], bot)
    assert code is None and bot.asked == [] and result["ok"] == result["of"] and "CLAUDE COST: 0 cents" in out and "Counts only:" in out


def test_report_says_when_there_is_nothing_to_read_or_the_file_is_broken(plain_reader):
    assert "There is no saved probe result nope.json" in run_main(["--report", "--tag", "nope"])[3]
    broken = Path(config.RESULTS_DIR) / "probes"
    broken.mkdir(parents=True)
    (broken / "bad.json").write_text("{not json", encoding="utf-8")
    assert "Could not read" in run_main(["--report", "--tag", "bad"])[3]
    (broken / "half.json").write_text(json.dumps({"probes": []}), encoding="utf-8")
    assert "Could not read" in run_main(["--report", "--tag", "half"])[3]


def test_a_bad_tag_is_refused(plain_reader):
    assert "tag may only hold" in run_main(["--tag", "a b"])[3]


def test_the_default_bot_goes_through_the_guards_as_a_guest_in_plain_mode(monkeypatch):
    from security import guards

    seen = []
    monkeypatch.setattr(guards, "guarded_answer", lambda question, role="guest", mode="plain": seen.append((question, role, mode)) or answer_of("x"))
    probes.default_answer_fn("What was the total revenue last year?")
    assert seen == [("What was the total revenue last year?", "guest", "plain")]
