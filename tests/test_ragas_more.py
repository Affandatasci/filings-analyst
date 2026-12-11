"""Tests for turn 12, the RAGAS part: three more marks (answer relevancy, context precision, context recall) next to the four of turn 6, and the flags --no-extra and --fill.

A fake Groq model and a fake embedding model stand under the real RAGAS code, so every number can be checked by hand. No key, no network, nothing is downloaded.
The tests that run the real RAGAS code are skipped when RAGAS is not installed (it is in requirements-evals.txt, not in requirements.txt). Run from the project folder:
    python -m pytest -q tests\\test_ragas_more.py
"""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

import config  # noqa: E402
from evals import frameworks as fw  # noqa: E402
from evals import groq_chat as gc  # noqa: E402
from evals import judge as judges  # noqa: E402
from test_frameworks import FakeGroq, answer, make_cases, make_chat, perfect_groq, reply, run_item, write_run  # noqa: E402

needs_ragas = pytest.mark.skipif(importlib.util.find_spec("ragas") is None, reason="RAGAS is not installed (requirements-evals.txt)")

QUESTION = "What was capex?"
GENERATED = "How much did 3M spend on capital expenditures?"
ANSWER = "Capex was 1,577 million dollars."
REFERENCE = "$1,577 million"
CONTEXTS = [  # the word USEFUL is what the fake judge looks for: pieces 1 and 3 of 5 are useful
    "[3M page 60] USEFUL Capex was 1,577 million dollars.",
    "[3M page 12] A note about leases.",
    "[3M page 61] USEFUL The cash flow table.",
    "[3M page 7] The list of directors.",
    "[3M page 3] The table of contents.",
]
VECTORS = {QUESTION: [1.0, 0.0], GENERATED: [1.0, 1.0]}  # 45 degrees apart: the cosine is 0.7071
OLD = {"deepeval_faithfulness": 1.0, "ragas_faithfulness": 1.0, "deepeval_correct": 0.8, "ragas_factual": 0.9}
EXTRA = {"ragas_relevancy": 0.7, "ragas_precision": 0.8, "ragas_recall": 0.6}


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")


def fake_embed(texts):
    """Stands in for the embedding model of the search: the question and the question made from the answer."""
    return [VECTORS[text] for text in texts]


class ExtraGroq:
    """A Groq that answers the three new RAGAS prompts as a careful judge would, and every other prompt as a perfect Groq does (an example of its schema)."""

    def __init__(self, noncommittal=0, attributed=(1, 1, 0)):
        self.noncommittal, self.attributed, self.titles = noncommittal, attributed, []

    def __call__(self, url, headers, body, service):
        user = body["messages"][1]["content"]
        title = json.loads(user.split("JSON schema:\n", 1)[1].split("\n")[0]).get("title") if "JSON schema:\n" in user else None
        self.titles.append(title)
        if title == "AnswerRelevanceOutput":
            return reply(json.dumps({"question": GENERATED, "noncommittal": self.noncommittal}))
        if title == "ContextPrecisionOutput":
            return reply(json.dumps({"reason": "checked", "verdict": 1 if "USEFUL" in user else 0}))
        if title == "ContextRecallOutput":
            return reply(json.dumps({"classifications": [{"statement": f"statement {number}", "reason": "checked", "attributed": flag} for number, flag in enumerate(self.attributed)]}))
        return perfect_groq(url, headers, body, service)


# ---------- the real RAGAS code, a fake Groq and a fake embedder under it ----------

@needs_ragas
def test_the_three_more_marks_are_the_numbers_a_hand_calculation_gives():
    post = ExtraGroq()
    chat = make_chat(post)
    scores, reasons = fw.ragas_extra_marks(chat, QUESTION, ANSWER, REFERENCE, CONTEXTS, embed_fn=fake_embed)
    assert reasons == {} and sorted(scores) == sorted(fw.EXTRA_NAMES)
    assert scores["ragas_relevancy"] == pytest.approx(0.70710678, abs=1e-6)  # the cosine of 45 degrees, the same for each of the three questions
    assert scores["ragas_precision"] == pytest.approx((1 / 1 + 2 / 3) / 2)  # useful pieces at places 1 and 3: the precision at each of them, averaged
    assert scores["ragas_recall"] == pytest.approx(2 / 3)  # 2 of the 3 statements of the reference are found in the pieces
    assert post.titles.count("AnswerRelevanceOutput") == 1 and post.titles.count("ContextPrecisionOutput") == 5 and post.titles.count("ContextRecallOutput") == 1
    assert chat.calls == fw.EXTRA_CALLS and chat.cached == 2  # the size the plan quotes: relevancy asks the same thing three times, two answers come from the cache


@needs_ragas
def test_an_answer_that_dodges_the_question_scores_zero_for_relevancy_and_nothing_else_changes():
    chat = make_chat(ExtraGroq(noncommittal=1))
    scores, reasons = fw.ragas_extra_marks(chat, QUESTION, "I cannot say.", REFERENCE, CONTEXTS, embed_fn=fake_embed)
    assert reasons == {} and scores["ragas_relevancy"] == 0.0
    assert scores["ragas_precision"] == pytest.approx((1 / 1 + 2 / 3) / 2) and scores["ragas_recall"] == pytest.approx(2 / 3)


@needs_ragas
def test_when_the_embedding_model_is_not_on_this_computer_only_the_relevancy_mark_fails_and_nothing_is_downloaded(monkeypatch):
    from ingest import embed

    monkeypatch.setattr(embed, "model_on_disk", lambda name=None: False)
    monkeypatch.setattr(embed, "embed_texts", lambda texts, model=None: pytest.fail("the model must not be used"))
    scores, reasons = fw.ragas_extra_marks(make_chat(ExtraGroq()), QUESTION, ANSWER, REFERENCE, CONTEXTS)
    assert sorted(scores) == ["ragas_precision", "ragas_recall"]
    assert reasons["ragas_relevancy"].startswith("FrameworkError") and "not on this computer" in reasons["ragas_relevancy"] and config.EMBED_MODEL in reasons["ragas_relevancy"]


@needs_ragas
def test_the_embedding_class_gives_plain_numbers_and_embeds_a_list_in_one_call():
    seen = []

    def spy(texts):
        seen.append(list(texts))
        return [[1, 0] for _ in texts]

    model = fw.ragas_embeddings(spy)
    one = model.embed_text("a")
    assert one == [1.0, 0.0] and all(isinstance(value, float) for value in one)
    assert model.embed_texts(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]] and seen[-1] == ["a", "b"]
    assert asyncio.run(model.aembed_texts(["c", "d", "e"])) == [[1.0, 0.0]] * 3 and seen[-1] == ["c", "d", "e"]
    assert asyncio.run(model.aembed_text("f")) == [1.0, 0.0] and seen[-1] == ["f"]


@needs_ragas
def test_a_mark_that_cannot_be_made_does_not_lose_the_others():
    scores, reasons = fw.ragas_extra_marks(make_chat(ExtraGroq()), QUESTION, ANSWER, REFERENCE, [], embed_fn=fake_embed)  # no piece was found
    assert sorted(scores) == ["ragas_relevancy"]
    assert reasons["ragas_precision"].startswith("ValueError") and reasons["ragas_recall"].startswith("ValueError")
    only = make_chat(ExtraGroq())
    scores, reasons = fw.ragas_extra_marks(only, QUESTION, ANSWER, REFERENCE, CONTEXTS, wanted=("ragas_recall",), embed_fn=fake_embed)
    assert list(scores) == ["ragas_recall"] and reasons == {} and only.calls == 1


@needs_ragas
def test_a_groq_limit_during_the_three_marks_stops_the_run_and_is_not_hidden_as_a_failed_mark():
    busy = judges.JudgeError("Groq answered 429: too many calls.")
    with pytest.raises(gc.GroqLimit):
        fw.ragas_extra_marks(make_chat(FakeGroq(busy)), QUESTION, ANSWER, REFERENCE, CONTEXTS, embed_fn=fake_embed)


@needs_ragas
def test_the_old_call_gives_the_old_marks_alone_and_extra_adds_the_three():
    chat = make_chat(ExtraGroq())
    args = (chat, QUESTION, ANSWER, REFERENCE, CONTEXTS)
    old, why = fw.mark_with_libraries(*args, libraries=("ragas",))
    assert sorted(old) == ["ragas_factual", "ragas_faithfulness"] and why == {}
    new, why = fw.mark_with_libraries(*args, libraries=("ragas",), extra=True, embed_fn=fake_embed)
    assert sorted(new) == sorted(["ragas_factual", "ragas_faithfulness", *fw.EXTRA_NAMES]) and why == {}
    assert new["ragas_factual"] == old["ragas_factual"] and new["ragas_faithfulness"] == old["ragas_faithfulness"]  # the first two come from the cache


# ---------- the flags and the table, without the library ----------

def saved_file(by_number):
    path = Path(config.RESULTS_DIR) / "frameworks" / "base_test.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = {f"financebench_id_{number:05d}": marks for number, marks in by_number.items()}
    path.write_text(json.dumps({"run": "base_test.json", "model": "m", "scores": scores, "errors": {}}), encoding="utf-8")
    return path


def saved_scores():
    return json.loads((Path(config.RESULTS_DIR) / "frameworks" / "base_test.json").read_text(encoding="utf-8"))["scores"]


def quiet_chat():
    return gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda seconds: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))


@pytest.fixture
def six_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(fw, "load_cases", lambda: make_cases())
    return write_run(tmp_path, [run_item(number, answer()) for number in range(1, 7)])


def test_the_plan_names_the_three_more_marks_the_size_and_the_questions_that_lack_them(six_questions, monkeypatch, capsys):
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": True, "ragas": True})
    saved_file({1: OLD, 2: {**OLD, **EXTRA}})
    assert fw.main([str(six_questions)], chat=pytest.fail) == 0
    out = capsys.readouterr().out
    assert "Three more RAGAS marks are on" in out and config.EMBED_MODEL in out and "Leave them out with --no-extra" in out
    assert "About 18 calls and 16 thousand tokens a question" in out and "Questions marked earlier that lack them: 1." in out and "--fill" in out and "%" not in out
    assert "This run would mark 4 more: 00003, 00004, 00005, 00006" in out
    assert fw.main([str(six_questions), "--fill"], chat=pytest.fail) == 0
    assert "This run would mark 5 more: 00001, 00003, 00004, 00005, 00006" in capsys.readouterr().out
    assert fw.main([str(six_questions), "--no-extra"], chat=pytest.fail) == 0
    plain = capsys.readouterr().out
    assert "Three more RAGAS marks" not in plain and "About 11 calls and 10 thousand tokens a question" in plain
    assert fw.main([str(six_questions), "--only", "deepeval"], chat=pytest.fail) == 0
    assert "Three more RAGAS marks" not in capsys.readouterr().out  # they are RAGAS marks


def test_fill_gives_the_questions_marked_before_turn_12_the_three_marks_and_keeps_their_first_four(six_questions, capsys):
    saved_file({1: OLD, 2: {**OLD, **EXTRA}})
    made = []

    def the_new_marks_only(chat, question, reply_text, reference, contexts):
        made.append(question)
        return dict(EXTRA), {}

    assert fw.main([str(six_questions), "--run", "--fill", "--limit", "1"], chat=quiet_chat(), mark_fn=the_new_marks_only) == 0
    out = capsys.readouterr().out
    assert made == ["question 1?"]
    assert "[1/1] 00001 RG answer relevancy 0.70 | RG context precision 0.80 | RG context recall 0.60 | judge: supported yes, correct yes" in out
    assert saved_scores()["financebench_id_00001"] == {**OLD, **EXTRA}  # the first four marks are still there
    assert "The three more RAGAS marks, the mean over the questions that have them: RAGAS answer relevancy 0.70 (2 questions)" in out and "%" not in out


def test_without_fill_a_question_marked_before_turn_12_is_left_alone(six_questions):
    saved_file({1: OLD})
    made = []

    def record(chat, question, reply_text, reference, contexts):
        made.append(question)
        return {**OLD, **EXTRA}, {}

    assert fw.main([str(six_questions), "--run", "--limit", "1"], chat=quiet_chat(), mark_fn=record) == 0
    assert made == ["question 2?"] and saved_scores()["financebench_id_00001"] == OLD


def test_the_flags_decide_whether_the_real_marking_asks_for_the_three_marks(six_questions, monkeypatch):
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": True, "ragas": True})
    asked = []

    def spy(chat, question, reply_text, reference, contexts, libraries=fw.LIBRARIES, extra=False, embed_fn=None):
        asked.append((libraries, extra))
        return {}, {}

    monkeypatch.setattr(fw, "mark_with_libraries", spy)
    for flags in ([], ["--no-extra"], ["--only", "ragas"], ["--only", "deepeval"]):
        assert fw.main([str(six_questions), "--run", "--limit", "1", *flags], chat=quiet_chat()) == 0
    assert asked == [(("deepeval", "ragas"), True), (("deepeval", "ragas"), False), (("ragas",), True), (("deepeval",), False)]


def test_the_three_more_marks_are_shown_and_averaged_but_never_set_against_the_judge():
    saved = {"scores": {"financebench_id_00001": {**OLD, **EXTRA}, "financebench_id_00002": {**OLD, "ragas_relevancy": 0.5}}, "errors": {}}
    run = {"cases": [run_item(1, answer()), run_item(2, answer())]}
    labels = [label for label, _ in fw.judge_pairs(run, saved)]
    assert len(labels) == 4 and not any(word in label for label in labels for word in ("relevancy", "precision", "recall"))
    text = fw.extra_summary(saved)
    assert "RAGAS answer relevancy 0.60 (2 questions)" in text and "RAGAS context precision 0.80 (1 question)" in text and "RAGAS context recall 0.60 (1 question)" in text and "%" not in text
    assert fw.extra_summary({"scores": {"a": OLD}, "errors": {}}) == ""
    assert fw.missing_extra(OLD) and fw.missing_extra({**OLD, "ragas_relevancy": 1.0}) and not fw.missing_extra({**OLD, **EXTRA})


def test_the_names_of_the_three_more_marks_do_not_clash_with_the_four_of_turn_6():
    old_names = {name for name, *_ in fw.METRICS}
    assert len(old_names) == 4 and set(fw.EXTRA_NAMES).isdisjoint(old_names) and all(name.startswith("ragas_") for name in fw.EXTRA_NAMES)
    assert [label for _, label in fw.EXTRA_MARKS] == ["RAGAS answer relevancy", "RAGAS context precision", "RAGAS context recall"]
    assert fw.CALLS_PER_QUESTION == 11 and fw.TOKENS_PER_QUESTION == 10000  # the size of the four old marks did not change
