"""Tests for turn 6: DeepEval and RAGAS on a free Groq model (python -m evals.frameworks) and the Groq helper under it (evals\\groq_chat.py).

No network and no key: a fake Groq answers. The tests that run the real DeepEval and RAGAS code are skipped when those libraries are not installed
(they are in requirements-evals.txt, not in requirements.txt). Run from the project folder:
    python -m pytest -q tests\\test_frameworks.py
"""
import importlib.util
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import config  # noqa: E402
from evals import frameworks as fw  # noqa: E402
from evals import groq_chat as gc  # noqa: E402
from evals import judge as judges  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402

DOC = "3M_2018_10K"
have_deepeval = importlib.util.find_spec("deepeval") is not None
have_ragas = importlib.util.find_spec("ragas") is not None
needs_deepeval = pytest.mark.skipif(not have_deepeval, reason="DeepEval is not installed (requirements-evals.txt)")
needs_ragas = pytest.mark.skipif(not have_ragas, reason="RAGAS is not installed (requirements-evals.txt)")


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")


def reply(text, tokens=(10, 5)):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}}


class FakeGroq:
    """Stands in for the Groq address: gives the replies one by one, then repeats the last. A reply that is an Exception is raised."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, headers, body, service):
        self.calls.append(body)
        item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(item, Exception):
            raise item
        return reply(item) if isinstance(item, str) else item


def make_chat(post, **options):
    sleeps = []
    chat = gc.GroqChat("llama-test", post_fn=post, sleep=sleeps.append, pause=options.pop("pause", 0), cache=judges.JsonlCache(Path(config.DATA_DIR) / "cache" / "framework_cache.jsonl"), **options)
    chat.sleeps = sleeps
    return chat


try:
    from pydantic import BaseModel

    class Verdict(BaseModel):
        verdict: str
        score: int
except ImportError:  # pydantic comes with the project libraries; without it the tests that need it are skipped
    Verdict = None

needs_pydantic = pytest.mark.skipif(Verdict is None, reason="pydantic is not installed")


# ---------- reading a reply ----------

def test_extract_json_finds_the_object_in_a_plain_fenced_or_wrapped_reply():
    assert gc.extract_json('{"a": 1}') == {"a": 1}
    assert gc.extract_json('Here you go:\n```json\n{"a": 2}\n```') == {"a": 2}
    assert gc.extract_json('I think {"a": 3} is right.') == {"a": 3}
    assert gc.extract_json('<think>maybe {"a": 0}</think>{"a": 4}') == {"a": 4}
    for bad in ("no json here", "[1, 2]", "", '{"a": '):
        with pytest.raises(ValueError):
            gc.extract_json(bad)


# ---------- the Groq helper ----------

def test_a_finished_call_is_kept_and_not_made_twice():
    post = FakeGroq("hello")
    chat = make_chat(post)
    assert chat.text("say hello") == "hello" and chat.text("say hello") == "hello"
    assert len(post.calls) == 1 and chat.calls == 1 and chat.cached == 1 and chat.tokens_in == 10 and chat.tokens_out == 5
    assert post.calls[0]["model"] == "llama-test" and post.calls[0]["temperature"] == 0
    again = make_chat(FakeGroq(Exception("must not be called")))
    assert again.text("say hello") == "hello" and again.calls == 0  # a new run reads the file


def test_calls_are_spaced_by_the_pause():
    clock = iter([100.0, 100.5, 100.5, 105.0, 105.0, 106.0, 106.0])
    post = FakeGroq("a")
    sleeps = []
    chat = gc.GroqChat("m", post_fn=post, sleep=sleeps.append, pause=2.5, clock=lambda: next(clock), cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    chat.text("one")
    chat.text("two")  # 0.5 seconds after the first: a wait of 2.0
    chat.text("three")  # 4.5 seconds after: no wait
    assert sleeps == [pytest.approx(2.0)]


@needs_pydantic
def test_structured_gives_an_object_and_tries_once_more_with_a_reminder():
    post = FakeGroq("sorry, no", '{"verdict": "yes", "score": 3}')
    chat = make_chat(post)
    result = chat.structured("Mark this.", Verdict)
    assert result.verdict == "yes" and result.score == 3 and len(post.calls) == 2
    assert "JSON schema" in post.calls[0]["messages"][1]["content"] and "not one JSON object" in post.calls[1]["messages"][1]["content"]
    bad = make_chat(FakeGroq('{"verdict": 5}'))
    with pytest.raises(judges.JudgeError, match="twice"):
        bad.structured("Mark this too.", Verdict)


@needs_pydantic
def test_a_reply_that_did_not_fit_is_not_kept_so_a_later_run_asks_again():
    chat = make_chat(FakeGroq("no json"))
    with pytest.raises(judges.JudgeError):
        chat.structured("Mark this.", Verdict)
    assert chat.calls == 2
    fresh = make_chat(FakeGroq('{"verdict": "yes", "score": 1}'))
    assert fresh.structured("Mark this.", Verdict).score == 1 and fresh.cached == 0


def test_a_busy_minute_waits_once_and_then_goes_on():
    busy = judges.JudgeError("Groq answered 429: too many calls: wait a minute and run again (the cache keeps what is done).")
    chat = make_chat(FakeGroq(busy, "fine"))
    assert chat.text("hello") == "fine" and gc.MINUTE_WAIT in chat.sleeps


def test_a_limit_that_stays_stops_the_run_in_plain_words():
    busy = judges.JudgeError("Groq answered 429: too many calls.")
    chat = make_chat(FakeGroq(busy))
    with pytest.raises(gc.GroqLimit, match="tomorrow if needed"):
        chat.text("hello")
    assert gc.MINUTE_WAIT in chat.sleeps and chat.calls == 0


def test_a_daily_limit_is_told_from_a_per_minute_limit_by_the_text_of_the_error(monkeypatch):
    body = b'{"error": {"message": "Rate limit reached for model on tokens per day (TPD): Limit 100000, Used 99000. Please try again in 9m."}}'

    def refuse(request, timeout=60):
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    sleeps = []
    chat = gc.GroqChat("m", sleep=sleeps.append, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    with pytest.raises(gc.GroqLimit, match="limit for each day"):
        chat.text("hello")
    assert gc.MINUTE_WAIT not in sleeps and chat.calls == 0  # no use waiting a minute for a limit that lasts the day


def test_other_groq_problems_are_not_hidden():
    with pytest.raises(judges.JudgeError, match="401"):
        make_chat(FakeGroq(judges.JudgeError("Groq answered 401: the key was refused."))).text("hello")
    with pytest.raises(judges.JudgeError, match="empty"):
        make_chat(FakeGroq({"choices": []})).text("hello")


def test_without_a_key_the_helper_says_so(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    with pytest.raises(judges.JudgeError, match="Missing GROQ_API_KEY"):
        make_chat(FakeGroq("x")).text("hello")


# ---------- which questions, and what is read ----------

def answer(text="Capex was 1,577 million dollars.", found=True, pieces=None, cites=((DOC, 60),)):
    pieces = [{"doc": DOC, "page": 59, "piece": 1, "text": "page fifty nine " * 20}, {"doc": DOC, "page": 60, "piece": 1, "text": "page sixty " * 20}] if pieces is None else pieces
    return {"answer": text, "found": found, "pieces": pieces, "citations": [{"doc": d, "page": p} for d, p in cites]}


def run_item(number, record, correct=True, supported=True, error=""):
    judge = {}
    if correct is not None:
        judge["correct"] = {"passed": correct}
    if supported is not None:
        judge["supported"] = {"passed": supported}
    return {"id": f"financebench_id_{number:05d}", "error": error, "answer": record, "judge": judge or None}


def test_only_answers_that_can_be_marked_are_taken():
    run = {"cases": [run_item(1, answer()), run_item(2, answer(found=False)), run_item(3, answer(text="  ")), run_item(4, answer(pieces=[])),
                     run_item(5, answer(), error="boom"), run_item(6, None)]}
    assert [item["id"] for item in fw.usable_items(run)] == ["financebench_id_00001"]


def test_the_context_has_the_cited_pages_first_and_is_cut_to_the_size():
    texts, cut = fw.context_texts(answer(), max_chars=100000)
    assert not cut and texts[0].startswith(f"[{DOC} page 60]") and texts[1].startswith(f"[{DOC} page 59]")
    texts, cut = fw.context_texts(answer(), max_chars=100)
    assert cut and sum(len(text.split("] ", 1)[1]) for text in texts) == 100 and texts[0].startswith(f"[{DOC} page 60]")
    assert fw.context_texts({"pieces": []}) == ([], False)


def test_the_next_questions_are_the_ones_not_marked_yet():
    items = [run_item(number, answer()) for number in range(1, 6)]
    done = {"financebench_id_00001", "financebench_id_00002"}
    assert [item["id"][-5:] for item in fw.choose(items, done, 2)] == ["00003", "00004"]
    assert [item["id"][-5:] for item in fw.choose(items, done, 9, ["00002", "financebench_id_00005"])] == ["00002", "00005"]
    assert fw.choose(items, done, 0) == []


# ---------- the command ----------

def make_cases(count=6):
    return [Case(id=f"financebench_id_{number:05d}", split="test", company="3M", doc=DOC, doc_type="10K", question_type="metrics-generated", reasoning_type="Numerical reasoning",
                 question=f"question {number}?", answer=f"reference {number}", justification="", evidence=(Evidence(page=60, text="e"),)) for number in range(1, count + 1)]


def write_run(tmp_path, items):
    path = tmp_path / "base_test.json"
    path.write_text(json.dumps({"tag": "base", "split": "test", "settings": {"mode": "plain"}, "cases": items}), encoding="utf-8")
    return path


def good_marks(chat, question, reply_text, reference, contexts):
    return {"deepeval_faithfulness": 1.0, "ragas_faithfulness": 1.0, "deepeval_correct": 0.8, "ragas_factual": 0.9}, {}


@pytest.fixture
def six_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(fw, "load_cases", lambda: make_cases())
    items = [run_item(number, answer(), correct=number != 2, supported=number != 2) for number in range(1, 7)]
    return write_run(tmp_path, items)


def test_without_run_the_command_prints_the_plan_and_makes_no_call(six_questions, monkeypatch, capsys):
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": False, "ragas": True})
    assert fw.main([str(six_questions)], chat=pytest.fail) == 0
    out = capsys.readouterr().out
    assert "CLAUDE COST: 0 cents" in out and "6 can be marked" in out and "This run would mark 5 more" in out
    assert "deepeval NO" in out and "ragas yes" in out and "GROQ_API_KEY: set" in out and "requirements-evals.txt" in out
    assert "--run --limit 5" in out and "%" not in out
    assert not (Path(config.RESULTS_DIR) / "frameworks").exists()


def test_run_marks_the_next_questions_prints_each_and_sets_them_beside_the_judge(six_questions, capsys):
    chat = gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda s: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    assert fw.main([str(six_questions), "--run", "--limit", "3"], chat=chat, mark_fn=good_marks) == 0
    out = capsys.readouterr().out
    assert "[1/3] 00001 DE faithfulness 1.00 | RG faithfulness 1.00 | DE GEval correct 0.80 | RG factual correctness 0.90 | judge: supported yes, correct yes" in out
    assert "[2/3] 00002" in out and "judge: supported NO, correct NO" in out
    mark_line = next(line for line in out.splitlines() if line.startswith("DeepEval faithfulness (supported)"))
    assert mark_line.split()[3:] == ["3", "67", "0", "0", "0"]  # n, agreement, kappa, catch rate, false alarm: a mark that says yes to all is no better than luck
    assert any(line.startswith("RAGAS factual correctness (correct)") for line in out.splitlines())
    assert "Groq calls: 0 new, 0 from the cache. Claude cents: 0." in out and "With so few questions these numbers are rough" in out and "%" not in out
    saved = json.loads((Path(config.RESULTS_DIR) / "frameworks" / "base_test.json").read_text(encoding="utf-8"))
    assert sorted(saved["scores"]) == ["financebench_id_00001", "financebench_id_00002", "financebench_id_00003"] and saved["errors"] == {}
    assert "question" not in json.dumps(saved) and (Path(config.RESULTS_DIR) / "frameworks" / ".gitignore").exists()  # no question text, kept out of Git


def test_a_second_run_goes_on_with_the_next_questions_and_the_table_grows(six_questions, capsys):
    chat = gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda s: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    fw.main([str(six_questions), "--run", "--limit", "2"], chat=chat, mark_fn=good_marks)
    capsys.readouterr()
    fw.main([str(six_questions), "--run", "--limit", "2"], chat=chat, mark_fn=good_marks)
    out = capsys.readouterr().out
    assert "[1/2] 00003" in out and "00001 DE" not in out and "(4 questions marked in all)" in out


def test_a_mark_that_failed_is_named_kept_and_tried_again_next_time(six_questions, capsys):
    calls = []

    def sometimes(chat, question, reply_text, reference, contexts):
        calls.append(question)
        if len(calls) == 1:
            return {"deepeval_faithfulness": 1.0}, {"ragas_faithfulness": "ValueError: no statements"}
        return good_marks(chat, question, reply_text, reference, contexts)

    chat = gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda s: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    fw.main([str(six_questions), "--run", "--limit", "1"], chat=chat, mark_fn=sometimes)
    out = capsys.readouterr().out
    assert "RG faithfulness FAILED" not in out and "ragas_faithfulness FAILED" in out and "ragas_faithfulness: ValueError: no statements" in out
    saved = json.loads((Path(config.RESULTS_DIR) / "frameworks" / "base_test.json").read_text(encoding="utf-8"))
    assert saved["errors"] == {"financebench_id_00001": {"ragas_faithfulness": "ValueError: no statements"}}
    fw.main([str(six_questions), "--run", "--limit", "1"], chat=chat, mark_fn=sometimes)
    again = capsys.readouterr().out
    assert "[1/1] 00001" in again  # the question with a failed mark comes first
    saved = json.loads((Path(config.RESULTS_DIR) / "frameworks" / "base_test.json").read_text(encoding="utf-8"))
    assert saved["errors"] == {}


def test_when_groq_says_stop_the_work_so_far_is_saved_and_the_run_ends_with_the_reason(six_questions, capsys):
    count = []

    def stops(chat, question, reply_text, reference, contexts):
        count.append(1)
        if len(count) == 2:
            raise gc.GroqLimit("Groq says too many calls. Run it again later.")
        return good_marks(chat, question, reply_text, reference, contexts)

    chat = gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda s: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    assert fw.main([str(six_questions), "--run", "--limit", "4"], chat=chat, mark_fn=stops) == 1
    out = capsys.readouterr().out
    assert "STOPPED: Groq says too many calls" in out and "[1/4] 00001" in out and "[2/4]" not in out
    assert list(json.loads((Path(config.RESULTS_DIR) / "frameworks" / "base_test.json").read_text(encoding="utf-8"))["scores"]) == ["financebench_id_00001"]


def test_run_needs_a_key_and_the_libraries_and_says_so_plainly(six_questions, monkeypatch):
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": False, "ragas": False})
    with pytest.raises(SystemExit, match="separate virtual environment"):
        fw.main([str(six_questions), "--run"])
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": True, "ragas": True})
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    with pytest.raises(SystemExit, match="Missing GROQ_API_KEY"):
        fw.main([str(six_questions), "--run"])


def test_a_question_that_is_not_in_the_question_files_is_skipped_not_fatal(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fw, "load_cases", lambda: make_cases(1))
    path = write_run(tmp_path, [run_item(1, answer()), run_item(77, answer())])
    chat = gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda s: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))
    fw.main([str(path), "--run"], chat=chat, mark_fn=good_marks)
    assert "00077: the question is not in your question files, skipped." in capsys.readouterr().out


def test_both_libraries_are_told_not_to_phone_home(monkeypatch):
    monkeypatch.delenv("DEEPEVAL_TELEMETRY_OPT_OUT", raising=False)
    monkeypatch.delenv("RAGAS_DO_NOT_TRACK", raising=False)
    fw.quiet_libraries()
    assert os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] == "YES" and os.environ["RAGAS_DO_NOT_TRACK"] == "true"


# ---------- the two real libraries, with a fake Groq under them ----------

def example(schema, defs=None):
    """A valid example value for a JSON schema: what a perfect Groq reply would hold."""
    defs = defs or schema.get("$defs", {})
    if "$ref" in schema:
        return example(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return next((example(part, defs) for part in schema["anyOf"] if part.get("type") != "null"), None)
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {key: example(value, defs) for key, value in schema.get("properties", {}).items()}
    if kind == "array":
        return [example(schema.get("items", {}), defs)]
    if kind == "string":
        return "yes"
    if kind in ("number", "integer"):
        return 1
    if kind == "boolean":
        return True
    return "yes"


def perfect_groq(url, headers, body, service):
    """A Groq that reads the JSON schema in the prompt and answers with an example of it."""
    user = body["messages"][1]["content"]
    if "JSON schema:\n" not in user:  # a prompt without a schema: the library's own prompt asks for JSON text in its own words
        return reply(json.dumps({"score": 8, "reason": "fine"}))
    schema = json.loads(user.split("JSON schema:\n", 1)[1].split("\n")[0])
    return reply(json.dumps(example(schema)))


@needs_deepeval
def test_deepeval_marks_an_answer_through_the_groq_helper(tmp_path):
    fw.quiet_libraries()
    chat = make_chat(perfect_groq)
    scores, reasons = fw.deepeval_marks(chat, "What was capex?", "Capex was 1,577 million dollars.", "$1,577 million", ["[3M page 60] Capex was 1,577 million dollars."])
    assert sorted(scores) == ["deepeval_correct", "deepeval_faithfulness"] and reasons == {} and all(0.0 <= value <= 1.0 for value in scores.values())
    assert chat.calls >= 4


@needs_ragas
def test_ragas_marks_an_answer_through_the_groq_helper(tmp_path):
    fw.quiet_libraries()
    chat = make_chat(perfect_groq)
    scores, reasons = fw.ragas_marks(chat, "What was capex?", "Capex was 1,577 million dollars.", "$1,577 million", ["[3M page 60] Capex was 1,577 million dollars."])
    assert sorted(scores) == ["ragas_factual", "ragas_faithfulness"] and reasons == {} and all(0.0 <= value <= 1.0 for value in scores.values())
    assert chat.calls >= 4


@pytest.mark.skipif(not (have_deepeval and have_ragas), reason="DeepEval or RAGAS is not installed (requirements-evals.txt)")
def test_a_repeat_of_the_same_marking_is_answered_from_the_cache():
    chat = make_chat(perfect_groq)
    args = (chat, "What was capex?", "Capex was 1,577 million dollars.", "$1,577 million", ["[3M page 60] Capex was 1,577 million dollars."])
    first, _ = fw.mark_with_libraries(*args)
    made = chat.calls
    second, _ = fw.mark_with_libraries(*args)
    assert sorted(first) == sorted(second) == sorted(name for name, *_ in fw.METRICS) and chat.calls == made and chat.cached >= made


def test_a_mark_that_cannot_be_read_is_a_reason_not_a_crash():
    scores, reasons = fw.attempt({"a": lambda: 0.5, "b": lambda: float("nan"), "c": lambda: 1 / 0, "d": lambda: 7})
    assert scores == {"a": 0.5, "d": 1.0} and reasons["b"].startswith("FrameworkError") and reasons["c"].startswith("ZeroDivisionError")
    with pytest.raises(gc.GroqLimit):
        fw.attempt({"x": lambda: (_ for _ in ()).throw(gc.GroqLimit("stop"))})
