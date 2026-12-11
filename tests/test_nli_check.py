"""Tests for turn 6: the NLI claim check (python -m evals.nli_check).

A fake model stands in, so nothing is downloaded and no key is needed. One test builds a tiny random model on the spot to check the real loading code,
and is skipped where the libraries for that are not installed. Run from the project folder:
    python -m pytest -q tests\\test_nli_check.py
"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import config  # noqa: E402
from evals import nli_check as nli  # noqa: E402

DOC = "3M_2018_10K"
PAGE_60 = "Capital expenditures: purchases of property, plant and equipment were 1,577 million dollars in 2018. The company paid dividends of 3,193 million dollars."
PAGE_61 = "Net income attributable to 3M was 5,349 million dollars in 2018, compared with 4,858 million dollars in 2017."


@pytest.fixture(autouse=True)
def clean_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def fake_scorer(pairs):
    """(contradiction, entailment, neutral): entailment when the statement is in the premise, contradiction when the premise has other numbers, else neutral."""
    scores = []
    for premise, statement in pairs:
        _, wanted = nli.tokens(statement)
        _, have = nli.tokens(premise)
        if " ".join(statement.lower().split()).rstrip(".") in premise.lower():
            scores.append((0.02, 0.95, 0.03))
        elif wanted and have and not (wanted & have):
            scores.append((0.9, 0.05, 0.05))
        else:
            scores.append((0.1, 0.1, 0.8))
    return scores


PIECES = [{"doc": DOC, "page": 60, "piece": 1, "text": PAGE_60}, {"doc": DOC, "page": 61, "piece": 1, "text": PAGE_61}]


# ---------- claims and stretches ----------

def test_an_answer_is_split_into_claims_and_a_decimal_point_does_not_end_one():
    claims = nli.split_claims("Capex was 1,577 million dollars in 2018. Net income rose to 5.2 billion dollars (up 3.5 percent)! OK.")
    assert claims == ["Capex was 1,577 million dollars in 2018.", "Net income rose to 5.2 billion dollars (up 3.5 percent)!"]
    assert nli.split_claims("") == [] and nli.split_claims(None) == [] and nli.split_claims("Yes.") == []


def test_stretches_share_200_characters_and_carry_their_page():
    text = "".join(str(number)[-1] for number in range(2000))
    windows = nli.make_windows([{"doc": DOC, "page": 60, "text": text}, {"doc": DOC, "page": 61, "text": ""}])
    assert len(windows) == 3 and all(label == f"{DOC} p60" for label, _ in windows) and all(len(chunk) <= nli.WINDOW_CHARS for _, chunk in windows)
    assert windows[0][1][nli.WINDOW_STEP:] == windows[1][1][: nli.WINDOW_CHARS - nli.WINDOW_STEP]
    assert nli.make_windows(None) == [] and len(nli.make_windows([{"doc": "A", "page": 1, "text": "short"}])) == 1


def test_stretches_are_ranked_by_shared_words_and_numbers():
    claim = nli.tokens("Capex was 1,577 million dollars.")
    assert nli.overlap(claim, PAGE_60) > nli.overlap(claim, PAGE_61)
    assert nli.tokens("It cost 1,577.")[1] == {"1577"}


# ---------- one claim, one answer ----------

def test_a_claim_is_shown_contradicted_or_not_shown():
    windows = nli.make_windows(PIECES)
    shown = nli.check_claim("Purchases of property, plant and equipment were 1,577 million dollars in 2018.", windows, fake_scorer)
    assert shown["verdict"] == "shown" and shown["where"] == f"{DOC} p60" and shown["entail"] == 0.95
    wrong = nli.check_claim("Capital expenditures were 9,999 million dollars.", windows, fake_scorer)
    assert wrong["verdict"] == "contradicted" and wrong["contra"] == 0.9
    unknown = nli.check_claim("The company opened a new office in Lisbon.", windows, fake_scorer)
    assert unknown["verdict"] == "not shown"
    assert nli.check_claim("Anything at all here.", [], fake_scorer)["verdict"] == "not shown"


def test_an_answer_passes_only_when_every_claim_is_shown():
    good = nli.check_answer({"answer": "Purchases of property, plant and equipment were 1,577 million dollars in 2018.", "pieces": PIECES}, fake_scorer)
    assert good["passed"] and len(good["claims"]) == 1
    mixed = nli.check_answer({"answer": "Purchases of property, plant and equipment were 1,577 million dollars in 2018. The company opened a new office in Lisbon.", "pieces": PIECES}, fake_scorer)
    assert not mixed["passed"] and [claim["verdict"] for claim in mixed["claims"]] == ["shown", "not shown"]
    assert nli.check_answer({"answer": "", "pieces": PIECES}, fake_scorer)["passed"] is False


# ---------- the model ----------

def test_scores_become_probabilities_and_probabilities_are_kept():
    probs = nli.probabilities([2.0, 0.5, -1.0])
    assert abs(sum(probs) - 1) < 1e-9 and probs[0] > probs[1] > probs[2]
    assert nli.probabilities([0.2, 0.7, 0.1]) == [0.2, 0.7, 0.1]
    with pytest.raises(nli.NliError, match="not 3"):
        nli.probabilities([0.4, 0.6])


def test_the_labels_of_the_model_decide_the_order():
    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}))
    names = nli.label_names(model)
    assert names == ["entailment", "neutral", "contradiction"]
    assert nli.canonical((0.7, 0.2, 0.1), names) == (0.1, 0.7, 0.2)  # (contradiction, entailment, neutral)
    inner = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})))
    assert nli.label_names(inner) == ["contradiction", "entailment", "neutral"]
    unnamed = SimpleNamespace(config=SimpleNamespace(id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}))
    assert nli.label_names(unnamed) == list(nli.LABELS) and nli.label_names(SimpleNamespace()) == list(nli.LABELS)


def install_fake_library(monkeypatch, logits, labels=None, fail=None):
    made = []

    class CrossEncoder:
        def __init__(self, name):
            if fail:
                raise fail
            made.append(name)
            self.config = SimpleNamespace(id2label=labels) if labels else None

        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [logits for _ in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=CrossEncoder))
    return made


def test_load_scorer_uses_the_model_and_returns_probabilities_in_a_fixed_order(monkeypatch):
    made = install_fake_library(monkeypatch, [0.1, 4.0, 0.2], labels={0: "contradiction", 1: "entailment", 2: "neutral"})
    scorer = nli.load_scorer("some/model")
    outputs = scorer([("premise", "statement"), ("premise two", "statement two")])
    assert made == ["some/model"] and len(outputs) == 2 and outputs[0][1] > 0.9 and abs(sum(outputs[0]) - 1) < 1e-9 and scorer([]) == []
    install_fake_library(monkeypatch, [4.0, 0.1, 0.2], labels={0: "entailment", 1: "neutral", 2: "contradiction"})
    assert nli.load_scorer("other")([("p", "s")])[0][1] > 0.9  # the model's own order is read, so entailment is still the second number


def test_load_scorer_explains_a_missing_library_and_a_failed_download(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(nli.NliError, match="pip install -r requirements.txt"):
        nli.load_scorer()
    install_fake_library(monkeypatch, [0, 0, 0], fail=OSError("no internet"))
    with pytest.raises(nli.NliError, match="Hugging Face"):
        nli.load_scorer("some/model")


def test_the_real_loading_code_reads_a_tiny_model_from_a_folder(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("torch")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list("abcdefghijklmnopqrstuvwxyz0123456789") + ["capex", "was", "million", "the", "of"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    folder = tmp_path / "tiny"
    try:
        tokenizer = transformers.BertTokenizer(str(tmp_path / "vocab.txt"))
        settings = transformers.BertConfig(
            vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
            num_labels=3, id2label={0: "contradiction", 1: "entailment", 2: "neutral"}, label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
        )
        transformers.BertForSequenceClassification(settings).save_pretrained(folder)
        tokenizer.save_pretrained(folder)
    except Exception as err:  # noqa: BLE001 - another version of the library may not build it this way: then there is nothing to check here
        pytest.skip(f"could not build a tiny test model with this version of transformers: {type(err).__name__}")
    scorer = nli.load_scorer(str(folder))
    outputs = scorer([("capex was 5 million", "capex was 5 million"), ("the of", "million")])
    assert len(outputs) == 2 and all(len(output) == 3 and abs(sum(output) - 1) < 1e-4 and all(0 <= value <= 1 for value in output) for output in outputs)


# ---------- the command ----------

def answered(number, text, found=True, supported=None, pieces=PIECES):
    record = {"id": f"financebench_id_{number:05d}", "error": "", "answer": {"answer": text, "found": found, "pieces": pieces}, "judge": None}
    if supported is not None:
        record["judge"] = {"supported": {"passed": supported}}
    return record


def make_run(tmp_path):
    cases = [
        answered(1, "Purchases of property, plant and equipment were 1,577 million dollars in 2018.", supported=True),
        answered(2, "The company opened a new office in Lisbon.", supported=False),
        answered(3, "The pieces do not show the answer.", found=False),
        answered(4, "Net income attributable to 3M was 5,349 million dollars in 2018.", supported=True),
        {"id": "financebench_id_00005", "error": "boom", "answer": None},
    ]
    path = tmp_path / "base_test.json"
    path.write_text(json.dumps({"tag": "base", "split": "test", "settings": {"mode": "plain"}, "cases": cases}), encoding="utf-8")
    return path


def test_without_run_the_command_only_prints_the_plan_and_downloads_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(nli, "load_scorer", lambda *a: pytest.fail("the model must not be loaded without --run"))
    assert nli.main([str(make_run(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "CLAUDE COST: 0 cents" in out and "3 can be checked" in out and "DOWNLOAD" in out and nli.DEFAULT_MODEL in out and "--run --limit 3" in out
    assert not (Path(config.RESULTS_DIR) / "nli").exists()


def test_run_checks_the_answers_prints_each_and_sets_them_beside_the_judge(tmp_path, capsys):
    path = make_run(tmp_path)
    assert nli.main([str(path), "--run"], scorer=fake_scorer) == 0
    out = capsys.readouterr().out
    assert "[1/3] 00001 1 claim: 1 shown, 0 not shown, 0 contradicted | NLI supported: yes | judge supported: yes" in out
    assert "[2/3] 00002 1 claim: 0 shown, 1 not shown, 0 contradicted | NLI supported: NO | judge supported: NO" in out
    assert 'not shown: "The company opened a new office in Lisbon."' in out
    mark_line = next(line for line in out.splitlines() if line.startswith("NLI (supported)"))
    assert mark_line.split()[2:] == ["3", "100", "100", "100", "0"]  # n, agreement, kappa, catch rate, false alarm
    assert "reads sentences, not tables" in out and "%" not in out
    saved = json.loads((Path(config.RESULTS_DIR) / "nli" / "base_test.json").read_text(encoding="utf-8"))
    assert set(saved["items"]) == {"financebench_id_00001", "financebench_id_00002", "financebench_id_00004"} and saved["model"] == nli.DEFAULT_MODEL
    assert (Path(config.RESULTS_DIR) / "nli" / ".gitignore").exists()  # the folder is kept out of Git


def test_a_second_run_goes_on_with_the_next_answers(tmp_path, capsys):
    path = make_run(tmp_path)
    nli.main([str(path), "--run", "--limit", "1"], scorer=fake_scorer)
    first = capsys.readouterr().out
    assert "[1/1] 00001" in first and "(1 answer checked in all)" in first  # one answer, not "1 answers"
    nli.main([str(path), "--run", "--limit", "1"], scorer=fake_scorer)
    second = capsys.readouterr().out
    assert "[1/1] 00002" in second and "00001 1 claim" not in second
    nli.main([str(path), "--run", "--limit", "5"], scorer=fake_scorer)
    third = capsys.readouterr().out
    assert "[1/1] 00004" in third
    nli.main([str(path), "--run"], scorer=fake_scorer)
    assert "Nothing new to check" in capsys.readouterr().out


def test_ids_picks_exactly_those_answers(tmp_path, capsys):
    nli.main([str(make_run(tmp_path)), "--run", "--ids", "00004"], scorer=fake_scorer)
    out = capsys.readouterr().out
    assert "[1/1] 00004" in out and "00001 1 claim" not in out and "00002 1 claim" not in out


def test_a_model_that_cannot_be_loaded_ends_the_run_with_the_reason(tmp_path, monkeypatch):
    def refuse(name):
        raise nli.NliError("The model could not be loaded: check the internet.")

    monkeypatch.setattr(nli, "load_scorer", refuse)
    with pytest.raises(SystemExit, match="check the internet"):
        nli.main([str(make_run(tmp_path)), "--run"])
