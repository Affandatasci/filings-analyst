"""Turn 6: DeepEval and RAGAS on a free Groq model, next to your own judge.

    python -m evals.frameworks                                   the plan: what is installed, which questions, how many calls. No call is made
    python -m evals.frameworks results\\runs\\base_test.json --run --limit 5
    python -m evals.frameworks --run --ids 01928,00735           only these questions

COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents. A free Groq model (GROQ_API_KEY in .env) does the marking, not Claude.

What it does: it takes the saved answers of a run (results\\runs), has DeepEval and RAGAS mark them, and sets their marks next to the verdicts of your own
judge in the same file. Four marks per answer, each from 0 to 1:
    DeepEval FaithfulnessMetric and RAGAS Faithfulness   is every claim of the answer in the pieces the bot was given?   compared with the judge's supported
    DeepEval GEval (correctness) and RAGAS FactualCorrectness   does the answer say what the reference answer says?      compared with the judge's correct
The table at the end gives agreement, kappa (agreement beyond luck), catch rate and false alarm for each, with the judge as the reference.
Read it as: how far two well known tools agree with a judge that was checked against your own marks. It is not a score of the bot.

Turn 12 adds three more RAGAS marks to every answer that RAGAS marks. They are numbers from 0 to 1 and the judge has no verdict for them, so they are shown and averaged, not scored for agreement:
    RAGAS answer relevancy   does the answer address the question that was asked? The free Groq model turns the answer back into questions, and the same local embedding model that the
                             search uses (config.EMBED_MODEL) compares each one with the real question. That model must already be on this computer: nothing is downloaded
    RAGAS context precision  are the pieces that help ranked above the pieces that do not? One call for each piece, using the reference answer
    RAGAS context recall     is every statement of the reference answer found in the pieces? One call
    --no-extra leaves the three out. --fill gives them to questions that were marked before turn 12 (their first four marks come from the cache, so only the new calls are made)

Limits, said plainly:
    The free Groq plan allows only a few thousand words a minute and a limit for each day. 5 questions is the default. When Groq says stop, the run saves
    what it has (results\\frameworks) and every finished call (data\\cache): run the same command later and it goes on with the next questions.
    The pieces given to the marking are cut to MAX_CONTEXT_CHARS characters, cited pages first, so a long context does not use up the day. The judge saw all of them.
    DeepEval and RAGAS are not in requirements.txt (they pull in many packages). Use a separate virtual environment: pip install -r requirements.txt -r requirements-evals.txt
Send only public filings and fake files to a free service, never client data. Neither library may send anything to its makers: both are set to opt out.
"""
import argparse
import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path

import config
from evals import agreement, judge as judges, report, run_eval
from evals.cases import CaseError, load_cases
from evals.groq_chat import GroqChat, GroqLimit

DEFAULT_LIMIT = 5
MAX_CONTEXT_CHARS = 9000
FAITHFUL_PASS = 0.99  # every claim supported, like the judge's rule for supported
CORRECT_PASS = 0.5
CALLS_PER_QUESTION, TOKENS_PER_QUESTION = 11, 10000  # a rough size, measured on the structure of the four metrics, not on Groq
EXTRA_CALLS, EXTRA_TOKENS = 7, 6000  # turn 12: relevancy asks once (the same question twice more comes from the cache), precision once for each of the 5 pieces, recall once
LIBRARIES = ("deepeval", "ragas")
METRICS = (  # name of the mark, the verdict of the judge it is compared with, the score from which it counts as a pass, the table label
    ("deepeval_faithfulness", "supported", FAITHFUL_PASS, "DeepEval faithfulness"),
    ("ragas_faithfulness", "supported", FAITHFUL_PASS, "RAGAS faithfulness"),
    ("deepeval_correct", "correct", CORRECT_PASS, "DeepEval GEval correct"),
    ("ragas_factual", "correct", CORRECT_PASS, "RAGAS factual correctness"),
)
EXTRA_MARKS = (  # turn 12: three more RAGAS marks. Numbers from 0 to 1, higher is better. The judge has no verdict for them: they are shown and averaged, not scored for agreement
    ("ragas_relevancy", "RAGAS answer relevancy"),
    ("ragas_precision", "RAGAS context precision"),
    ("ragas_recall", "RAGAS context recall"),
)
EXTRA_NAMES = tuple(name for name, _ in EXTRA_MARKS)
CORRECT_CRITERIA = (
    "Decide whether the actual output gives the same facts and figures as the expected output for the question in the input. "
    "Small rounding is fine. A wrong number, unit, period or company is not."
)
INSTALL = "pip install -r requirements.txt -r requirements-evals.txt   (in a separate virtual environment: python -m venv ai_env_evals)"


class FrameworkError(RuntimeError):
    """A library is missing or does not look like the one this code was written for."""


def quiet_libraries():
    """Neither library may send anything to its makers. Set before they are imported."""
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")


def installed():
    return {name: importlib.util.find_spec(name) is not None for name in LIBRARIES}


def short(text, width=160):
    return " ".join(str(text).split())[:width]


# ---------- which questions, and what the marking gets to read ----------

def usable_items(run):
    """The answers that can be marked: an answer with text and pieces, no error, and the bot did not say that the pieces do not show it."""
    keep = []
    for item in run.get("cases", []):
        answer = item.get("answer") or {}
        if item.get("error") or not str(answer.get("answer") or "").strip() or not answer.get("pieces") or answer.get("found") is False:
            continue
        keep.append(item)
    return keep


def context_texts(answer, max_chars=MAX_CONTEXT_CHARS):
    """(the pieces the bot was given as a list of texts, whether they were cut). Pieces of cited pages first, then the others, at most max_chars in all."""
    cited = {(str(cite.get("doc")), cite.get("page")) for cite in answer.get("citations") or []}
    pieces = sorted(answer.get("pieces") or [], key=lambda piece: (str(piece.get("doc")), piece.get("page")) not in cited)  # a stable sort: cited first
    texts, used, cut = [], 0, False
    for piece in pieces:
        text = str(piece.get("text") or "").strip()
        if not text:
            continue
        room = max_chars - used
        if room <= 0:
            cut = True
            break
        if len(text) > room:
            text, cut = text[:room], True
        texts.append(f"[{piece.get('doc')} page {piece.get('page')}] {text}")
        used += len(text)
    return texts, cut


def choose(items, done, limit, ids=None):
    """The next questions to mark: not marked yet, in the order of the file, at most limit (or exactly the short ids that were asked for)."""
    if ids:
        wanted = {name.strip() for name in ids if name.strip()}
        return [item for item in items if report_short(item["id"]) in wanted or item["id"] in wanted]
    return [item for item in items if item["id"] not in done][:limit]


def report_short(case_id):
    return str(case_id).removeprefix("financebench_id_")


# ---------- the two libraries ----------

def deepeval_model(chat):
    """DeepEval talks to this object instead of OpenAI."""
    from deepeval.models import DeepEvalBaseLLM

    class GroqDeepEval(DeepEvalBaseLLM):
        def __init__(self):
            super().__init__(chat.model)

        def load_model(self):
            return self

        def generate(self, prompt, schema=None):
            return chat.structured(prompt, schema) if schema is not None else chat.text(prompt)

        async def a_generate(self, prompt, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return "groq/" + chat.model

    return GroqDeepEval()


def ragas_model(chat):
    """RAGAS talks to this object instead of OpenAI."""
    from ragas.llms.base import InstructorBaseRagasLLM

    class GroqRagas(InstructorBaseRagasLLM):
        def __init__(self):
            self.model = chat.model

        def generate(self, prompt, response_model):
            return chat.structured(prompt, response_model)

        async def agenerate(self, prompt, response_model):
            return chat.structured(prompt, response_model)

    return GroqRagas()


def number(value, name):
    """A mark as a float between 0 and 1, or an error with a plain reason."""
    if value is None or value != value:
        raise FrameworkError(f"{name} gave no score")
    return min(1.0, max(0.0, float(value)))


def deepeval_marks(chat, question, answer, reference, contexts, wanted=("deepeval_faithfulness", "deepeval_correct")):
    """{mark: score} for DeepEval. A mark that fails is left out and named in the second value: {mark: reason}."""
    from deepeval.metrics import FaithfulnessMetric, GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    model = deepeval_model(chat)
    case = LLMTestCase(input=question, actual_output=answer, expected_output=reference, retrieval_context=contexts)
    metrics = {
        "deepeval_faithfulness": lambda: FaithfulnessMetric(threshold=0.5, model=model, include_reason=False, async_mode=False),
        "deepeval_correct": lambda: GEval(
            name="Correctness", criteria=CORRECT_CRITERIA, model=model, threshold=0.5, async_mode=False,
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        ),
    }
    return attempt({name: (lambda make=metrics[name]: make().measure(case, _show_indicator=False)) for name in wanted})


def ragas_marks(chat, question, answer, reference, contexts, wanted=("ragas_faithfulness", "ragas_factual")):
    """{mark: score} for RAGAS, and {mark: reason} for the marks that failed."""
    from ragas.metrics.collections import FactualCorrectness, Faithfulness

    llm = ragas_model(chat)
    metrics = {
        "ragas_faithfulness": lambda: asyncio.run(Faithfulness(llm=llm).ascore(user_input=question, response=answer, retrieved_contexts=contexts)).value,
        "ragas_factual": lambda: asyncio.run(FactualCorrectness(llm=llm).ascore(response=answer, reference=reference)).value,
    }
    return attempt({name: metrics[name] for name in wanted})


def ragas_embeddings(embed_fn=None):
    """Turn 12: what RAGAS asks for to compare questions (answer relevancy). The local model of the search (config.EMBED_MODEL) does it, so nothing is sent anywhere and, because
    nothing is downloaded without your OK, the model must already be on this computer. embed_fn(list of texts) gives a list of vectors; the tests pass a small fake."""
    from ragas.embeddings.base import BaseRagasEmbedding

    if embed_fn is None:
        from ingest import embed

        if not embed.model_on_disk():
            raise FrameworkError(f"the embedding model {config.EMBED_MODEL} is not on this computer, and nothing is downloaded without your OK (the search needs the same model)")
        embed_fn = embed.embed_texts

    class LocalEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return self.embed_texts([text])[0]

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

        def embed_texts(self, texts, **kwargs):  # one call of the model for all the texts
            return [[float(value) for value in vector] for vector in embed_fn(list(texts))]

        async def aembed_texts(self, texts, **kwargs):
            return self.embed_texts(texts)

    return LocalEmbeddings()


def ragas_extra_marks(chat, question, answer, reference, contexts, wanted=EXTRA_NAMES, embed_fn=None):
    """Turn 12: {mark: score} for the three more RAGAS marks, and {mark: reason} for the marks that failed. A failed mark never loses the others."""
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall

    llm = ragas_model(chat)
    metrics = {
        "ragas_relevancy": lambda: asyncio.run(AnswerRelevancy(llm=llm, embeddings=ragas_embeddings(embed_fn)).ascore(user_input=question, response=answer)).value,
        "ragas_precision": lambda: asyncio.run(ContextPrecision(llm=llm).ascore(user_input=question, reference=reference, retrieved_contexts=contexts)).value,
        "ragas_recall": lambda: asyncio.run(ContextRecall(llm=llm).ascore(user_input=question, retrieved_contexts=contexts, reference=reference)).value,
    }
    return attempt({name: metrics[name] for name in wanted})


def attempt(jobs):
    """Run each job. A free Groq limit stops everything. Any other problem is kept as a reason and the other marks go on."""
    scores, reasons = {}, {}
    for name, job in jobs.items():
        try:
            scores[name] = number(job(), name)
        except GroqLimit:
            raise
        except Exception as err:  # noqa: BLE001 - a library can fail in many ways: one mark failing must not lose the others
            reasons[name] = f"{type(err).__name__}: {short(err, 140)}"
    return scores, reasons


def mark_with_libraries(chat, question, answer, reference, contexts, libraries=LIBRARIES, extra=False, embed_fn=None):
    """All the marks for one answer, from the libraries that are asked for. Returns (scores, reasons).
    extra=True (turn 12) adds the three more RAGAS marks when RAGAS is asked for. The default is False, so a call made the old way gives the old four marks."""
    quiet_libraries()
    scores, reasons = {}, {}
    for name, function in (("deepeval", deepeval_marks), ("ragas", ragas_marks)):
        if name in libraries:
            more, why = function(chat, question, answer, reference, contexts)
            scores.update(more)
            reasons.update(why)
    if extra and "ragas" in libraries:
        more, why = ragas_extra_marks(chat, question, answer, reference, contexts, embed_fn=embed_fn)
        scores.update(more)
        reasons.update(why)
    return scores, reasons


# ---------- saved marks, the plan, the table ----------

def results_path(run_path):
    return Path(config.RESULTS_DIR) / "frameworks" / (Path(run_path).stem + ".json")


def load_saved(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"scores": {}, "errors": {}}
    return {"scores": data.get("scores") or {}, "errors": data.get("errors") or {}}


def save_marks(path, run_name, model, saved):
    path = Path(path)
    run_eval.ensure_private_folder(path.parent)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"run": run_name, "model": model, "scores": saved["scores"], "errors": saved["errors"]}, indent=1), encoding="utf-8")
    os.replace(temp, path)


def judge_pairs(run, saved, libraries=LIBRARIES):
    """For each mark: (the judge's pass, the tool's pass) over the questions that have both. Returns [(label, pairs)]."""
    by_id = {item["id"]: item for item in run.get("cases", [])}
    named = []
    for name, kind, pass_at, label in METRICS:
        if name.split("_")[0] not in libraries:
            continue
        pairs = []
        for case_id, scores in saved["scores"].items():
            verdict = ((by_id.get(case_id) or {}).get("judge") or {}).get(kind)
            if verdict is not None and name in scores:
                pairs.append((bool(verdict["passed"]), scores[name] >= pass_at))
        named.append((f"{label} ({kind})", pairs))
    return named


def missing_extra(scores):
    """Turn 12: True when a question was marked without all three more RAGAS marks (a question marked before turn 12, or one where a mark failed)."""
    return any(name not in scores for name in EXTRA_NAMES)


def extra_summary(saved):
    """Turn 12: one plain line with the mean of each of the three more RAGAS marks over the questions that have it, or an empty text when none has."""
    parts = []
    for name, label in EXTRA_MARKS:
        values = [scores[name] for scores in saved["scores"].values() if name in scores]
        if values:
            parts.append(f"{label} {sum(values) / len(values):.2f} ({len(values)} {agreement.noun(len(values), 'question')})")
    if not parts:
        return ""
    return "The three more RAGAS marks, the mean over the questions that have them: " + "; ".join(parts) + ". The judge has no verdict to compare them with: read them as numbers from 0 to 1, higher is better."


def plan_lines(path, run, items, chosen, saved, model, have, libraries, extra=False):
    asked = len(run.get("cases", []))
    calls, tokens = CALLS_PER_QUESTION + (EXTRA_CALLS if extra else 0), TOKENS_PER_QUESTION + (EXTRA_TOKENS if extra else 0)
    lines = [
        f"File: {path} ({asked} {agreement.noun(asked, 'question')}, {len(items)} can be marked: the others have no answer, an error, or said that the pieces do not show it).",
        f"Marked before: {len(saved['scores'])}. This run would mark {len(chosen)} more" + (": " + ", ".join(report_short(item["id"]) for item in chosen) if chosen else "") + ".",
        f"Groq model: {model}. About {calls} calls and {tokens // 1000} thousand tokens a question. For {len(chosen)} {agreement.noun(len(chosen), 'question')}: about {calls * len(chosen)} calls and "
        f"{tokens * len(chosen) // 1000} thousand tokens. The free plan has a limit for each day; when Groq says stop the run saves its work and you run it again later.",
        "Installed: " + ", ".join(f"{name} {'yes' if have[name] else 'NO'}" for name in LIBRARIES) + f". GROQ_API_KEY: {'set' if getattr(config, 'GROQ_API_KEY', None) else 'NOT set'}.",
    ]
    if not all(have[name] for name in libraries):
        lines.append("Missing library: " + INSTALL)
    if extra:
        lines.append(f"Three more RAGAS marks are on (answer relevancy, context precision, context recall). They use the local embedding model {config.EMBED_MODEL}, which must already be on this computer. Leave them out with --no-extra.")
        before = sum(1 for scores in saved["scores"].values() if missing_extra(scores))
        if before:
            lines.append(f"Questions marked earlier that lack them: {before}. Add --fill to give them the three marks too (their first four marks come from the cache).")
    lines.append("To run it:  python -m evals.frameworks " + path + f" --run --limit {max(len(chosen), 1)}")
    return lines


def scores_line(number_, total, item, scores, reasons):
    parts = []
    for name, kind, _, label in METRICS + tuple((key, None, None, words) for key, words in EXTRA_MARKS):
        if name in scores:
            parts.append(f"{label.replace('DeepEval ', 'DE ').replace('RAGAS ', 'RG ')} {scores[name]:.2f}")
        elif name in reasons:
            parts.append(f"{name} FAILED")
    verdicts = item.get("judge") or {}
    judged = ", ".join(f"{kind} {'yes' if verdicts[kind]['passed'] else 'NO'}" for kind in ("supported", "correct") if kind in verdicts)
    return f"[{number_}/{total}] {report_short(item['id'])} " + " | ".join(parts) + (f" | judge: {judged}" if judged else "")


def main(argv=None, chat=None, mark_fn=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="DeepEval and RAGAS on a free Groq model, next to your judge (turn 6).")
    parser.add_argument("file", nargs="?", help="a run file with judge verdicts (default: the newest in results\\runs)")
    parser.add_argument("--run", action="store_true", help="really make the calls (without it only the plan is printed)")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help=f"mark at most this many more questions (default {DEFAULT_LIMIT})")
    parser.add_argument("--ids", metavar="ID,ID", help="only these questions, short ids such as 01928,00735")
    parser.add_argument("--model", help=f"Groq model (default {judges.GROQ_MODEL}, the one the Groq judge uses)")
    parser.add_argument("--only", choices=LIBRARIES, help="only DeepEval or only RAGAS")
    parser.add_argument("--no-extra", action="store_true", help="leave out the three more RAGAS marks of turn 12 (answer relevancy, context precision, context recall)")
    parser.add_argument("--fill", action="store_true", help="also mark the questions that were marked before turn 12, so that they get the three more RAGAS marks (their first four marks come from the cache)")
    args = parser.parse_args(argv)
    model = args.model or judges.GROQ_MODEL
    libraries = (args.only,) if args.only else LIBRARIES
    extra = not args.no_extra and "ragas" in libraries  # turn 12: the three more RAGAS marks
    have = installed()
    path = Path(args.file) if args.file else report.newest_run()
    run = report.load_run(path)
    items = usable_items(run)
    saved = load_saved(results_path(path))
    done = {case_id for case_id in saved["scores"] if case_id not in saved["errors"] and not (args.fill and extra and missing_extra(saved["scores"][case_id]))}
    chosen = choose(items, done, max(args.limit, 0), args.ids.split(",") if args.ids else None)
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (a free Groq model does the marking)\n")
    if not args.run:
        print("\n".join(plan_lines(str(path), run, items, chosen, saved, model, have, libraries, extra=extra)))
        return 0
    if mark_fn is None:
        if not any(have[name] for name in libraries):
            sys.exit("Neither DeepEval nor RAGAS is installed here. Install them in a separate virtual environment:\n  " + INSTALL)
        libraries = tuple(name for name in libraries if have[name])
        extra = extra and "ragas" in libraries
        mark_fn = lambda *call: mark_with_libraries(*call, libraries=libraries, extra=extra)  # noqa: E731
    if chat is None and not getattr(config, "GROQ_API_KEY", None):
        sys.exit("Missing GROQ_API_KEY. Add it to .env (see .env.example). A Groq key is free.")
    if not chosen:
        print("Nothing new to mark in this file." if items else "No answer in this file can be marked.")
    try:
        cases = {case.id: case for case in load_cases()}
    except CaseError as err:
        sys.exit(str(err))
    chat = chat or GroqChat(model)
    stopped = ""
    for number_, item in enumerate(chosen, start=1):
        case = cases.get(item["id"])
        if case is None:
            print(f"[{number_}/{len(chosen)}] {report_short(item['id'])}: the question is not in your question files, skipped.")
            continue
        contexts, _ = context_texts(item["answer"])
        try:
            scores, reasons = mark_fn(chat, case.question, item["answer"]["answer"], case.answer, contexts)
        except GroqLimit as err:
            stopped = str(err)
            break
        except judges.JudgeError as err:
            stopped = f"Groq problem: {err}"
            break
        saved["scores"][item["id"]] = {**saved["scores"].get(item["id"], {}), **scores}  # turn 12: a second pass (--fill) keeps the marks that were saved before
        if reasons:
            saved["errors"][item["id"]] = reasons
        else:
            saved["errors"].pop(item["id"], None)
        save_marks(results_path(path), path.name, model, saved)
        print(scores_line(number_, len(chosen), item, scores, reasons))
        for name, why in reasons.items():
            print(f"    {name}: {why}")
    print(f"\nGroq calls: {chat.calls} new, {chat.cached} from the cache. Claude cents: 0.")
    if stopped:
        print("STOPPED: " + stopped)
    named = judge_pairs(run, saved, libraries)
    if any(pairs for _, pairs in named):
        print("\n" + "\n".join(agreement.table_lines(f"The judge of {path.name} against DeepEval and RAGAS ({len(saved['scores'])} {agreement.noun(len(saved['scores']), 'question')} marked in all):", named, "the judge")))
        print("With so few questions these numbers are rough. Mark more over several days (the same command) before you quote one.")
    more = extra_summary(saved)
    if more:
        print("\n" + more)
    print(f"Saved: {results_path(path)} (private, never pushed).")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
