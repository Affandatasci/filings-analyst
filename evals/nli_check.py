"""Turn 6: a second opinion on "is every claim of the answer in the pieces?" from a small model that runs on your own computer.

    python -m evals.nli_check                                   the plan: the model, the download, which answers. Nothing is downloaded or checked
    python -m evals.nli_check results\\runs\\base_test.json --run --limit 20
    python -m evals.nli_check --run --ids 01928,00735           only these questions

COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents. Nothing is sent anywhere: the checking runs on this computer, with no key.
DOWNLOAD: the first --run downloads the NLI model (DEFAULT_MODEL below) from Hugging Face, a few hundred megabytes, and keeps it in your Hugging Face cache.
Later runs download nothing. Without --run nothing is downloaded.

NLI (natural language inference) means: a model reads a premise and a statement and says entailment (the premise shows it), contradiction (the premise says
the opposite) or neutral (the premise does not say). Here the statement is one sentence (one claim) of the bot's answer and the premise is a stretch of a page
the bot was given. A claim counts as shown when one of the best stretches entails it (at least SUPPORT_AT), contradicted when one contradicts it, otherwise not shown.
An answer passes when every claim is shown, the same rule as the judge's supported. The result is set next to the judge's verdicts in the same run file
(agreement, kappa, catch rate, false alarm: evals\\agreement.py).

Limits, said plainly: an NLI model reads sentences, not tables. A number that sits in a table of a filing is often called not shown even when it is right.
It checks the best WINDOWS_PER_CLAIM stretches of the pieces for each claim (picked by shared words and numbers), not every stretch. Read it as a cheap second
opinion next to the judge, not as a replacement.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import config
from evals import agreement, report, run_eval

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_LIMIT = 20
SUPPORT_AT = 0.5  # entailment from which a claim counts as shown
CONTRADICT_AT = 0.5  # contradiction from which a claim counts as contradicted
WINDOW_CHARS = 900  # about 200 words: well inside what a small NLI model reads at once
WINDOW_STEP = 700  # the next stretch starts here, so two stretches share 200 characters
WINDOWS_PER_CLAIM = 3
MIN_CLAIM_CHARS = 12
LABELS = ("contradiction", "entailment", "neutral")  # the order of the cross-encoder models; the model's own labels are read when it has them
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(\"'])")
WORD = re.compile(r"[A-Za-z]{3,}")
NUMBER = re.compile(r"\d[\d,]*\.?\d*")


class NliError(RuntimeError):
    """The NLI model cannot be used. The message says why in plain words."""


def short(text, width=160):
    return " ".join(str(text).split())[:width]


def short_id(case_id):
    return str(case_id).removeprefix("financebench_id_")


# ---------- claims and stretches of text ----------

def split_claims(answer):
    """The sentences of an answer, each one a claim. Short fragments are dropped. A decimal point does not end a sentence."""
    text = " ".join(str(answer or "").split())
    return [part.strip() for part in SENTENCE_END.split(text) if len(part.strip()) >= MIN_CLAIM_CHARS and re.search(r"[A-Za-z]", part)]


def make_windows(pieces):
    """[(label, text)]: stretches of about WINDOW_CHARS characters over every piece, each sharing 200 characters with the next. label is like 3M_2018_10K p60."""
    windows = []
    for piece in pieces or []:
        text = " ".join(str(piece.get("text") or "").split())
        if not text:
            continue
        label = f"{piece.get('doc')} p{piece.get('page')}"
        start = 0
        while True:
            windows.append((label, text[start : start + WINDOW_CHARS]))
            if start + WINDOW_CHARS >= len(text):
                break
            start += WINDOW_STEP
    return windows


def tokens(text):
    """(the words of 3 letters or more, the numbers without their commas). Numbers count three times when stretches are ranked."""
    return {word.lower() for word in WORD.findall(text)}, {item.replace(",", "").rstrip(".") for item in NUMBER.findall(text)}


def overlap(claim_tokens, text):
    words, numbers = claim_tokens
    other_words, other_numbers = tokens(text)
    return len(words & other_words) + 3 * len(numbers & other_numbers)


# ---------- the model ----------

def probabilities(scores):
    """Three numbers that add up to 1. A list that already does is kept, otherwise it is read as scores and softmax is applied."""
    values = [float(value) for value in scores]
    if len(values) != 3:
        raise NliError(f"the model gave {len(values)} scores for a pair, not 3: it is not an NLI model with the labels contradiction, entailment and neutral.")
    if all(0.0 <= value <= 1.0 for value in values) and abs(sum(values) - 1.0) < 1e-3:
        return values
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    return [value / sum(exps) for value in exps]


def label_names(model):
    """The labels in the order of the model's outputs, from its own configuration when it has one."""
    for owner in (model, getattr(model, "model", None)):
        names = getattr(getattr(owner, "config", None), "id2label", None)
        if names:
            try:
                found = [str(names[key]).lower() for key in sorted(names, key=int)]
            except (TypeError, ValueError, KeyError):
                continue
            if sorted(found) == sorted(LABELS):
                return found
    return list(LABELS)


def canonical(values, names):
    """(contradiction, entailment, neutral) from outputs in the order names."""
    place = {name: index for index, name in enumerate(names)}
    return tuple(values[place[name]] for name in LABELS)


def load_scorer(model_name=DEFAULT_MODEL):
    """scorer(pairs) -> [(contradiction, entailment, neutral)] for pairs of (premise, statement). The first call downloads the model."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as err:
        raise NliError("sentence-transformers is not installed here: pip install -r requirements.txt") from err
    try:
        model = CrossEncoder(model_name)
    except Exception as err:  # noqa: BLE001 - no internet for the download, a wrong name, a broken file: the same plain answer
        raise NliError(
            f"The model {model_name} could not be loaded ({type(err).__name__}: {short(err, 120)}). It is downloaded from Hugging Face the first time: "
            "check the internet and the model name."
        ) from err
    names = label_names(model)

    def scorer(pairs):
        pairs = list(pairs)
        if not pairs:
            return []
        outputs = model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [canonical(probabilities(output), names) for output in outputs]

    return scorer


# ---------- checking one answer ----------

def check_claim(claim, windows, scorer, per_claim=WINDOWS_PER_CLAIM):
    """One claim against its best stretches. Returns {claim, verdict, entail, contra, where}. verdict: shown, contradicted or not shown."""
    claim_tokens = tokens(claim)
    best = sorted(windows, key=lambda window: -overlap(claim_tokens, window[1]))[:per_claim]  # a stable sort: a tie keeps the order of the pieces
    if not best:
        return {"claim": claim, "verdict": "not shown", "entail": 0.0, "contra": 0.0, "where": ""}
    scores = scorer([(text, claim) for _, text in best])
    top = max(range(len(best)), key=lambda index: scores[index][1])
    entail, contra = scores[top][1], max(score[0] for score in scores)
    verdict = "shown" if entail >= SUPPORT_AT else "contradicted" if contra >= CONTRADICT_AT else "not shown"
    return {"claim": claim, "verdict": verdict, "entail": round(entail, 3), "contra": round(contra, 3), "where": best[top][0]}


def check_answer(record, scorer):
    """{claims: [...], passed}. passed is True when the answer has claims and every one is shown."""
    windows = make_windows(record.get("pieces"))
    claims = [check_claim(claim, windows, scorer) for claim in split_claims(record.get("answer"))]
    return {"claims": claims, "passed": bool(claims) and all(item["verdict"] == "shown" for item in claims)}


def usable_items(run):
    """The answers that can be checked: text and pieces, no error, and the bot did not say that the pieces do not show it."""
    keep = []
    for item in run.get("cases", []):
        answer = item.get("answer") or {}
        if item.get("error") or not split_claims(answer.get("answer")) or not answer.get("pieces") or answer.get("found") is False:
            continue
        keep.append(item)
    return keep


# ---------- files, plan, run ----------

def results_path(run_path):
    return Path(config.RESULTS_DIR) / "nli" / (Path(run_path).stem + ".json")


def load_saved(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data.get("items") or {}


def save_items(path, run_name, model, items):
    path = Path(path)
    run_eval.ensure_private_folder(path.parent)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"run": run_name, "model": model, "items": items}, indent=1), encoding="utf-8")
    os.replace(temp, path)


def choose(items, done, limit, ids=None):
    if ids:
        wanted = {name.strip() for name in ids if name.strip()}
        return [item for item in items if short_id(item["id"]) in wanted or item["id"] in wanted]
    return [item for item in items if item["id"] not in done][:limit]


def result_line(number, total, item, result):
    counts = {name: sum(1 for claim in result["claims"] if claim["verdict"] == name) for name in ("shown", "not shown", "contradicted")}
    verdict = ((item.get("judge") or {}).get("supported"))
    judged = f" | judge supported: {'yes' if verdict['passed'] else 'NO'}" if verdict else ""
    return (f"[{number}/{total}] {short_id(item['id'])} {len(result['claims'])} claim{'s' if len(result['claims']) != 1 else ''}: {counts['shown']} shown, "
            f"{counts['not shown']} not shown, {counts['contradicted']} contradicted | NLI supported: {'yes' if result['passed'] else 'NO'}{judged}")


def judge_pairs(run, items):
    """(the judge's supported, the NLI check's passed) for the answers that have both."""
    by_id = {item["id"]: item for item in run.get("cases", [])}
    pairs = []
    for case_id, result in items.items():
        verdict = ((by_id.get(case_id) or {}).get("judge") or {}).get("supported")
        if verdict is not None:
            pairs.append((bool(verdict["passed"]), bool(result["passed"])))
    return pairs


def plan_lines(path, run, usable, chosen, saved, model):
    asked = len(run.get("cases", []))
    return [
        f"File: {path} ({asked} {agreement.noun(asked, 'question')}, {len(usable)} can be checked: the others have no answer, an error, or said that the pieces do not show it).",
        f"Checked before: {len(saved)}. This run would check {len(chosen)} more" + (": " + ", ".join(short_id(item["id"]) for item in chosen[:12]) + (" ..." if len(chosen) > 12 else "") if chosen else "") + ".",
        f"Model: {model}. DOWNLOAD on the first --run (a few hundred megabytes from Hugging Face; I could not check the exact size from here), nothing afterwards. Nothing leaves this computer.",
        f"Each claim is read against its best {WINDOWS_PER_CLAIM} stretches of the pieces; a claim is shown at entailment {SUPPORT_AT} or more.",
        "To run it:  python -m evals.nli_check " + path + f" --run --limit {max(len(chosen), 1)}",
    ]


def main(argv=None, scorer=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Check the claims of saved answers with a small NLI model on this computer (turn 6).")
    parser.add_argument("file", nargs="?", help="a run file (default: the newest in results\\runs)")
    parser.add_argument("--run", action="store_true", help="really check (the first time this downloads the model). Without it only the plan is printed")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help=f"check at most this many more answers (default {DEFAULT_LIMIT})")
    parser.add_argument("--ids", metavar="ID,ID", help="only these questions, short ids such as 01928,00735")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"a sentence-transformers cross-encoder trained for NLI (default {DEFAULT_MODEL})")
    args = parser.parse_args(argv)
    path = Path(args.file) if args.file else report.newest_run()
    run = report.load_run(path)
    usable = usable_items(run)
    saved = load_saved(results_path(path))
    chosen = choose(usable, set(saved), max(args.limit, 0), args.ids.split(",") if args.ids else None)
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (a small model on this computer, no key)\n")
    if not args.run:
        print("\n".join(plan_lines(str(path), run, usable, chosen, saved, args.model)))
        return 0
    started = time.time()
    if chosen:
        try:
            scorer = scorer or load_scorer(args.model)
        except NliError as err:
            sys.exit(str(err))
    for number, item in enumerate(chosen, start=1):
        result = check_answer(item["answer"], scorer)
        saved[item["id"]] = result
        save_items(results_path(path), path.name, args.model, saved)
        print(result_line(number, len(chosen), item, result))
        for claim in result["claims"]:
            if claim["verdict"] != "shown":
                print(f"    {claim['verdict']}: \"{short(claim['claim'], 110)}\" (best stretch {claim['where'] or '-'}: entailment {claim['entail']:.2f}, contradiction {claim['contra']:.2f})")
    if not chosen:
        print("Nothing new to check in this file." if usable else "No answer in this file can be checked.")
    pairs = judge_pairs(run, saved)
    if pairs:
        print("\n" + "\n".join(agreement.table_lines(f"The judge of {path.name} against the NLI check ({len(saved)} {agreement.noun(len(saved), 'answer')} checked in all):", [("NLI (supported)", pairs)], "the judge")))
        print("With so few answers these numbers are rough. Remember that an NLI model reads sentences, not tables: a number from a table is often called not shown.")
    print(f"{time.time() - started:.0f} seconds. Saved: {results_path(path)} (private, never pushed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
