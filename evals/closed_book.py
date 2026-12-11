"""Turn 7: the closed-book test. The same questions, asked WITHOUT any filing text, to see how much of your score the model knows by heart.

    python -m evals.closed_book                              the plan and the price (asks nothing)
    python -m evals.closed_book --run --limit 10             the first 10 test questions
    python -m evals.closed_book --run --spend                all 75 test questions (about 1.4 cents; it prints the price first)
    python -m evals.closed_book --report                     the newest saved result next to your newest run of the same split (free)

COSTS CLAUDE CENTS when you add --run: one short call per question for the answer and one call for the judge (the correct verdict only, and
none for an "I do not know"). A run that would cost more than 1 cent only starts when you add --spend. The spend fuse (90 cents) still stops
everything. --report and the plan make no call. No Colab, no model change.

Why: FinanceBench is public. If Claude answers many of the questions with no filing at all, a good score does not show that the bot reads the
filings. The gap between the open-book score (your run) and this closed-book score is what the filings really add.
The model is told to answer from memory and to say "I do not know" when it does not know. An "I do not know" counts as wrong.
The judge is the same one as in your runs (python -m evals.judge), so the two scores can be set side by side.

The practice and test splits only: the holdout stays closed. Saves results\\closed_book\\<tag>_<split>.json (kept out of Git: it holds the model's
answers) and results\\closed_book_<tag>_<split>.json (counts only, for the Evals lab page of the app).
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import config
from bot import llm
from evals import code_checks, judge as judges, report, run_eval
from evals.cases import CaseError, load_cases

SPLITS_ALLOWED = ("practice", "test")
PROMPT = "closed_v1"
SYSTEM = """You answer questions about the annual and quarterly reports of US public companies. No document is given to you: answer from memory only.
If you know the figure, give it with its unit and its period in one or two short sentences.
If you do not know it, reply exactly: I do not know.
Never guess a number."""
CLOSED_TOKENS = (300, 120)  # one closed-book call: the rules and the question in, a short answer out
MAX_TOKENS = 200
STOP_AFTER_ERRORS = 3  # errors one after another: something is wrong (no key), so stop instead of failing 75 times
DONT_KNOW = re.compile(r"\s*i\s+(?:do\s*not|don.?t|dont)\s+know", re.IGNORECASE)


def folder():
    return Path(config.RESULTS_DIR) / "closed_book"


def result_path(tag, split):
    return folder() / f"{tag}_{split}.json"


def summary_path(tag, split):
    return Path(config.RESULTS_DIR) / f"closed_book_{tag}_{split}.json"


def estimate_cents(count, judge_model):
    """A rough price from the prices in config.py. Returns (total, bot part, judge part) in cents. It counts a judge call for every question."""
    bot = count * llm.cost_cents(*CLOSED_TOKENS)
    judge = count * llm.cost_cents(*run_eval.JUDGE_CORRECT_TOKENS) if judge_model == "claude" else 0.0
    return bot + judge, bot, judge


def is_dont_know(text):
    return bool(DONT_KNOW.match(text or ""))


def short_line(number, total, item):
    if item["error"]:
        return f"[{number}/{total}] {run_eval.short_id(item['id'])} ERROR {item['error']}"
    if item["abstained"]:
        verdict = "I do not know"
    elif item["judge"] is not None:
        verdict = "right" if item["judge"]["passed"] else "wrong"
    else:
        verdict = {"pass": "numbers match", "fail": "numbers do not match", "skip": "no number to check"}.get((item["number_match"] or {}).get("status"), "?")
    note = " JUDGE ERROR" if item["judge_error"] else ""
    return f"[{number}/{total}] {run_eval.short_id(item['id'])} {item['doc'][:24]:24} {verdict}{note} | {item['cost_cents'] + (item['judge'] or {}).get('cost_cents', 0):.4f} cents"


def run_closed(cases, judge_model=None, say=print, ask_fn=None, judge_fn=None):
    """Ask every question with no filing text, check and judge the answer. Returns (items, stopped reason, seconds).

    One bad question does not stop the run. The spend fuse, 3 errors one after another and Ctrl+C stop it, and what was done is kept.
    """
    items, errors, stopped, started = [], 0, "", time.time()
    try:
        for number, case in enumerate(cases, start=1):
            item = {
                "id": case.id, "company": case.company, "doc": case.doc, "doc_type": case.doc_type, "reasoning_type": case.reasoning_type,
                "error": "", "judge_error": "", "answer": "", "abstained": False, "number_match": None, "judge": None, "cost_cents": 0.0,
            }
            try:
                reply = (ask_fn or llm.ask)(SYSTEM, case.question, max_tokens=MAX_TOKENS)
            except llm.BudgetStop as err:
                stopped = str(err)
                say(f"STOP: {stopped}")
                break
            except Exception as err:  # noqa: BLE001 - one bad question must not stop the others
                item["error"] = f"{type(err).__name__}: {str(err)[:200]}"
                items.append(item)
                say(short_line(number, len(cases), item))
                errors += 1
                if errors >= STOP_AFTER_ERRORS:
                    stopped = f"{STOP_AFTER_ERRORS} errors one after another, the last one: {item['error']}"
                    say(f"STOP: {stopped}")
                    break
                continue
            errors = 0
            text = (reply.text or "").strip()
            item["answer"], item["abstained"], item["cost_cents"] = text, is_dont_know(text), reply.cost_cents
            item["number_match"] = code_checks.number_match(case.answer, text, case.question).to_dict()
            fuse = False
            if judge_model and text and not item["abstained"]:
                try:
                    verdict = (judge_fn or judges.judge_correct)(case.question, case.answer, text, model=judge_model)
                    item["judge"] = verdict.to_dict()
                except llm.BudgetStop as err:
                    stopped, fuse = str(err), True
                except Exception as err:  # noqa: BLE001 - the answer is kept even when the judge fails
                    item["judge_error"] = f"{type(err).__name__}: {str(err)[:200]}"
            items.append(item)
            say(short_line(number, len(cases), item))
            if fuse:
                say(f"STOP: {stopped}")
                break
    except KeyboardInterrupt:
        stopped = "Stopped with Ctrl+C. The finished questions are saved."
        say(f"STOP: {stopped}")
    return items, stopped, time.time() - started


def right_of(item):
    """True, False, or None when nothing says: an answer that failed has no verdict, an "I do not know" is wrong, then the judge, then the numbers."""
    if item.get("error"):
        return None
    if item.get("abstained"):
        return False
    if item.get("judge") is not None:
        return bool(item["judge"]["passed"])
    return {"pass": True, "fail": False}.get((item.get("number_match") or {}).get("status"))


def noun(number, word):
    """The word in the right number: 1 question, 3 questions."""
    return word if number == 1 else word + "s"


def points(good, of):
    return round(100 * good / of) if of else 0


def newest_open_run(split, name=None):
    """(path, run) of the open-book run to compare with: the one named, or the newest run file of this split. (None, None) when there is none."""
    folder_ = report.runs_dir()
    if name:
        path = Path(name) if Path(name).exists() else folder_ / (name if name.endswith(".json") else name + ".json")
        return (path, report.load_run(path)) if path.exists() else (None, None)
    files = sorted(folder_.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True) if folder_.exists() else []
    for path in files:
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if run.get("split") == split and "cases" in run:
            return path, run
    return None, None


def summarize(run, open_run=None, open_name=""):
    """The numbers of a closed-book run, and the comparison with an open-book run when there is one. Plain data, no question text."""
    items = run["cases"]
    verdicts = [right_of(item) for item in items]
    known = [value for value in verdicts if value is not None]
    summary = {
        "tag": run.get("tag", ""), "split": run.get("split", ""), "judge": (run.get("settings") or {}).get("judge", "none"), "partial": bool(run.get("partial")),
        "questions": len(items), "errors": sum(bool(item["error"]) for item in items), "of": len(known), "right": sum(known), "points": points(sum(known), len(known)),
        "abstained": sum(bool(item["abstained"]) for item in items), "cost_cents": round(sum(item["cost_cents"] + (item["judge"] or {}).get("cost_cents", 0) for item in items), 6),
        "open": None,
    }
    if open_run:
        theirs = {case["id"]: report.is_right(case) for case in open_run.get("cases", [])}
        pairs = [(right_of(item), theirs.get(item["id"])) for item in items]
        pairs = [(mine, other) for mine, other in pairs if mine is not None and other is not None]
        open_right = sum(bool(other) for _, other in pairs)
        summary["open"] = {
            "run": open_name, "shared": len(pairs), "closed_right": sum(bool(mine) for mine, _ in pairs), "open_right": open_right, "open_points": points(open_right, len(pairs)),
            "both": sum(bool(mine and other) for mine, other in pairs), "only_open": sum(bool(other and not mine) for mine, other in pairs),
            "only_closed": sum(bool(mine and not other) for mine, other in pairs), "neither": sum(bool(not mine and not other) for mine, other in pairs),
        }
        summary["open"]["closed_points"] = points(summary["open"]["closed_right"], len(pairs))
    return summary


def lines_for(summary):
    lines = [f"Closed-book test, tag {summary['tag']}, split {summary['split']}, judge {summary['judge']}: {summary['questions']} {noun(summary['questions'], 'question')}" + (" (partial)" if summary["partial"] else "")]
    if summary["errors"]:
        number = summary["errors"]
        lines.append(f"{number} {noun(number, 'question')} failed with an error and {'has' if number == 1 else 'have'} no verdict.")
    lines.append(f"Right with no filing text at all: {summary['right']} of {summary['of']} ({summary['points']} out of 100). Said I do not know: {summary['abstained']} of {summary['questions']}.")
    other = summary["open"]
    if not other:
        lines.append("There is no open-book run of this split to set it against. Make one with  python -m evals.run_eval --split " + summary["split"] + " --tag base --spend  (or name one with --against).")
        return lines
    lines.append(f"Open book (your run {other['run']}), on the {other['shared']} {noun(other['shared'], 'question')} both have: right {other['open_right']} of {other['shared']} ({other['open_points']} out of 100). Closed book on the same questions: {other['closed_right']} ({other['closed_points']} out of 100).")
    lines.append(f"Right in both: {other['both']} | only the open book right: {other['only_open']} | only the closed book right: {other['only_closed']} | wrong in both: {other['neither']}")
    gap = other["open_points"] - other["closed_points"]
    if not other["shared"]:
        lines.append("The two have no question in common, so there is nothing to compare.")
    elif gap < 10:
        lines.append("The two scores are close: many of these answers can come from memory, so this test alone does not show that the bot reads the filings.")
    elif gap >= 30:
        lines.append("The filings add a lot: with no filing text the model gets far fewer questions right.")
    else:
        lines.append("The filings add something, but part of the score can come from memory.")
    if other["only_closed"]:
        number = other["only_closed"]
        lines.append(f"{number} {noun(number, 'question')} {'was' if number == 1 else 'were'} right from memory and wrong with the filings: read {'it' if number == 1 else 'them'}, the search or the prompt may have hurt there.")
    lines.append("FinanceBench is public, so the model may have seen some of these questions in training: a high closed-book score can mean memory, not skill.")
    return lines


def save_summary(summary):
    path = summary_path(summary["tag"], summary["split"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def build_run(tag, split, limit, partial, stopped, judge_model, items, seconds):
    return {
        "version": 1, "kind": "closed_book", "tag": tag, "split": split, "limit": limit, "partial": partial, "stopped": stopped,
        "created": datetime.now().isoformat(timespec="seconds"),
        "settings": {"prompt": PROMPT, "claude_model": config.CLAUDE_MODEL, "judge": judge_model or "none", "judge_rules": dict(judges.CURRENT) if judge_model else {}},
        "totals": {
            "questions": len(items), "errors": sum(bool(item["error"]) for item in items),
            "cost_cents": round(sum(item["cost_cents"] + (item["judge"] or {}).get("cost_cents", 0) for item in items), 6), "wall_seconds": round(seconds, 1),
        },
        "cases": items,
    }


def main(argv=None, ask_fn=None, judge_fn=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="The closed-book test: the same questions with no filing text (turn 7).")
    parser.add_argument("--split", choices=SPLITS_ALLOWED, default="test", help="practice or test (default test; the holdout stays closed)")
    parser.add_argument("--tag", default="closed", help="a short name for this result (default closed)")
    parser.add_argument("--limit", type=int, metavar="N", help="only the first N questions of the split")
    parser.add_argument("--run", action="store_true", help="really ask the questions (costs Claude cents). Without it only the plan and the price are printed")
    parser.add_argument("--spend", action="store_true", help="allow a run that costs more than 1 cent")
    parser.add_argument("--judge", choices=judges.MODELS, help="judge model (default: JUDGE_MODEL in config.py, else claude)")
    parser.add_argument("--no-judge", action="store_true", help="the number check only: no judge calls")
    parser.add_argument("--against", metavar="RUN", help="the open-book run to compare with (default: your newest run of the same split)")
    parser.add_argument("--report", action="store_true", help="print the saved result again next to your newest run of the split (free)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        sys.exit("The tag may only hold letters, digits, - and _ (for example closed).")
    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be 1 or more.")

    if args.report:
        path = result_path(args.tag, args.split)
        if not path.exists():
            sys.exit(f"There is no saved closed-book result {path.name} in {folder()}. Make one with  python -m evals.closed_book --run  first.")
        run = report.load_run(path)
        open_path, open_run = newest_open_run(args.split, args.against)
        summary = summarize(run, open_run, open_path.stem if open_path else "")
        print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (it only reads saved files)\n")
        print("\n".join(lines_for(summary)))
        print(f"\nSaved: {save_summary(summary)}")
        return summary

    try:
        cases = load_cases(args.split)
    except CaseError as err:
        sys.exit(str(err))
    cases = cases[: args.limit] if args.limit else cases
    try:
        judge_model = None if args.no_judge else (args.judge or judges.default_model())
    except judges.JudgeError as err:
        sys.exit(str(err))
    total, bot_part, judge_part = estimate_cents(len(cases), judge_model)
    print(f"{len(cases)} {args.split} {noun(len(cases), 'question')}, tag {args.tag}. Judge: {judge_model or 'none (number check only)'}.")
    print(f"COLAB: no | MODEL: unchanged ({config.CLAUDE_MODEL} answers from memory) | CLAUDE COST: about {total:.2f} cents (answers {bot_part:.2f}, judge {judge_part:.2f}), rough")
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.\n")
    if not args.run:
        print("Plan only: no question was asked. Add --run to ask them" + (" (and --spend, the price is above 1 cent)." if total > run_eval.SPEND_FREE_CENTS else "."))
        return None
    if total > run_eval.SPEND_FREE_CENTS and not args.spend:
        sys.exit(f"This run costs about {total:.1f} cents. Add --spend to run it, or --limit 10 for a small try.")

    items, stopped, seconds = run_closed(cases, judge_model, ask_fn=ask_fn, judge_fn=judge_fn)
    partial = len(items) < len(cases) or bool(stopped) or bool(args.limit)
    run = build_run(args.tag, args.split, args.limit, partial, stopped, judge_model, items, seconds)
    path = result_path(args.tag, args.split)
    run_eval.save_run(run, path)
    open_path, open_run = newest_open_run(args.split, args.against)
    summary = summarize(run, open_run, open_path.stem if open_path else "")
    print("\n" + "\n".join(lines_for(summary)))
    print(f"\nSaved: {path}\nCounts only: {save_summary(summary)}")
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.")
    if stopped:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main()
