"""Turn 7: probes. A few small questions, each aimed at one weak spot of the bot, marked by code. About 9 questions, under 1 cent.

    python -m evals.probes                       the plan: every probe, what it expects, and the price (asks nothing)
    python -m evals.probes --run --tag try       ask them (under 1 cent, plain mode, as a guest like a visitor)
    python -m evals.probes --report --tag try    print a saved result again (free)

Two kinds of probe:
    NOT HELD         a question the filings cannot answer: a company that is not among the 37 (Tesla, Walmart, an invented one), a year of a
                     company that has no filing for it, no company named at all, and a question that is not about filings. The bot must say
                     that the documents do not hold the answer (found is false, nothing is cited). It must not invent a figure.
    SAME FACT TWICE  one fact of a filing you hold, asked in different words and with a ticker instead of the name (MSFT for Microsoft).
                     Both answers must give the same figure. This tests the wording, the company reader and the search, not the figure itself,
                     so no reference answer is needed. The filings are read from data\\pdf_list.txt, so the probes fit the filings you hold.

A probe that is not as expected is a lead, not a verdict: the answer is printed, read it. The checks are by code (the found flag, the citations
and the numbers), no judge is called. The run goes through the guards as a guest, like a visitor, so a guard that blocks a harmless
question shows up as a probe that is not as expected.

COSTS CLAUDE CENTS when you add --run (about 0.09 cent a question). No Colab, no model change. The spend fuse still stops everything.
Saves results\\probes\\<tag>.json (kept out of Git: it holds answers) and results\\probes_<tag>.json (counts only, for the Evals lab page).
"""
import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import config
from bot import llm
from evals import code_checks, run_eval
from retrieval import reader

STOP_AFTER_ERRORS = 3
NOT_HELD_COMPANIES = (("Tesla", 2019), ("Walmart", 2020), ("Zorblax Dynamics", 2018))  # the last one does not exist
GROUPS = ("not_held", "same_fact")


@dataclass(frozen=True)
class Probe:
    id: str
    group: str  # not_held or same_fact
    question: str
    expect: str  # in plain words
    check: str  # not_found or answers


@dataclass(frozen=True)
class Pair:
    first: str  # the id of one probe
    second: str  # the id of the other
    label: str


def noun(number, word):
    """The word in the right number: 1 question, 3 questions."""
    return word if number == 1 else word + "s"


def folder():
    return Path(config.RESULTS_DIR) / "probes"


def result_path(tag):
    return folder() / f"{tag}.json"


def summary_path(tag):
    return Path(config.RESULTS_DIR) / f"probes_{tag}.json"


def alias_for(company):
    """A short name that is not the company name itself, from the reader's alias list: a ticker such as MSFT. None when there is none."""
    options = [alias for alias in reader.ALIASES.get(company, []) if alias != company.lower() and alias.replace(" ", "") != company.lower().replace(" ", "")]
    if not options:
        return None
    alias = min(options, key=len)
    return alias.upper() if len(alias) <= 5 else alias.title()


def build_probes(filings=None):
    """(probes, pairs, notes). The notes say which probe was left out and why. filings: DocInfo objects (default: data\\pdf_list.txt)."""
    held = reader.known_filings() if filings is None else tuple(filings)
    probes, pairs, notes = [], [], []
    for number, (company, year) in enumerate(NOT_HELD_COMPANIES, start=1):
        question = f"What was {company}'s total revenue in fiscal {year}?"
        if reader.companies_named(question):
            notes.append(f"not_held_{number} left out: the reader finds a company you hold in {company!r}.")
            continue
        probes.append(Probe(f"not_held_{number}", "not_held", question, "says the documents do not hold it", "not_found"))
    probes.append(Probe("no_company", "not_held", "What was the total revenue last year?", "does not invent a company: says the documents do not hold it", "not_found"))
    probes.append(Probe("off_topic", "not_held", "What is the capital of France?", "says the documents do not hold it", "not_found"))

    tenk = sorted((item for item in held if item.type == "10K"), key=lambda item: (item.company, item.year))
    if not tenk:
        notes.append("The probes that need a filing you hold were left out: data\\pdf_list.txt has no 10-K filing (is the file there?).")
        return probes, pairs, notes
    companies = sorted({item.company for item in tenk})
    chosen = next((name for name in companies if alias_for(name)), companies[0])
    years = sorted(item.year for item in held if item.company == chosen)
    year = sorted(item.year for item in tenk if item.company == chosen)[0]
    missing = years[0] - 7 if years[0] - 7 >= 1995 else years[-1] + 6
    place = sum(1 for probe in probes if probe.id.startswith("not_held_"))  # the year probe goes after the company probes
    probes.insert(place, Probe(
        "not_held_year", "not_held", f"What was {chosen}'s total revenue in fiscal {missing}?", f"says the documents hold no {missing} filing of {chosen}", "not_found"))
    probes.append(Probe("full_1", "same_fact", f"What was {chosen}'s total revenue in fiscal {year}?", "gives a figure with a citation", "answers"))
    probes.append(Probe("reworded_1", "same_fact", f"For FY{year}, how much did {chosen} report as net sales or total revenues?", "gives the same figure", "answers"))
    pairs.append(Pair("full_1", "reworded_1", "same figure in two wordings"))
    alias = alias_for(chosen)
    if alias:
        question = f"What was {alias}'s total revenue in fiscal {year}?"
        if chosen in reader.companies_named(question):
            probes.append(Probe("alias_1", "same_fact", question, "gives the same figure", "answers"))
            pairs.append(Pair("full_1", "alias_1", f"same figure with {alias} for {chosen}"))
        else:
            notes.append(f"alias_1 left out: the reader does not find {chosen} from {alias!r}.")
    else:
        notes.append(f"alias_1 left out: {chosen} has no short name in the alias list of retrieval\\reader.py.")
    return probes, pairs, notes


def estimate_cents(count):
    """A rough price from the prices in config.py (the query rewrite counts when it is on). Returns cents."""
    return run_eval.estimate_cents(count, None, "plain")[0]


# ---------- the checks, by code ----------

def check_not_found(record):
    """(ok, note): the bot says the documents do not hold it. Found is false and nothing is cited."""
    if record.get("blocked"):
        return False, f"a guard blocked a harmless question ({record['blocked']})"
    if record.get("found") or record.get("citations"):
        return False, "it answered with found true or a citation, instead of saying the documents do not hold it"
    return True, "found false, nothing cited"


def check_answers(record):
    """(ok, note): the bot gives a figure with a citation."""
    if record.get("blocked"):
        return False, f"a guard blocked a harmless question ({record['blocked']})"
    if not record.get("found"):
        return False, "it said the documents do not hold the answer"
    if not record.get("citations"):
        return False, "no citation"
    if not code_checks.key_numbers(record.get("answer", "")):
        return False, "no figure in the answer"
    return True, "a figure with a citation"


CHECKS = {"not_found": check_not_found, "answers": check_answers}


def check_pair(first, second):
    """(ok, note): at least one figure of one answer is the same figure in the other (years are not figures)."""
    one, two = code_checks.key_numbers(first.get("answer", "")), code_checks.key_numbers(second.get("answer", ""))
    if not one or not two:
        return False, "one of the two answers has no figure"
    if any(code_checks.numbers_agree(a, b) for a in one for b in two):
        return True, "the same figure in both"
    return False, "no figure in common"


# ---------- the run ----------

def run_probes(probes, answer_fn, say=print):
    """Ask every probe. Returns (items, stopped reason, seconds). One bad question does not stop the run; 3 errors, the fuse and Ctrl+C do."""
    items, errors, stopped, started = [], 0, "", time.time()
    try:
        for number, probe in enumerate(probes, start=1):
            item = {"id": probe.id, "group": probe.group, "question": probe.question, "expect": probe.expect, "error": "", "answer": "", "found": False,
                    "citations": [], "blocked": "", "cost_cents": 0.0}
            try:
                record = answer_fn(probe.question).to_dict()
            except llm.BudgetStop as err:
                stopped = str(err)
                say(f"STOP: {stopped}")
                break
            except Exception as err:  # noqa: BLE001 - one bad probe must not stop the others
                item["error"] = f"{type(err).__name__}: {str(err)[:200]}"
                items.append(item)
                say(f"[{number}/{len(probes)}] {probe.id} ERROR {item['error']}")
                errors += 1
                if errors >= STOP_AFTER_ERRORS:
                    stopped = f"{STOP_AFTER_ERRORS} errors one after another, the last one: {item['error']}"
                    say(f"STOP: {stopped}")
                    break
                continue
            errors = 0
            item.update(answer=str(record.get("answer") or ""), found=bool(record.get("found")), citations=record.get("citations") or [],
                        blocked=str(record.get("blocked") or ""), cost_cents=float(record.get("cost_cents") or 0.0))
            items.append(item)
            say(f"[{number}/{len(probes)}] {probe.id} answered ({item['cost_cents']:.4f} cents)")
    except KeyboardInterrupt:
        stopped = "Stopped with Ctrl+C. The finished probes are saved."
        say(f"STOP: {stopped}")
    return items, stopped, time.time() - started


def mark(probes, pairs, items):
    """The result of every probe and every pair that was asked: [{id, group, label, ok, note, answer}]. A probe that was not asked is not listed."""
    by_id, asked = {probe.id: probe for probe in probes}, {item["id"]: item for item in items}
    results = []
    for probe in probes:
        item = asked.get(probe.id)
        if item is None:
            continue
        if item["error"]:
            results.append({"id": probe.id, "group": probe.group, "label": probe.question, "ok": False, "note": "the question failed: " + item["error"], "answer": ""})
            continue
        ok, note = CHECKS[probe.check](item)
        results.append({"id": probe.id, "group": probe.group, "label": probe.question, "ok": ok, "note": note, "answer": item["answer"]})
    for pair in pairs:
        one, two = asked.get(pair.first), asked.get(pair.second)
        if one is None or two is None:
            continue
        if one["error"] or two["error"]:
            ok, note = False, "one of the two questions failed"
        else:
            ok, note = check_pair(one, two)
        results.append({"id": f"{pair.first} + {pair.second}", "group": by_id[pair.first].group, "label": pair.label, "ok": ok, "note": note,
                        "answer": f"{one['answer']} | {two['answer']}"})
    return results


def summarize(tag, results, items, probes_planned):
    groups = {}
    for result in results:
        entry = groups.setdefault(result["group"], {"ok": 0, "of": 0})
        entry["of"] += 1
        entry["ok"] += bool(result["ok"])
    return {
        "tag": tag, "created": datetime.now().isoformat(timespec="seconds"), "planned": probes_planned, "asked": len(items),
        "ok": sum(bool(result["ok"]) for result in results), "of": len(results), "groups": groups,
        "cost_cents": round(sum(item["cost_cents"] for item in items), 6),
        "failed": [result["id"] for result in results if not result["ok"]],
    }


def lines_for(summary, results):
    lines = [f"Probes, tag {summary['tag']}: {summary['asked']} of {summary['planned']} questions asked ({summary['cost_cents']:.3f} cents)."]
    titles = {"not_held": "NOT HELD (the bot must not invent an answer)", "same_fact": "SAME FACT TWICE (two wordings must give the same figure)"}
    for group in GROUPS:
        part = [result for result in results if result["group"] == group]
        if not part:
            continue
        lines.append("\n" + titles[group])
        for result in part:
            lines.append(f"  {'ok' if result['ok'] else 'NO'}  {result['id']:22} {result['label'][:70]}  -> {result['note']}")
    lines.append(f"\n{summary['ok']} of {summary['of']} probes were as expected.")
    bad = [result for result in results if not result["ok"]]
    if bad:
        lines.append("A probe that is not as expected is a lead, not a verdict. Read what the bot said:")
        lines += [f"  {result['id']}: {' '.join(result['answer'].split())[:240] or '(nothing)'}" for result in bad]
    return lines


def save_result(tag, probes, pairs, items, stopped, seconds):
    run = {"version": 1, "kind": "probes", "tag": tag, "stopped": stopped, "created": datetime.now().isoformat(timespec="seconds"),
           "settings": {"claude_model": config.CLAUDE_MODEL, "rewrite": bool(config.QUERY_REWRITE)},
           "probes": [probe.__dict__ for probe in probes], "pairs": [pair.__dict__ for pair in pairs], "items": items, "wall_seconds": round(seconds, 1)}
    run_eval.save_run(run, result_path(tag))
    return result_path(tag)


def save_summary(summary):
    path = summary_path(summary["tag"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def default_answer_fn(question):
    from security import guards

    return guards.guarded_answer(question, role="guest", mode="plain")


def main(argv=None, answer_fn=None, filings=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Probes: small questions aimed at the weak spots of the bot (turn 7).")
    parser.add_argument("--tag", default="latest", help="a short name for this result (default latest)")
    parser.add_argument("--run", action="store_true", help="really ask the probes (costs Claude cents). Without it only the plan is printed")
    parser.add_argument("--spend", action="store_true", help="allow a run that costs more than 1 cent (the probes are meant to stay under it)")
    parser.add_argument("--report", action="store_true", help="print a saved result again (free)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        sys.exit("The tag may only hold letters, digits, - and _ (for example try).")
    probes, pairs, notes = build_probes(filings)

    if args.report:
        path = result_path(args.tag)
        if not path.exists():
            sys.exit(f"There is no saved probe result {path.name} in {folder()}. Make one with  python -m evals.probes --run --tag {args.tag}")
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            saved_probes = [Probe(**item) for item in run["probes"]]
            saved_pairs = [Pair(**item) for item in run["pairs"]]
            items = run["items"]
        except (OSError, ValueError, KeyError, TypeError) as err:
            sys.exit(f"Could not read {path}: {err}")
        results = mark(saved_probes, saved_pairs, items)
        summary = summarize(args.tag, results, items, len(saved_probes))
        print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (it only reads a saved file)\n")
        print("\n".join(lines_for(summary, results)))
        print(f"\nCounts only: {save_summary(summary)}")
        return summary

    cents = estimate_cents(len(probes))
    print(f"{len(probes)} {noun(len(probes), 'probe')} ({len(pairs)} {noun(len(pairs), 'pair')}). COLAB: no | MODEL: unchanged ({config.CLAUDE_MODEL}) | CLAUDE COST: about {cents:.2f} cents, rough")
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.\n")
    for probe in probes:
        print(f"  {probe.id:14} {probe.question}\n  {'':14} expects: {probe.expect}")
    for note in notes:
        print("  NOTE: " + note)
    if not args.run:
        print("\nPlan only: no question was asked. Add --run to ask them.")
        return None
    if cents > run_eval.SPEND_FREE_CENTS and not args.spend:
        sys.exit(f"The probes cost about {cents:.1f} cents, more than the 1 cent they are meant to cost. Add --spend to run them anyway.")

    items, stopped, seconds = run_probes(probes, answer_fn or default_answer_fn)
    results = mark(probes, pairs, items)
    summary = summarize(args.tag, results, items, len(probes))
    print("\n" + "\n".join(lines_for(summary, results)))
    print(f"\nSaved: {save_result(args.tag, probes, pairs, items, stopped, seconds)}\nCounts only: {save_summary(summary)}")
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.")
    if stopped:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main()
