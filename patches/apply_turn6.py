#!/usr/bin/env python3
# apply_turn6.py: kappa for the judge check, step grading of the agent, DeepEval and RAGAS on a free Groq model, and an NLI claim check
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn6.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn6.py --check      say what would change, write nothing
#     python patches\apply_turn6.py --undo       put everything back
# It changes only the files listed below, never pushes, installs nothing and never opens .env.
import argparse
import codecs
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


# ---------- what this turn does ----------
TURN = 6
TITLE = 'kappa for the judge check, step grading of the agent, DeepEval and RAGAS on a free Groq model, and an NLI claim check'
INTRO = ['1. evals\\agreement.py and evals\\calibrate_judge.py: the judge check also prints kappa (agreement beyond luck) for every judge, under the old '
 'table, which is unchanged.',
 '2. bot\\agent.py and evals\\step_grade.py: every agent step now logs which pages it returned and what a calculation gave. python -m '
 'evals.step_grade grades each step (useful, missed, repeated, used) and can put an agent run next to a plain run. It only reads run files.',
 '3. evals\\groq_chat.py and evals\\frameworks.py: DeepEval and RAGAS mark saved answers with a free Groq model (faithfulness and correctness) and '
 "are set next to your judge, with kappa. A run saves its work and stops in plain words when Groq's free limit is reached. The two libraries are NOT "
 'installed by this patch: see requirements-evals.txt.',
 '4. evals\\nli_check.py: checks each claim of an answer against the pieces with a small NLI model on your computer. The model is downloaded only '
 'when you run it with --run.',
 '5. Four new test files, a README section, and .gitignore lines for the new results folders. This patch downloads nothing, installs nothing and '
 'makes no Claude call.']

REQUIRES = [
    ('db/pgvector_read.py', r'''def read_page''', 'Turn 6 needs turn 4 first: the pgvector backend is missing. Run python patches\\apply_turn4.py first (and turns 1 to 3 before it).'),
    ('bot/agent.py', r'''def check_path''', 'Turn 6 needs the agent of turn 1: bot\\agent.py has no check_path. Run python patches\\apply_turn1.py first.'),
    ('evals/calibrate_judge.py', r'''def calibration_stats''', 'Turn 6 needs the judge check (evals\\calibrate_judge.py), and it is not as expected here. Run the earlier patches first.'),
]

EDITS = [
    {"id": 'agent: step_pages and step_result', "path": 'bot/agent.py',
     "old": r'''class Step:
    """One tool call that was made (or refused) and what came back."""
''',
     "new": r'''KEEP_PAGES = 10  # turn 6: pages of one step kept in its log


def step_pages(hits, limit=KEEP_PAGES):
    """The doc and page of each piece a step returned, each page once, in order. evals/step_grade.py grades a step with it."""
    pages = []
    for hit in hits:
        page = [getattr(hit, "doc", ""), getattr(hit, "page", 0)]
        if page not in pages:
            pages.append(page)
    return pages[:limit]


def step_result(name, text, ok):
    """What a calculate step returned (the number after the equals sign). Empty for every other tool and for a failed call."""
    return text.rsplit("=", 1)[-1].strip()[:40] if name == "calculate" and ok else ""


class Step:
    """One tool call that was made (or refused) and what came back."""
'''},
    {"id": 'agent: the step log', "path": 'bot/agent.py',
     "old": r'''    def log(self, number):
        return {"stage": "agent", "step": number, "tool": self.name, "args": self.args, "ok": self.ok, "valid": self.valid, "repeat": self.repeat,
                "refused": self.refused, "pieces": len(self.hits), "error": self.error}
''',
     "new": r'''    def log(self, number):
        # turn 6: pages and result are what evals/step_grade.py needs to grade a step (which pages came back, which number a calculation gave)
        return {"stage": "agent", "step": number, "tool": self.name, "args": self.args, "ok": self.ok, "valid": self.valid, "repeat": self.repeat,
                "refused": self.refused, "pieces": len(self.hits), "error": self.error, "pages": step_pages(self.hits),
                "result": step_result(self.name, self.text, self.ok)}
'''},
    {"id": 'calibrate_judge: the aim in the docstring', "path": 'evals/calibrate_judge.py',
     "old": r'''Aim for agreement 85 out of 100 and catch rate 80 out of 100.''',
     "new": r'''Aim for agreement 85 out of 100, catch rate 80 out of 100 and kappa 60 (agreement beyond luck, turn 6).'''},
    {"id": 'calibrate_judge: import', "path": 'evals/calibrate_judge.py',
     "old": r'''from evals import judge as judges
''',
     "new": r'''from evals import agreement
from evals import judge as judges
'''},
    {"id": 'calibrate_judge: the kappa lines', "path": 'evals/calibrate_judge.py',
     "old": r'''    for model, outcome in results.items():
        wrong = [i for i in ids if i in outcome["verdicts"] and outcome["verdicts"][i].passed != marks[i]]
''',
     "new": r'''    beyond = [(model, [(marks[i], outcome["verdicts"][i].passed) for i in ids]) for model, outcome in results.items() if not outcome["error"]]
    if beyond:  # turn 6: kappa takes away the agreement that luck alone would give
        print("\n".join(agreement.kappa_lines(beyond)))
    for model, outcome in results.items():
        wrong = [i for i in ids if i in outcome["verdicts"] and outcome["verdicts"][i].passed != marks[i]]
'''},
    {"id": 'README: checking the checkers', "path": 'README.md',
     "old": r'''

## Run it yourself
''',
     "new": r'''

## Checking the checkers

The judge marks the bot, so the judge needs checking too. Four small tools do that. The three new commands never call Claude. The judge check calls the judge once and keeps its answers, so a second run costs nothing.

- `python -m evals.calibrate_judge` also prints kappa now. Plain agreement is flattered by luck: with 14 right answers out of 20, a judge that says pass every time already agrees 14 times out of 20. Kappa takes the luck away: 0 means no better than guessing, 100 means the same marks every time.
- `python -m evals.step_grade` grades every step of an agent run (did this search bring an evidence page, was this calculation used in the answer, did a step repeat), not only the last answer.
- `python -m evals.frameworks` has DeepEval and RAGAS mark saved answers with a free Groq model and sets their marks next to the judge's, with kappa. The two libraries are in `requirements-evals.txt`, not in `requirements.txt`: use a separate virtual environment.
- `python -m evals.nli_check` checks each claim of an answer against the pieces with a small NLI model that runs on my own computer (downloaded once). It reads sentences, not tables, so it is a second opinion and not a replacement for the judge.

They are built and tested, but I have not run them on the full test set yet, so this README quotes no score from them.

## Run it yourself
'''},
    {"id": 'README: the evals folder', "path": 'README.md',
     "old": r'''- `evals/` the exam: cases, free code checks, the judge, the report, the experiments, the 40 attacks, the pgvector lab
''',
     "new": r'''- `evals/` the exam: cases, free code checks, the judge, the report, the experiments, the 40 attacks, the pgvector lab, kappa, step grading of the agent, DeepEval and RAGAS on a free Groq model, an NLI claim check
'''},
    {"id": 'README: an honest limit', "path": 'README.md',
     "old": r'''- The judge is Claude Haiku 5.5, the same model that writes the answers, so it can share the bot's blind spots.
''',
     "new": r'''- The judge is Claude Haiku 5.5, the same model that writes the answers, so it can share the bot's blind spots. Kappa, DeepEval, RAGAS and an NLI model are there to check it, but they are not run on the full test set yet.
'''},
]

APPENDS = [
    {"id": '.gitignore: marks of the extra checkers', "path": '.gitignore', "marker": r'''results/frameworks/''',
     "text": r'''
# Turn 6: the marks of DeepEval, RAGAS and the NLI check stay on my laptop
results/frameworks/
results/nli/
.deepeval/
'''},
]

REPLACES = [
]

NEW_FILES = [
    {"path": 'evals/agreement.py',
     "text": r'''"""Turn 6: agreement beyond luck (Cohen's kappa), and one table that compares any checker with a reference.

Plain agreement is how often two markers gave the same mark. With 20 answers of which 14 are right, a judge that says "pass" to every
answer already agrees 14 times out of 20 without reading one of them. Kappa takes that luck away:

    kappa = (agreement - luck) / (1 - luck)

Luck is the agreement that two markers would get by chance, given how often each of them says pass. In this project kappa is shown in points
out of 100, like the other scores of the judge check: 0 means no better than luck, 100 means the same marks every time, below 0 means worse
than luck. With 20 answers the number is rough: a change of two answers can move it by 10 points or more.

Everything here works on pairs (mark of A, mark of B), True for pass. A is the reference: your own marks, or the judge you trust more.
It needs no key, no network and no extra library.
"""

AIM_KAPPA = 60  # points out of 100: from here the judge is moderate to substantial beyond luck
WORDS = ((20, "slight"), (40, "fair"), (60, "moderate"), (80, "substantial"), (100, "almost perfect"))  # the bands of Landis and Koch


def clean(pairs):
    return [(bool(first), bool(second)) for first, second in pairs]


def tally(pairs):
    """(both pass, only A passes, only B passes, both fail)."""
    pairs = clean(pairs)
    both_pass = sum(1 for first, second in pairs if first and second)
    only_first = sum(1 for first, second in pairs if first and not second)
    only_second = sum(1 for first, second in pairs if second and not first)
    return both_pass, only_first, only_second, len(pairs) - both_pass - only_first - only_second


def luck(pairs):
    """The share of agreement that two markers would reach by chance (0 to 1), or None with no pairs."""
    pairs = clean(pairs)
    if not pairs:
        return None
    both_pass, only_first, only_second, both_fail = tally(pairs)
    n = len(pairs)
    return ((both_pass + only_first) * (both_pass + only_second) + (only_second + both_fail) * (only_first + both_fail)) / (n * n)


def cohen_kappa(pairs):
    """Kappa from -1 to 1. None when it cannot be told: no pairs, or both markers always say the same single thing."""
    pairs = clean(pairs)
    if not pairs:
        return None
    both_pass, _, _, both_fail = tally(pairs)
    chance = luck(pairs)
    if chance >= 1:
        return None
    return ((both_pass + both_fail) / len(pairs) - chance) / (1 - chance)


def points(value):
    """A share from 0 to 1 (or kappa from -1 to 1) as whole points out of 100. None stays None."""
    return None if value is None else round(100 * value)


def kappa_points(pairs):
    return points(cohen_kappa(pairs))


def luck_points(pairs):
    return points(luck(pairs))


def kappa_word(kappa):
    """Plain words for a kappa in points out of 100."""
    if kappa is None:
        return "cannot be told"
    if kappa < 0:
        return "worse than luck"
    if kappa == 0:
        return "no better than luck"
    return next(word for top, word in WORDS if kappa <= top)


def show(value):
    return "-" if value is None else str(value)


def share(top, bottom):
    return round(100 * top / bottom) if bottom else None


def compare(pairs):
    """Everything one checker says about itself next to a reference, in points out of 100.

    agreement: same mark as the reference. kappa: agreement beyond luck. luck: the agreement that luck alone would give.
    catch: the reference's fails that the checker also fails. false_alarm: the reference's passes that the checker fails.
    """
    pairs = clean(pairs)
    reference_fails = [(first, second) for first, second in pairs if not first]
    reference_passes = [(first, second) for first, second in pairs if first]
    return {
        "n": len(pairs),
        "agreement": share(sum(first == second for first, second in pairs), len(pairs)),
        "kappa": kappa_points(pairs),
        "luck": luck_points(pairs),
        "catch": share(sum(not second for _, second in reference_fails), len(reference_fails)),
        "false_alarm": share(sum(not second for _, second in reference_passes), len(reference_passes)),
        "reference_fails": len(reference_fails),
    }


def kappa_lines(named_pairs, aim=AIM_KAPPA):
    """The kappa block of the judge check. named_pairs: [(name, pairs)]. Returns the lines to print (empty when there is nothing to show)."""
    named_pairs = [(name, pairs) for name, pairs in named_pairs if pairs]
    if not named_pairs:
        return []
    lines = ["Beyond luck (kappa, out of 100: 0 means no better than guessing from how often the judge says pass):"]
    scored = []
    for name, pairs in named_pairs:
        kappa, chance = kappa_points(pairs), luck_points(pairs)
        lines.append(f"  {name:8} kappa {show(kappa):>4} ({kappa_word(kappa)}); luck alone would give agreement {show(chance)} out of 100")
        if kappa is not None:
            scored.append((kappa, name))
    best = max(scored) if scored else None
    if best and best[0] > 0:
        lines.append(f"Best beyond luck: {best[1]} (kappa {best[0]}). Aim: kappa {aim} or more. With 20 answers this number is rough.")
    else:
        lines.append(f"No judge is better than luck on these answers. Aim: kappa {aim} or more. With 20 answers this number is rough.")
    return lines


def noun(count, word):
    """The word as it is written for this count: noun(1, "answer") is answer, noun(3, "answer") is answers."""
    return word if count == 1 else word + "s"


def table_lines(title, checkers, reference="the reference"):
    """A table that compares checkers with a reference. checkers: [(name, pairs)] with pairs of (reference mark, checker mark)."""
    width = max([len("checker")] + [len(name) for name, _ in checkers])
    lines = [title, f"{'checker':{width}} {'n':>3} {'agreement':>10} {'kappa':>6} {'catch rate':>11} {'false alarm':>12}"]
    for name, pairs in checkers:
        stats = compare(pairs)
        lines.append(
            f"{name:{width}} {stats['n']:>3} {show(stats['agreement']):>10} {show(stats['kappa']):>6} {show(stats['catch']):>11} {show(stats['false_alarm']):>12}"
        )
    lines.append(
        f"(out of 100. agreement = same mark as {reference}; kappa = agreement beyond luck, 0 means no better than luck; "
        f"catch rate = fails of {reference} that the checker also fails; false alarm = passes of {reference} that the checker fails)"
    )
    return lines
'''},
    {"path": 'evals/step_grade.py',
     "text": r'''"""Turn 6: grade every step of the agent, not only its last answer.

    python -m evals.step_grade                                    the newest agent run in results\\runs
    python -m evals.step_grade results\\runs\\agent1_practice.json
    python -m evals.step_grade results\\runs\\agent1_practice.json --against results\\runs\\base_practice.json    next to a plain run
    python -m evals.step_grade results\\runs\\agent1_practice.json --list                                         every step of every question

COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents. It only reads a saved run file: no Claude call, no search, no network.

The path checks of bot\\agent.py say whether the path was legal (no repeat, valid arguments, inside the step limit, nothing above the role). They do not
say whether a step helped. This grades each step with plain rules and the evidence pages of the question:
    search_filings, read_page   useful: a piece of that step is on an evidence page. missed: pieces came back, none on an evidence page. empty: nothing came back
    calculate                   used: the number it returned is in the final answer. unused: it is not
    list_documents              info (not graded)
    any tool                    repeated (the same call as an earlier step), invalid, refused or failed: not graded for use
Runs made before turn 6 did not record the pages of each step: their steps show as not graded. Make a new agent run (the first line only prints the cost):
    python -m evals.run_eval --split practice --tag agent1 --mode agent --dry-run
    python -m evals.run_eval --split practice --tag agent1 --mode agent
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evals import agreement, code_checks, report

PAGE_TOOLS = ("search_filings", "read_page")
GRADE_ORDER = ("useful", "missed", "empty", "used", "unused", "info", "repeated", "invalid", "refused", "failed", "not graded")
LIMIT_STOPS = ("step limit", "call limit", "token limit", "bad reply")
SHOWN = 10  # ids listed for a problem


def short_id(case_id):
    return str(case_id).removeprefix("financebench_id_")


def pair(item):
    """[doc, page] from a saved file becomes (doc, page)."""
    return (str(item[0]), item[1])


def agent_steps(answer):
    """(the step events in order, the stop event) of one saved answer. Both empty for a plain answer."""
    events = [event for event in (answer or {}).get("events") or [] if isinstance(event, dict)]
    steps = sorted((event for event in events if event.get("stage") == "agent"), key=lambda event: event.get("step") or 0)
    stop = next((event for event in events if event.get("stage") == "agent_stop"), {})
    return steps, stop


def used_in_answer(result, answer):
    """Is the number that calculate returned in the answer? Rounding and scale words count as the same number (the rules of the number check)."""
    wanted = code_checks.parse_numbers(str(result))
    if not wanted:
        return False
    got = code_checks.parse_numbers(str(answer))
    return any(code_checks.numbers_agree(wanted[0], other) for other in got)


def grade_step(event, gold, answer_text):
    """(grade, note) of one step. gold: the evidence pages of the question as a set of (doc, page)."""
    tool = event.get("tool", "")
    if event.get("repeat"):
        return "repeated", "the same call as an earlier step"
    if not event.get("valid", True):
        return "invalid", "the arguments were not valid"
    if event.get("refused"):
        return "refused", "the role may not read that file"
    if not event.get("ok", True):
        return "failed", str(event.get("error") or "the tool gave an error")[:80]
    if tool in PAGE_TOOLS:
        if "pages" not in event:
            return "not graded", "this run did not record the pages of its steps"
        pages = [pair(item) for item in event["pages"]]
        if not pages:
            return "empty", "nothing came back"
        on_evidence = [item for item in pages if item in gold]
        if on_evidence:
            return "useful", f"{on_evidence[0][0]} p{on_evidence[0][1]} is an evidence page"
        return "missed", f"{len(pages)} page{'s' if len(pages) != 1 else ''}, none an evidence page"
    if tool == "calculate":
        if "result" not in event:
            return "not graded", "this run did not record the result of its steps"
        return ("used", "its number is in the answer") if used_in_answer(event["result"], answer_text) else ("unused", "its number is not in the answer")
    return "info", "not graded"


def grade_item(item):
    """The graded steps and the path facts of one question of a run file."""
    answer = item.get("answer") or {}
    steps, stop = agent_steps(answer)
    gold = {pair(page) for page in item.get("evidence") or []}
    graded = []
    for event in steps:
        grade, note = grade_step(event, gold, str(answer.get("answer") or ""))
        graded.append({"step": event.get("step"), "tool": event.get("tool", ""), "grade": grade, "note": note})
    has_pages = all("pages" in event for event in steps)  # a run made after turn 6 records the pages of every step
    given = {pair((piece["doc"], piece["page"])) for piece in answer.get("pieces") or []}
    first = next((step["step"] for step in graded if step["grade"] == "useful"), None)
    cited = {pair((cite["doc"], cite["page"])) for cite in answer.get("citations") or []}
    returned = {pair(page) for event in steps for page in event.get("pages") or []}
    return {
        "id": item.get("id", ""), "error": item.get("error") or "", "steps": graded, "n": len(graded), "has_pages": has_pages,
        "found": bool(gold & given), "first": first,
        "after": sum(1 for step in graded if first is not None and step["step"] > first and step["tool"] in PAGE_TOOLS),
        "stop": stop.get("reason", ""), "cited": len(cited),
        "grounded": (cited <= returned) if cited and has_pages and steps else None,
        "cost": float(answer.get("cost_cents") or 0.0), "right": report.metric(item, "correct"),
    }


def grade_run(run):
    """Every answered question of a run file, graded. A question that ended in an error is left out."""
    return [grade_item(item) for item in run.get("cases", []) if item.get("answer") and not item.get("error")]


def summarize(graded):
    """The counts behind the report."""
    by_tool = {}
    for one in graded:
        for step in one["steps"]:
            by_tool.setdefault(step["tool"] or "unknown", Counter())[step["grade"]] += 1
    found_at = Counter(one["first"] for one in graded if one["first"] is not None)
    return {
        "questions": len(graded), "steps": sum(one["n"] for one in graded), "found": sum(one["found"] for one in graded),
        "found_at": found_at, "after": sum(one["after"] for one in graded), "by_tool": by_tool,
        "limit_stops": sum(1 for one in graded if one["stop"] in LIMIT_STOPS), "no_tool": sum(1 for one in graded if one["n"] == 0),
        "not_graded": sum(1 for one in graded if one["n"] and not one["has_pages"]),
        "cite_known": sum(1 for one in graded if one["grounded"] is not None), "cite_grounded": sum(1 for one in graded if one["grounded"]),
    }


def listed(ids, limit=SHOWN):
    ids = [short_id(item) for item in ids]
    return ", ".join(ids[:limit]) + (f" and {len(ids) - limit} more" if len(ids) > limit else "")


def report_lines(name, run, graded):
    """The plain report of one agent run."""
    total = summarize(graded)
    mode = (run.get("settings") or {}).get("mode") or "?"
    lines = [f"Step grading of {name} (mode {mode}): {total['questions']} question{'s' if total['questions'] != 1 else ''}, {total['steps']} step{'s' if total['steps'] != 1 else ''}."]
    if not total["questions"]:
        return lines + ["There is no answered question in this file."]
    if not total["steps"]:
        return lines + ["No question has an agent step: this is a plain run, or the agent answered every question without a tool."]
    lines.append(f"The evidence page was among the pages the agent was given: {total['found']} of {total['questions']} {agreement.noun(total['questions'], 'question')}.")
    if total["not_graded"]:
        lines.append(f"{total['not_graded']} of {total['questions']} {agreement.noun(total['questions'], 'question')} were made before turn 6 (their steps did not record the pages): those steps are not graded.")
    else:
        where = ", ".join(f"step {number}: {total['found_at'].get(number, 0)}" for number in range(1, max([4, *total["found_at"]]) + 1))
        lines.append(f"First found by {where}.")
    lines.append(f"Steps per question: {total['steps'] / total['questions']:.1f} on average. Steps that looked for more after the evidence was already found: {total['after']}.")
    lines.append(f"Stopped by a limit: {total['limit_stops']} of {total['questions']} {agreement.noun(total['questions'], 'question')}. Answered without any tool: {total['no_tool']} of {total['questions']}.")
    if total["cite_known"]:
        lines.append(f"Every cited page was one that a step returned: {total['cite_grounded']} of {total['cite_known']} {agreement.noun(total['cite_known'], 'answer')} that cite.")
    for tool in sorted(total["by_tool"]):
        counts = total["by_tool"][tool]
        count = sum(counts.values())
        lines.append(f"  {tool:15} {count} step{'s' if count != 1 else ''}: " + ", ".join(f"{counts[grade]} {grade}" for grade in GRADE_ORDER if counts[grade]))
    never = [one["id"] for one in graded if not one["found"]]
    if never:
        lines.append(f"Evidence never found: {listed(never)}.")
    repeated = [one["id"] for one in graded if any(step["grade"] == "repeated" for step in one["steps"])]
    if repeated:
        lines.append(f"A step repeated an earlier call in: {listed(repeated)}.")
    return lines


def step_lines(graded):
    lines = []
    for one in graded:
        lines.append(f"{short_id(one['id'])}: {one['n']} step{'s' if one['n'] != 1 else ''}, evidence {'found' if one['found'] else 'NOT found'}, stop {one['stop'] or '-'}")
        lines += [f"    step {step['step']} {step['tool']}: {step['grade']} ({step['note']})" for step in one["steps"]]
    return lines


def against_lines(agent_graded, plain_graded, agent_name, plain_name):
    """The same questions in a plain run and in the agent run: is the extra cost buying anything?"""
    plain = {one["id"]: one for one in plain_graded}
    both = [(one, plain[one["id"]]) for one in agent_graded if one["id"] in plain]
    if not both:
        return [f"{plain_name} has none of the questions of {agent_name}: nothing to compare."]
    n = len(both)
    lines = [f"Next to {plain_name} (the same {n} question{'s' if n != 1 else ''}):"]
    lines.append(f"  evidence page found: plain {sum(p['found'] for _, p in both)} of {n}, agent {sum(a['found'] for a, _ in both)} of {n}")
    judged = [(a, p) for a, p in both if a["right"] is not None and p["right"] is not None]
    if judged:
        lines.append(f"  answer right by the judge: plain {sum(bool(p['right']) for _, p in judged)} of {len(judged)}, agent {sum(bool(a['right']) for a, _ in judged)} of {len(judged)}")
    lines.append(f"  bot cost per question: plain {sum(p['cost'] for _, p in both) / n:.3f} cents, agent {sum(a['cost'] for a, _ in both) / n:.3f} cents")
    return lines


def newest_agent_run():
    folder = report.runs_dir()
    files = sorted(folder.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True) if folder.exists() else []
    for path in files:
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(run, dict) and (run.get("settings") or {}).get("mode") == "agent" and "cases" in run:
            return path
    raise SystemExit("There is no agent run yet. Make one (the first line only prints the cost):\n"
                     "  python -m evals.run_eval --split practice --tag agent1 --mode agent --dry-run\n"
                     "  python -m evals.run_eval --split practice --tag agent1 --mode agent")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Grade every step of an agent run (turn 6).")
    parser.add_argument("file", nargs="?", help="an agent run file (default: the newest agent run in results\\runs)")
    parser.add_argument("--against", metavar="FILE", help="a plain run of the same questions, to put next to it")
    parser.add_argument("--list", action="store_true", help="also list every step of every question")
    args = parser.parse_args(argv)
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (it only reads saved run files)\n")
    path = Path(args.file) if args.file else newest_agent_run()
    run = report.load_run(path)
    graded = grade_run(run)
    print("\n".join(report_lines(path.name, run, graded)))
    if args.list and graded:
        print("\n" + "\n".join(step_lines(graded)))
    if args.against:
        other = Path(args.against)
        print("\n" + "\n".join(against_lines(graded, grade_run(report.load_run(other)), path.name, other.name)))


if __name__ == "__main__":
    main()
'''},
    {"path": 'evals/groq_chat.py',
     "text": r'''"""Turn 6: one careful way to call a free Groq model many times (for DeepEval and RAGAS, which make 5 to 10 calls for one answer).

It reuses the plumbing of evals\\judge.py (the key, the Groq address, the waits after a busy reply) and adds what a long run needs:
    a cache      every finished call is kept in data\\cache\\framework_cache.jsonl (that folder is kept out of Git), so a run that stops can be started
                 again and no finished call is made twice
    a pause      at least PAUSE_SECONDS between two calls, because the free plan allows only a few calls and a few thousand words a minute
    a plain stop the free plan also has a limit for a whole day. When Groq says so, GroqLimit carries a plain message and the run stops with its work saved
Nothing here costs Claude cents. Send only public filings and fake files to a free service, never client data.
"""
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import config
from evals import judge as judges

PAUSE_SECONDS = 2.5  # between two calls (the free plan: about 30 calls a minute at most)
MINUTE_WAIT = 65  # one longer wait when Groq still says "too many calls" after the short waits
MAX_TOKENS = 1500
CACHE_VERSION = "framework_v1"
SYSTEM_TEXT = "You are a careful, literal assistant. Follow the instructions exactly."
SYSTEM_JSON = "You are a careful, literal assistant. Follow the instructions exactly. Reply with one JSON object and nothing else: no text before or after it, no code fence."
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class GroqLimit(RuntimeError):
    """Groq will not answer more for now. The message says it in plain words, and that the finished calls are saved."""


def extract_json(text):
    """The JSON object inside a reply: a plain object, one in a code fence, or one with words around it. Raises ValueError when there is none."""
    text = THINK.sub("", str(text)).strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("the reply holds no JSON object")


def schema_instruction(schema):
    """The sentence that tells the model which JSON to write. schema is a pydantic model class."""
    return "\n\nWrite your whole reply as one JSON object that follows this JSON schema:\n" + json.dumps(schema.model_json_schema(), separators=(",", ":"))


def cache_path():
    return Path(config.DATA_DIR) / "cache" / "framework_cache.jsonl"


class GroqChat:
    """Calls to one Groq model. post_fn and sleep are for tests: post_fn(url, headers, body, service) returns the reply as a dict."""

    def __init__(self, model=None, post_fn=None, sleep=time.sleep, cache=None, pause=PAUSE_SECONDS, clock=time.monotonic):
        self.model = model or judges.GROQ_MODEL
        self.post_fn, self.sleep, self.pause, self.clock = post_fn, sleep, pause, clock
        self.cache = cache if cache is not None else judges.JsonlCache(cache_path())
        self.calls, self.cached, self.tokens_in, self.tokens_out = 0, 0, 0, 0
        self._last = None
        self._error_body = ""

    # ---------- one call ----------

    def _opener(self, request, timeout=60):
        """urlopen that keeps the text of an error reply, so a limit for the whole day can be told from a limit for one minute."""
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as err:
            try:
                self._error_body = err.read().decode("utf-8", "replace")[:800]
            except Exception:  # noqa: BLE001 - the text is only a hint
                self._error_body = ""
            raise

    def _send(self, body):
        headers = {"Authorization": "Bearer " + judges._key("GROQ_API_KEY")}
        if self.post_fn:
            return self.post_fn(judges.GROQ_URL, headers, body, "Groq")
        return judges.post_json(judges.GROQ_URL, headers, body, "Groq", opener=self._opener, sleep=self.sleep)

    def _post(self, system, user, max_tokens):
        body = {
            "model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0,
        }
        for attempt in (1, 2):
            if self._last is not None:
                wait = self.pause - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._error_body = ""
            try:
                data = self._send(body)
            except judges.JudgeError as err:
                self._last = self.clock()
                if "429" not in str(err):
                    raise
                if "per day" in self._error_body.lower() or attempt == 2:
                    raise GroqLimit(
                        "Groq says too many calls. The free plan has a limit for each day (and for each minute): run the same command again later, "
                        "tomorrow if needed. Every finished call is saved in data\\cache, so nothing is made twice and no Claude cents are used."
                    ) from err
                self.sleep(MINUTE_WAIT)  # one longer wait, then one more try
                continue
            self._last = self.clock()
            self.calls += 1
            usage = data.get("usage") or {}
            self.tokens_in += int(usage.get("prompt_tokens", 0))
            self.tokens_out += int(usage.get("completion_tokens", 0))
            try:
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as err:
                raise judges.JudgeError("Groq gave no answer (the reply was empty).") from err
        raise GroqLimit("Groq did not answer.")  # not reached

    def complete(self, system, user, check=None, max_tokens=MAX_TOKENS):
        """The reply text for one prompt. check(text) may raise ValueError: such a reply is not kept in the cache, so a later run asks again."""
        key = hashlib.sha256(json.dumps([CACHE_VERSION, self.model, system, user, max_tokens]).encode("utf-8")).hexdigest()
        kept = self.cache.get(key)
        if kept is not None:
            self.cached += 1
            return kept["text"]
        text = self._post(system, user, max_tokens)
        if check is not None:
            check(text)
        self.cache.put(key, {"text": text})
        return text

    # ---------- what the two frameworks ask for ----------

    def text(self, prompt):
        """A plain text reply."""
        return self.complete(SYSTEM_TEXT, prompt)

    def structured(self, prompt, model_class):
        """A reply as an instance of model_class (a pydantic class). One second try with a reminder if the first reply does not fit."""
        user = prompt + schema_instruction(model_class)
        reminder = "\n\nYour last reply was not one JSON object that follows the schema. Reply again with the JSON object only."
        problem = None
        for extra in ("", reminder):
            try:
                text = self.complete(SYSTEM_JSON, user + extra, check=lambda reply: model_class.model_validate(extract_json(reply)))
                return model_class.model_validate(extract_json(text))
            except ValueError as err:  # includes pydantic's ValidationError
                problem = err
        raise judges.JudgeError(f"The Groq model {self.model} twice gave a reply that does not fit {model_class.__name__}: {str(problem)[:160]}")
'''},
    {"path": 'evals/frameworks.py',
     "text": r'''"""Turn 6: DeepEval and RAGAS on a free Groq model, next to your own judge.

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
LIBRARIES = ("deepeval", "ragas")
METRICS = (  # name of the mark, the verdict of the judge it is compared with, the score from which it counts as a pass, the table label
    ("deepeval_faithfulness", "supported", FAITHFUL_PASS, "DeepEval faithfulness"),
    ("ragas_faithfulness", "supported", FAITHFUL_PASS, "RAGAS faithfulness"),
    ("deepeval_correct", "correct", CORRECT_PASS, "DeepEval GEval correct"),
    ("ragas_factual", "correct", CORRECT_PASS, "RAGAS factual correctness"),
)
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


def mark_with_libraries(chat, question, answer, reference, contexts, libraries=LIBRARIES):
    """All the marks for one answer, from the libraries that are asked for. Returns (scores, reasons)."""
    quiet_libraries()
    scores, reasons = {}, {}
    for name, function in (("deepeval", deepeval_marks), ("ragas", ragas_marks)):
        if name in libraries:
            more, why = function(chat, question, answer, reference, contexts)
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


def plan_lines(path, run, items, chosen, saved, model, have, libraries):
    asked = len(run.get("cases", []))
    lines = [
        f"File: {path} ({asked} {agreement.noun(asked, 'question')}, {len(items)} can be marked: the others have no answer, an error, or said that the pieces do not show it).",
        f"Marked before: {len(saved['scores'])}. This run would mark {len(chosen)} more" + (": " + ", ".join(report_short(item["id"]) for item in chosen) if chosen else "") + ".",
        f"Groq model: {model}. About {CALLS_PER_QUESTION} calls and {TOKENS_PER_QUESTION // 1000} thousand tokens a question. For {len(chosen)} {agreement.noun(len(chosen), 'question')}: about {CALLS_PER_QUESTION * len(chosen)} calls and "
        f"{TOKENS_PER_QUESTION * len(chosen) // 1000} thousand tokens. The free plan has a limit for each day; when Groq says stop the run saves its work and you run it again later.",
        "Installed: " + ", ".join(f"{name} {'yes' if have[name] else 'NO'}" for name in LIBRARIES) + f". GROQ_API_KEY: {'set' if getattr(config, 'GROQ_API_KEY', None) else 'NOT set'}.",
    ]
    if not all(have[name] for name in libraries):
        lines.append("Missing library: " + INSTALL)
    lines.append("To run it:  python -m evals.frameworks " + path + f" --run --limit {max(len(chosen), 1)}")
    return lines


def scores_line(number_, total, item, scores, reasons):
    parts = []
    for name, kind, _, label in METRICS:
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
    args = parser.parse_args(argv)
    model = args.model or judges.GROQ_MODEL
    libraries = (args.only,) if args.only else LIBRARIES
    have = installed()
    path = Path(args.file) if args.file else report.newest_run()
    run = report.load_run(path)
    items = usable_items(run)
    saved = load_saved(results_path(path))
    done = {case_id for case_id in saved["scores"] if case_id not in saved["errors"]}
    chosen = choose(items, done, max(args.limit, 0), args.ids.split(",") if args.ids else None)
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (a free Groq model does the marking)\n")
    if not args.run:
        print("\n".join(plan_lines(str(path), run, items, chosen, saved, model, have, libraries)))
        return 0
    if mark_fn is None:
        if not any(have[name] for name in libraries):
            sys.exit("Neither DeepEval nor RAGAS is installed here. Install them in a separate virtual environment:\n  " + INSTALL)
        libraries = tuple(name for name in libraries if have[name])
        mark_fn = lambda *call: mark_with_libraries(*call, libraries=libraries)  # noqa: E731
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
        saved["scores"][item["id"]] = scores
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
    print(f"Saved: {results_path(path)} (private, never pushed).")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'evals/nli_check.py',
     "text": r'''"""Turn 6: a second opinion on "is every claim of the answer in the pieces?" from a small model that runs on your own computer.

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
'''},
    {"path": 'requirements-evals.txt',
     "text": r'''# Turn 6: the two libraries of  python -m evals.frameworks . They are NOT in requirements.txt: they pull in many packages that can clash with the ones of the app.
# Use a separate virtual environment, from the project folder:
#     python -m venv ai_env_evals
#     ai_env_evals\Scripts\activate
#     pip install -r requirements.txt -r requirements-evals.txt
# Both are used with a free Groq model (GROQ_API_KEY in .env), never with an OpenAI key.
# The NLI check (python -m evals.nli_check) needs neither of them: it uses sentence-transformers from requirements.txt.
# These two versions are the ones the tests of turn 6 were run with.
deepeval==4.3.7
ragas==0.4.4
'''},
    {"path": 'tests/test_agreement.py',
     "text": r'''"""Tests for turn 6: agreement beyond luck (kappa), and the kappa lines of the judge check (python -m evals.calibrate_judge).

No network, no key, no model: a fake Claude and a fake Groq stand in. Run from the project folder:
    python -m pytest -q tests\\test_agreement.py
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import config  # noqa: E402
from bot import llm  # noqa: E402
from evals import agreement as ag  # noqa: E402
from evals import calibrate_judge as cal  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402

YES = '{"verdict": "yes", "reason": "same facts"}'
NO = '{"verdict": "no", "reason": "wrong number"}'
KNOWN = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15  # the textbook example: kappa 0.4


# ---------- the numbers ----------

def test_kappa_of_a_known_example():
    assert ag.kappa_points(KNOWN) == 40 and ag.luck_points(KNOWN) == 50
    assert ag.compare(KNOWN) == {"n": 50, "agreement": 70, "kappa": 40, "luck": 50, "catch": 60, "false_alarm": 20, "reference_fails": 25}
    assert round(ag.cohen_kappa(KNOWN), 6) == 0.4


def test_a_judge_that_passes_everything_agrees_70_but_has_kappa_zero():
    lazy = [(True, True)] * 14 + [(False, True)] * 6
    stats = ag.compare(lazy)
    assert stats["agreement"] == 70 and stats["kappa"] == 0 and stats["luck"] == 70 and stats["catch"] == 0 and stats["false_alarm"] == 0
    assert ag.kappa_word(0) == "no better than luck"
    always_fail = [(True, False)] * 14 + [(False, False)] * 6
    assert ag.compare(always_fail)["kappa"] == 0 and ag.compare(always_fail)["agreement"] == 30


def test_kappa_cannot_be_told_when_nothing_varies_or_there_is_nothing():
    assert ag.cohen_kappa([]) is None and ag.kappa_points([]) is None and ag.luck(()) is None
    assert ag.cohen_kappa([(True, True)] * 3) is None and ag.kappa_points([(False, False)] * 2) is None
    assert ag.kappa_word(None) == "cannot be told" and ag.compare([])["agreement"] is None


def test_opposite_marks_are_worse_than_luck_and_equal_marks_give_100():
    assert ag.kappa_points([(True, False), (False, True)]) == -100
    assert ag.kappa_points([(True, True), (False, False), (True, True)]) == 100
    assert ag.kappa_word(-5) == "worse than luck" and ag.kappa_word(100) == "almost perfect"


def test_the_words_follow_the_bands():
    values = (1, 20, 21, 40, 41, 60, 61, 80, 81)
    assert [ag.kappa_word(value) for value in values] == ["slight", "slight", "fair", "fair", "moderate", "moderate", "substantial", "substantial", "almost perfect"]


def test_marks_other_than_booleans_are_read_as_pass_or_fail():
    assert ag.kappa_points([(1, 1), (0, 0), (1, 1), (0, 1)]) == ag.kappa_points([(True, True), (False, False), (True, True), (False, True)])


def test_the_kappa_lines_name_every_judge_and_say_what_beats_luck():
    good = [(True, True)] * 14 + [(False, False)] * 6
    lazy = [(True, True)] * 14 + [(False, True)] * 6
    lines = ag.kappa_lines([("claude", lazy), ("groq", good)])
    text = "\n".join(lines)
    claude = next(line for line in lines if line.strip().startswith("claude"))
    groq = next(line for line in lines if line.strip().startswith("groq"))
    assert claude.split()[:3] == ["claude", "kappa", "0"] and "no better than luck" in claude and "agreement 70 out of 100" in claude
    assert groq.split()[:3] == ["groq", "kappa", "100"] and "almost perfect" in groq
    assert "Best beyond luck: groq (kappa 100)" in text and f"Aim: kappa {ag.AIM_KAPPA}" in text and "%" not in text
    assert "No judge is better than luck" in "\n".join(ag.kappa_lines([("claude", lazy)]))
    assert ag.kappa_lines([]) == [] and ag.kappa_lines([("x", [])]) == []


def test_the_table_compares_each_checker_with_the_reference():
    lines = ag.table_lines("Title", [("one", KNOWN), ("two", [])], reference="the judge")
    mark_line = next(line for line in lines if line.startswith("one"))
    assert mark_line.split()[1:] == ["50", "70", "40", "60", "20"]
    two = next(line for line in lines if line.startswith("two"))
    assert two.split()[1:] == ["0", "-", "-", "-", "-"]
    assert lines[0] == "Title" and "the judge" in lines[-1] and "%" not in "\n".join(lines)


# ---------- the judge check prints kappa ----------

def make_cases(count=20):
    return [
        Case(id=f"financebench_id_{number:05d}", split="practice" if number <= 10 else "test", company="3M", doc="3M_2018_10K", doc_type="10K",
             question_type="metrics-generated", reasoning_type="Numerical reasoning", question=f"question {number}", answer=f"reference {number}",
             justification="", evidence=(Evidence(page=1, text="evidence"),))
        for number in range(1, count + 1)
    ]


@pytest.fixture
def judge_check(tmp_path, monkeypatch):
    """The saved 20 answers and 20 hand marks (the first 6 are fails) of a judge check, in an empty data folder."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    cases = make_cases()
    monkeypatch.setattr(cal, "load_cases", lambda: cases)
    ids = [case.id for case in cases]
    cal.folder().mkdir(parents=True)
    answers = {case_id: {"source": "practice", "k": 5, "answer": f"bot answer {number}", "citations": [], "found": True, "pieces": [], "cost_cents": 0.0}
               for number, case_id in enumerate(ids, start=1)}
    cal.answers_path().write_text(json.dumps({"seed": 1, "ids": ids, "answers": answers}), encoding="utf-8")
    with cal.marks_path().open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "mark", "note"])
        for number, case_id in enumerate(ids):
            writer.writerow([case_id, "fail" if number < 6 else "pass", ""])
    return ids


def lazy_ask(system, user, max_tokens=500):
    return llm.Reply(YES, 1000, 50, 0.01, 0.1, "claude-test", "end_turn", 1)


def careful_post(url, headers, body, service):
    """A judge that agrees with the hand marks: no for bot answers 1 to 6, yes for the others."""
    number = int(re.search(r"<bot_answer>\s*bot answer (\d+)", body["messages"][1]["content"]).group(1))
    return {"choices": [{"message": {"content": NO if number <= 6 else YES}}], "usage": {}}


def test_the_judge_check_prints_kappa_beside_agreement(judge_check, monkeypatch, capsys):
    monkeypatch.setattr(cal, "available_models", lambda: (["claude", "groq"], []))
    monkeypatch.setattr(config, "GROQ_API_KEY", "k")
    cal.calibrate(argparse.Namespace(judge="all"), ask_fn=lazy_ask, post_fn=careful_post)
    out = capsys.readouterr().out
    claude = next(line for line in out.splitlines() if line.startswith("claude"))
    groq = next(line for line in out.splitlines() if line.startswith("groq"))
    assert claude.split()[1:4] == ["70", "0", "0"] and groq.split()[1:4] == ["100", "100", "0"]  # the old table is unchanged
    assert "Agrees most with you: claude (70 out of 100)" in out or "Agrees most with you: groq (100 out of 100)" in out
    assert "Beyond luck (kappa" in out
    assert any(line.split()[:3] == ["claude", "kappa", "0"] for line in out.splitlines()) and any(line.split()[:3] == ["groq", "kappa", "100"] for line in out.splitlines())
    assert "Best beyond luck: groq (kappa 100)" in out and "WARNING" not in out and "%" not in out


def test_a_judge_that_says_yes_to_everything_is_shown_as_no_better_than_luck(judge_check, monkeypatch, capsys):
    cal.calibrate(argparse.Namespace(judge="claude"), ask_fn=lazy_ask)
    out = capsys.readouterr().out
    assert "Agrees most with you: claude (70 out of 100)" in out  # the old line stays
    assert "kappa    0 (no better than luck)" in out and "No judge is better than luck" in out


def test_noun_is_plural_except_for_one():
    assert ag.noun(1, "answer") == "answer" and ag.noun(0, "answer") == "answers" and ag.noun(3, "question") == "questions"


def test_the_table_widens_for_a_long_name_so_the_columns_stay_in_line():
    lines = ag.table_lines("Title", [("a very long name of a checker (supported)", KNOWN), ("short", KNOWN)])
    assert len(lines[1]) == len(lines[2]) == len(lines[3])
'''},
    {"path": 'tests/test_step_grade.py',
     "text": r'''"""Tests for turn 6: grading every step of the agent (python -m evals.step_grade) and the two new fields of the agent's step log.

No network, no key, no model: a fake Claude and a fake search stand in. Run from the project folder:
    python -m pytest -q tests\\test_step_grade.py
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import config  # noqa: E402
from bot import agent, llm  # noqa: E402
from evals import step_grade as sg  # noqa: E402
from retrieval.search import Hit  # noqa: E402

DOC = "3M_2018_10K"
GOLD = {(DOC, 60)}


@pytest.fixture(autouse=True)
def clean_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def event(step, tool, pages=(), ok=True, **more):
    base = {"stage": "agent", "step": step, "tool": tool, "args": {}, "ok": ok, "valid": True, "repeat": False, "refused": False,
            "pieces": len(pages), "error": "", "pages": [list(page) for page in pages], "result": ""}
    base.update(more)
    return base


def item(number, events, answer="Capex was 1,577 million dollars.", pieces=((DOC, 60),), cites=((DOC, 60),), evidence=((DOC, 60),), correct=True, cost=0.2, stop="answered"):
    return {
        "id": f"financebench_id_{number:05d}", "error": "", "evidence": [list(page) for page in evidence],
        "answer": {
            "answer": answer, "citations": [{"doc": doc, "page": page} for doc, page in cites],
            "pieces": [{"doc": doc, "page": page, "piece": 1, "text": "text"} for doc, page in pieces],
            "events": events + [{"stage": "agent_stop", "reason": stop, "steps": len(events)}], "cost_cents": cost,
        },
        "judge": None if correct is None else {"correct": {"passed": correct}},
    }


# ---------- one step ----------

def test_a_search_or_page_step_is_useful_when_it_returns_an_evidence_page():
    assert sg.grade_step(event(1, "search_filings", [(DOC, 59), (DOC, 60)]), GOLD, "")[0] == "useful"
    assert sg.grade_step(event(1, "read_page", [(DOC, 60)]), GOLD, "")[0] == "useful"
    assert sg.grade_step(event(1, "search_filings", [(DOC, 12)]), GOLD, "")[0] == "missed"
    assert sg.grade_step(event(1, "search_filings", [("Other_2018_10K", 60)]), GOLD, "")[0] == "missed"  # the same page number in another file is not evidence
    assert sg.grade_step(event(1, "search_filings", []), GOLD, "")[0] == "empty"


def test_a_step_that_broke_a_rule_or_failed_is_not_graded_for_use():
    assert sg.grade_step(event(2, "search_filings", [(DOC, 60)], repeat=True, ok=False), GOLD, "")[0] == "repeated"
    assert sg.grade_step(event(2, "search_filings", valid=False, ok=False), GOLD, "")[0] == "invalid"
    assert sg.grade_step(event(2, "read_page", ok=False, refused=True), GOLD, "")[0] == "refused"
    grade, note = sg.grade_step(event(2, "read_page", ok=False, error="no such page"), GOLD, "")
    assert grade == "failed" and "no such page" in note


def test_a_calculation_is_used_when_its_number_is_in_the_answer():
    assert sg.grade_step(event(1, "calculate", result="0.262833"), GOLD, "The ratio was 0.26.")[0] == "used"
    assert sg.grade_step(event(1, "calculate", result="1577"), GOLD, "Capex was 1.6 billion dollars.")[0] == "used"
    assert sg.grade_step(event(1, "calculate", result="42"), GOLD, "The ratio was 0.26.")[0] == "unused"
    assert sg.grade_step(event(1, "calculate", result=""), GOLD, "The ratio was 0.26.")[0] == "unused"
    assert sg.used_in_answer("not a number", "0.26") is False
    assert sg.grade_step(event(1, "list_documents"), GOLD, "")[0] == "info"


def test_a_step_of_an_old_run_has_no_pages_and_is_not_graded():
    old = {"stage": "agent", "step": 1, "tool": "search_filings", "args": {}, "ok": True, "valid": True, "repeat": False, "refused": False, "pieces": 3, "error": ""}
    assert sg.grade_step(old, GOLD, "")[0] == "not graded"
    assert sg.grade_step({**old, "tool": "calculate"}, GOLD, "")[0] == "not graded"


# ---------- one question and a whole run ----------

def three_questions():
    return [
        item(1, [event(1, "search_filings", [(DOC, 59), (DOC, 60)]), event(2, "calculate", result="0.2558"), event(3, "search_filings", [(DOC, 61)])], answer="The ratio was 0.26."),
        item(2, [event(1, "search_filings", [(DOC, 12)]), event(2, "search_filings", [(DOC, 12)], repeat=True, ok=False, error="repeat"), event(3, "read_page", ok=False, error="no such page")],
             pieces=((DOC, 12),), cites=(), correct=False),
        item(3, [], pieces=(), cites=(), correct=None, stop="answered"),
    ]


def test_a_question_is_graded_step_by_step_with_its_path_facts():
    one = sg.grade_item(three_questions()[0])
    assert [step["grade"] for step in one["steps"]] == ["useful", "used", "missed"]
    assert one["found"] and one["first"] == 1 and one["after"] == 1 and one["grounded"] is True and one["stop"] == "answered" and one["right"] is True
    two = sg.grade_item(three_questions()[1])
    assert [step["grade"] for step in two["steps"]] == ["missed", "repeated", "failed"]
    assert not two["found"] and two["first"] is None and two["grounded"] is None and two["right"] is False


def test_a_citation_to_a_page_no_step_returned_is_not_grounded():
    bad = item(4, [event(1, "search_filings", [(DOC, 60)])], cites=((DOC, 99),))
    assert sg.grade_item(bad)["grounded"] is False


def test_the_summary_counts_questions_steps_and_stops():
    graded = sg.grade_run({"cases": three_questions() + [{"id": "financebench_id_00009", "error": "boom", "answer": None}]})
    assert len(graded) == 3  # a question that ended in an error is left out
    total = sg.summarize(graded)
    assert total["questions"] == 3 and total["steps"] == 6 and total["found"] == 1 and total["found_at"][1] == 1 and total["no_tool"] == 1 and total["after"] == 1
    assert total["by_tool"]["search_filings"]["repeated"] == 1 and total["by_tool"]["calculate"]["used"] == 1
    assert total["cite_known"] == 1 and total["cite_grounded"] == 1


def test_the_report_says_it_in_plain_words():
    run = {"settings": {"mode": "agent"}, "cases": three_questions()}
    text = "\n".join(sg.report_lines("agent1_practice.json", run, sg.grade_run(run)))
    assert "3 questions, 6 steps" in text and "The evidence page was among the pages the agent was given: 1 of 3 questions." in text
    assert "First found by step 1: 1, step 2: 0" in text and "Answered without any tool: 1 of 3" in text
    assert "search_filings  4 steps: 1 useful, 2 missed, 1 repeated" in text and "calculate       1 step: 1 used" in text
    assert "Evidence never found: 00002, 00003." in text and "A step repeated an earlier call in: 00002." in text
    assert "%" not in text
    listing = "\n".join(sg.step_lines(sg.grade_run(run)))
    assert "step 1 search_filings: useful (3M_2018_10K p60 is an evidence page)" in listing


def test_a_run_made_before_turn_6_is_reported_as_not_graded():
    old_event = {"stage": "agent", "step": 1, "tool": "search_filings", "ok": True, "valid": True, "repeat": False, "refused": False, "pieces": 3, "error": ""}
    run = {"settings": {"mode": "agent"}, "cases": [item(1, [old_event])]}
    text = "\n".join(sg.report_lines("old.json", run, sg.grade_run(run)))
    assert "made before turn 6" in text and "1 not graded" in text


def test_a_plain_run_has_no_steps():
    run = {"settings": {"mode": "plain"}, "cases": [item(1, [])]}
    assert "No question has an agent step" in "\n".join(sg.report_lines("base.json", run, sg.grade_run(run)))
    assert "no answered question" in "\n".join(sg.report_lines("none.json", {"cases": []}, []))


def test_the_agent_run_is_put_next_to_a_plain_run_of_the_same_questions():
    agent_run = {"cases": three_questions()}
    plain_run = {"cases": [item(1, [], cost=0.06), item(2, [], pieces=((DOC, 12),), cites=(), correct=False, cost=0.06), item(7, [])]}
    lines = sg.against_lines(sg.grade_run(agent_run), sg.grade_run(plain_run), "agent.json", "plain.json")
    text = "\n".join(lines)
    assert "the same 2 questions" in text and "evidence page found: plain 1 of 2, agent 1 of 2" in text
    assert "answer right by the judge: plain 1 of 2, agent 1 of 2" in text and "plain 0.060 cents, agent 0.200 cents" in text
    assert "nothing to compare" in sg.against_lines(sg.grade_run(agent_run), [], "agent.json", "plain.json")[0]


# ---------- the command ----------

def write_run(name, mode, cases, age=0):
    folder = Path(config.RESULTS_DIR) / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({"tag": name, "settings": {"mode": mode}, "cases": cases}), encoding="utf-8")
    stamp = time.time() - age
    import os
    os.utime(path, (stamp, stamp))
    return path


def test_the_command_grades_the_newest_agent_run_and_costs_nothing(capsys):
    write_run("agent_old_practice.json", "agent", three_questions()[:1], age=500)
    write_run("agent_new_practice.json", "agent", three_questions(), age=100)
    write_run("plain_newest_practice.json", "plain", [item(1, [])], age=1)
    sg.main([])
    out = capsys.readouterr().out
    assert "CLAUDE COST: 0 cents" in out and "Step grading of agent_new_practice.json (mode agent): 3 questions" in out and "%" not in out


def test_the_command_with_a_list_and_a_plain_run(capsys):
    agent_path = write_run("agent1_practice.json", "agent", three_questions())
    plain_path = write_run("base_practice.json", "plain", [item(1, [], cost=0.06)])
    sg.main([str(agent_path), "--list", "--against", str(plain_path)])
    out = capsys.readouterr().out
    assert "00001: 3 steps, evidence found" in out and "Next to base_practice.json (the same 1 question):" in out


def test_without_an_agent_run_the_command_says_how_to_make_one():
    write_run("base_practice.json", "plain", [item(1, [])])
    with pytest.raises(SystemExit, match="--mode agent"):
        sg.main([])


# ---------- the agent's own step log (bot/agent.py) ----------

def test_the_step_log_records_the_pages_of_the_pieces_and_the_result_of_a_calculation():
    hits = [SimpleNamespace(doc=DOC, page=60), SimpleNamespace(doc=DOC, page=60), SimpleNamespace(doc=DOC, page=61)]
    log = agent.Step("search_filings", {"query": "q"}, "text", True, hits, []).log(1)
    assert log["pages"] == [[DOC, 60], [DOC, 61]] and log["pieces"] == 3 and log["result"] == ""
    calc = agent.Step("calculate", {"expression": "3 / 4"}, "3 / 4 = 0.75", True, [], []).log(2)
    assert calc["result"] == "0.75" and calc["pages"] == []
    assert agent.Step("calculate", {"expression": "3 / 0"}, "ERROR: division by zero", False, [], [], error="division by zero").log(3)["result"] == ""
    many = [SimpleNamespace(doc=DOC, page=number) for number in range(30)]
    assert len(agent.Step("search_filings", {}, "t", True, many, []).log(1)["pages"]) == agent.KEEP_PAGES


def test_an_agent_run_leaves_a_log_that_step_grade_can_read():
    hit = Hit(score=0.5, doc=DOC, company="3M", year=2018, period="FY", type="10K", page=60, piece=1, text="Capex was 1,577 million.", source="real", access="public")
    replies = iter([
        '{"tool": "search_filings", "args": {"query": "capex"}}',
        '{"tool": "calculate", "args": {"expression": "1577 / 6000"}}',
        '{"answer": "The ratio was 0.26.", "citations": [{"doc": "3M_2018_10K", "page": 60}], "found": true}',
    ])

    def ask(system, user, max_tokens=500):
        return llm.Reply(next(replies), 1000, 50, 0.01, 0.1, "claude-test", "end_turn", 1)

    result = agent.run_agent("What was the ratio?", role=None, ask_fn=ask, search_fn=lambda query, **options: [hit])
    record = result.to_dict(include_text=True)
    graded = sg.grade_item({"id": "financebench_id_00001", "error": "", "evidence": [[DOC, 60]], "answer": record, "judge": None})
    assert [step["grade"] for step in graded["steps"]] == ["useful", "used"]
    assert graded["found"] and graded["first"] == 1 and graded["grounded"] is True and graded["stop"] == "answered"
    assert agent.check_path(result) == []  # the path checks of turn 1 still pass
'''},
    {"path": 'tests/test_nli_check.py',
     "text": r'''"""Tests for turn 6: the NLI claim check (python -m evals.nli_check).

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
'''},
    {"path": 'tests/test_frameworks.py',
     "text": r'''"""Tests for turn 6: DeepEval and RAGAS on a free Groq model (python -m evals.frameworks) and the Groq helper under it (evals\\groq_chat.py).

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
'''},
]

NEXT = ['python -m evals.calibrate_judge shows the kappa lines. It needs your 20 hand marks. A judge check that you already ran costs nothing again, '
 'because the judge keeps its answers.',
 'python -m evals.step_grade needs an agent run made after this patch (older runs did not record the pages of each step). Make one only when you '
 'decide: python -m evals.run_eval --split practice --tag agent1 --mode agent --dry-run prints the cost first and makes no call.',
 'DeepEval and RAGAS, in a separate virtual environment: python -m venv ai_env_evals, then ai_env_evals\\Scripts\\activate, then pip install -r '
 'requirements.txt -r requirements-evals.txt. GROQ_API_KEY must be in .env (the key is free).',
 'python -m evals.frameworks prints the plan and calls nothing. python -m evals.frameworks --run --limit 5 marks 5 answers. The free Groq plan has a '
 'daily limit: when it says stop, run the same command later.',
 'python -m evals.nli_check prints the plan and downloads nothing. python -m evals.nli_check --run --limit 20 downloads the model once from Hugging '
 'Face and checks 20 answers on your computer.',
 'Not run by me: your Groq key, the real model download, and your own run files. I ran every new command and test on made up data, with a fake Groq '
 'and a fake NLI model, and the DeepEval and RAGAS code itself with a fake Groq under it.',
 'Look at the change with git diff. Commit and push only when you decide. This patch never pushes.']

PAID = None


# ---------------------------------------------------------------------------------------------
# The engine. It is the same in the patch files of turns 1 to 4; only the part above it differs. Turn 5 changes one thing: what --undo says about a file you changed after the patch.
# It reads only the files named above, writes only those files, backs them up first, installs nothing and never pushes.
# ---------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BACKUP = ROOT / ".patches_backup" / ("turn%d" % TURN)
MANIFEST = BACKUP / "manifest.json"
BLANK_KEYS = ("ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "SUPABASE_URL", "SUPABASE_KEY", "LANGSMITH_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "DATABASE_URL")
TEST_TIMEOUT = 1800  # seconds for one test run


def say(text=""):
    print(text, flush=True)


def sha_of(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return text.replace("\r\n", "\n")


def fit(text, eol):
    text = norm(text)
    return text.replace("\n", "\r\n") if eol == "crlf" else text


def project_eol():
    try:
        raw = (ROOT / "config.py").read_bytes()
    except OSError:
        return "lf"
    return "crlf" if raw.count(b"\r\n") * 2 > raw.count(b"\n") else "lf"


class FileState:
    def __init__(self, rel, text, eol, existed):
        self.rel, self.text, self.eol, self.existed = rel, text, eol, existed
        self.original = text

    @property
    def changed(self):
        return (not self.existed) or self.text != self.original


def read_state(rel):
    raw = (ROOT / rel).read_bytes()
    text = raw.decode("utf-8")
    crlf = raw.count(b"\r\n")
    lone_lf = raw.count(b"\n") - crlf
    lone_cr = raw.count(b"\r") - crlf
    if lone_cr or (crlf and lone_lf):
        return FileState(rel, text, "mixed", True)
    return FileState(rel, text, "crlf" if crlf else "lf", True)


def load_manifest():
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def check_syntax(rel, text):
    """An empty text when the new content is sound, otherwise the problem."""
    try:
        if rel.endswith(".py"):
            compile(norm(text), rel, "exec")
        elif rel.endswith(".json"):
            json.loads(text)
        elif rel.endswith((".yml", ".yaml")):
            try:
                import yaml
            except ImportError:
                return ""
            list(yaml.safe_load_all(text))
    except Exception as err:  # noqa: BLE001
        return "%s: the new content would not be valid (%s: %s)" % (rel, type(err).__name__, str(err)[:160])
    return ""


def build_plan():
    """Work out every change in memory first. Returns (files, report, problems). Nothing is written here."""
    files, report, problems, reported = {}, [], [], set()
    made_before = set(load_manifest().get("created", []))
    new_eol = project_eol()

    def complain(rel, text):
        if (rel, text) not in reported:
            reported.add((rel, text))
            problems.append(text)

    def get(rel):
        if rel in files:
            return files[rel]
        if not (ROOT / rel).is_file():
            files[rel] = None
            return None
        try:
            state = read_state(rel)
        except (OSError, UnicodeDecodeError) as err:
            complain(rel, "%s: I cannot read it as UTF-8 text (%s)." % (rel, type(err).__name__))
            files[rel] = None
            return None
        if state.eol == "mixed":
            complain(rel, "%s: its line endings are mixed (Windows and Unix). I will not guess." % rel)
            files[rel] = None
            return None
        files[rel] = state
        return state

    def missing(rel):
        if (ROOT / rel).exists():
            return  # already reported as unreadable
        complain(rel, "%s: the file is not there. Is this the filings_analyst folder?" % rel)

    for rel, text, message in REQUIRES:
        state = get(rel)
        if state is None or norm(text) not in norm(state.text):
            complain(rel, message)

    for op in EDITS:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        old, new = fit(op["old"], state.eol), fit(op["new"], state.eol)
        if new in state.text:
            report.append(("already", rel, op["id"]))
            continue
        want = op.get("count", 1)
        found = state.text.count(old)
        if found != want:
            complain(rel, "%s: the place for change '%s' was found %d time(s), I expected %d. The file is not the one I tested against." % (rel, op["id"], found, want))
            continue
        state.text = state.text.replace(old, new)
        report.append(("edit", rel, op["id"]))

    for op in APPENDS:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        if norm(op["marker"]) in norm(state.text):
            report.append(("already", rel, op["id"]))
            continue
        line_end = "\r\n" if state.eol == "crlf" else "\n"
        if state.text and not state.text.endswith("\n"):
            state.text += line_end
        state.text += fit(op["text"], state.eol)
        if not state.text.endswith("\n"):
            state.text += line_end
        report.append(("append", rel, op["id"]))

    for op in REPLACES:
        rel = op["path"]
        state = get(rel)
        if state is None:
            missing(rel)
            continue
        if norm(state.text) == norm(op["text"]):
            report.append(("already", rel, op["id"]))
        elif sha_of(norm(state.text).encode("utf-8")) == op["old_sha"]:
            state.text = fit(op["text"], state.eol)
            report.append(("replace", rel, op["id"]))
        else:
            complain(rel, "%s: this is not the version I tested against, so I will not replace it." % rel)

    for op in NEW_FILES:
        rel = op["path"]
        if (ROOT / rel).exists():
            state = get(rel)
            if state is not None and (norm(state.text) == norm(op["text"]) or rel in made_before):
                report.append(("already", rel, "new file"))
            elif state is not None:
                complain(rel, "%s: it exists already with other content, so I will not overwrite it." % rel)
            continue
        files[rel] = FileState(rel, fit(op["text"], new_eol), new_eol, False)
        report.append(("new", rel, "new file"))

    for rel, state in files.items():
        if state is not None and state.changed:
            bad = check_syntax(rel, state.text)
            if bad:
                complain(rel, bad)
    return files, report, problems


def write_files(files):
    """Back up what exists, write the manifest, then write the files (each through a temporary file). Returns the paths written."""
    BACKUP.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest.update({"turn": TURN, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    for key in ("modified", "created"):
        manifest.setdefault(key, [])
    manifest.setdefault("sha", {})
    todo = []
    for rel, state in files.items():
        if state is None or not state.changed:
            continue
        data = state.text.encode("utf-8")
        todo.append((rel, data))
        if state.existed:
            if rel not in manifest["modified"]:
                manifest["modified"].append(rel)
            saved = BACKUP / rel
            if not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(ROOT / rel), str(saved))
        elif rel not in manifest["created"]:
            manifest["created"].append(rel)
        manifest["sha"][rel] = sha_of(data)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        for rel, data in todo:
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".patch_tmp")
            temp.write_bytes(data)
            os.replace(str(temp), str(target))
    except Exception as err:  # noqa: BLE001
        say("A write failed (%s). I am putting your files back." % type(err).__name__)
        for note in restore(manifest, force=True):
            say("  " + note)
        raise
    return [rel for rel, _ in todo]


def restore(manifest, force=False, backup=None):
    """Put the backed-up files back and remove the files this patch made. Returns notes about what was left alone."""
    notes = []
    shas = manifest.get("sha", {})
    backup = backup or BACKUP
    for rel in manifest.get("modified", []):
        saved, target = backup / rel, ROOT / rel
        if not saved.exists():
            notes.append("%s: no backup found, left as it is." % rel)
            continue
        original = saved.read_bytes()
        if target.exists() and not force:
            now = target.read_bytes()
            if now != original and shas.get(rel) and sha_of(now) != shas[rel]:
                notes.append("%s: you changed it after the patch, so I left it. Its old version is in the backup folder named below." % rel)
                continue
        target.write_bytes(original)
    for rel in manifest.get("created", []):
        target = ROOT / rel
        if not target.exists():
            continue
        if not force and shas.get(rel) and sha_of(target.read_bytes()) != shas[rel]:
            notes.append("%s: you changed it after the patch, so I left it." % rel)
            continue
        target.unlink()
        parent = target.parent
        while parent != ROOT and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()  # a folder this patch made and nothing else uses
            parent = parent.parent
    return notes


def undo(force):
    manifest = load_manifest()
    if not manifest:
        say("Nothing to undo: there is no backup of turn %d (%s)." % (TURN, BACKUP))
        return 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    kept, count = BACKUP.with_name("turn%d_undone_%s" % (TURN, stamp)), 1
    while kept.exists():  # two undos in the same second must not share a folder
        count += 1
        kept = BACKUP.with_name("turn%d_undone_%s_%d" % (TURN, stamp, count))
    BACKUP.rename(kept)  # first the rename, so the notes can name the folder that now holds the old versions
    notes = restore(manifest, force=force, backup=kept)
    if notes:
        say("Turn %d is undone, except for %d file(s) that you changed after the patch:" % (TURN, len(notes)))
    else:
        say("Turn %d is undone: %d file(s) put back, %d file(s) removed." % (TURN, len(manifest.get("modified", [])), len(manifest.get("created", []))))
    for note in notes:
        say("  " + note)
    if notes:
        say("  The old versions of every file this patch changed are in %s. Copy a file from there to put it back. Next time, --undo --force puts everything back, also the files you changed." % kept)
    return 0


def parse_run(text, code, seconds):
    failed = set(re.findall(r"^(?:FAILED|ERROR) (\S+)", text, re.M))
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for line in reversed([line for line in text.strip().splitlines() if line.strip()]):
        found = re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", line)
        if found:
            for number, word in found:
                counts["error" if word.startswith("error") else word] = int(number)
            break
    return {"code": code, "seconds": seconds, "failed_ids": failed, "ok": code in (0, 1), **counts}


def run_tests(label):
    """One free test run: no keys, no network. Returns a dict, or None when pytest is missing."""
    if importlib.util.find_spec("pytest") is None:
        say("")
        say("pytest is not installed in this Python, so I skip the tests. To install it:  python -m pip install pytest")
        return None
    env = dict(os.environ)
    for name in BLANK_KEYS:
        env[name] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    say("")
    say("Tests %s (free: no keys, no network). This can take a few minutes ..." % label)
    command = [sys.executable, "-u", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "console_output_style=classic", "--tb=line", "-rfE", "--maxfail=300"]
    started = time.time()
    process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer = threading.Timer(TEST_TIMEOUT, process.kill)
    timer.start()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pieces = []
    try:
        while True:
            chunk = process.stdout.read(1)
            if not chunk:
                break
            shown = decoder.decode(chunk)
            pieces.append(shown)
            sys.stdout.write(shown)
            sys.stdout.flush()
    finally:
        timer.cancel()
    code = process.wait()
    say("")
    return parse_run("".join(pieces), code, time.time() - started)


def summary(run):
    return "%d passed, %d failed, %d errors, %d skipped (%.0f s)" % (run["passed"], run["failed"], run["error"], run["skipped"], run["seconds"])


def show_diff(files):
    for rel, state in files.items():
        if state is None or not state.changed:
            continue
        old = [] if not state.existed else norm(state.original).splitlines()
        for line in difflib.unified_diff(old, norm(state.text).splitlines(), "a/" + rel, "b/" + rel, lineterm="", n=2):
            say(line)


def run_paid():
    say("")
    say("PAID PROOF: " + PAID["what"])
    say("COLAB: no | MODEL: unchanged | CLAUDE COST: " + PAID["estimate"])
    command = [sys.executable, str(ROOT / PAID["script"])] + list(PAID.get("args", []))
    return subprocess.call(command, cwd=str(ROOT))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn %d: %s" % (TURN, TITLE))
    parser.add_argument("--check", action="store_true", help="say what would change and write nothing")
    parser.add_argument("--diff", action="store_true", help="with --check: show every changed line")
    parser.add_argument("--undo", action="store_true", help="put every file back as it was before this patch")
    parser.add_argument("--force", action="store_true", help="with --undo: also put back files you changed after the patch")
    parser.add_argument("--no-tests", action="store_true", help="do not run the tests before and after")
    if PAID:
        parser.add_argument("--spend", action="store_true", help="after the patch, run the paid proof (%s)" % PAID["estimate"])
    args = parser.parse_args(argv)
    spend = bool(PAID) and args.spend

    if not (ROOT / "config.py").is_file() or not (ROOT / "bot").is_dir():
        say("This file must sit in the patches folder inside filings_analyst, next to config.py and the bot folder. Not found in: %s" % ROOT)
        return 2
    say("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents" + ((" (the paid proof, only with --spend: %s)" % PAID["estimate"]) if PAID else ""))
    say("Turn %d: %s" % (TURN, TITLE))
    say("Project folder: %s" % ROOT)
    if args.undo:
        return undo(args.force)

    files, report, problems = build_plan()
    if problems:
        say("")
        say("I did NOT change anything, because these do not fit:")
        for problem in problems:
            say("  - " + problem)
        say("Send me this text and I will fix the patch.")
        return 2

    changed = [rel for rel, state in files.items() if state is not None and state.changed]
    kinds = {}
    for kind, _rel, _id in report:
        kinds[kind] = kinds.get(kind, 0) + 1
    say("")
    for line in INTRO:
        say("  " + line)
    say("")
    say("Plan: %d change(s) in existing files, %d new file(s), %d part(s) already in place." % (
        kinds.get("edit", 0) + kinds.get("append", 0) + kinds.get("replace", 0), kinds.get("new", 0), kinds.get("already", 0)))
    for rel in changed:
        say("  %s %s" % ("new   " if not files[rel].existed else "change", rel))
    if args.check:
        if args.diff:
            say("")
            show_diff(files)
        say("")
        say("Nothing was written (--check).")
        return 0

    if not changed:
        say("")
        say("Turn %d is already applied. Nothing to do." % TURN)
        if spend:
            return run_paid()
        if PAID:
            say("The paid proof was not run. To run it (%s):  python patches\\apply_turn%d.py --spend" % (PAID["estimate"], TURN))
        return 0

    before = None if args.no_tests else run_tests("BEFORE the patch")
    write_files(files)
    say("Wrote %d file(s). Old versions are saved in %s" % (len(changed), BACKUP))
    say("To go back:  python patches\\apply_turn%d.py --undo" % TURN)
    after = None if args.no_tests else run_tests("AFTER the patch")

    new_failures = []
    if after is not None:
        if before is not None:
            say("Before the patch: " + summary(before))
        say("After the patch:  " + summary(after))
        new_failures = sorted(after["failed_ids"] - (before["failed_ids"] if before else set()))
        if not after["ok"] and not after["failed_ids"]:
            new_failures = ["(pytest stopped early, exit code %s)" % after["code"]]
    say("")
    if after is None:
        say("RESULT: turn %d applied. The tests were not run." % TURN)
    elif new_failures:
        say("RESULT: turn %d applied, BUT these tests fail now and did not fail before:" % TURN)
        for name in new_failures[:30]:
            say("  - " + name)
        say("Your files are patched. To go back:  python patches\\apply_turn%d.py --undo   (or send me this text to repair it)" % TURN)
    else:
        say("RESULT: turn %d applied. No new test failures." % TURN)
    say("")
    say("What to do next:")
    for line in NEXT:
        say("  - " + line)
    if spend and not new_failures:
        run_paid()
    elif PAID and not spend:
        say("  - The paid proof was NOT run. To run it (%s):  python patches\\apply_turn%d.py --spend" % (PAID["estimate"], TURN))
    elif spend and new_failures:
        say("  - I did not start the paid proof because of the failing tests above.")
    return 1 if new_failures else 0


if __name__ == "__main__":
    sys.exit(main())
