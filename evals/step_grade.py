"""Turn 6: grade every step of the agent, not only its last answer.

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
