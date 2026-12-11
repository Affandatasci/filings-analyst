"""Turn 7: nDCG, how HIGH in the list the evidence pages sit. Free: no Claude call, no key, no model.

    python -m evals.ndcg                       the newest run in results\\runs
    python -m evals.ndcg --run base_test       a run by its file name (with or without .json)
    python -m evals.ndcg --k 3                 only the first 3 pieces of each list count

The "page found" mark of a run only says that an evidence page is somewhere in the list the bot was given. nDCG also says where.
An evidence page at place 1 scores 100 out of 100, at place 2 about 63, at place 5 about 39, and a page that is not in the list scores 0.
With two evidence pages the score is the gain of both, set against the best order the list could have had.
A page is counted once, even when two of its pieces are in the list.

It reads the saved run (the pieces and the evidence pages are in the file) and writes results\\ndcg_<run>.json (ndcg_<run>_k3.json with --k 3),
which holds numbers and short question ids only. The Evals lab page of the app shows it.
In an agent run the pieces are listed in the order the tools first returned them, so the score is only a rough guide there.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import config
from evals import report


def discount(place):
    """How much a hit at this place (1 is the top) is worth: 1 at place 1, then smaller and smaller."""
    return 1.0 / math.log2(place + 1)


def ndcg_at_k(ranked, wanted, k=None):
    """The nDCG of one search, from 0 to 1. None when no evidence page is wanted.

    ranked  the (doc, page) of each piece, best first
    wanted  the evidence pages, as (doc, page) pairs
    k       only the first k pieces count (default: all of them)
    """
    wanted = set(wanted)
    if not wanted:
        return None
    shown = list(ranked)[:k] if k else list(ranked)
    cutoff = k or len(shown)
    seen, gain = set(), 0.0
    for place, pair in enumerate(shown, start=1):
        if pair in wanted and pair not in seen:
            seen.add(pair)
            gain += discount(place)
    best = sum(discount(place) for place in range(1, min(len(wanted), cutoff) + 1))
    return gain / best if best else 0.0


def first_place(ranked, wanted, k=None):
    """The place (1 is the top) of the first evidence page in the list, or None when there is none."""
    wanted = set(wanted)
    shown = list(ranked)[:k] if k else list(ranked)
    return next((place for place, pair in enumerate(shown, start=1) if pair in wanted), None)


def score_run(run, k=None):
    """One result for every answered question of a saved run: {id, ndcg, place, pieces, reasoning_type, doc_type}."""
    results = []
    for item in run.get("cases", []):
        answer = item.get("answer")
        if not answer:
            continue  # the question has no answer (an error), so there is no list to score
        ranked = [(piece["doc"], piece["page"]) for piece in answer.get("pieces", [])]
        wanted = [tuple(pair) for pair in item.get("evidence", [])]
        value = ndcg_at_k(ranked, wanted, k)
        if value is None:
            continue
        results.append({
            "id": item.get("id", ""), "ndcg": value, "place": first_place(ranked, wanted, k), "pieces": len(ranked),
            "reasoning_type": item.get("reasoning_type", ""), "doc_type": item.get("doc_type", ""),
        })
    return results


def points(values):
    """The mean of a list of 0 to 1 numbers, out of 100 (one decimal)."""
    return round(100 * sum(values) / len(values), 1) if values else 0.0


def noun(number, word):
    """The word in the right number: 1 question, 3 questions."""
    return word if number == 1 else word + "s"


def short(case_id):
    return str(case_id).removeprefix("financebench_id_")


def summarize(results, run, k=None, name=""):
    """The numbers of one run: the mean, the counts by place, the groups and the lowest questions. Plain data, ready for a file."""
    count = len(results)
    summary = {
        "run": name or run.get("tag", ""), "split": run.get("split", ""), "mode": (run.get("settings") or {}).get("mode", "plain"),
        "k": k, "questions": count, "unanswered": len(run.get("cases", [])) - count,
        "ndcg": points([item["ndcg"] for item in results]),
        "place_1": sum(item["place"] == 1 for item in results),
        "top_3": sum(item["place"] is not None and item["place"] <= 3 for item in results),
        "missing": sum(item["place"] is None for item in results),
        "groups": {},
    }
    for field in ("reasoning_type", "doc_type"):
        groups = {}
        for item in results:
            groups.setdefault(item[field] or "unknown", []).append(item["ndcg"])
        summary["groups"][field] = {
            label: {"questions": len(values), "ndcg": points(values), "rough": len(values) < report.MIN_SLICE}
            for label, values in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
        }
    lowest = sorted(results, key=lambda item: (item["ndcg"], item["id"]))[:5]
    summary["lowest"] = [{"id": short(item["id"]), "ndcg": round(100 * item["ndcg"], 1), "place": item["place"]} for item in lowest]
    return summary


def lines_for(summary):
    """The report as plain lines."""
    count = summary["questions"]
    cut = f", only the first {summary['k']} pieces count" if summary["k"] else ""
    lines = [f"nDCG of run {summary['run']} ({count} answered {noun(count, 'question')}{cut})"]
    if not count:
        return lines + ["No question of this run has a list of pieces and an evidence page, so there is nothing to score."]
    if summary["unanswered"]:
        number = summary["unanswered"]
        lines.append(f"{number} {noun(number, 'question')} {'has' if number == 1 else 'have'} no answer (an error) and {'is' if number == 1 else 'are'} left out.")
    lines.append(f"nDCG: {summary['ndcg']} out of 100 (100 means every evidence page is at the very top of the list).")
    lines.append(
        f"The first evidence page is at place 1 for {summary['place_1']} of {count} questions, in the first 3 for {summary['top_3']} of {count}, "
        f"and not in the list for {summary['missing']} of {count}."
    )
    if summary["mode"] == "agent":
        lines.append("This is an agent run: the pieces are in the order the tools first returned them, so read the score as a rough guide.")
    for field, title in (("reasoning_type", "By reasoning type"), ("doc_type", "By document type")):
        groups = summary["groups"].get(field) or {}
        if len(groups) > 1:
            lines.append(title + ": " + "; ".join(f"{label} {item['ndcg']} ({item['questions']}{', rough' if item['rough'] else ''})" for label, item in groups.items()))
    if summary["lowest"]:
        lines.append("Lowest: " + ", ".join(f"{item['id']} ({item['ndcg']}, " + (f"place {item['place']}" if item["place"] else "not in the list") + ")" for item in summary["lowest"]))
    lines.append("Read it next to the page found score of the report: that one only asks whether the page is in the list at all.")
    return lines


def find_run(name):
    """The path of a run file: the newest one, or the one named (a file name in results\\runs, with or without .json, or a full path)."""
    if not name:
        return report.newest_run()
    path = Path(name)
    if not path.exists():
        path = report.runs_dir() / (name if name.endswith(".json") else name + ".json")
    if not path.exists():
        raise SystemExit(f"There is no run file {name!r} in {report.runs_dir()}. The runs there: " + (", ".join(sorted(item.stem for item in report.runs_dir().glob("*.json"))[:8]) or "none yet"))
    return path


def save_summary(summary, run_path):
    """results\\ndcg_<run>.json, or ndcg_<run>_k3.json when only the first 3 pieces counted, so a cut-off score never replaces the full one."""
    folder = Path(config.RESULTS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    cut = f"_k{summary['k']}" if summary.get("k") else ""
    path = folder / f"ndcg_{Path(run_path).stem}{cut}.json"
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="nDCG of the saved runs: how high the evidence pages sit in the list of pieces (turn 7, free).")
    parser.add_argument("--run", help="a run file name in results\\runs (default: the newest run)")
    parser.add_argument("--k", type=int, metavar="N", help="only the first N pieces of each list count")
    parser.add_argument("--no-save", action="store_true", help="print only, do not write results\\ndcg_<run>.json")
    args = parser.parse_args(argv)
    if args.k is not None and args.k < 1:
        sys.exit("--k must be 1 or more.")
    path = find_run(args.run)
    run = report.load_run(path)
    summary = summarize(score_run(run, args.k), run, args.k, name=path.stem)
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (it only reads a saved run)\n")
    print("\n".join(lines_for(summary)))
    if not args.no_save and summary["questions"]:
        print(f"\nSaved: {save_summary(summary, path)}")
    return summary


if __name__ == "__main__":
    main()
