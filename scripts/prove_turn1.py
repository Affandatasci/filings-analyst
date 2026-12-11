"""Turn 1 proof: ask a few real questions, then read back what the log and the trace now keep.

COSTS CLAUDE CENTS. It prints the price first and asks nothing without --spend.

    python scripts\\prove_turn1.py               says what it would ask and what it would cost, and stops
    python scripts\\prove_turn1.py --spend       asks the questions

It asks 5 questions that name no company (the case where the old search line was a sentence asking for the company), then 5 practice
questions in plain mode and 3 in agent mode. They are logged with the source "proof", so they never count against the money of the
public demo. Then it reads the newest records back and says whether the new columns are there. Traces go to LangSmith when the key is set.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot import lookup  # noqa: E402
from monitor import flow, store, tracing  # noqa: E402

TAG = "proof1"
SOURCE = "proof"
NO_COMPANY = (
    "What was the net income last year?",
    "How much did they spend on capital expenditures in 2019?",
    "What is the gross margin?",
    "Did revenue grow in fiscal 2020?",
    "What were the main risk factors?",
)
PRACTICE_PLAIN, PRACTICE_AGENT = 5, 3


def jobs(practice=None):
    """[(question, mode)] in the order they are asked. practice: the practice questions (default: read from data\\cases)."""
    if practice is None:
        from evals.cases import load_cases

        practice = [case.question for case in load_cases("practice")]
    plain = [(question, "plain") for question in NO_COMPANY] + [(question, "plain") for question in practice[:PRACTICE_PLAIN]]
    agent = [(question, "agent") for question in practice[PRACTICE_PLAIN:PRACTICE_PLAIN + PRACTICE_AGENT]]
    return plain + agent


def price(todo):
    return sum(flow.CENTS[mode] for _question, mode in todo)


def main(argv=None, ask_fn=None, client=None, practice=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn 1 proof: real questions, then read the log back (costs Claude cents).")
    parser.add_argument("--spend", action="store_true", help="really ask the questions (without it the script only says what it would do)")
    args = parser.parse_args(argv)
    try:
        todo = jobs(practice)
    except Exception as err:  # noqa: BLE001 - the practice questions are not on this computer
        todo = jobs([])
        print(f"The practice questions could not be read ({type(err).__name__}), so only the {len(todo)} questions without a company are used.")
    plain = sum(1 for _question, mode in todo if mode == "plain")
    print(f"COLAB: no | MODEL: unchanged | CLAUDE COST: about {price(todo):.2f} cents ({plain} plain and {len(todo) - plain} agent questions)")
    print(f"Log: {store.store_name(client)}")
    if not args.spend:
        for number, (question, mode) in enumerate(todo, 1):
            print(f"  {number}. [{mode}] {question}")
        print("\nNothing was asked. Add --spend to ask them.")
        return 0

    seen, spent = [], 0.0
    for number, (question, mode) in enumerate(todo, 1):
        outcome = flow.ask(question, "guest", mode, session="proof", ask_fn=ask_fn, client=client, tag=TAG, source=SOURCE)
        if outcome.result is None:
            print(f"{number}. STOPPED by a limit: {outcome.limit.text}")
            break
        result = outcome.result
        facts = store.search_facts(result)
        spent += result.cost_cents
        seen += facts["queries"]
        print(f"{number}. [{mode}] {question[:80]}")
        print(f"     searched: {' | '.join(facts['queries']) or '(no search line recorded)'}   ({result.cost_cents:.4f} cents)")
        if facts["search_problem"]:
            print(f"     note: {facts['search_problem']}")
    tracing.flush()

    print("")
    print(f"Spent: {spent:.4f} cents.")
    spoken = [line for line in seen if lookup.asks_back(line)]
    print("Search lines that read like a question or an apology: " + (f"{len(spoken)}. Look at them above." if spoken else "none. The fix holds on these questions."))
    records = store.requests_between(source=SOURCE, limit=max(len(todo), 1), client=client)
    with_columns = [item for item in records if "queries" in item]
    if not records:
        print("The log could not be read back, or nothing was saved. Run:  python -m monitor.store --check")
    elif not with_columns:
        print("The log saved the older columns only. Run the part of db\\schema.sql under Turn 1 in the Supabase SQL Editor once, then run this again.")
    else:
        newest = with_columns[0]
        print(f"The log keeps the new columns: {len(with_columns)} of {len(records)} newest records have them.")
        print(f"  newest record: model {newest.get('model') or '-'}, {newest.get('calls')} Claude call(s), {newest.get('pieces')} pieces, "
              f"{newest.get('whole_pages')} whole pages, search lines {newest.get('queries')}")
    print(f"Traces: sent to LangSmith when LANGSMITH_API_KEY is set (project {tracing.PROJECT}, tag run:{TAG}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
