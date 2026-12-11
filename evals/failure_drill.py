"""Turn 7: the failure drill. It breaks things on purpose, with made up failures, and checks that the project recovers. Free.

    python -m evals.failure_drill

No Claude call, no key, no Qdrant, no internet. Everything it writes goes into a temporary folder that is deleted at the end,
and the results folder and the log of your project are not touched. It checks three things:

    WHAT A VISITOR READS   seven kinds of failure go through monitor.flow.ask. The visitor gets one plain sentence, never a key, a host
                           or a raw error, and the failure is still written to the log.
    THE SEARCH TRIES AGAIN a lost connection to Qdrant is tried again (3 tries). A missing index or a refused key is not, and the spend
                           fuse is never tried again.
    A CUT PAID RUN         a run_eval run is cut by Ctrl+C or by the spend fuse after 3 of 5 questions. The finished questions are kept in
                           a progress file, and the same command with --resume asks only the missing questions.

The drill only shows that the recovery code works on made up failures. It cannot make your real Qdrant or your real Claude fail.
It exits with 1 when something was not handled.
"""
import contextlib
import io
import json
import logging
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from bot import llm, recover  # noqa: E402
from bot.answer import Answer  # noqa: E402
from evals import run_eval  # noqa: E402
from evals.cases import Case, Evidence  # noqa: E402
from monitor import flow, store  # noqa: E402
from retrieval.search import Hit  # noqa: E402

DOC = "3M_2018_10K"
QUESTION = "What was 3M's capital expenditure in FY2018?"
LEAKS = ("401", "ANTHROPIC_API_KEY", "sk-ant", "db.example", "Qdrant search failed", "pgvector", "Spend fuse", "Traceback")

# what goes wrong, what a visitor should read (the kind), and the error as the project really raises it
VISITOR = (
    ("Claude gives up after 4 tries", "claude_busy", lambda: RuntimeError("Claude did not answer after 4 tries (APIConnectionError, status None). Try again in a few minutes.")),
    ("Claude refuses the key", "claude_setup", lambda: RuntimeError("Claude refused the key (401). Check ANTHROPIC_API_KEY in .env.")),
    ("The spend fuse stops Claude", "budget", lambda: llm.BudgetStop("Spend fuse: 90.10 cents are used and the limit is 90. No Claude call was made.")),
    ("Qdrant does not answer", "search", lambda: RuntimeError("Qdrant search failed.\n  query_points: ResponseHandlingException: timed out")),
    ("The Postgres vector search fails", "search", lambda: RuntimeError("The pgvector search failed: the database did not answer. Set SEARCH_BACKEND=qdrant to go back to Qdrant.")),
    ("An error nobody planned for", "other", lambda: ValueError("boom")),
    ("An error that holds a key and a host", "other", lambda: RuntimeError("login failed for sk-ant-api03-SECRET at db.example.internal")),
)


class Drill:
    """One result: which group, what was broken, did the project recover, and one short line on what happened."""

    def __init__(self, group, label, ok, detail):
        self.group, self.label, self.ok, self.detail = group, label, ok, detail


# ---------- a safe place to break things ----------

@contextlib.contextmanager
def sandbox(cases=None):
    """A temporary results folder, data folder and log. What the drill changes is put back, also when it fails."""
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        root = Path(folder)
        stack.enter_context(mock.patch.object(config, "RESULTS_DIR", root / "results"))
        stack.enter_context(mock.patch.object(config, "DATA_DIR", root / "data"))
        stack.enter_context(mock.patch.object(config, "LANGSMITH_API_KEY", None, create=True))  # no trace of a made up question is sent anywhere
        if cases is not None:
            stack.enter_context(mock.patch.object(run_eval, "load_cases", lambda split: list(cases)))
        store.set_client(store.FileClient(root / "monitor_logs"))
        store.reset_tally()
        try:
            yield root
        finally:
            store.set_client(None)


def make_cases(count=5):
    return [
        Case(
            id=f"financebench_id_{90000 + number:05d}", split="test", company="3M", doc=DOC, doc_type="10K", question_type="metrics-generated",
            reasoning_type="Numerical reasoning", question=f"What was the capex in made up case {number}?", answer="$1,577 million", justification="",
            evidence=(Evidence(page=60, text="evidence text"),),
        )
        for number in range(1, count + 1)
    ]


def fake_answer(question):
    hit = Hit(score=0.5, doc=DOC, company="3M", year=2018, period="FY", type="10K", page=60, piece=1, text="Capex was 1,577 million.", source="real", access="public")
    return Answer(
        question=question, answer="Capex was 1,577 million dollars.", citations=[{"doc": DOC, "page": 60}], found=True, hits=[hit],
        tokens_in=2000, tokens_out=100, cost_cents=0.03, seconds=0.1, search_seconds=0.05, calls=1, format_ok=True, prompt="bot_v1", model="drill",
    )


def counting(stop_at=None, error=None):
    """A made up bot. It counts its calls and, at call number stop_at, raises error (a KeyboardInterrupt or a BudgetStop)."""
    state = {"calls": 0}

    def answer_fn(question):
        state["calls"] += 1
        if stop_at is not None and state["calls"] == stop_at:
            raise error
        return fake_answer(question)

    answer_fn.state = state
    return answer_fn


def run_main(argv, answer_fn):
    """run_eval.main on made up cases. Returns (exit code or None, the lines it printed, the exit message if there was one)."""
    buffer, code, message = io.StringIO(), None, ""
    with contextlib.redirect_stdout(buffer):
        try:
            run_eval.main(argv, answer_fn=answer_fn)
        except SystemExit as err:
            code = err.code if isinstance(err.code, int) else 1
            message = err.code if isinstance(err.code, str) else ""
    return code, buffer.getvalue(), message


def saved_run(root, name="drill_test.json"):
    path = root / "results" / "runs" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def progress_count(root, name="drill_test.progress.jsonl"):
    path = root / "results" / "runs" / name
    return len(path.read_text(encoding="utf-8").splitlines()) - 1 if path.exists() else None  # the first line is the header


# ---------- the three groups ----------

def visitor_drills():
    results = []
    with sandbox():
        client = store.FileClient(Path(config.DATA_DIR) / "drill_logs")
        for label, kind, make_error in VISITOR:
            error = make_error()

            def broken(question, role="guest", mode="plain", _error=error):
                raise _error

            outcome = flow.ask(QUESTION, ask_fn=broken, client=client, tag="drill")
            result = outcome.result
            wanted = recover.SAYS[kind]
            if result is None:
                results.append(Drill("WHAT A VISITOR READS", label, False, "no answer came back at all"))
                continue
            leaked = [piece for piece in LEAKS if piece in result.answer]
            problems = []
            if result.answer != wanted:
                problems.append("wrong sentence")
            if leaked:
                problems.append("leaks " + leaked[0])
            if not result.blocked.startswith("error:"):
                problems.append("not marked as an error")
            if outcome.request_id is None:
                problems.append("not written to the log")
            detail = ("sentence of kind " + kind + ", logged") if not problems else "; ".join(problems)
            results.append(Drill("WHAT A VISITOR READS", label, not problems, detail))
    return results


def search_drills():
    results, group = [], "THE SEARCH TRIES AGAIN"
    transient = RuntimeError("Qdrant search failed.\n  query_points: ResponseHandlingException: timed out")
    cases = (
        ("Qdrant drops twice, then answers", [transient, transient], True, 3),
        ("Qdrant stays down", [transient] * 5, False, 3),
        ("The index is missing (404), no second try", [RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 404 Not Found")], False, 1),
        ("The key is refused (403), no second try", [RuntimeError("Qdrant search failed.\n  query_points: UnexpectedResponse: 403 Forbidden")], False, 1),
        ("The spend fuse is never tried again", [llm.BudgetStop("Spend fuse: limit reached")], False, 1),
    )
    for label, failures, recovers, calls_wanted in cases:
        queue, waits = list(failures), []

        def search(query):
            if queue:
                raise queue.pop(0)
            return ["a piece"]

        counted = {"calls": 0}

        def counted_search(query):
            counted["calls"] += 1
            return search(query)

        wrapped = recover.retrying(counted_search, sleep=waits.append)
        try:
            wrapped("capex")
            answered = True
        except Exception:  # noqa: BLE001 - the drill only wants to know that it was raised
            answered = False
        ok = answered == recovers and counted["calls"] == calls_wanted
        detail = f"{counted['calls']} {'try' if counted['calls'] == 1 else 'tries'}, " + ("answered" if answered else "the failure was raised") + (f", waited {sum(waits):g} s" if waits else "")
        results.append(Drill(group, label, ok, detail))
    return results


def cut_run_drills():
    group, results = "A CUT PAID RUN", []
    base = ["--split", "test", "--tag", "drill", "--no-judge"]

    # a: Ctrl+C after 3 of 5 questions, a --resume with other settings, then a --resume that finishes the run
    with sandbox(make_cases()) as root:
        code, _, _ = run_main(base, counting(stop_at=4, error=KeyboardInterrupt()))
        cut = saved_run(root)
        saved = len(cut["cases"]) if cut else 0
        results.append(Drill(group, "Ctrl+C after 3 of 5 questions", code == 1 and saved == 3 and progress_count(root) == 3,
                             f"exit {code}, {saved} questions saved, {progress_count(root)} in the progress file"))
        refused = counting()
        code, _, message = run_main(base + ["--k", "3", "--resume"], refused)
        ok = code == 1 and refused.state["calls"] == 0 and "other settings" in message and progress_count(root) == 3
        results.append(Drill(group, "--resume with other settings is refused", ok,
                             f"{refused.state['calls']} questions asked, " + ("refused, the progress file is untouched" if ok else "NOT refused")))
        second = counting()
        code, _, _ = run_main(base + ["--resume"], second)
        done = saved_run(root)
        order = [item["id"] for item in done["cases"]] if done else []
        ok = code is None and second.state["calls"] == 2 and len(order) == 5 and order == sorted(order) and progress_count(root) is None
        results.append(Drill(group, "--resume asks only the 2 missing questions", ok,
                             f"{second.state['calls']} questions asked, {len(order)} in the run, progress file {'gone' if progress_count(root) is None else 'still there'}"))

    # b: the spend fuse in the middle, then --resume
    with sandbox(make_cases()) as root:
        code, _, _ = run_main(base, counting(stop_at=3, error=llm.BudgetStop("Spend fuse: made up")))
        cut = saved_run(root)
        saved = len(cut["cases"]) if cut else 0
        results.append(Drill(group, "The spend fuse stops the run after 2 questions", code == 1 and saved == 2 and progress_count(root) == 2,
                             f"exit {code}, {saved} questions saved, {progress_count(root)} in the progress file"))
        second = counting()
        code, _, _ = run_main(base + ["--resume"], second)
        done = saved_run(root)
        total = len(done["cases"]) if done else 0
        results.append(Drill(group, "--resume finishes it", code is None and second.state["calls"] == 3 and total == 5,
                             f"{second.state['calls']} questions asked, {total} in the run"))

    # c: the same command again without --resume must not throw the saved work away
    with sandbox(make_cases()) as root:
        run_main(base, counting(stop_at=3, error=KeyboardInterrupt()))
        fresh = counting()
        code, _, message = run_main(base, fresh)
        ok = code == 1 and fresh.state["calls"] == 0 and "--resume" in message and progress_count(root) == 2
        results.append(Drill(group, "The same command without --resume does not overwrite", ok,
                             f"{fresh.state['calls']} questions asked, " + ("it told me to use --resume" if "--resume" in message else "no warning")))
    return results


def lines_for(results):
    lines, group = [], None
    for number, item in enumerate(results, start=1):
        if item.group != group:
            group = item.group
            lines.append("\n" + group)
        lines.append(f"{number:3d} {'ok' if item.ok else 'NO'}  {item.label:52} {item.detail}")
    missed = [item for item in results if not item.ok]
    lines.append("")
    lines.append(f"All {len(results)} drills were handled." if not missed else f"{len(missed)} of {len(results)} drills were NOT handled: " + "; ".join(item.label for item in missed))
    return lines


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents (made up failures, nothing leaves this computer, nothing of your project is written)")
    before = logging.root.manager.disable
    logging.disable(logging.WARNING)  # the warnings of the made up failures would only clutter this printout
    try:
        results = visitor_drills() + search_drills() + cut_run_drills()
    finally:
        logging.disable(before)
    print("\n".join(lines_for(results)))
    print("\nThis shows that the recovery code works on made up failures. It does not make your real Qdrant or your real Claude fail.")
    return 0 if all(item.ok for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
