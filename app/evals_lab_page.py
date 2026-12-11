"""Turn 7: the Evals lab page. What the newer checks found, in one place.

    streamlit run app\\streamlit_app.py          as one more page of the app (the page list at the left)
    streamlit run app\\evals_lab_page.py         alone

It reads saved files from results\\ only (the numbers files that the commands write) and makes no Claude call. Where a file is missing it
says which command makes it. Nothing on this page shows a question, an answer or a piece of a filing.
"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402


def read_json(path):
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def newest(folder, pattern):
    """The newest file of a folder that fits the pattern, or None."""
    folder = Path(folder)
    files = sorted(folder.glob(pattern), key=lambda path: path.stat().st_mtime) if folder.exists() else []
    return files[-1] if files else None


def group_table(groups):
    """The groups of an nDCG file as a list of dicts for a table."""
    return [
        {"Group": label, "Questions": item.get("questions"), "nDCG (out of 100)": item.get("ndcg"), "Note": "few questions, rough" if item.get("rough") else ""}
        for label, item in (groups or {}).items()
    ]


def ndcg_section(results):
    st.header("Where the evidence page sits (nDCG)")
    data = read_json(newest(results, "ndcg_*.json"))
    if not data or not data.get("questions"):
        st.info("No nDCG file yet. It reads your newest run and costs nothing:  python -m evals.ndcg")
        return
    columns = st.columns(4)
    columns[0].metric("nDCG, out of 100", data.get("ndcg"))
    columns[1].metric("Evidence page at place 1", f"{data.get('place_1')} of {data.get('questions')}")
    columns[2].metric("In the first 3", f"{data.get('top_3')} of {data.get('questions')}")
    columns[3].metric("Not in the list", f"{data.get('missing')} of {data.get('questions')}")
    st.caption(f"Run {data.get('run')}. 100 means every evidence page is at the very top of the list of pieces the bot was given. "
               "The page found score of the scores page only says that the page is somewhere in the list.")
    if data.get("k"):
        st.caption(f"Only the first {data.get('k')} pieces of each list counted.")
    if data.get("mode") == "agent":
        st.caption("This is an agent run: the pieces are in the order the tools first returned them, so read the score as a rough guide.")
    field = st.selectbox("Cut by", list((data.get("groups") or {}).keys()), format_func=lambda name: {"reasoning_type": "reasoning type", "doc_type": "document type"}.get(name, name)) if data.get("groups") else None
    if field:
        st.dataframe(group_table(data["groups"][field]), hide_index=True)


def closed_book_section(results):
    st.header("Closed book against open book")
    data = read_json(newest(results, "closed_book_*.json"))
    if not data:
        st.info("No closed-book result yet. It asks the questions with no filing text at all (about 1.4 cents for 75 questions):  python -m evals.closed_book --run --spend")
        return
    other = data.get("open") or {}
    columns = st.columns(3)
    columns[0].metric("Closed book, out of 100", data.get("points"))
    columns[1].metric("Open book, out of 100", other.get("open_points", "no run to compare"))
    columns[2].metric("Said I do not know", f"{data.get('abstained')} of {data.get('questions')}")
    if other:
        st.write(f"On the {other.get('shared')} questions both have: right in both {other.get('both')}, only the open book right {other.get('only_open')}, "
                 f"only the closed book right {other.get('only_closed')}, wrong in both {other.get('neither')}. Open book run: {other.get('run')}.")
    st.caption("Closed book means the same questions with no filing text. If its score is close to the open book score, the model knows many of the answers by heart "
               "and the test does not show that the bot reads the filings. FinanceBench is public, so some memory is possible.")


def probes_section(results):
    st.header("Probes")
    data = read_json(newest(results, "probes_*.json"))
    if not data:
        st.info("No probe result yet. About 9 small questions, under 1 cent:  python -m evals.probes --run")
        return
    columns = st.columns(2)
    columns[0].metric("Probes as expected", f"{data.get('ok')} of {data.get('of')}")
    columns[1].metric("Cost (cents)", f"{float(data.get('cost_cents') or 0):.3f}")
    names = {"not_held": "Not held (the bot must not invent an answer)", "same_fact": "Same fact twice (two wordings, one figure)"}
    st.dataframe([{"Group": names.get(name, name), "As expected": f"{item.get('ok')} of {item.get('of')}"} for name, item in (data.get("groups") or {}).items()], hide_index=True)
    if data.get("failed"):
        st.warning("Not as expected: " + ", ".join(data["failed"]) + ". A probe that is not as expected is a lead, not a verdict: read the answers in results\\probes\\ on your computer.")


def agent_attacks_section(results):
    st.header("Attacks on the tools of the agent")
    path = newest(results, "agent_attack_table_*.txt")
    if path is None:
        st.info("No agent attack table yet. 14 attacks on the four tools, about 1.3 cents:  python -m evals.agent_attacks --run --spend")
        return
    st.code(path.read_text(encoding="utf-8"), language=None)
    st.caption(f"File: {path.name}. The attack messages are mine. They find holes; they do not prove safety.")


def drill_section():
    st.header("Failure drill")
    st.write("The drill breaks things on purpose (a busy Claude, a lost Qdrant connection, a run cut by Ctrl+C or by the spend fuse) and checks that the project recovers. "
             "It costs nothing and runs on your computer:")
    st.code("python -m evals.failure_drill", language="powershell")


def page():
    results = Path(config.RESULTS_DIR)
    st.title("Evals lab")
    st.caption("The newer checks of the project, from saved files only. This page makes no Claude call and needs no key. Each box says which command makes its numbers.")
    ndcg_section(results)
    closed_book_section(results)
    probes_section(results)
    agent_attacks_section(results)
    drill_section()


if __name__ == "__main__":  # a Streamlit page runs as __main__; an import (the tests) does not start the page
    page()
