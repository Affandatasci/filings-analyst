"""Turn 2: the list of the 11 SQL views, and a reader for their SQL. No database and no extra library needed.

The SQL lives in one place, the Turn 2 block of db\\schema.sql, so the page, the report and the tests cannot drift away from
what Supabase runs. Each view is written in schema.sql like this:

    -- v_name: one line that says what the view tells you
    -- (more comment lines are fine)
    create or replace view v_name as
    select ...
    ;
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "db" / "schema.sql"

LIVE_VIEWS = (
    ("v_daily_requests", "Requests per day"),
    ("v_cost_per_task", "Cost per answered question"),
    ("v_latency_p95", "Slowest 1 in 20 (P95)"),
    ("v_weekly_drift", "Weekly drift of the live answers"),
    ("v_block_reasons", "Why messages were blocked"),
    ("v_search_health", "What the search did"),
    ("v_role_usage", "Use by role"),
    ("v_failure_types", "Failures by type"),
)
EVAL_VIEWS = (
    ("v_eval_history", "Eval runs"),
    ("v_eval_drift", "Weekly drift of the eval scores"),
    ("v_eval_cost", "Cost of the eval runs"),
)
VIEWS = LIVE_VIEWS + EVAL_VIEWS
VIEW_NAMES = tuple(name for name, _ in VIEWS)
TITLES = dict(VIEWS)

CREATE = re.compile(r"^create or replace view (v_[a-z0-9_]+) as\s*$")


def _code(line):
    """A line of SQL without its trailing comment."""
    return re.sub(r"--.*$", "", line).rstrip()


def view_sources(path=None):
    """{name: {"title", "note", "sql"}} for every view found in the schema file (db\\schema.sql by default)."""
    lines = Path(path or SCHEMA).read_text(encoding="utf-8").splitlines()
    found, index = {}, 0
    while index < len(lines):
        match = CREATE.match(lines[index])
        if not match:
            index += 1
            continue
        name, start = match.group(1), index
        while index < len(lines) and not _code(lines[index]).endswith(";"):
            index += 1
        comment, before = [], start - 1
        while before >= 0 and lines[before].startswith("--"):
            comment.insert(0, lines[before][2:].strip())
            before -= 1
        note = " ".join(comment)
        if note.startswith(name + ":"):
            note = note[len(name) + 1:].strip()
        found[name] = {"title": TITLES.get(name, name), "note": note, "sql": "\n".join(lines[start:index + 1])}
        index += 1
    return found
