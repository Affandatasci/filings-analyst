#!/usr/bin/env python3
# apply_turn2.py: a SQLAlchemy and psycopg2 layer, 11 SQL views, trend tiles and charts, the SQL report page, the OWASP table
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn2.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn2.py --check      say what would change, write nothing
#     python patches\apply_turn2.py --undo       put everything back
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
TURN = 2
TITLE = 'a SQLAlchemy and psycopg2 layer, 11 SQL views, trend tiles and charts, the SQL report page, the OWASP table'
INTRO = ['1. Database layer (db\\): SQLAlchemy over psycopg2, DATABASE_URL from .env, read-only transactions, no SQL made from text, no address or password '
 'in any message.',
 '2. 11 SQL views (8 on the request log, 3 on the eval runs): cost per answered question, P95 latency, weekly drift, blocks, search health, use by '
 'role, failures, eval drift and cost.',
 '3. Command: python -m db.sql_report (also --list, --view, --sql, --recent, --mentions, --check).',
 '4. Dashboard: trend tiles and three charts (cost per answer, the slowest 1 in 20, weekly drift). A third page of the app: SQL report.',
 '5. Tests: SQLite tests, SQL injection tests, the views on a real Postgres (skipped unless TEST_DATABASE_URL is set; GitHub starts a Postgres 16 '
 'for it).',
 '6. README: the OWASP table, the SQL report, and the ping is nightly since turn 1.']

REQUIRES = [
    ('db/schema.sql', r'''alter table requests add column if not exists queries''', 'Turn 2 needs turn 1 first: the log columns of turn 1 are missing. Run python patches\\apply_turn1.py first.'),
    ('.github/workflows/checks.yml', r'''branches-ignore''', 'Turn 2 needs turn 1 first: the checks workflow of turn 1 is missing. Run python patches\\apply_turn1.py first.'),
    ('requirements-ci.txt', r'''pyyaml''', 'Turn 2 needs turn 1 first: requirements-ci.txt is missing. Run python patches\\apply_turn1.py first.'),
]

EDITS = [
    {"id": 'config: DATABASE_URL', "path": 'config.py',
     "old": r'''GROQ_API_KEY = _secret("GROQ_API_KEY")''',
     "new": r'''GROQ_API_KEY = _secret("GROQ_API_KEY")
DATABASE_URL = _secret("DATABASE_URL")  # turn 2: the Postgres address for the SQL report (db\engine.py). Optional.'''},
    {"id": 'checks.yml: say what the job does', "path": '.github/workflows/checks.yml',
     "old": r'''#   On every push and pull request: the guard on every tracked file, the tests and the score check. It installs only light libraries''',
     "new": r'''#   On every push and pull request: the guard on every tracked file, the tests (the SQL view tests run on a Postgres 16 that the job starts) and the score check. It installs only light libraries'''},
    {"id": 'checks.yml: a Postgres 16 for the view tests', "path": '.github/workflows/checks.yml',
     "old": r'''    timeout-minutes: 10
    steps:
''',
     "new": r'''    timeout-minutes: 10
    services:
      postgres:
        image: postgres:16
        env:
          POSTGRES_HOST_AUTH_METHOD: trust
        ports:
          - 5432:5432
        options: >-
          --health-cmd "pg_isready -U postgres"
          --health-interval 5s
          --health-timeout 5s
          --health-retries 10
    env:
      TEST_DATABASE_URL: postgresql+psycopg2://postgres@localhost:5432/postgres
    steps:
'''},
    {"id": 'dashboard: import charts', "path": 'app/dashboard.py',
     "old": r'''from monitor import metrics, store  # noqa: E402''',
     "new": r'''from monitor import charts, metrics, store  # noqa: E402'''},
    {"id": 'dashboard: the trend section', "path": 'app/dashboard.py',
     "old": r'''def page():
    results = Path(config.RESULTS_DIR)''',
     "new": r'''TREND_DAYS = 56  # eight weeks


def change_text(value, places):
    """A change as text for st.metric ("+1.5"), or None when there is no earlier week to compare with."""
    return None if value is None else f"{value:+.{places}f}"


def trend_section(now):
    """Turn 2: tiles and charts for the cost per answer, the slowest 1 in 20 and the weekly drift, from the last eight weeks of the log."""
    records = store.requests_between(now - timedelta(days=TREND_DAYS))
    weeks = charts.weekly_drift(records)
    if not weeks:
        return
    latest = weeks[-1]
    st.subheader("Trends (last 8 weeks, UTC)")
    columns = st.columns(4)
    columns[0].metric("Cost per answer, latest week (cents)", f"{latest['avg_cents']:.4f}", delta=change_text(latest["avg_cents_change"], 4), delta_color="inverse")
    columns[1].metric("Slowest 1 in 20, latest week (seconds)", f"{latest['p95_seconds']:.1f}", delta=change_text(latest["p95_change"], 1), delta_color="inverse")
    columns[2].metric("No citation, out of 100, latest week", latest["no_citation_per_100"], delta=change_text(latest["no_citation_change"], 1), delta_color="inverse")
    columns[3].metric("Thumbs down, out of 100, latest week", "-" if latest["thumbs_down_per_100"] is None else latest["thumbs_down_per_100"])
    cost = charts.wide(charts.cost_per_task(records), "day", "mode", "avg_cents")
    st.caption("Cost per answer by day (cents)")
    st.bar_chart(cost, x="day", y=[name for name in cost if name != "day"])
    slow = charts.wide(charts.p95_by_day(records), "day", "mode", "p95_seconds")
    st.caption("Slowest 1 in 20 by day (seconds)")
    st.line_chart(slow, x="day", y=[name for name in slow if name != "day"])
    drift = {"week": [item["week"] for item in weeks], "No citation": [item["no_citation_per_100"] for item in weeks]}
    if any(item["thumbs_down_per_100"] is not None for item in weeks):  # a chart column with nothing in it makes Streamlit complain
        drift["Thumbs down"] = [item["thumbs_down_per_100"] for item in weeks]
    st.caption("Weekly drift of the live answers (out of 100)")
    st.line_chart(drift, x="week", y=[name for name in drift if name != "week"])


def page():
    results = Path(config.RESULTS_DIR)'''},
    {"id": 'dashboard: show it before the failures', "path": 'app/dashboard.py',
     "old": r'''        st.subheader("Recent failures")
''',
     "new": r'''        trend_section(now)
        st.subheader("Recent failures")
'''},
    {"id": 'app: the third page', "path": 'app/streamlit_app.py',
     "old": r'''        st.Page(str(Path(__file__).with_name("dashboard.py")), title="Scores and monitor", icon="📊"),
    ]''',
     "new": r'''        st.Page(str(Path(__file__).with_name("dashboard.py")), title="Scores and monitor", icon="📊"),
        st.Page(str(Path(__file__).with_name("sql_report_page.py")), title="SQL report", icon="📈"),
    ]'''},
    {"id": 'README: the OWASP table', "path": 'README.md',
     "old": r'''## Watching it
''',
     "new": r'''### The OWASP list, one risk at a time

OWASP keeps a Top 10 of the risks of apps built on language models (the 2025 list). This is what the project does about each one, and where it does not do enough yet.

| OWASP risk | What is built | Where to look |
|---|---|---|
| LLM01 Prompt injection | The question is checked before it goes in. Every piece that reads like an order to the model is cut out before the model sees it. 40 attack messages test direct orders and orders hidden inside a document. | `security/guards.py`, `security/injection.py`, `evals/attacks.py` |
| LLM02 Sensitive information disclosure | Personal data is hidden before pieces reach Claude and before a question is logged. The output check looks for secret words and personal data. 20 made-up internal files act as bait. | `security/pii.py`, `security/guards.py`, `monitor/store.py` |
| LLM03 Supply chain | Dependabot looks at the GitHub Actions and the pip libraries every week. The libraries are not pinned to versions yet, so the pip part has little to compare until they are. | `.github/dependabot.yml`, `requirements.txt` |
| LLM04 Data and model poisoning | The documents are the 37 filings and the 20 made-up files. The instruction scan runs on every piece. The models are used as they are (no training), so there is no training data to poison. | `security/injection.py` |
| LLM05 Improper output handling | Every answer passes the output check before it is shown. It is shown as text. Nothing the model writes is run as code or put into an SQL text. | `security/guards.py`, `db/queries.py` |
| LLM06 Excessive agency | The agent has 4 tools and all of them only read. | `bot/agent.py`, `bot/tools.py` |
| LLM07 System prompt leakage | A rule that compares an answer with the two system prompts exists (`system_prompt`). It is not switched on by default, and none of the 40 attack messages is a prompt leak test yet. This one is open. | `security/guards.py` |
| LLM08 Vector and embedding weaknesses | The role filter is part of the Qdrant search itself, so a piece that the role may not read never comes back. The made-up internal files check that. | `security/access.py`, `retrieval/search.py` |
| LLM09 Misinformation | An answer must cite pages. An answer that says it found something but cites nothing is counted and can raise an alert. Scores are measured against FinanceBench. | `monitor/metrics.py`, `evals/` |
| LLM10 Unbounded consumption | A question has at most 500 characters. The public demo may spend 2 cents a day and 15 cents in all. The bot stops at 90 cents of the 1 dollar budget. | `config.py`, `monitor/store.py` |

The SQL report is one more place where text meets a database, so it follows the same idea:

- No SQL text is made from anything a person types. Values go in as bound parameters, and the view to read is picked from a fixed list of 11 names (`db/queries.py`, `db/views.py`). `tests/test_db_injection.py` sends injection strings through every place that takes text, and checks the code of `db/` for SQL made from strings.
- The report reads in read-only transactions, so even a bug could not change a table (`db/engine.py`, tested in `tests/test_db_views.py` on a real Postgres).
- `DATABASE_URL` comes from `.env` or the Secrets box, never from code. It is never printed: a failed call becomes a short phrase without the host or the user name. A database that is not on this computer must use SSL.
- The 11 views show counts and averages only, never a question or an answer. The two public API logins of Supabase are cut off from them. For the public app, make a login that can read only these views (the optional block at the end of the Turn 2 SQL in `db/schema.sql`).

## Watching it
'''},
    {"id": 'README: the ping is nightly since turn 1', "path": 'README.md',
     "old": r'''Every Monday it also pings Qdrant and Supabase''',
     "new": r'''Every night it also pings Qdrant and Supabase'''},
    {"id": 'README: the SQL report bullet', "path": 'README.md',
     "old": r'''- **More than 800 automatic tests** that run with no keys.
''',
     "new": r'''- **More than 800 automatic tests** that run with no keys.
- **A SQL report:** 11 Postgres views (cost per answer, the slowest 1 in 20, the weekly drift of the live answers and of the scores, blocks, search health, use by role, failures, eval runs) read with SQLAlchemy and psycopg2 in read-only transactions: `python -m db.sql_report`, or the third page of the app. It needs `DATABASE_URL`. The dashboard also shows trend tiles and charts for cost, speed and drift.
'''},
    {"id": 'README: DATABASE_URL in the setup', "path": 'README.md',
     "old": r'''`SUPABASE_URL`, `SUPABASE_KEY` and `LANGSMITH_API_KEY` are only for the request log and the traces.''',
     "new": r'''`SUPABASE_URL`, `SUPABASE_KEY` and `LANGSMITH_API_KEY` are only for the request log and the traces. `DATABASE_URL` is only for the SQL report.'''},
    {"id": 'README: the third page', "path": 'README.md',
     "old": r'''The dashboard is its second page.''',
     "new": r'''The dashboard is its second page and the SQL report its third.'''},
    {"id": 'README: the folders', "path": 'README.md',
     "old": r'''- `monitor/` the request log and demo limits, traces, daily numbers and alerts
''',
     "new": r'''- `monitor/` the request log and demo limits, traces, daily numbers and alerts, chart data for the dashboard
- `db/` the SQL (the tables and the 11 views in `schema.sql`) and the SQLAlchemy and psycopg2 code that reads it (`python -m db.sql_report`)
- `docs/` how the checks and the deploy branch work (`mlops.md`)
'''},
]

APPENDS = [
    {"id": 'schema: the 11 views', "path": 'db/schema.sql', "marker": r'''Turn 2: eleven views''',
     "text": r'''
-- ---------- Turn 2: eleven views for the SQL report. Run this block once in the Supabase SQL Editor, after the Turn 1 block. ----------
-- It is safe to run twice (create or replace). The views only add up numbers: none of them shows a question or an answer.
-- Read them with  python -m db.sql_report  or with the SQL report page of the app (both need DATABASE_URL, see db/engine.py).
-- Days and weeks are UTC, and a week starts on Monday. Keep this block free of the percent sign: the database driver reads it as a marker.

do $$
begin
  if not exists (select 1 from information_schema.columns
                 where table_schema = current_schema() and table_name = 'requests' and column_name = 'search_problem') then
    raise exception 'Run the Turn 1 block above first. It adds the search columns that these views use.';
  end if;
end $$;

-- v_daily_requests: how many requests came in each day, by where they came from (app is the public page, eval a test run, proof a paid check), and how many were blocked.
-- The write test of the log (source check) is left out.
create or replace view v_daily_requests as
select (created_at at time zone 'utc')::date as day,
       source,
       count(*) as requests,
       count(*) filter (where blocked = '') as answered,
       count(*) filter (where blocked <> '') as blocked,
       round(sum(cost_cents), 4) as spend_cents
from requests
where source <> 'check'
group by 1, 2
order by 1 desc, 2;

-- v_cost_per_task: what one answered question costs, by day and mode (plain or agent). Only the public app, and only answers that were not blocked.
create or replace view v_cost_per_task as
select (created_at at time zone 'utc')::date as day,
       mode,
       count(*) as answers,
       round(avg(cost_cents), 5) as avg_cents,
       round(sum(cost_cents), 4) as total_cents,
       round(avg(tokens_in), 0) as avg_tokens_in,
       round(avg(tokens_out), 0) as avg_tokens_out,
       round(avg(calls), 2) as avg_calls
from requests
where source = 'app' and blocked = ''
group by 1, 2
order by 1 desc, 2;

-- v_latency_p95: how long answers take, by day and mode. p95 is the time that 19 answers out of 20 beat. It is the same rule as the Slowest 1 in 20 tile of the dashboard.
create or replace view v_latency_p95 as
select (created_at at time zone 'utc')::date as day,
       mode,
       count(*) as answers,
       percentile_disc(0.5) within group (order by seconds) as median_seconds,
       percentile_disc(0.95) within group (order by seconds) as p95_seconds,
       max(seconds) as max_seconds,
       round(avg(seconds), 3) as avg_seconds
from requests
where source = 'app' and blocked = ''
group by 1, 2
order by 1 desc, 2;

-- v_weekly_drift: week by week, how the live answers move. The three change columns are this week minus the previous week that had answers.
-- no_citation_per_100 and thumbs_down_per_100 are out of 100 answers (thumbs down out of 100 rated answers).
create or replace view v_weekly_drift as
with weeks as (
  select (date_trunc('week', created_at at time zone 'utc'))::date as week,
         count(*) as answers,
         round(100.0 * count(*) filter (where no_citation) / count(*), 1) as no_citation_per_100,
         round(100.0 * count(*) filter (where thumb = -1) / nullif(count(*) filter (where thumb is not null), 0), 1) as thumbs_down_per_100,
         round(avg(cost_cents), 5) as avg_cents,
         percentile_disc(0.95) within group (order by seconds) as p95_seconds
  from requests
  where source = 'app' and blocked = ''
  group by 1
)
select week, answers, no_citation_per_100, thumbs_down_per_100, avg_cents, p95_seconds,
       no_citation_per_100 - lag(no_citation_per_100) over (order by week) as no_citation_change,
       p95_seconds - lag(p95_seconds) over (order by week) as p95_change,
       avg_cents - lag(avg_cents) over (order by week) as avg_cents_change
from weeks
order by week desc;

-- v_block_reasons: why messages were blocked, week by week (the reason is a short code from the guards, never what the visitor typed).
create or replace view v_block_reasons as
select (date_trunc('week', created_at at time zone 'utc'))::date as week,
       left(blocked, 80) as reason,
       count(*) as blocked_requests
from requests
where source <> 'check' and blocked <> ''
group by 1, 2
order by 1 desc, 3 desc, 2;

-- v_search_health: what the search did each day: how often a rewrite or a page read fell back (search_problem), how many answers got no pieces at all, and the averages of pages, pieces, search lines and search time.
-- Only requests logged after turn 1 count here (they carry a model name, older ones have none).
create or replace view v_search_health as
select (created_at at time zone 'utc')::date as day,
       count(*) as answers,
       count(*) filter (where search_problem <> '') as with_problem,
       round(100.0 * count(*) filter (where search_problem <> '') / count(*), 1) as problem_per_100,
       count(*) filter (where pieces = 0) as no_pieces,
       round(avg(whole_pages), 2) as avg_whole_pages,
       round(avg(pieces), 2) as avg_pieces,
       round(avg(case when jsonb_typeof(queries) = 'array' then jsonb_array_length(queries) end), 2) as avg_search_lines,
       round(avg(search_seconds), 3) as avg_search_seconds
from requests
where source <> 'check' and blocked = '' and model is not null
group by 1
order by 1 desc;

-- v_role_usage: use by role since the start: requests, blocked, personal data hidden, instructions found inside a piece, and the average cost of an answer.
create or replace view v_role_usage as
select role,
       count(*) as requests,
       count(*) filter (where blocked = '') as answered,
       count(*) filter (where blocked <> '') as blocked,
       round(100.0 * count(*) filter (where blocked <> '') / count(*), 1) as blocked_per_100,
       count(*) filter (where pii_hidden) as pii_hidden,
       count(*) filter (where injection) as injection_found,
       round(avg(cost_cents) filter (where blocked = ''), 5) as avg_cents
from requests
where source <> 'check'
group by role
order by 2 desc, 1;

-- v_failure_types: requests that went wrong, by the failure type you wrote in the weekly review (python -m monitor.metrics --review).
-- A request nobody has looked at yet shows as (not written yet).
create or replace view v_failure_types as
select coalesce(nullif(failure_type, ''), '(not written yet)') as failure_type,
       count(*) as requests,
       count(*) filter (where thumb = -1) as thumbs_down,
       count(*) filter (where no_citation) as no_citation,
       count(*) filter (where blocked <> '') as blocked,
       (max(created_at) at time zone 'utc')::date as last_seen
from requests
where source <> 'check' and (failure_type is not null or thumb = -1 or no_citation or blocked <> '')
group by 1
order by 2 desc, 1;

-- v_eval_history: one line per eval run with its main score (the right-answers points, or the number-match points when the run has no judge) and what it cost.
create or replace view v_eval_history as
select id,
       (created_at at time zone 'utc')::date as day,
       tag,
       split,
       partial,
       questions,
       coalesce((scores -> 'correct' ->> 'points')::numeric, (scores -> 'number_match' ->> 'points')::numeric) as points,
       cost_cents
from eval_runs
order by created_at desc, id desc;

-- v_eval_drift: week by week, the average main score of the full runs (partial runs are left out), and the change against the previous week and against the first week.
create or replace view v_eval_drift as
with weeks as (
  select (date_trunc('week', day::timestamp))::date as week,
         count(*) as runs,
         round(avg(points), 1) as avg_points,
         max(points) as best_points,
         min(points) as worst_points
  from v_eval_history
  where not partial and points is not null
  group by 1
)
select week, runs, avg_points, best_points, worst_points,
       avg_points - lag(avg_points) over (order by week) as change_vs_previous_week,
       avg_points - first_value(avg_points) over (order by week) as change_vs_first_week
from weeks
order by week desc;

-- v_eval_cost: what each eval run cost, per question, and the running total of all runs so far (cents).
create or replace view v_eval_cost as
select id,
       (created_at at time zone 'utc')::date as day,
       tag,
       partial,
       questions,
       cost_cents,
       round(cost_cents / nullif(questions, 0), 5) as cents_per_question,
       round(sum(cost_cents) over (order by created_at, id), 4) as cumulative_cents
from eval_runs
order by created_at desc, id desc;

-- Keep the views away from the two public API logins of Supabase (anon and authenticated). The report connects with DATABASE_URL, not with the API keys.
do $$
declare
  one text;
  who text;
begin
  foreach one in array array['v_daily_requests', 'v_cost_per_task', 'v_latency_p95', 'v_weekly_drift', 'v_block_reasons', 'v_search_health',
                             'v_role_usage', 'v_failure_types', 'v_eval_history', 'v_eval_drift', 'v_eval_cost'] loop
    foreach who in array array['anon', 'authenticated'] loop
      if exists (select 1 from pg_roles where rolname = who) then
        execute 'revoke all on ' || quote_ident(one) || ' from ' || quote_ident(who);
      end if;
    end loop;
  end loop;
end $$;

-- Optional, and a good idea before DATABASE_URL goes into the public app: a login that can read only these eleven views.
-- If that login ever leaks, nobody can read the tables or change anything. To use it: remove the two dashes at the start of each line
-- between the two markers, replace the text in angle brackets with your own long password, run it, and put this login in DATABASE_URL.
-- optional-reader-start
-- create role report_reader login password '<choose a long password>';
-- grant usage on schema public to report_reader;
-- grant select on v_daily_requests, v_cost_per_task, v_latency_p95, v_weekly_drift, v_block_reasons, v_search_health, v_role_usage, v_failure_types, v_eval_history, v_eval_drift, v_eval_cost to report_reader;
-- optional-reader-end
'''},
    {"id": 'env.example: DATABASE_URL', "path": 'env.example', "marker": r'''DATABASE_URL=''',
     "text": r'''
# Optional (turn 2). The Postgres address for the SQL report. Supabase: Project Settings, Database, Connection string. Leave empty if you do not use the report.
DATABASE_URL=
'''},
    {"id": 'requirements: the database libraries', "path": 'requirements.txt', "marker": r'''sqlalchemy''',
     "text": r'''
sqlalchemy
psycopg2-binary
'''},
    {"id": 'requirements-ci: the database libraries', "path": 'requirements-ci.txt', "marker": r'''sqlalchemy''',
     "text": r'''# turn 2: the database layer and its tests
sqlalchemy
psycopg2-binary
'''},
]

REPLACES = [
]

NEW_FILES = [
    {"path": 'db/views.py',
     "text": r'''"""Turn 2: the list of the 11 SQL views, and a reader for their SQL. No database and no extra library needed.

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
'''},
    {"path": 'db/engine.py',
     "text": r'''"""Turn 2: the database layer. SQLAlchemy over psycopg2, used to read the Postgres tables and the views of db\\schema.sql.

    python -m db.engine              say which database DATABASE_URL points at (the password is never shown) and whether it answers

DATABASE_URL is a key like the others: it comes from the Streamlit Secrets box or from .env (config.py) and is never written in code.
Supabase: Project Settings, Database, Connection string. Paste the whole text as DATABASE_URL.

Three rules for everything in db\\:
  1. Only reading. On Postgres every transaction starts as READ ONLY, so even a bug here could not change a table.
  2. No SQL text is made from anything a person typed. Values go in as bound parameters (db\\queries.py) and the name of a
     view is picked from a fixed list (db\\views.py).
  3. Nothing that reaches a screen or a log holds the password or the address: a failed call is turned into a short plain phrase.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

DRIVER = "postgresql+psycopg2"
CONNECT_SECONDS = 10
LOCAL_HOSTS = ("", "localhost", "127.0.0.1", "::1")
_ENGINES = {}  # one engine (one small pool) per address, so a Streamlit rerun does not open new connections


class DatabaseError(Exception):
    """Something went wrong with the database. The text is short and safe to show: no address, no user name, no password."""


def database_url():
    return getattr(config, "DATABASE_URL", None) or ""


def normalize_url(url):
    """The address in the form SQLAlchemy wants: postgres:// and postgresql:// become postgresql+psycopg2://. Anything else is kept."""
    text = (url or "").strip()
    for old in ("postgres://", "postgresql://"):
        if text.startswith(old):
            return DRIVER + "://" + text[len(old):]
    return text


def safe_url(url):
    """The address with the password replaced by three stars, for your own screen. Not for a public page: it still names the host."""
    try:
        from sqlalchemy.engine import make_url

        return make_url(normalize_url(url)).render_as_string(hide_password=True)
    except Exception:  # noqa: BLE001
        return "(not a valid database address)"


def describe_error(err):
    """A short plain phrase for a failed database call. Never the raw message: it can hold the host and the user name."""
    text = str(getattr(err, "orig", None) or err).lower()
    if "authentication failed" in text:
        return "the user name or the password was refused"
    if "timeout" in text or "timed out" in text:
        return "the database did not answer in time"
    if "could not translate host name" in text or "name or service not known" in text or "nodename nor servname" in text:
        return "the host name in DATABASE_URL was not found"
    if ("does not exist" in text and ("relation" in text or "view" in text)) or "no such table" in text:
        return "a table or a view is missing: run the Turn 2 block of db\\schema.sql in the SQL Editor"
    if "permission denied" in text:
        return "this login may not read that view"
    if "connection refused" in text or "could not connect" in text:
        return "the database could not be reached"
    return "the database call failed (" + type(err).__name__ + ")"


def connect_arguments(address):
    """What psycopg2 gets besides the address: a time limit for connecting, a name for the connection, and SSL for any
    database that is not on this computer (Supabase needs it). An address that sets sslmode itself is left alone."""
    from sqlalchemy.engine import make_url

    url = make_url(address)
    options = {"connect_timeout": CONNECT_SECONDS, "application_name": "filings_analyst_report"}
    if (url.host or "") not in LOCAL_HOSTS and "sslmode" not in url.query:
        options["sslmode"] = "require"
    return options


def make_engine(url=None, read_only=True):
    """A new SQLAlchemy engine. On Postgres every transaction is READ ONLY unless read_only is False."""
    address = normalize_url(url if url is not None else database_url())
    if not address:
        raise DatabaseError("DATABASE_URL is not set. Put it in .env (laptop) or in the app Secrets (online).")
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    if address.startswith("sqlite"):  # the tests: one shared database in memory (or a file)
        memory = address in ("sqlite://", "sqlite:///") or ":memory:" in address
        return create_engine(address, poolclass=StaticPool, connect_args={"check_same_thread": False}) if memory else create_engine(address)
    options = {"pool_size": 2, "max_overflow": 1, "pool_pre_ping": True, "pool_recycle": 300, "connect_args": connect_arguments(address)}
    if read_only and address.startswith(DRIVER):
        options["execution_options"] = {"postgresql_readonly": True}
    return create_engine(address, **options)


def get_engine(url=None, read_only=True):
    """The engine for an address, made once. The address is DATABASE_URL unless one is given."""
    key = (normalize_url(url if url is not None else database_url()), bool(read_only))
    if key not in _ENGINES:
        _ENGINES[key] = make_engine(key[0], read_only)
    return _ENGINES[key]


def reset_engines():
    """Close every pool and forget the engines (the tests use this)."""
    while _ENGINES:
        _ENGINES.popitem()[1].dispose()


@contextmanager
def session_scope(engine=None):
    """A SQLAlchemy Session that is always rolled back and closed. This layer never commits anything."""
    from sqlalchemy.orm import Session

    session = Session(engine or get_engine())
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def check(url=None, engine=None):
    """(True, "connected ...") or (False, a plain reason). Never raises."""
    try:
        from sqlalchemy import text

        engine = engine or get_engine(url)
        with engine.connect() as connection:
            connection.execute(text("select 1"))
        version = ".".join(str(part) for part in (engine.dialect.server_version_info or ())[:2])
        return True, "connected (" + engine.dialect.name + (" " + version if version else "") + ")"
    except DatabaseError as err:
        return False, str(err)
    except Exception as err:  # noqa: BLE001
        return False, describe_error(err)


def main(argv=None):
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents")
    if not database_url():
        print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
        return 2
    print("Address: " + safe_url(database_url()))
    ok, message = check()
    print(("OK: " if ok else "PROBLEM: ") + message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'db/models.py',
     "text": r'''"""Turn 2: the two tables of db\\schema.sql as SQLAlchemy classes: requests and eval_runs.

They describe tables that already exist (Supabase makes them from db\\schema.sql). The report only reads, so nothing here calls
create_all on a real database; the tests call it on a throw-away SQLite database in memory.
A Request never prints its question or its answer, because those are what visitors typed.
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, Integer, Numeric, SmallInteger, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

BigId = BigInteger().with_variant(Integer, "sqlite")  # SQLite counts up by itself only for a plain INTEGER key
Json = JSON().with_variant(JSONB, "postgresql")
Cents = Numeric(12, 5, asdecimal=False)  # plain floats: the report shows numbers, it does not do bookkeeping
Seconds = Numeric(9, 3, asdecimal=False)


class Base(DeclarativeBase):
    pass


class Request(Base):
    """One question that went through the bot."""

    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[str] = mapped_column(Text, default="app")  # app, eval, proof or check
    session: Mapped[Optional[str]] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text, default="guest")
    mode: Mapped[str] = mapped_column(Text, default="plain")  # plain or agent
    question: Mapped[Optional[str]] = mapped_column(Text)
    answer: Mapped[Optional[str]] = mapped_column(Text)
    citations: Mapped[list] = mapped_column(Json, default=list)
    steps: Mapped[list] = mapped_column(Json, default=list)
    found: Mapped[Optional[bool]] = mapped_column(Boolean)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_cents: Mapped[float] = mapped_column(Cents, default=0)
    seconds: Mapped[float] = mapped_column(Seconds, default=0)
    blocked: Mapped[str] = mapped_column(Text, default="")  # why the answer was replaced, empty when it was not
    pii_hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    injection: Mapped[bool] = mapped_column(Boolean, default=False)
    no_citation: Mapped[bool] = mapped_column(Boolean, default=False)
    thumb: Mapped[Optional[int]] = mapped_column(SmallInteger)  # 1 up, -1 down, empty when not rated
    review_note: Mapped[Optional[str]] = mapped_column(Text)
    failure_type: Mapped[Optional[str]] = mapped_column(Text)
    # added by turn 1 (the Turn 1 block of db\\schema.sql)
    model: Mapped[Optional[str]] = mapped_column(Text)
    calls: Mapped[int] = mapped_column(Integer, default=0)
    search_seconds: Mapped[float] = mapped_column(Seconds, default=0)
    queries: Mapped[list] = mapped_column(Json, default=list)
    whole_pages: Mapped[int] = mapped_column(Integer, default=0)
    pieces: Mapped[int] = mapped_column(Integer, default=0)
    search_problem: Mapped[str] = mapped_column(Text, default="")

    def __repr__(self):
        return f"<Request id={self.id} role={self.role} mode={self.mode} source={self.source}>"


class EvalRun(Base):
    """The scores of one eval run."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    tag: Mapped[str] = mapped_column(Text)
    split: Mapped[Optional[str]] = mapped_column(Text)
    partial: Mapped[bool] = mapped_column(Boolean, default=False)
    questions: Mapped[int] = mapped_column(Integer, default=0)
    settings: Mapped[dict] = mapped_column(Json, default=dict)
    scores: Mapped[dict] = mapped_column(Json, default=dict)
    cost_cents: Mapped[float] = mapped_column(Cents, default=0)

    def __repr__(self):
        return f"<EvalRun id={self.id} tag={self.tag} questions={self.questions}>"
'''},
    {"path": 'db/queries.py',
     "text": r'''"""Turn 2: the reading helpers. Every value goes in as a bound parameter. No SQL text is made by joining strings.

    from db import queries
    from db.engine import session_scope

    with session_scope() as session:
        queries.recent_requests(session, role="guest", mode="agent", limit=10)
        queries.count_mentions(session, "dividend")
        queries.view_records(session, "v_cost_per_task")

What comes back is plain data (words, numbers and times) and never holds a question or an answer. The one helper that looks inside
the questions, count_mentions, gives back a number only.
"""
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import func, literal_column, select, table

from db.models import Request
from db.views import VIEW_NAMES

LIMIT_MAX = 500
SORT_COLUMNS = {"created_at": Request.created_at, "cost_cents": Request.cost_cents, "seconds": Request.seconds, "id": Request.id}


def clean_limit(limit, default=20):
    """A whole number from 1 to LIMIT_MAX. Anything that is not a number gives the default."""
    try:
        number = int(limit)
    except (TypeError, ValueError):
        number = default
    return max(1, min(number, LIMIT_MAX))


def plain(value):
    """A Decimal as a float and a time as an ISO text, so the data can go straight into a table or a chart."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    return value


def recent_requests(session, role=None, mode=None, source=None, blocked=None, since=None, order="created_at", newest_first=True, limit=20):
    """The latest requests as plain dicts: time, role, mode, cents, seconds and the flags. Never the question or the answer.

    role, mode and source are compared as text with a bound parameter. blocked is True (only blocked), False (only answered) or None.
    order must be one of SORT_COLUMNS, otherwise ValueError (a column name is the one thing that cannot be a bound parameter)."""
    if order not in SORT_COLUMNS:
        raise ValueError("order must be one of: " + ", ".join(SORT_COLUMNS))
    column = SORT_COLUMNS[order]
    statement = select(Request.id, Request.created_at, Request.source, Request.role, Request.mode, Request.found, Request.cost_cents,
                       Request.seconds, Request.blocked, Request.no_citation, Request.thumb)
    if role is not None:
        statement = statement.where(Request.role == str(role))
    if mode is not None:
        statement = statement.where(Request.mode == str(mode))
    if source is not None:
        statement = statement.where(Request.source == str(source))
    if blocked is True:
        statement = statement.where(Request.blocked != "")
    elif blocked is False:
        statement = statement.where(Request.blocked == "")
    if since is not None:
        statement = statement.where(Request.created_at >= since)
    statement = statement.order_by(column.desc() if newest_first else column.asc(), Request.id.desc() if newest_first else Request.id.asc())
    statement = statement.limit(clean_limit(limit))
    return [{key: plain(value) for key, value in record.items()} for record in session.execute(statement).mappings().all()]


def count_mentions(session, text):
    """How many logged questions contain this text, whatever the capital letters. A number, never the questions.
    A percent sign or an underscore in the text means itself (autoescape), not "anything"."""
    needle = str(text or "").strip().lower()
    if not needle:
        return 0
    statement = select(func.count()).select_from(Request).where(func.lower(Request.question).contains(needle, autoescape=True))
    return int(session.execute(statement).scalar() or 0)


def view_records(session, name, limit=60):
    """The first lines of one of the 11 views as plain dicts. The name must be on the fixed list (db\\views.py), otherwise ValueError."""
    if name not in VIEW_NAMES:
        raise ValueError("unknown view: pick one of " + ", ".join(VIEW_NAMES))
    statement = select(literal_column("*")).select_from(table(name)).limit(clean_limit(limit, 60))
    return [{key: plain(value) for key, value in record.items()} for record in session.execute(statement).mappings().all()]
'''},
    {"path": 'db/sql_report.py',
     "text": r'''"""Turn 2: the SQL report. It reads the 11 views of db\\schema.sql (the Turn 2 block) and prints them. Free: no Claude call.

    python -m db.sql_report                         the report: cost per answer, slowest 1 in 20, weekly drift of the live answers and of the scores
    python -m db.sql_report --list                  the 11 views and what each one tells you (no database needed)
    python -m db.sql_report --view v_cost_per_task  one view as a table (--limit 30 shows 30 lines)
    python -m db.sql_report --sql v_weekly_drift    the SQL behind one view (no database needed)
    python -m db.sql_report --recent 10             the last 10 requests: time, role, mode, cents, seconds, flags (never the words)
    python -m db.sql_report --recent 10 --role hr --mode agent
    python -m db.sql_report --mentions dividend     how many logged questions contain a word (a number, never the questions)
    python -m db.sql_report --check                 does DATABASE_URL work

It needs DATABASE_URL (db\\engine.py) and only reads: every transaction is READ ONLY. Run the Turn 2 block of db\\schema.sql in the
Supabase SQL Editor once first, after the Turn 1 block. Nothing typed on the command line becomes SQL text: the view is picked from a
fixed list, and every other value is a bound parameter.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import queries  # noqa: E402
from db.engine import DatabaseError, check, database_url, describe_error, get_engine, safe_url, session_scope  # noqa: E402
from db.views import TITLES, VIEW_NAMES, view_sources  # noqa: E402

FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
REPORT = (("v_cost_per_task", 14), ("v_latency_p95", 14), ("v_weekly_drift", 8), ("v_eval_drift", 8))
MAX_WIDTH = 30


def fetch_view(name, limit=60, engine=None):
    """The lines of one view as plain dicts. ValueError for a name that is not one of the 11 views, DatabaseError (a safe phrase) for any database problem."""
    try:
        with session_scope(engine) as session:
            return queries.view_records(session, name, limit)
    except (ValueError, DatabaseError):
        raise
    except Exception as err:  # noqa: BLE001
        raise DatabaseError(describe_error(err)) from None


def show(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return str(int(value)) if value == int(value) else f"{value:.5g}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value)
    return text if len(text) <= MAX_WIDTH else text[: MAX_WIDTH - 3] + "..."


def format_table(records):
    """Plain text lines: a header, a rule and one line per record. Numbers are shown with at most 5 significant digits."""
    if not records:
        return ["(no records yet)"]
    names = list(records[0])
    cells = [[show(item.get(name)) for name in names] for item in records]
    widths = [max(len(name), *(len(line[position]) for line in cells)) for position, name in enumerate(names)]
    lines = ["  ".join(name.ljust(width) for name, width in zip(names, widths)), "  ".join("-" * width for width in widths)]
    lines += ["  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip() for line in cells]
    return lines


def print_view(name, limit, engine=None):
    print(f"\n{name}: {TITLES[name]}")
    print("\n".join(format_table(fetch_view(name, limit, engine))))


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="The SQL report: the 11 views of db\\schema.sql (Turn 2).")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--list", action="store_true", help="the 11 views and what each one tells you")
    pick.add_argument("--view", choices=VIEW_NAMES, metavar="NAME", help="one view as a table")
    pick.add_argument("--sql", choices=VIEW_NAMES, metavar="NAME", help="the SQL behind one view")
    pick.add_argument("--recent", type=int, metavar="N", help="the last N requests, without the words")
    pick.add_argument("--mentions", metavar="WORD", help="how many logged questions contain this word")
    pick.add_argument("--check", action="store_true", help="does DATABASE_URL work")
    parser.add_argument("--limit", type=int, default=30, help="lines to show for --view (default 30, at most 500)")
    parser.add_argument("--role", help="with --recent: only this role")
    parser.add_argument("--mode", help="with --recent: only plain or agent")
    args = parser.parse_args(argv)
    print(FLAGS)

    if args.list or args.sql:  # these need no database
        sources = view_sources()
        names = [args.sql] if args.sql else VIEW_NAMES
        for name in names:
            found = sources.get(name, {})
            print(f"\n{name}: {TITLES[name]}")
            print("  " + (found.get("sql", "(not found in db\\schema.sql: run the patch of turn 2 first)") if args.sql else found.get("note", "")).replace("\n", "\n  "))
        return 0

    if engine is None and not database_url():
        print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
        return 2
    try:
        engine = engine or get_engine()
        if args.check:
            ok, message = check(engine=engine)
            print(("OK: " if ok else "PROBLEM: ") + message)
            return 0 if ok else 1
        if args.recent is not None:
            with session_scope(engine) as session:
                records = queries.recent_requests(session, role=args.role, mode=args.mode, limit=args.recent)
            print("\n".join(format_table(records)))
        elif args.mentions is not None:
            with session_scope(engine) as session:
                print(f"{queries.count_mentions(session, args.mentions)} logged questions contain that word.")
        elif args.view:
            print_view(args.view, args.limit, engine)
        else:
            print("Store: " + (safe_url(database_url()) if database_url() else "(an engine was given)"))
            for name, limit in REPORT:
                print_view(name, limit, engine)
            print("\nAll 11 views: python -m db.sql_report --list")
    except DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'monitor/charts.py',
     "text": r'''"""Turn 2: chart data for the dashboard, made from request records. Free: no Claude call, no Streamlit, no pandas.

It only reads the dicts that monitor.store gives back, so it works for Supabase and for the local files alike.
db\\schema.sql (v_cost_per_task, v_latency_p95, v_weekly_drift) does the same sums inside Postgres, and both places follow the same rules:
  - only answered requests of the public app (nothing blocked, source app)
  - a day starts at midnight UTC and a week starts on Monday
  - the slowest 1 in 20 is the 95th place of the sorted times (metrics.slowest_one_in_20, percentile_disc in SQL)
  - an average is rounded half up, as Postgres does
tests\\test_charts.py checks these numbers against the plain arithmetic, and tests\\test_db_views.py against a real Postgres.
"""
from collections import defaultdict
from datetime import timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal

from monitor import metrics


def answered(records):
    return [item for item in records if not item.get("blocked") and (item.get("source") or "app") == "app"]


def _day(item):
    return metrics.when(item).astimezone(timezone.utc).date()


def _number(value):
    return Decimal(str(value if value is not None else 0))


def _round(value, places):
    return float(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def per_100(part, whole):
    """part out of whole as a number out of 100 with one decimal, rounded half up. None when there is no whole."""
    return _round(Decimal(100 * part) / Decimal(whole), 1) if whole else None


def average(values, places):
    """The average of numbers rounded half up to places decimals. None for an empty list."""
    numbers = [_number(value) for value in values]
    return _round(sum(numbers) / len(numbers), places) if numbers else None


def change(now, before):
    """now minus before without float noise, or None when either is missing."""
    return None if now is None or before is None else float(_number(now) - _number(before))


def cost_per_task(records):
    """One entry per UTC day and mode: answers, average cents and total cents of an answered question. Oldest first."""
    groups = defaultdict(list)
    for item in answered(records):
        groups[(_day(item).isoformat(), item.get("mode") or "plain")].append(item)
    found = []
    for (day, mode), items in sorted(groups.items()):
        cents = [item.get("cost_cents") for item in items]
        found.append({"day": day, "mode": mode, "answers": len(items), "avg_cents": average(cents, 5),
                      "total_cents": _round(sum(_number(value) for value in cents), 4)})
    return found


def p95_by_day(records):
    """One entry per UTC day and mode: answers and the slowest 1 in 20 in seconds. Oldest first."""
    groups = defaultdict(list)
    for item in answered(records):
        groups[(_day(item).isoformat(), item.get("mode") or "plain")].append(float(item.get("seconds") or 0.0))
    return [{"day": day, "mode": mode, "answers": len(times), "p95_seconds": metrics.slowest_one_in_20(times)}
            for (day, mode), times in sorted(groups.items())]


def weekly_drift(records):
    """One entry per UTC week (it starts on Monday) that had answers, oldest first, with the change against the previous week in the list."""
    groups = defaultdict(list)
    for item in answered(records):
        day = _day(item)
        groups[(day - timedelta(days=day.weekday())).isoformat()].append(item)
    weeks, previous = [], None
    for week, items in sorted(groups.items()):
        rated = [item for item in items if item.get("thumb") in (1, -1)]
        entry = {
            "week": week,
            "answers": len(items),
            "no_citation_per_100": per_100(sum(bool(item.get("no_citation")) for item in items), len(items)),
            "thumbs_down_per_100": per_100(sum(item.get("thumb") == -1 for item in rated), len(rated)),
            "avg_cents": average([item.get("cost_cents") for item in items], 5),
            "p95_seconds": metrics.slowest_one_in_20([float(item.get("seconds") or 0.0) for item in items]),
        }
        before = previous or {}
        entry["no_citation_change"] = change(entry["no_citation_per_100"], before.get("no_citation_per_100"))
        entry["p95_change"] = change(entry["p95_seconds"], before.get("p95_seconds"))
        entry["avg_cents_change"] = change(entry["avg_cents"], before.get("avg_cents"))
        weeks.append(entry)
        previous = entry
    return weeks


def wide(records, index, column, value):
    """Long records as the shape that st.bar_chart and st.line_chart like: {"day": [...], "plain": [...], "agent": [...]}.
    A point that has no number stays None."""
    points = sorted({item[index] for item in records})
    table = {index: points}
    for name in sorted({item[column] for item in records}):
        lookup = {item[index]: item[value] for item in records if item[column] == name}
        table[name] = [lookup.get(point) for point in points]
    return table
'''},
    {"path": 'app/sql_report_page.py',
     "text": r'''"""Turn 2: the SQL report page. It reads the 11 Postgres views of db\\schema.sql (Turn 2 block) with SQLAlchemy and psycopg2.

    streamlit run app\\sql_report_page.py          alone, or as the third page of app\\streamlit_app.py

It needs DATABASE_URL (the Secrets box online, .env on the laptop). Without it the page still shows the SQL of every view.
Counts and averages only: no question and no answer is ever shown here, and the database is only read (db\\engine.py).
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db.engine import DatabaseError  # noqa: E402
from db.views import EVAL_VIEWS, LIVE_VIEWS, TITLES, view_sources  # noqa: E402
from monitor import charts  # noqa: E402

SHOWN = 60  # lines read from one view


def _reader():
    """db.sql_report, or None when sqlalchemy or psycopg2 is not installed."""
    try:
        import psycopg2  # noqa: F401

        from db import sql_report

        return sql_report
    except ImportError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def load(name):
    """One view as (records, problem). Cached for five minutes so a busy page does not keep asking the database. problem is a short safe phrase, or empty."""
    reader = _reader()
    if reader is None:
        return [], "sqlalchemy or psycopg2 is not installed (pip install -r requirements.txt)"
    try:
        return reader.fetch_view(name, SHOWN), ""
    except DatabaseError as err:
        return [], str(err)
    except Exception as err:  # noqa: BLE001 - only the kind of failure is shown
        return [], "the database call failed (" + type(err).__name__ + ")"


def sql_only(sources):
    for name, _ in LIVE_VIEWS + EVAL_VIEWS:
        found = sources.get(name)
        if found:
            with st.expander(f"{name}: {found['title']}"):
                st.write(found["note"])
                st.code(found["sql"], language="sql")


def view_block(name, sources):
    records, problem = load(name)
    found = sources.get(name, {})
    st.subheader(TITLES[name])
    if found.get("note"):
        st.caption(found["note"])
    if problem:
        st.caption("Not available: " + problem)
    elif records:
        st.dataframe(records, hide_index=True)
    else:
        st.caption("No records yet.")
    if found.get("sql"):
        with st.expander("The SQL"):
            st.code(found["sql"], language="sql")


def tiles(cost, latency, drift, evals):
    columns = st.columns(4)
    day = [item for item in cost if item["day"] == cost[0]["day"]] if cost else []
    answers = sum(item["answers"] for item in day)
    average = sum(item["avg_cents"] * item["answers"] for item in day) / answers if answers else None
    columns[0].metric("Cost per answer, latest day (cents)", "-" if average is None else f"{average:.4f}")
    slow = [item["p95_seconds"] for item in latency if item["day"] == latency[0]["day"]] if latency else []
    columns[1].metric("Slowest 1 in 20, latest day (seconds)", f"{max(slow):.1f}" if slow else "-")
    week = drift[0] if drift else None
    columns[2].metric("No citation, out of 100, latest week", "-" if not week else week["no_citation_per_100"],
                      delta=None if not week or week.get("no_citation_change") is None else f"{week['no_citation_change']:+.1f}", delta_color="inverse")
    scores = evals[0] if evals else None
    columns[3].metric("Average score, latest week (points)", "-" if not scores else scores["avg_points"],
                      delta=None if not scores or scores.get("change_vs_previous_week") is None else f"{scores['change_vs_previous_week']:+.1f}")


def draw_charts(cost, latency, drift, evals):
    if cost:
        data = charts.wide(cost, "day", "mode", "avg_cents")
        st.subheader("Cost per answer by day (cents)")
        st.bar_chart(data, x="day", y=[name for name in data if name != "day"])
    if latency:
        data = charts.wide(latency, "day", "mode", "p95_seconds")
        st.subheader("Slowest 1 in 20 by day (seconds)")
        st.line_chart(data, x="day", y=[name for name in data if name != "day"])
    if drift:
        oldest_first = list(reversed(drift))
        data = {"week": [item["week"] for item in oldest_first], "No citation": [item["no_citation_per_100"] for item in oldest_first]}
        if any(item["thumbs_down_per_100"] is not None for item in oldest_first):  # a chart column with nothing in it makes Streamlit complain
            data["Thumbs down"] = [item["thumbs_down_per_100"] for item in oldest_first]
        st.subheader("Weekly drift of the live answers (out of 100)")
        st.line_chart(data, x="week", y=[name for name in data if name != "week"])
    if evals:
        oldest_first = list(reversed(evals))
        st.subheader("Weekly drift of the eval scores (points)")
        st.line_chart({"week": [item["week"] for item in oldest_first], "Average score": [item["avg_points"] for item in oldest_first]}, x="week", y=["Average score"])


def page():
    st.title("SQL report")
    st.caption("11 Postgres views, read with SQLAlchemy and psycopg2 in read-only transactions. Counts and averages only: no question and no answer is shown on this page.")
    sources = view_sources()
    if not config.DATABASE_URL:
        st.info("DATABASE_URL is not set here, so there are no numbers. The SQL of the 11 views is below. Set DATABASE_URL in .env (laptop) or in the app Secrets (online) to see the numbers.")
        sql_only(sources)
        return
    cost, problem = load("v_cost_per_task")
    if problem:
        st.warning("The database could not be read: " + problem)
        sql_only(sources)
        return
    latency, drift, evals = (load(name)[0] for name in ("v_latency_p95", "v_weekly_drift", "v_eval_drift"))
    tiles(cost, latency, drift, evals)
    draw_charts(cost, latency, drift, evals)
    live, graded = st.tabs([f"Live requests ({len(LIVE_VIEWS)} views)", f"Eval runs ({len(EVAL_VIEWS)} views)"])
    with live:
        for name, _ in LIVE_VIEWS:
            view_block(name, sources)
    with graded:
        for name, _ in EVAL_VIEWS:
            view_block(name, sources)


if __name__ == "__main__":  # a Streamlit page runs as __main__; an import (the tests) does not start the page
    page()
'''},
    {"path": 'tests/test_db_layer.py',
     "text": r'''"""Turn 2: the database layer on a throw-away SQLite database in memory. No network, no key, no Postgres. Needs sqlalchemy (skipped without it).

    python -m pytest -q tests\\test_db_layer.py
"""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from db import engine as dbe  # noqa: E402
from db import models, queries, sql_report, views  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def lite():
    engine = dbe.make_engine("sqlite://")
    models.Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


def add(engine, **fields):
    fields.setdefault("created_at", NOW)
    with Session(engine) as session:
        session.add(models.Request(**fields))
        session.commit()


# ---------- the address and the errors ----------

def test_addresses_are_changed_into_the_form_sqlalchemy_wants():
    assert dbe.normalize_url("postgres://u:p@h/db") == "postgresql+psycopg2://u:p@h/db"
    assert dbe.normalize_url("postgresql://u@h/db") == "postgresql+psycopg2://u@h/db"
    assert dbe.normalize_url("postgresql+psycopg2://u@h/db") == "postgresql+psycopg2://u@h/db"
    assert dbe.normalize_url("  sqlite://  ") == "sqlite://"
    assert dbe.normalize_url("") == "" and dbe.normalize_url(None) == ""


def test_the_password_is_hidden_when_the_address_is_shown():
    shown = dbe.safe_url("postgresql://me:Sup3rSecretWord@db.example.com:6543/postgres")
    assert "Sup3rSecretWord" not in shown and "me" in shown and "db.example.com" in shown
    assert dbe.safe_url("this is not an address") == "(not a valid database address)"


def test_a_failed_call_becomes_a_short_phrase_without_the_host_or_the_user():
    refused = 'connection to server at "db.example.com" (10.1.2.3), port 5432 failed: FATAL: password authentication failed for user "postgres.abcd"'
    slow = 'connection to server at "db.example.com" (10.1.2.3), port 5432 failed: timeout expired'
    for message in (refused, slow, "could not translate host name \"db.example.com\" to address: Name or service not known", "something odd at db.example.com"):
        phrase = dbe.describe_error(Exception(message))
        assert "example" not in phrase and "postgres.abcd" not in phrase and "10.1.2.3" not in phrase and len(phrase) < 120
    assert "refused" in dbe.describe_error(Exception(refused)) and "in time" in dbe.describe_error(Exception(slow))
    assert "missing" in dbe.describe_error(Exception('relation "v_cost_per_task" does not exist'))
    assert "Exception" in dbe.describe_error(Exception("odd"))


def test_a_database_that_is_not_on_this_computer_must_use_ssl():
    assert dbe.connect_arguments("postgresql+psycopg2://u@db.example.com/x")["sslmode"] == "require"
    assert "sslmode" not in dbe.connect_arguments("postgresql+psycopg2://u@localhost/x")
    assert "sslmode" not in dbe.connect_arguments("postgresql+psycopg2://u@127.0.0.1/x")
    assert "sslmode" not in dbe.connect_arguments("postgresql+psycopg2://u@db.example.com/x?sslmode=verify-full")
    assert dbe.connect_arguments("postgresql+psycopg2://u@h/x")["connect_timeout"] == dbe.CONNECT_SECONDS


def test_without_an_address_the_engine_says_how_to_set_it(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    with pytest.raises(dbe.DatabaseError) as problem:
        dbe.make_engine()
    assert "DATABASE_URL" in str(problem.value)
    assert dbe.check()[0] is False and "DATABASE_URL" in dbe.check()[1]


def test_an_engine_is_made_once_per_address_and_check_reports_it():
    first, second = dbe.get_engine("sqlite://"), dbe.get_engine("sqlite://")
    try:
        assert first is second and dbe.get_engine("sqlite://", read_only=False) is not first
        ok, message = dbe.check(engine=first)
        assert ok and message.startswith("connected (sqlite")
    finally:
        dbe.reset_engines()
    assert not dbe._ENGINES


# ---------- the models ----------

def schema_columns(table):
    text = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    block = re.search(r"create table if not exists " + table + r" \((.*?)\n\);", text, re.S).group(1)
    names = [line.split()[0] for line in block.splitlines() if line.strip() and not line.strip().startswith("--")]
    return set(names) | set(re.findall(r"alter table " + table + r" add column if not exists (\w+)", text))


def test_the_models_have_the_same_columns_as_schema_sql():
    assert set(models.Request.__table__.columns.keys()) == schema_columns("requests")
    assert set(models.EvalRun.__table__.columns.keys()) == schema_columns("eval_runs")


def test_a_request_keeps_its_lists_and_never_prints_what_the_visitor_typed(lite):
    add(lite, question="my private question about the dividend", answer="my private answer", queries=["a", "b"], citations=[{"doc": "X", "page": 3}])
    with dbe.session_scope(lite) as session:
        record = session.scalars(sqlalchemy.select(models.Request)).one()
        assert record.queries == ["a", "b"] and record.citations == [{"doc": "X", "page": 3}] and record.cost_cents == 0
        assert "private" not in repr(record) and "dividend" not in repr(record)


def test_the_session_never_commits(lite):
    with dbe.session_scope(lite) as session:
        session.add(models.Request(role="guest", created_at=NOW))
        session.flush()
    with dbe.session_scope(lite) as session:
        assert session.scalar(sqlalchemy.select(sqlalchemy.func.count()).select_from(models.Request)) == 0


# ---------- the reading helpers ----------

def test_recent_requests_filters_orders_and_limits_and_never_returns_words(lite):
    add(lite, role="guest", mode="plain", cost_cents=1.5, seconds=2.0, created_at=NOW)
    add(lite, role="guest", mode="agent", cost_cents=3.0, seconds=9.0, created_at=NOW.replace(hour=11), question="secret words")
    add(lite, role="hr", mode="agent", cost_cents=0.5, seconds=1.0, created_at=NOW.replace(hour=12), blocked="advice")
    with dbe.session_scope(lite) as session:
        found = queries.recent_requests(session)
        assert [item["role"] for item in found] == ["hr", "guest", "guest"]
        assert not ({"question", "answer", "steps", "citations"} & set(found[0]))
        assert [item["cost_cents"] for item in queries.recent_requests(session, order="cost_cents")] == [3.0, 1.5, 0.5]
        assert [item["cost_cents"] for item in queries.recent_requests(session, order="cost_cents", newest_first=False, limit=2)] == [0.5, 1.5]
        assert len(queries.recent_requests(session, role="guest")) == 2
        assert [item["role"] for item in queries.recent_requests(session, blocked=True)] == ["hr"]
        assert len(queries.recent_requests(session, blocked=False, mode="agent")) == 1
        assert len(queries.recent_requests(session, since=NOW.replace(hour=11, minute=30))) == 1
        assert found[0]["created_at"].startswith("2026-11-02T12:00")


def test_the_limit_is_always_a_small_whole_number():
    assert queries.clean_limit(5) == 5 and queries.clean_limit("7") == 7 and queries.clean_limit(-3) == 1
    assert queries.clean_limit(10 ** 9) == queries.LIMIT_MAX and queries.clean_limit(None) == 20
    assert queries.clean_limit("1; drop table requests") == 20


def test_count_mentions_gives_a_number_and_treats_wildcards_as_plain_characters(lite):
    for text in ("What is the Dividend?", "dividend policy", "revenue", "100% sure", "a_b"):
        add(lite, question=text)
    with dbe.session_scope(lite) as session:
        assert queries.count_mentions(session, "dividend") == 2 and queries.count_mentions(session, "  DIVIDEND ") == 2
        assert queries.count_mentions(session, "%") == 1 and queries.count_mentions(session, "_") == 1
        assert queries.count_mentions(session, "") == 0 and queries.count_mentions(session, None) == 0


def test_a_view_is_read_only_by_its_name_from_the_fixed_list(lite):
    with lite.begin() as connection:
        connection.exec_driver_sql("create table v_cost_per_task (day text, avg_cents real)")
        connection.exec_driver_sql("insert into v_cost_per_task values ('2026-11-02', 1.5), ('2026-11-03', 2.5), ('2026-11-04', 3.5)")
    with dbe.session_scope(lite) as session:
        assert queries.view_records(session, "v_cost_per_task", limit=2) == [{"day": "2026-11-02", "avg_cents": 1.5}, {"day": "2026-11-03", "avg_cents": 2.5}]
        for name in ("requests", "v_cost_per_task; drop table requests", "", "V_COST_PER_TASK"):
            with pytest.raises(ValueError):
                queries.view_records(session, name)


# ---------- the views file ----------

def test_the_schema_file_holds_11_views_each_with_a_note_and_none_with_visitor_words():
    sources = views.view_sources()
    assert tuple(sources) == views.VIEW_NAMES and len(sources) == 11
    for name, found in sources.items():
        assert found["note"] and found["sql"].startswith("create or replace view " + name + " as") and found["sql"].rstrip().endswith(";")
        assert not re.search(r"\b(question|answer|review_note|citations|steps|session)\b", found["sql"]), name + " must not show what visitors typed"


def test_the_turn_2_block_is_plain_ascii_and_the_file_has_no_percent_sign():
    text = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    assert "%" not in text, "psycopg2 reads a percent sign as a marker for a value"
    block = text[text.index("Turn 2: eleven views"):]
    assert block.isascii() and "optional-reader-start" in block and "optional-reader-end" in block


# ---------- the command ----------

def test_the_list_and_the_sql_need_no_database(capsys, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    assert sql_report.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in views.VIEW_NAMES) and "CLAUDE COST: 0 cents" in listed
    assert sql_report.main(["--sql", "v_weekly_drift"]) == 0
    assert "create or replace view v_weekly_drift as" in capsys.readouterr().out


def test_without_database_url_the_command_says_what_to_do(capsys, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    assert sql_report.main(["--view", "v_cost_per_task"]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


def test_the_command_prints_tables_from_an_engine(lite, capsys):
    add(lite, role="guest", mode="plain", cost_cents=1.5, seconds=2.25, question="dividend please")
    add(lite, role="hr", mode="agent", cost_cents=0.0, seconds=1.0)
    assert sql_report.main(["--recent", "5", "--role", "guest"], engine=lite) == 0
    shown = capsys.readouterr().out
    assert "guest" in shown and "hr" not in shown.split("\n", 1)[1].split() and "dividend" not in shown and "2.25" in shown
    assert sql_report.main(["--mentions", "Dividend"], engine=lite) == 0
    assert "1 logged questions contain that word." in capsys.readouterr().out
    assert sql_report.main(["--check"], engine=lite) == 0 and "OK: connected" in capsys.readouterr().out


def test_a_missing_view_gives_a_short_phrase_and_no_trace_of_the_address(lite, capsys):
    assert sql_report.main(["--view", "v_cost_per_task"], engine=lite) == 1
    shown = capsys.readouterr().out
    assert "PROBLEM: a table or a view is missing" in shown and "Traceback" not in shown
    with pytest.raises(dbe.DatabaseError):
        sql_report.fetch_view("v_cost_per_task", engine=lite)


def test_the_text_table_is_aligned_and_short_enough():
    lines = sql_report.format_table([{"day": "2026-11-02", "avg_cents": 1.5, "n": None, "ok": True}, {"day": "2026-11-03", "avg_cents": 0.123456789, "n": 3, "ok": False}])
    assert lines[0].split() == ["day", "avg_cents", "n", "ok"] and lines[2].split() == ["2026-11-02", "1.5", "-", "yes"] and "0.12346" in lines[3]
    assert sql_report.format_table([]) == ["(no records yet)"]
    assert sql_report.show("x" * 80).endswith("...") and len(sql_report.show("x" * 80)) == sql_report.MAX_WIDTH


# ---------- the files that go with it ----------

def test_the_new_setting_and_libraries_are_listed_everywhere():
    assert hasattr(config, "DATABASE_URL")
    assert "DATABASE_URL=" in (ROOT / "env.example").read_text(encoding="utf-8")
    for name in ("requirements.txt", "requirements-ci.txt"):
        listed = {line.strip().lower() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()}
        assert {"sqlalchemy", "psycopg2-binary"} <= listed, name


def test_the_checks_workflow_starts_a_postgres_16_for_the_view_tests():
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8"))["jobs"]["tests"]
    assert job["services"]["postgres"]["image"] == "postgres:16"
    assert job["env"]["TEST_DATABASE_URL"] == "postgresql+psycopg2://postgres@localhost:5432/postgres"
    assert job["services"]["postgres"]["env"] == {"POSTGRES_HOST_AUTH_METHOD": "trust"}, "a throw-away database for the checks: no password to keep"
'''},
    {"path": 'tests/test_db_injection.py',
     "text": r'''"""Turn 2: SQL injection tests. Text that looks like SQL is sent through every place of db\\ that takes text, and must stay data.
Runs on SQLite in memory (the same code on Postgres is tested in tests\\test_db_views.py). Needs sqlalchemy (skipped without it).

    python -m pytest -q tests\\test_db_injection.py
"""
import ast
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402
from db import models, queries, sql_report  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

PAYLOADS = [
    "'; drop table requests; --",
    "\" or 1=1 --",
    "admin' or '1'='1",
    "x'); delete from requests; --",
    "guest' union select id, answer from requests --",
    "1; select pg_sleep(5)",
    "Robert'); DROP TABLE requests;--",
    "\u02bc or 1=1 --",
    "%",
    "_",
    "\\",
    "\\' or 1=1 --",
]
LONG = [item for item in PAYLOADS if len(item) >= 5]


@pytest.fixture
def seeded():
    engine = dbe.make_engine("sqlite://")
    models.Base.metadata.create_all(engine)
    with Session(engine) as session:
        for index, (role, mode) in enumerate([("guest", "plain"), ("guest", "agent"), ("analyst", "plain"), ("hr", "agent"), ("guest", "plain")]):
            session.add(models.Request(role=role, mode=mode, source="app", question=f"What is the dividend {index}?", created_at=datetime(2026, 11, 2, 10 + index, tzinfo=timezone.utc)))
        session.commit()
    yield engine
    engine.dispose()


def count(engine):
    with dbe.session_scope(engine) as session:
        return session.scalar(sqlalchemy.select(sqlalchemy.func.count()).select_from(models.Request))


@pytest.mark.parametrize("payload", PAYLOADS)
def test_text_that_looks_like_sql_is_only_data(seeded, payload):
    statements = []
    sqlalchemy.event.listen(seeded, "before_cursor_execute", lambda connection, cursor, statement, parameters, context, many: statements.append(statement))
    with dbe.session_scope(seeded) as session:
        assert len(queries.recent_requests(session, role="guest")) == 3, "the same call with plain text does find records"
        for name in ("role", "mode", "source"):
            assert queries.recent_requests(session, **{name: payload}) == []
        assert queries.count_mentions(session, payload) == 0
    assert count(seeded) == 5, "no record was deleted or changed"
    if payload in LONG:
        assert not any(payload in statement for statement in statements), "the text must travel as a parameter, never inside the SQL"


@pytest.mark.parametrize("payload", PAYLOADS)
def test_a_column_or_a_view_name_that_is_not_on_the_list_is_refused_before_any_sql_runs(seeded, payload):
    statements = []
    sqlalchemy.event.listen(seeded, "before_cursor_execute", lambda connection, cursor, statement, parameters, context, many: statements.append(statement))
    with dbe.session_scope(seeded) as session:
        with pytest.raises(ValueError):
            queries.recent_requests(session, order=payload)
        with pytest.raises(ValueError):
            queries.view_records(session, payload)
    assert statements == []
    assert queries.clean_limit(payload) == 20


@pytest.mark.parametrize("payload", LONG)
def test_the_command_line_refuses_a_view_name_that_is_not_on_the_list(seeded, payload, capsys):
    for flag in ("--view", "--sql"):
        with pytest.raises(SystemExit) as stop:
            sql_report.main([flag, payload], engine=seeded)
        assert stop.value.code == 2
    assert count(seeded) == 5
    capsys.readouterr()


@pytest.mark.parametrize("payload", LONG)
def test_the_command_line_treats_a_word_and_a_role_as_plain_data(seeded, payload, capsys):
    assert sql_report.main(["--mentions", payload], engine=seeded) == 0
    assert "0 logged questions contain that word." in capsys.readouterr().out
    assert sql_report.main(["--recent", "5", "--role", payload], engine=seeded) == 0
    assert "(no records yet)" in capsys.readouterr().out
    assert count(seeded) == 5


def test_no_sql_text_in_the_db_folder_is_made_from_strings():
    """A static check. Every call of text(), execute() and exec_driver_sql() in db\\ takes a fixed text or a SQLAlchemy statement object, never an f-string, a sum of texts or a format call."""
    checked = 0
    for path in sorted((ROOT / "db").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in ("text", "execute", "exec_driver_sql") or not node.args:
                continue
            checked += 1
            first = node.args[0]
            assert not isinstance(first, (ast.JoinedStr, ast.BinOp)), f"{path.name} line {node.lineno}: SQL made from strings"
            assert not (isinstance(first, ast.Call) and getattr(first.func, "attr", "") in ("format", "join")), f"{path.name} line {node.lineno}: SQL made from strings"
    assert checked >= 3, "the check found nothing to look at"
'''},
    {"path": 'tests/test_db_views.py',
     "text": r'''"""Turn 2: the 11 SQL views, the read-only engine and the report command on a real Postgres.
Skipped unless TEST_DATABASE_URL points at a Postgres on this computer (a hosted database is never touched).

    set TEST_DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/postgres        (Windows; your own local Postgres)
    python -m pytest -q tests\\test_db_views.py

Nothing stays behind: most tests run inside one transaction that is rolled back, and the one that has to commit uses a schema that is
dropped again at the end. On GitHub the checks workflow starts a Postgres 16 and sets TEST_DATABASE_URL for it.
"""
import json
import os
import sys
import uuid
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402
from db import queries, sql_report, views  # noqa: E402
from monitor import charts, metrics  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

URL = os.getenv("TEST_DATABASE_URL", "")
SCHEMA = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")


def on_this_computer():
    return bool(URL) and (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS


pytestmark = pytest.mark.skipif(not on_this_computer(), reason="set TEST_DATABASE_URL to a Postgres on this computer to run the view tests")

DEFAULTS = {"source": "app", "role": "guest", "mode": "plain", "blocked": "", "cost_cents": 0, "seconds": 1, "tokens_in": 0, "tokens_out": 0,
            "calls": 1, "no_citation": False, "pii_hidden": False, "injection": False, "model": "m", "pieces": 3, "whole_pages": 0,
            "search_seconds": 0.5, "search_problem": ""}


def add(connection, **fields):
    record = dict(DEFAULTS, **fields)
    names = list(record)
    if "queries" in record:
        record["queries"] = json.dumps(record["queries"])
    marks = [("cast(:" + name + " as jsonb)") if name == "queries" else (":" + name) for name in names]
    connection.execute(text("insert into requests (" + ", ".join(names) + ") values (" + ", ".join(marks) + ")"), record)


def add_run(connection, tag, when, points, cost, questions=75, partial=False, key="correct"):
    connection.execute(text("insert into eval_runs (created_at, tag, split, partial, questions, scores, cost_cents) values (:when, :tag, 'test', :partial, :questions, cast(:scores as jsonb), :cost)"),
                       {"when": when, "tag": tag, "partial": partial, "questions": questions, "scores": json.dumps({key: {"points": points}}), "cost": cost})


def fetch(connection, name):
    assert name in views.VIEW_NAMES
    return [dict(item) for item in connection.execute(text("select * from " + name)).mappings().all()]


def sample_records():
    """Ten requests over three weeks, with a Sunday night, a Monday morning and a time zone that moves a request to the day before."""
    records = []

    def one(when, **fields):
        records.append(dict({"created_at": when, "source": "app", "mode": "plain", "blocked": "", "cost_cents": 1.0, "seconds": 2.0, "no_citation": False, "thumb": None}, **fields))

    one("2026-11-02T10:00:00+00:00", cost_cents=1.25, seconds=2.5)
    one("2026-11-03T10:00:00+00:00", cost_cents=0.75, seconds=3.5, no_citation=True, thumb=-1)
    one("2026-11-08T23:59:59+00:00", cost_cents=2.0, seconds=10.0, mode="agent", thumb=1)
    one("2026-11-09T03:00:00+05:00", cost_cents=1.0, seconds=4.0)  # 22:00 UTC on the Sunday: still the first week
    one("2026-11-09T00:00:00+00:00", cost_cents=3.0, seconds=6.0, no_citation=True)  # Monday: the second week
    one("2026-11-10T10:00:00+00:00", cost_cents=0.5, seconds=1.5, thumb=-1)
    one("2026-11-10T11:00:00+00:00", cost_cents=0.5, seconds=1.0, blocked="advice")  # blocked: not an answer
    one("2026-11-10T12:00:00+00:00", cost_cents=9.0, seconds=9.0, source="eval")  # not the public app
    one("2026-11-16T10:00:00+00:00", cost_cents=1.1, seconds=7.0, mode="agent", no_citation=True, thumb=1)
    one("2026-11-17T10:00:00+00:00", cost_cents=1.2, seconds=8.0)
    return records


def connect(prepare=None):
    engine = create_engine(dbe.normalize_url(URL))
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql("create schema pytest_views")
        connection.exec_driver_sql("set local search_path = pytest_views")
        if prepare:
            prepare(connection)
        connection.exec_driver_sql(SCHEMA)
    except BaseException:
        transaction.rollback()
        connection.close()
        engine.dispose()
        raise
    return engine, connection, transaction


def close(engine, connection, transaction):
    transaction.rollback()
    connection.close()
    engine.dispose()


@pytest.fixture
def pg():
    parts = connect()
    yield parts[1]
    close(*parts)


@pytest.fixture
def pg_api():
    """The same schema, with the two public API logins of Supabase and Supabase's habit of giving them every new table."""
    def prepare(connection):
        try:
            with connection.begin_nested():
                connection.exec_driver_sql("do $$ begin if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if; "
                                           "if not exists (select 1 from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if; end $$")
                connection.exec_driver_sql("alter default privileges in schema pytest_views grant select on tables to anon, authenticated")
        except sqlalchemy.exc.DBAPIError:
            pytest.skip("this database login may not create roles")

    parts = connect(prepare)
    yield parts[1]
    close(*parts)


# ---------- the views ----------

def test_the_schema_runs_twice_and_all_11_views_answer_on_empty_tables(pg):
    pg.exec_driver_sql(SCHEMA)  # the second run changes nothing and fails nowhere
    for name in views.VIEW_NAMES:
        assert fetch(pg, name) == [], name


def test_the_turn_2_block_refuses_to_run_before_the_turn_1_block():
    engine = create_engine(dbe.normalize_url(URL))
    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            connection.exec_driver_sql("create schema pytest_early")
            connection.exec_driver_sql("set local search_path = pytest_early")
            connection.exec_driver_sql(SCHEMA[: SCHEMA.index("-- ---------- Turn 1")])
            with pytest.raises(sqlalchemy.exc.DBAPIError) as problem:
                connection.exec_driver_sql(SCHEMA[SCHEMA.index("-- ---------- Turn 2"):])
            assert "Run the Turn 1 block" in str(problem.value)
            transaction.rollback()
    finally:
        engine.dispose()


def test_cost_per_task_is_by_day_and_mode_for_answered_app_requests_only(pg):
    for record in sample_records():
        add(pg, **record)
    found = {(str(item["day"]), item["mode"]): item for item in fetch(pg, "v_cost_per_task")}
    assert set(found) == {("2026-11-02", "plain"), ("2026-11-03", "plain"), ("2026-11-08", "agent"), ("2026-11-08", "plain"), ("2026-11-09", "plain"), ("2026-11-10", "plain"), ("2026-11-16", "agent"), ("2026-11-17", "plain")}
    assert float(found[("2026-11-10", "plain")]["avg_cents"]) == 0.5 and found[("2026-11-10", "plain")]["answers"] == 1, "the blocked request and the eval request are left out"
    expected = charts.cost_per_task(sample_records())
    assert [(str(item["day"]), item["mode"], item["answers"], float(item["avg_cents"]), float(item["total_cents"])) for item in sorted(fetch(pg, "v_cost_per_task"), key=lambda i: (str(i["day"]), i["mode"]))] == [
        (item["day"], item["mode"], item["answers"], item["avg_cents"], item["total_cents"]) for item in expected]


@pytest.mark.parametrize("count", [1, 2, 3, 19, 20, 21, 40, 57])
def test_p95_in_sql_is_the_same_number_as_the_slowest_one_in_20_of_the_dashboard(pg, count):
    times = [round(((index * 7919) % 1000) / 10, 1) for index in range(count)]
    for index, seconds in enumerate(times):
        add(pg, created_at="2026-11-02T10:00:00+00:00", seconds=seconds, mode="plain")
    found = fetch(pg, "v_latency_p95")
    assert len(found) == 1 and found[0]["answers"] == count
    assert float(found[0]["p95_seconds"]) == metrics.slowest_one_in_20(times)
    assert float(found[0]["max_seconds"]) == max(times)


def test_weekly_drift_in_sql_is_the_same_as_the_python_of_the_dashboard(pg):
    for record in sample_records():
        add(pg, **record)
    in_sql = sorted(fetch(pg, "v_weekly_drift"), key=lambda item: item["week"])
    in_python = charts.weekly_drift(sample_records())
    assert [str(item["week"]) for item in in_sql] == [item["week"] for item in in_python] == ["2026-11-02", "2026-11-09", "2026-11-16"]
    for found, wanted in zip(in_sql, in_python):
        for name in ("answers", "no_citation_per_100", "thumbs_down_per_100", "avg_cents", "p95_seconds", "no_citation_change", "p95_change", "avg_cents_change"):
            have = None if found[name] is None else float(found[name])
            assert have == wanted[name], (found["week"], name, have, wanted[name])
    assert in_python[0]["no_citation_change"] is None and in_python[1]["no_citation_change"] is not None


def test_the_other_live_views_count_what_they_say(pg):
    add(pg, created_at="2026-11-02T10:00:00+00:00", role="guest", blocked="advice", cost_cents=0)
    add(pg, created_at="2026-11-02T11:00:00+00:00", role="guest", blocked="advice", cost_cents=0)
    add(pg, created_at="2026-11-03T11:00:00+00:00", role="guest", blocked="too long " + "x" * 200)
    add(pg, created_at="2026-11-03T12:00:00+00:00", role="hr", mode="agent", cost_cents=2.0, pii_hidden=True, injection=True, failure_type="search missed", thumb=-1, no_citation=True)
    add(pg, created_at="2026-11-03T13:00:00+00:00", role="guest", cost_cents=1.0, search_problem="asked back", pieces=0, whole_pages=2, queries=["a", "b", "c"], search_seconds=1.0)
    add(pg, created_at="2026-11-03T14:00:00+00:00", role="guest", cost_cents=3.0, pieces=4, whole_pages=0, queries=["a"], search_seconds=0.5)
    add(pg, created_at="2026-11-03T15:00:00+00:00", role="guest", cost_cents=7.0, model=None)  # logged before turn 1: no model name
    add(pg, created_at="2026-11-03T16:00:00+00:00", source="check", role="guest", cost_cents=99)
    daily = {(str(item["day"]), item["source"]): item for item in fetch(pg, "v_daily_requests")}
    assert set(daily) == {("2026-11-02", "app"), ("2026-11-03", "app")}, "the write test (check) is left out"
    assert (daily[("2026-11-02", "app")]["requests"], daily[("2026-11-02", "app")]["blocked"], daily[("2026-11-03", "app")]["answered"]) == (2, 2, 4)
    reasons = {(str(item["week"]), item["reason"]): item["blocked_requests"] for item in fetch(pg, "v_block_reasons")}
    assert reasons[("2026-11-02", "advice")] == 2 and len([key for key in reasons if key[1].startswith("too long")]) == 1
    assert max(len(key[1]) for key in reasons) == 80, "a reason is cut to 80 characters"
    health = fetch(pg, "v_search_health")
    assert len(health) == 1, "the second day has only blocked requests, and the request logged before turn 1 has no model name"
    third = health[0]
    assert str(third["day"]) == "2026-11-03" and (third["answers"], third["with_problem"], third["no_pieces"]) == (3, 1, 1)
    assert (float(third["problem_per_100"]), float(third["avg_pieces"]), float(third["avg_whole_pages"]), float(third["avg_search_lines"]), float(third["avg_search_seconds"])) == (33.3, 2.33, 0.67, 1.33, 0.667)
    roles = {item["role"]: item for item in fetch(pg, "v_role_usage")}
    assert roles["guest"]["requests"] == 6 and roles["guest"]["blocked"] == 3 and float(roles["guest"]["blocked_per_100"]) == 50.0
    assert roles["hr"]["pii_hidden"] == 1 and roles["hr"]["injection_found"] == 1 and float(roles["hr"]["avg_cents"]) == 2.0
    failures = {item["failure_type"]: item for item in fetch(pg, "v_failure_types")}
    assert failures["search missed"]["thumbs_down"] == 1 and failures["search missed"]["no_citation"] == 1
    assert failures["(not written yet)"]["blocked"] == 3 and failures["(not written yet)"]["requests"] == 3


def test_the_eval_views_follow_the_scores_the_weeks_and_the_money(pg):
    add_run(pg, "base", "2026-11-03T10:00:00+00:00", 81.3, 9.5)
    add_run(pg, "part", "2026-11-04T10:00:00+00:00", 50.0, 1.2, questions=10, partial=True)
    add_run(pg, "nm", "2026-11-10T10:00:00+00:00", 70.0, 0.0, key="number_match")
    add_run(pg, "v2", "2026-11-11T10:00:00+00:00", 84.0, 9.9)
    history = {item["tag"]: item for item in fetch(pg, "v_eval_history")}
    assert [float(history[tag]["points"]) for tag in ("base", "part", "nm", "v2")] == [81.3, 50.0, 70.0, 84.0]
    drift = sorted(fetch(pg, "v_eval_drift"), key=lambda item: item["week"])
    assert [str(item["week"]) for item in drift] == ["2026-11-02", "2026-11-09"]
    assert float(drift[0]["avg_points"]) == 81.3, "the partial run is left out"
    assert float(drift[1]["avg_points"]) == 77.0 and drift[1]["runs"] == 2 and float(drift[1]["best_points"]) == 84.0
    assert float(drift[1]["change_vs_previous_week"]) == -4.3 and float(drift[1]["change_vs_first_week"]) == -4.3 and drift[0]["change_vs_previous_week"] is None
    cost = {item["tag"]: item for item in fetch(pg, "v_eval_cost")}
    assert float(cost["v2"]["cumulative_cents"]) == 20.6 and float(cost["base"]["cumulative_cents"]) == 9.5 and float(cost["part"]["cents_per_question"]) == 0.12


# ---------- who may read them ----------

def test_the_public_api_logins_cannot_read_the_views_although_every_new_table_is_open_to_them(pg_api):
    pg_api.exec_driver_sql("create table probe (x int)")
    assert pg_api.execute(text("select has_table_privilege('anon', 'pytest_views.probe', 'select')")).scalar() is True, "the setup copies Supabase: new tables are open"
    for name in views.VIEW_NAMES:
        for who in ("anon", "authenticated"):
            assert pg_api.execute(text("select has_table_privilege(:who, :view, 'select')"), {"who": who, "view": "pytest_views." + name}).scalar() is False, (name, who)


def optional_reader_sql():
    block = SCHEMA.split("-- optional-reader-start\n", 1)[1].split("-- optional-reader-end", 1)[0]
    return "\n".join(line[3:] if line.startswith("-- ") else line for line in block.splitlines()).replace("schema public", "schema pytest_views")


def test_the_optional_reader_login_can_read_the_views_and_nothing_else(pg):
    add(pg, created_at="2026-11-02T10:00:00+00:00", question="a private question", cost_cents=1.0)
    try:
        with pg.begin_nested():
            pg.exec_driver_sql(optional_reader_sql())
            pg.exec_driver_sql("set local role report_reader")
    except sqlalchemy.exc.DBAPIError:
        pytest.skip("this database login may not create roles or use them")
    assert len(fetch(pg, "v_cost_per_task")) == 1
    for statement in ("select question from requests", "select * from requests", "insert into requests (role) values ('x')", "delete from requests"):
        with pytest.raises(sqlalchemy.exc.DBAPIError) as refused:
            with pg.begin_nested():
                pg.execute(text(statement))
        assert "permission denied" in str(refused.value), statement
    pg.exec_driver_sql("reset role")


def test_the_read_only_engine_cannot_write_and_the_other_one_can():
    reader, writer = dbe.make_engine(URL), dbe.make_engine(URL, read_only=False)
    try:
        with reader.connect() as connection:
            assert connection.execute(text("select current_setting('transaction_read_only')")).scalar() == "on"
            with pytest.raises(sqlalchemy.exc.DBAPIError) as refused:
                connection.execute(text("create table pytest_readonly_should_fail (x int)"))
            assert "read-only" in str(refused.value)
        with writer.connect() as connection:
            assert connection.execute(text("select current_setting('transaction_read_only')")).scalar() == "off"
    finally:
        reader.dispose()
        writer.dispose()


def test_check_and_the_address_helpers_work_against_the_real_server():
    engine = dbe.make_engine(URL)
    try:
        ok, message = dbe.check(engine=engine)
        assert ok and message.startswith("connected (postgresql 1")
    finally:
        engine.dispose()
    broken = dbe.make_engine("postgresql+psycopg2://nobody@localhost:1/none")
    try:
        ok, message = dbe.check(engine=broken)
        assert not ok and "localhost" not in message and "nobody" not in message
    finally:
        broken.dispose()


# ---------- injection, once more, on Postgres ----------

PAYLOADS = ["'; drop table requests; --", "\" or 1=1 --", "admin' or '1'='1", "guest' union select id, answer from requests --", "1; select pg_sleep(5)", "%", "_", "\\", "\\' or 1=1 --"]


@pytest.mark.parametrize("payload", PAYLOADS)
def test_text_that_looks_like_sql_is_only_data_on_postgres(pg, payload):
    add(pg, created_at="2026-11-02T10:00:00+00:00", question="What is the dividend?")
    with Session(bind=pg, join_transaction_mode="create_savepoint") as session:
        for name in ("role", "mode", "source"):
            assert queries.recent_requests(session, **{name: payload}) == []
        assert queries.count_mentions(session, payload) == 0
        assert len(queries.recent_requests(session, role="guest")) == 1 and queries.count_mentions(session, "DIVIDEND") == 1
    assert pg.execute(text("select count(*) from requests")).scalar() == 1


# ---------- the command, end to end ----------

@pytest.fixture
def committed():
    name = "pytest_cli_" + uuid.uuid4().hex[:8]
    admin = create_engine(dbe.normalize_url(URL), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.exec_driver_sql("create schema " + name)
    seeded = create_engine(dbe.normalize_url(URL), connect_args={"options": "-c search_path=" + name})
    try:
        with seeded.begin() as connection:
            connection.exec_driver_sql(SCHEMA)
            for record in sample_records():
                add(connection, **record)
            add_run(connection, "base", "2026-11-03T10:00:00+00:00", 81.3, 9.5)
        yield name
    finally:
        seeded.dispose()
        with admin.connect() as connection:
            connection.exec_driver_sql("drop schema " + name + " cascade")
        admin.dispose()


def test_the_report_command_prints_the_views_from_a_real_postgres_in_read_only_transactions(committed, capsys):
    reader = create_engine(dbe.normalize_url(URL), connect_args={"options": "-c search_path=" + committed}, execution_options={"postgresql_readonly": True})
    try:
        assert sql_report.main([], engine=reader) == 0
        shown = capsys.readouterr().out
        assert all(name in shown for name in ("v_cost_per_task", "v_latency_p95", "v_weekly_drift", "v_eval_drift")) and "2026-11-16" in shown and "81.3" in shown
        assert sql_report.main(["--view", "v_role_usage"], engine=reader) == 0 and "guest" in capsys.readouterr().out
        assert sql_report.main(["--recent", "3", "--role", "guest"], engine=reader) == 0
        assert sql_report.main(["--mentions", "dividend"], engine=reader) == 0 and "0 logged questions" in capsys.readouterr().out
        for name in views.VIEW_NAMES:
            assert isinstance(sql_report.fetch_view(name, 5, engine=reader), list)
    finally:
        reader.dispose()
'''},
    {"path": 'tests/test_charts.py',
     "text": r'''"""Turn 2: the chart data of the dashboard (monitor\\charts.py). Plain arithmetic, no network, no key, no Streamlit.

    python -m pytest -q tests\\test_charts.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monitor import charts, metrics  # noqa: E402


def rec(when, mode="plain", cents=1.0, seconds=2.0, blocked="", no_citation=False, thumb=None, source="app"):
    return {"created_at": when, "source": source, "mode": mode, "cost_cents": cents, "seconds": seconds, "blocked": blocked, "no_citation": no_citation, "thumb": thumb}


def test_cost_per_task_is_by_day_and_mode_and_leaves_out_blocked_and_other_sources():
    records = [
        rec("2026-11-02T10:00:00+00:00", cents=1.0), rec("2026-11-02T11:00:00+00:00", cents=2.0), rec("2026-11-02T12:00:00+00:00", mode="agent", cents=4.0),
        rec("2026-11-02T13:00:00+00:00", cents=50.0, blocked="advice"), rec("2026-11-02T14:00:00+00:00", cents=60.0, source="eval"), rec("2026-11-03T10:00:00Z", cents=0.5),
    ]
    assert charts.cost_per_task(records) == [
        {"day": "2026-11-02", "mode": "agent", "answers": 1, "avg_cents": 4.0, "total_cents": 4.0},
        {"day": "2026-11-02", "mode": "plain", "answers": 2, "avg_cents": 1.5, "total_cents": 3.0},
        {"day": "2026-11-03", "mode": "plain", "answers": 1, "avg_cents": 0.5, "total_cents": 0.5},
    ]
    assert charts.cost_per_task([]) == [] and charts.p95_by_day([]) == [] and charts.weekly_drift([]) == []


def test_a_request_late_on_a_sunday_in_another_time_zone_counts_on_the_utc_day():
    moved = rec("2026-11-09T03:00:00+05:00")  # 22:00 UTC on Sunday the 8th
    assert charts.cost_per_task([moved])[0]["day"] == "2026-11-08" and charts.weekly_drift([moved])[0]["week"] == "2026-11-02"
    assert charts.weekly_drift([rec("2026-11-09T00:00:00+00:00")])[0]["week"] == "2026-11-09"


def test_the_slowest_one_in_20_is_the_same_rule_as_the_tile_on_the_dashboard():
    times = [float(number) for number in (5, 1, 9, 3, 7, 2, 8, 4, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)]
    records = [rec("2026-11-02T10:00:00+00:00", seconds=seconds) for seconds in times]
    assert charts.p95_by_day(records) == [{"day": "2026-11-02", "mode": "plain", "answers": 20, "p95_seconds": metrics.slowest_one_in_20(times)}]
    assert metrics.slowest_one_in_20(times) == 19.0


def test_rounding_is_half_up_like_postgres_and_not_to_the_even_number():
    assert charts.per_100(1, 16) == 6.3 and charts.per_100(1, 8) == 12.5 and charts.per_100(0, 5) == 0.0 and charts.per_100(1, 0) is None
    assert charts.average([0.25, 0.26], 1) == 0.3 and charts.average([], 2) is None and charts.average([None, 1], 1) == 0.5
    assert charts.change(0.15432, 0.1) == 0.05432 and charts.change(None, 1) is None and charts.change(1, None) is None


def test_weekly_drift_has_one_entry_per_week_with_the_change_against_the_week_before():
    records = [
        rec("2026-11-02T10:00:00+00:00", cents=1.0, seconds=2.0), rec("2026-11-03T10:00:00+00:00", cents=2.0, seconds=4.0, no_citation=True, thumb=-1),
        rec("2026-11-04T10:00:00+00:00", cents=1.0, seconds=3.0, thumb=1), rec("2026-11-05T10:00:00+00:00", cents=1.0, seconds=1.0),
        rec("2026-11-17T10:00:00+00:00", cents=3.0, seconds=8.0, no_citation=True), rec("2026-11-18T10:00:00+00:00", cents=3.0, seconds=6.0),
        rec("2026-11-18T11:00:00+00:00", cents=9.0, seconds=60.0, blocked="advice"),
    ]
    first, second = charts.weekly_drift(records)
    assert first == {"week": "2026-11-02", "answers": 4, "no_citation_per_100": 25.0, "thumbs_down_per_100": 50.0, "avg_cents": 1.25, "p95_seconds": 4.0,
                     "no_citation_change": None, "p95_change": None, "avg_cents_change": None}
    assert second == {"week": "2026-11-16", "answers": 2, "no_citation_per_100": 50.0, "thumbs_down_per_100": None, "avg_cents": 3.0, "p95_seconds": 8.0,
                      "no_citation_change": 25.0, "p95_change": 4.0, "avg_cents_change": 1.75}, "the week with no traffic in between is skipped, and the blocked request is left out"


def test_the_wide_shape_is_what_the_streamlit_charts_take():
    long = [{"day": "2026-11-03", "mode": "plain", "v": 2.0}, {"day": "2026-11-02", "mode": "agent", "v": 4.0}, {"day": "2026-11-02", "mode": "plain", "v": 1.0}]
    assert charts.wide(long, "day", "mode", "v") == {"day": ["2026-11-02", "2026-11-03"], "agent": [4.0, None], "plain": [1.0, 2.0]}
    assert charts.wide([], "day", "mode", "v") == {"day": []}
'''},
    {"path": 'tests/test_sql_pages.py',
     "text": r'''"""Turn 2: the SQL report page, and the trend tiles and charts that were added to the dashboard, run headless with Streamlit's own test runner.
No network and no key. Needs streamlit and sqlalchemy (each test is skipped without them).

    python -m pytest -q tests\\test_sql_pages.py
"""
import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("sqlalchemy")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import streamlit as st  # noqa: E402
from db import sql_report  # noqa: E402
from db.engine import DatabaseError  # noqa: E402
from db.views import LIVE_VIEWS, VIEW_NAMES  # noqa: E402
from monitor import store  # noqa: E402

PAGE, BOARD = str(ROOT / "app" / "sql_report_page.py"), str(ROOT / "app" / "dashboard.py")

FAKE = {
    "v_cost_per_task": [{"day": "2026-11-09", "mode": "plain", "answers": 2, "avg_cents": 2.0}, {"day": "2026-11-09", "mode": "agent", "answers": 2, "avg_cents": 4.0},
                        {"day": "2026-11-02", "mode": "plain", "answers": 3, "avg_cents": 1.5}],
    "v_latency_p95": [{"day": "2026-11-09", "mode": "plain", "p95_seconds": 5.5}, {"day": "2026-11-09", "mode": "agent", "p95_seconds": 12.0}, {"day": "2026-11-02", "mode": "plain", "p95_seconds": 4.0}],
    "v_weekly_drift": [{"week": "2026-11-09", "no_citation_per_100": 10.0, "thumbs_down_per_100": None, "no_citation_change": -5.0}, {"week": "2026-11-02", "no_citation_per_100": 15.0, "thumbs_down_per_100": 20.0, "no_citation_change": None}],
    "v_eval_drift": [{"week": "2026-11-09", "avg_points": 84.0, "change_vs_previous_week": 2.7}, {"week": "2026-11-02", "avg_points": 81.3, "change_vs_previous_week": None}],
}


@pytest.fixture(autouse=True)
def fresh_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_page():
    return AppTest.from_file(PAGE, default_timeout=30).run()


def test_without_database_url_the_page_still_shows_the_sql_of_all_11_views(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)
    at = run_page()
    assert not at.exception and "DATABASE_URL is not set" in at.info[0].value
    assert len(at.expander) == 11 and not at.metric and not at.dataframe
    assert "create or replace view v_daily_requests as" in at.expander[0].code[0].value


def test_with_data_the_page_shows_four_tiles_the_charts_and_a_table_and_the_sql_for_every_view(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://x@localhost/x", raising=False)
    monkeypatch.setattr(sql_report, "fetch_view", lambda name, limit=60, engine=None: FAKE.get(name, [{"a": 1}]))
    at = run_page()
    assert not at.exception and not at.warning
    assert [item.label for item in at.metric][0].startswith("Cost per answer") and len(at.metric) == 4
    assert at.metric[0].value == "3.0000", "two plain answers at 2 cents and two agent answers at 4 cents on the latest day"
    assert at.metric[1].value == "12.0" and at.metric[2].value == "10.0" and at.metric[2].delta == "-5.0" and at.metric[3].value == "84.0"
    assert len(at.tabs) == 2 and len(at.dataframe) == 11 and len(at.expander) == 11
    assert len([item for item in at.main if "chart" in item.type]) == 4


def test_a_database_problem_is_shown_as_a_short_phrase_and_the_sql_is_still_there(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://x@db.example.com/x", raising=False)

    def broken(name, limit=60, engine=None):
        raise DatabaseError("the database did not answer in time")

    monkeypatch.setattr(sql_report, "fetch_view", broken)
    at = run_page()
    assert not at.exception and "the database did not answer in time" in at.warning[0].value
    assert "example" not in at.warning[0].value and len(at.expander) == 11 and not at.metric


def test_the_app_lists_the_page_third_and_every_view_has_a_title():
    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert source.index("dashboard.py") < source.index("sql_report_page.py") and 'title="SQL report"' in source
    assert (ROOT / "app" / "sql_report_page.py").is_file() and len(VIEW_NAMES) == 11 and len(LIVE_VIEWS) == 8


def test_the_dashboard_shows_trend_tiles_and_charts_when_the_log_has_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "empty")
    client = store.get_client()
    now = store.now_utc()
    for index, (days_ago, cents, seconds, no_citation) in enumerate([(2, 1.0, 3.0, False), (3, 2.0, 5.0, True), (9, 1.0, 2.0, False), (10, 3.0, 4.0, False), (16, 2.0, 6.0, True)]):
        client.insert(store.REQUESTS, {"source": "app", "role": "guest", "mode": "agent" if index % 2 else "plain", "blocked": "", "cost_cents": cents, "seconds": seconds,
                                       "no_citation": no_citation, "created_at": store.iso(now - timedelta(days=days_ago, minutes=index))})
    at = AppTest.from_file(BOARD, default_timeout=30).run()
    assert not at.exception
    assert "Trends (last 8 weeks, UTC)" in [item.value for item in at.subheader]
    labels = [item.label for item in at.metric]
    assert any(label.startswith("Cost per answer, latest week") for label in labels) and any(label.startswith("Slowest 1 in 20, latest week") for label in labels)
    assert len([item for item in at.main if "chart" in item.type]) == 3


def test_the_dashboard_without_a_log_has_no_trend_section(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "empty")
    at = AppTest.from_file(BOARD, default_timeout=30).run()
    assert not at.exception and "Trends (last 8 weeks, UTC)" not in [item.value for item in at.subheader]
'''},
]

NEXT = ['Install the two new libraries: python -m pip install -r requirements.txt',
 "Supabase: open db\\schema.sql, copy the block under 'Turn 2' (after the Turn 1 block), paste it in the SQL Editor and press Run (once; safe to run "
 'twice).',
 'Put DATABASE_URL in .env: Supabase, Project Settings, Database, Connection string (the whole text, with your password). Then: python -m db.engine '
 'and python -m db.sql_report',
 'Before DATABASE_URL goes into the app Secrets online: make the read-only login (the optional block at the end of the Turn 2 SQL) and use that '
 'login in it.',
 'Optional, a real Postgres on your computer for the view tests: set TEST_DATABASE_URL, then python -m pytest -q tests\\test_db_views.py (on GitHub '
 'it runs by itself).',
 'Look at the change with git diff. Commit and push only when you decide. This patch never pushes.']

PAID = None


# ---------------------------------------------------------------------------------------------
# The engine. It is the same in the four patch files; only the part above it differs.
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


def restore(manifest, force=False):
    """Put the backed-up files back and remove the files this patch made. Returns notes about what was left alone."""
    notes = []
    shas = manifest.get("sha", {})
    for rel in manifest.get("modified", []):
        saved, target = BACKUP / rel, ROOT / rel
        if not saved.exists():
            notes.append("%s: no backup found, left as it is." % rel)
            continue
        original = saved.read_bytes()
        if target.exists() and not force:
            now = target.read_bytes()
            if now != original and shas.get(rel) and sha_of(now) != shas[rel]:
                notes.append("%s: you changed it after the patch, so I left it (add --force to put the old version back anyway)." % rel)
                continue
        target.write_bytes(original)
    for rel in manifest.get("created", []):
        target = ROOT / rel
        if not target.exists():
            continue
        if not force and shas.get(rel) and sha_of(target.read_bytes()) != shas[rel]:
            notes.append("%s: you changed it after the patch, so I left it (add --force to remove it anyway)." % rel)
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
    notes = restore(manifest, force=force)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    BACKUP.rename(BACKUP.with_name("turn%d_undone_%s" % (TURN, stamp)))
    say("Turn %d is undone: %d file(s) put back, %d file(s) removed." % (TURN, len(manifest.get("modified", [])), len(manifest.get("created", []))))
    for note in notes:
        say("  " + note)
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
