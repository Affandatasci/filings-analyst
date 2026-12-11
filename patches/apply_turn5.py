#!/usr/bin/env python3
# apply_turn5.py: repairs, a push list, the SQL lab (six SQL files and two Python labs) and a check of the Supabase key before RLS is switched on
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn5.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn5.py --check      say what would change, write nothing
#     python patches\apply_turn5.py --undo       put everything back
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
TURN = 5
TITLE = 'repairs, a push list, the SQL lab (six SQL files and two Python labs) and a check of the Supabase key before RLS is switched on'
INTRO = ['1. db\\filings_lab.sql to db\\write_lab.sql: six SQL labs on your own filings (tables and keys, text search, functions and views, hybrid search, '
 'JSON, writes and rollbacks). They build only the schema lab; the real tables are only read.',
 '2. db\\psycopg2_lab.py and db\\sqlalchemy_lab.py: the same ideas from Python, eight steps each, on small tables in the schema lab. --clean drops '
 'them again.',
 '3. db\\sql_report.py --security: says which kind of Supabase key is in .env (it never prints the key) and whether switching RLS on for requests '
 'and eval_runs is safe for the app.',
 '4. scripts\\push_list.py: what is changed and not in Git yet, by turn, and what the commit guard would stop. It only reads: it never adds, commits '
 'or pushes.',
 '5. Repairs: two page tests are skipped when psycopg2 is missing, three test files show the PowerShell line for TEST_DATABASE_URL, .gitignore skips '
 'empty .db files, the README cost, the reranker note and the patches folder are corrected.',
 '6. tests\\test_sql_lab.py tests all of it. The Postgres tests run only on a Postgres on this computer (TEST_DATABASE_URL) and are skipped '
 'otherwise; the vector parts run where pgvector is installed. The pgvector job on GitHub runs the file too.']

REQUIRES = [
    ('db/pgvector_read.py', r'''def read_page''', 'Turn 5 needs turn 4 first: the pgvector backend is missing. Run python patches\\apply_turn4.py first (and turns 1 to 3 before it).'),
    ('db/sql_report.py', r'''def fetch_view''', 'Turn 5 needs turn 2 first: the SQL report is missing. Run python patches\\apply_turn2.py first.'),
    ('tests/test_sql_pages.py', r'''def test_with_data_the_page_shows_four_tiles''', 'Turn 5 needs turn 2 first: its page tests are missing. Run python patches\\apply_turn2.py first.'),
]

EDITS = [
    {"id": 'sql_report: the usage line', "path": 'db/sql_report.py',
     "old": r'''    python -m db.sql_report --check                 does DATABASE_URL work
''',
     "new": r'''    python -m db.sql_report --check                 does DATABASE_URL work
    python -m db.sql_report --security              is it safe to switch RLS on for requests and eval_runs? (turn 5; it never prints a key)
'''},
    {"id": 'sql_report: the imports', "path": 'db/sql_report.py',
     "old": r'''import argparse
import sys
from pathlib import Path
''',
     "new": r'''import argparse
import base64
import json
import sys
from pathlib import Path
'''},
    {"id": 'sql_report: config', "path": 'db/sql_report.py',
     "old": r'''from db import queries  # noqa: E402
''',
     "new": r'''import config  # noqa: E402
from db import queries  # noqa: E402
'''},
    {"id": 'sql_report: text', "path": 'db/sql_report.py',
     "old": r'''from db.views import TITLES, VIEW_NAMES, view_sources  # noqa: E402
''',
     "new": r'''from db.views import TITLES, VIEW_NAMES, view_sources  # noqa: E402
from sqlalchemy import text  # noqa: E402
'''},
    {"id": 'sql_report: the key check', "path": 'db/sql_report.py',
     "old": r'''def show(value):
''',
     "new": r'''# ---------- turn 5: is it safe to click Enable RLS on requests and eval_runs? ----------
# The app writes its request log through the Supabase API with SUPABASE_KEY (monitor/store.py). A key of the kind service_role (or a secret key)
# ignores RLS, so switching RLS on cannot stop the log. A key of the kind anon (or a publishable key) obeys RLS: with RLS on and no policy every
# write of the log would be refused. So the answer depends on the KIND of the key. Only the kind is looked at and shown, never the key itself.

SUPABASE_KEY_ROLES = {"service_role": ("a service_role key", True), "anon": ("an anon key", False)}
SECURITY_TABLES = ("requests", "eval_runs", "filing_chunks")

# Two fixed statements that only read the catalog of Postgres. Nothing typed anywhere becomes part of them.
LOGIN_SQL = text("select current_user as login, coalesce((select rolsuper or rolbypassrls from pg_roles where rolname = current_user), false) as login_bypasses")
TABLES_SQL = text(
    "select c.relname as table_name, c.relrowsecurity as rls_on, "
    "case when exists (select 1 from pg_roles where rolname = 'anon') then has_table_privilege('anon', c.oid, 'select') else false end as anon_can_read "
    "from pg_class c join pg_namespace n on n.oid = c.relnamespace "
    "where n.nspname = 'public' and c.relkind in ('r', 'p') and c.relname in ('requests', 'eval_runs', 'filing_chunks') "
    "order by c.relname"
)


def key_kind(key):
    """(what kind of key it is, whether it ignores RLS). The second is True, False, or None when it cannot be told. The key itself is never returned."""
    key = (key or "").strip()
    if not key:
        return "not set", None
    if key.startswith("sb_secret_"):
        return "a secret key", True
    if key.startswith("sb_publishable_"):
        return "a publishable key", False
    parts = key.split(".")
    if len(parts) == 3:  # the older keys are JWTs: the middle part says which Postgres role the key logs in as
        try:
            payload = json.loads(base64.urlsafe_b64decode(parts[1] + "==="))
        except (ValueError, TypeError):
            payload = None
        role = payload.get("role") if isinstance(payload, dict) else None
        if isinstance(role, str) and role in SUPABASE_KEY_ROLES:
            return SUPABASE_KEY_ROLES[role]
    return "a key of an unknown kind", None


def security_facts(connection):
    """What the database says: the login and whether it ignores RLS, and for each of the three tables of this project in the schema public whether RLS is on
    and whether the role anon may read it. It only reads."""
    login = connection.execute(LOGIN_SQL).mappings().one()
    tables = [dict(item) for item in connection.execute(TABLES_SQL).mappings().all()]
    return {"postgres": True, "login": login["login"], "login_bypasses": bool(login["login_bypasses"]), "tables": tables}


def security_check(engine=None, key=None):
    """The facts behind security_lines. The kind of the key needs no database. With no engine the tables are not looked at (postgres is None)."""
    label, bypasses = key_kind(getattr(config, "SUPABASE_KEY", None) if key is None else key)
    facts = {"key_kind": label, "key_bypasses": bypasses, "postgres": None, "login": None, "login_bypasses": None, "tables": []}
    if engine is None:
        return facts
    if engine.dialect.name != "postgresql":
        facts["postgres"] = False
        return facts
    with engine.connect() as connection:
        facts.update(security_facts(connection))
    return facts


def security_lines(facts):
    """The plain sentences of the check, as a list of lines."""
    kind, bypasses = facts["key_kind"], facts["key_bypasses"]
    lines = ["Supabase key (SUPABASE_KEY): " + kind + "."]
    if kind == "not set":
        lines.append("SUPABASE_KEY is not set here, so the app writes its request log to local files and does not call Supabase from this computer.")
    elif bypasses is True:
        lines.append("This key ignores RLS, so switching RLS on for requests and eval_runs is safe for the app: it keeps writing its log.")
    elif bypasses is False:
        lines.append("Do NOT switch RLS on for requests or eval_runs yet. This key obeys RLS, and with RLS on and no policy every write of the log would be refused.")
        lines.append("First put a service_role key or a secret key (it starts with sb_secret_) in SUPABASE_KEY (Supabase: Project Settings, API Keys), then run this check again.")
    else:
        lines.append("I cannot say whether this key ignores RLS (I know the kinds service_role, anon, secret and publishable), so I cannot say that switching RLS on is safe.")
    if kind != "not set":
        lines.append("This is the key on this computer (.env). The online app reads its own copy in the Secrets box: it must be the same kind.")
    if facts["postgres"] is None:
        lines.append("DATABASE_URL is not set, so the tables and the database login were not looked at.")
        return lines
    if not facts["postgres"]:
        lines.append("The database in DATABASE_URL is not Postgres, so the tables and the database login were not looked at.")
        return lines
    lines.append("Database login (DATABASE_URL): the role " + str(facts["login"]) + (" ignores RLS." if facts["login_bypasses"] else " obeys RLS."))
    for item in facts["tables"]:
        lines.append("  " + item["table_name"] + ": RLS is " + ("on" if item["rls_on"] else "off") + ", the role anon " + ("can" if item["anon_can_read"] else "cannot") + " read it.")
    found = [item["table_name"] for item in facts["tables"]]
    gone = [name for name in SECURITY_TABLES if name not in found]
    if gone:
        lines.append("Not found in the schema public of this database: " + ", ".join(gone) + ".")
    for item in facts["tables"]:
        if not item["rls_on"] and item["anon_can_read"]:
            lines.append("WARNING: " + item["table_name"] + " can be read with the anon key (RLS is off and anon may select). The anon key is meant to be public, so treat the table as open.")
        if item["rls_on"] and bypasses is False and item["table_name"] != "filing_chunks":
            lines.append("WARNING: RLS is on for " + item["table_name"] + " and the key in SUPABASE_KEY obeys RLS, so writes to it are refused unless a policy allows them.")
    if not facts["login_bypasses"]:
        lines.append("WARNING: the database login obeys RLS, so RLS on a table would also hide it from the SQL report and from the pgvector search.")
    off = [item["table_name"] for item in facts["tables"] if not item["rls_on"] and item["table_name"] in ("requests", "eval_runs")]
    if bypasses is True and off:
        lines.append("To switch it on: Supabase, Table Editor, " + " and ".join(off) + ", Enable RLS. Add no policy: with none, anon and authenticated see nothing. Then run this check again.")
    return lines


def run_security(engine=None):
    """Print the key check. 0 when it ran, 1 for a database problem, 2 when DATABASE_URL is missing (the part about the key is still printed)."""
    if engine is None and not database_url():
        print("\n".join(security_lines(security_check(None))))
        return 2
    try:
        facts = security_check(engine or get_engine())
    except DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001
        print("PROBLEM: " + describe_error(err))
        return 1
    print("\n".join(security_lines(facts)))
    return 0


def show(value):
'''},
    {"id": 'sql_report: --security', "path": 'db/sql_report.py',
     "old": r'''    pick.add_argument("--check", action="store_true", help="does DATABASE_URL work")
''',
     "new": r'''    pick.add_argument("--check", action="store_true", help="does DATABASE_URL work")
    pick.add_argument("--security", action="store_true", help="is it safe to switch RLS on for requests and eval_runs? (reads the kind of the key, never prints it)")
'''},
    {"id": 'sql_report: run --security', "path": 'db/sql_report.py',
     "old": r'''    if engine is None and not database_url():
        print("DATABASE_URL is not set. Supabase:''',
     "new": r'''    if args.security:  # turn 5: the key check, the part about the key needs no database
        return run_security(engine)

    if engine is None and not database_url():
        print("DATABASE_URL is not set. Supabase:'''},
    {"id": 'sql_report_page: the lab list', "path": 'app/sql_report_page.py',
     "old": r'''if __name__ == "__main__":  # a Streamlit page runs as __main__; an import (the tests) does not start the page
    page()''',
     "new": r'''LAB = (  # turn 5: the SQL lab, in the order to run it
    ("db/filings_lab.sql", "three linked tables with keys, joins, grouping, ranks and EXPLAIN"),
    ("db/text_search_lab.sql", "ILIKE against full text search, ranking and a GIN index"),
    ("db/functions_lab.sql", "functions, a view and a materialized view, and a similarity cut-off (needs pgvector)"),
    ("db/hybrid_lab.sql", "keyword search and meaning search fused into one list (needs pgvector)"),
    ("db/jsonb_lab.sql", "the citations in the request log: count, unpack, join and index JSON"),
    ("db/write_lab.sql", "upsert, RETURNING, constraints, cascades, truncate and a rolled back transaction"),
    ("db/psycopg2_lab.py", "the same ideas from Python with psycopg2: bound values, cursors, errors, commit and rollback"),
    ("db/sqlalchemy_lab.py", "the same ideas with SQLAlchemy: Core, the ORM, what is sent to the database, the unit of work"),
)


def lab_list():
    """Turn 5: the SQL lab as a plain list below the report. Static text: it reads nothing and shows no number."""
    st.subheader("The SQL lab")
    st.caption("Six SQL files and two Python files that I wrote to learn Postgres on my own filings. They build and change only a schema called lab, never the real tables.")
    st.markdown("\n".join(f"- `{name}`: {what}" for name, what in LAB))


if __name__ == "__main__":  # a Streamlit page runs as __main__; an import (the tests) does not start the page
    page()
    lab_list()'''},
    {"id": 'test_sql_pages: psycopg2 present or not', "path": 'tests/test_sql_pages.py',
     "old": r'''PAGE, BOARD = str(ROOT / "app" / "sql_report_page.py"), str(ROOT / "app" / "dashboard.py")
''',
     "new": r'''PAGE, BOARD = str(ROOT / "app" / "sql_report_page.py"), str(ROOT / "app" / "dashboard.py")

try:
    import psycopg2  # noqa: F401

    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False
needs_psycopg2 = pytest.mark.skipif(not HAS_PSYCOPG2, reason="psycopg2 is not installed (pip install -r requirements.txt)")
'''},
    {"id": 'test_sql_pages: the data test', "path": 'tests/test_sql_pages.py',
     "old": r'''def test_with_data_the_page_shows_four_tiles_the_charts_and_a_table_and_the_sql_for_every_view(monkeypatch):
''',
     "new": r'''@needs_psycopg2
def test_with_data_the_page_shows_four_tiles_the_charts_and_a_table_and_the_sql_for_every_view(monkeypatch):
'''},
    {"id": 'test_sql_pages: the problem test', "path": 'tests/test_sql_pages.py',
     "old": r'''def test_a_database_problem_is_shown_as_a_short_phrase_and_the_sql_is_still_there(monkeypatch):
''',
     "new": r'''@needs_psycopg2
def test_a_database_problem_is_shown_as_a_short_phrase_and_the_sql_is_still_there(monkeypatch):
'''},
    {"id": 'test_db_views: the PowerShell line', "path": 'tests/test_db_views.py',
     "old": r'''    set TEST_DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/postgres        (Windows; your own local Postgres)
''',
     "new": r'''    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
'''},
    {"id": 'test_pgvector: the PowerShell line', "path": 'tests/test_pgvector.py',
     "old": r'''    set TEST_DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/postgres        (Windows; your own local Postgres)
''',
     "new": r'''    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
'''},
    {"id": 'test_sql_practice: the PowerShell line', "path": 'tests/test_sql_practice.py',
     "old": r'''    set TEST_DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/postgres        (Windows; your own local Postgres)
''',
     "new": r'''    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'        (PowerShell; your own local Postgres)
'''},
    {"id": 'checks.yml: the SQL lab in the pgvector job', "path": '.github/workflows/checks.yml',
     "old": r'''        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py tests/test_search_backend.py
''',
     "new": r'''        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py tests/test_search_backend.py tests/test_sql_lab.py
'''},
    {"id": 'checks.yml: the step name', "path": '.github/workflows/checks.yml',
     "old": r'''      - name: The vector tests, the SQL practice and the views on a Postgres with pgvector
''',
     "new": r'''      - name: The vector tests, the SQL practice, the views and the SQL lab on a Postgres with pgvector
'''},
    {"id": 'README: the cost', "path": 'README.md',
     "old": r'''has cost 48.3 US cents of Claude calls so far''',
     "new": r'''has cost 49.4 US cents of Claude calls so far'''},
    {"id": 'README: no reranker', "path": 'README.md',
     "old": r'''| 63 against 66 | the first (v2) |
''',
     "new": r'''| 63 against 66 | the first (v2) |

I did not build a reranker (a second model that puts the best pieces in a new order). With the best 5 pieces the right page is already found for 66 of the 85 questions, and even a perfect reranker that looked at the best 20 pieces could reach 72 of 85 at most, 6 more. That is too little to pay for a second model. `python -m evals.rerank_test` prints the count.
'''},
    {"id": 'README: the SQL lab', "path": 'README.md',
     "old": r'''

## Run it yourself
''',
     "new": r'''
- **A SQL lab and a key check:** six SQL files for a Supabase schema called `lab`, so the real tables are never touched (`db/filings_lab.sql`, then text search, functions and views, hybrid search, JSON and writes with rollbacks), the same ideas from Python with psycopg2 and with SQLAlchemy (`python -m db.psycopg2_lab`, `python -m db.sqlalchemy_lab`), and `python -m db.sql_report --security`. That last one tells the kind of the Supabase key in `.env` (it never prints the key) and says whether switching RLS on for the log tables is safe for the app, because a key of the kind anon would be locked out of its own log. `tests/test_sql_lab.py` runs all of it on a Postgres on this computer.

## Run it yourself
'''},
    {"id": 'README: the db folder', "path": 'README.md',
     "old": r'''the 16 practice queries in `practice.sql`) and the SQLAlchemy and psycopg2 code (`python -m db.sql_report`, `db.pgvector`, `db.practice`)''',
     "new": r'''the 16 practice queries in `practice.sql`, the six SQL lab files from `filings_lab.sql` to `write_lab.sql`) and the SQLAlchemy and psycopg2 code (`python -m db.sql_report`, `db.pgvector`, `db.practice`, `db.psycopg2_lab`, `db.sqlalchemy_lab`)'''},
    {"id": 'README: the scripts folder', "path": 'README.md',
     "old": r'''- `scripts/` downloading the PDFs, the fake bait files, index checks, the score check that CI runs
''',
     "new": r'''- `scripts/` downloading the PDFs, the fake bait files, index checks, the score check that CI runs, the commit guard, and `push_list.py` (what is changed and not in Git yet, by turn; it only reads)
'''},
    {"id": 'README: the patches folder', "path": 'README.md',
     "old": r'''- `apply_*.py` one file patchers I used to change the project in one step; each makes a backup first and has an `--undo`
''',
     "new": r'''- `patches/` the one file patchers (`apply_turn1.py` and so on) that I used to change the project in one step; each makes a backup first and has an `--undo`
'''},
]

APPENDS = [
    {"id": '.gitignore: the empty SQLite files', "path": '.gitignore', "marker": r'''*.db''',
     "text": r'''
# Turn 5: empty SQLite files that a practice script can leave in the project folder
*.db
'''},
]

REPLACES = [
]

NEW_FILES = [
    {"path": 'db/filings_lab.sql',
     "text": r'''-- Turn 5, SQL lab 1 of 6: your filings as three linked tables (companies, filings, pieces). Safe to run twice.
--
-- How to run it: Supabase, SQL Editor, New query, paste this whole file, press Run once (part 1 builds the tables). Then paste or highlight one
-- exercise at a time and press Run: the editor runs only the highlighted text and shows the result of the last statement. psql works too.
-- The editor may ask you to confirm because the file contains DROP. Every DROP and every write here starts with lab. : the file only builds
-- and changes its own schema called lab. Your real tables (requests, eval_runs, filing_chunks) and your practice schema are only read, never changed.
-- The order of the six labs: filings_lab, text_search_lab, functions_lab, hybrid_lab, jsonb_lab, write_lab (each one says what it needs first).
-- No percent sign and no character outside ASCII in this file: the database driver reads a percent sign as a marker.
-- Your numbers at the end of part 1 should be companies 27, filings 57, pieces 11164, the same as your practice schema.

-- ===== Part 1: build the three tables from filing_chunks (run this part in one go)
create schema if not exists lab;

drop table if exists lab.pieces cascade;
drop table if exists lab.filings cascade;
drop table if exists lab.companies cascade;

create table lab.companies (
  id    integer generated always as identity primary key,
  name  text not null unique
);

create table lab.filings (
  id          integer generated always as identity primary key,
  company_id  integer not null references lab.companies (id),
  doc         text not null unique,
  year        integer not null,
  period      text not null default '',
  type        text not null default '',
  access      text not null default ''
);

create table lab.pieces (
  point_id   text primary key,
  filing_id  integer not null references lab.filings (id),
  page       integer not null,
  piece      integer not null,
  text       text not null
);

-- A foreign key does not make an index by itself. These two make the joins below fast.
create index lab_filings_company_idx on lab.filings (company_id);
create index lab_pieces_filing_idx on lab.pieces (filing_id);

insert into lab.companies (name)
select distinct coalesce(nullif(company, ''), 'unknown')
from filing_chunks
order by 1;

insert into lab.filings (company_id, doc, year, period, type, access)
select c.id, f.doc, f.year, f.period, f.type, f.access
from (
  select doc,
         min(coalesce(nullif(company, ''), 'unknown')) as company,
         min(year) as year,
         min(period) as period,
         min(type) as type,
         min(access) as access
  from filing_chunks
  where doc <> ''
  group by doc
) as f
join lab.companies c on c.name = f.company
order by f.doc;

insert into lab.pieces (point_id, filing_id, page, piece, text)
select p.point_id, f.id, p.page, p.piece, p.text
from filing_chunks p
join lab.filings f on f.doc = p.doc;

analyze lab.companies;
analyze lab.filings;
analyze lab.pieces;

select (select count(*) from lab.companies) as companies,
       (select count(*) from lab.filings) as filings,
       (select count(*) from lab.pieces) as pieces;

-- ===== Part 2: ten exercises. Each one stands alone, so run them one at a time.

-- 1. Join and group by: how many pieces and filings does each company have? (three tables, two joins)
select c.name as company, count(distinct f.id) as filings, count(*) as pieces
from lab.companies c
join lab.filings f on f.company_id = c.id
join lab.pieces p on p.filing_id = f.id
group by c.name
order by pieces desc, company
limit 10;

-- 2. HAVING filters after the grouping (WHERE filters before it): companies that have filings in more than one year
select c.name as company, count(distinct f.year) as years, min(f.year) as first_year, max(f.year) as last_year
from lab.companies c
join lab.filings f on f.company_id = c.id
group by c.name
having count(distinct f.year) > 1
order by years desc, company;

-- 3. CASE turns a number into a label: the length of a piece in three bands
select case when length(text) < 800 then 'short'
            when length(text) < 1600 then 'medium'
            else 'long' end as band,
       count(*) as pieces
from lab.pieces
group by 1
order by 2 desc;

-- 4. An anti join: filings that have no piece (a left join that keeps only the empty side). The answer should be no record at all.
select f.doc
from lab.filings f
left join lab.pieces p on p.filing_id = f.id
where p.point_id is null;

-- 5. The same question with NOT EXISTS, usually the clearer way to say "has none"
select f.doc
from lab.filings f
where not exists (select 1 from lab.pieces p where p.filing_id = f.id);

-- 6. A window function keeps every record and adds a rank: each company's filings, ranked by their number of pieces
select company, doc, pieces, rank() over (partition by company order by pieces desc) as rank_in_company
from (
  select c.name as company, f.doc, count(*) as pieces
  from lab.companies c
  join lab.filings f on f.company_id = c.id
  join lab.pieces p on p.filing_id = f.id
  group by c.name, f.doc
) as per_filing
order by company, rank_in_company, doc
limit 20;

-- 7. A CTE (WITH) names a step, and a window over the whole result gives a running share: the biggest companies first
with per_company as (
  select c.name as company, count(*) as pieces
  from lab.companies c
  join lab.filings f on f.company_id = c.id
  join lab.pieces p on p.filing_id = f.id
  group by c.name
)
select company, pieces,
       round(100.0 * sum(pieces) over (order by pieces desc, company) / sum(pieces) over (), 1) as running_share
from per_company
order by pieces desc, company
limit 10;

-- 8. The five longest pieces and where they sit (page and filing): a join with ORDER BY and LIMIT
select f.doc, p.page, p.piece, length(p.text) as characters
from lab.pieces p
join lab.filings f on f.id = p.filing_id
order by characters desc, f.doc, p.page, p.piece
limit 5;

-- 9. Constraints say no. The block tries three forbidden things and writes the answer of the database into lab.lesson_log.
--    The first one is the error you saw on practice.companies: SQLSTATE 23503, a foreign key violation. The error is the lesson.
drop table if exists lab.lesson_log;
create table lab.lesson_log (step integer, tried text, answer text);

do $$
begin
  begin
    delete from lab.companies where id = (select min(id) from lab.companies);
    insert into lab.lesson_log values (1, 'delete a company that still has filings', 'it worked (not expected)');
  exception when foreign_key_violation then
    insert into lab.lesson_log values (1, 'delete a company that still has filings', 'refused: foreign key violation');
  end;
  begin
    insert into lab.companies (name) select name from lab.companies limit 1;
    insert into lab.lesson_log values (2, 'add a company name that exists already', 'it worked (not expected)');
  exception when unique_violation then
    insert into lab.lesson_log values (2, 'add a company name that exists already', 'refused: unique violation');
  end;
  begin
    insert into lab.filings (company_id, doc, year) values (null, 'no_company_doc', 2020);
    insert into lab.lesson_log values (3, 'add a filing without a company', 'it worked (not expected)');
  exception when not_null_violation then
    insert into lab.lesson_log values (3, 'add a filing without a company', 'refused: not null violation');
  end;
end
$$;

select step, tried, answer from lab.lesson_log order by step;

-- 10. The plan: how Postgres runs exercise 1. Read it from the inside out. Look for Hash Join, Seq Scan and Index Scan, and the times.
explain analyze
select c.name, count(*)
from lab.companies c
join lab.filings f on f.company_id = c.id
join lab.pieces p on p.filing_id = f.id
group by c.name;
'''},
    {"path": 'db/text_search_lab.sql',
     "text": r'''-- Turn 5, SQL lab 2 of 6: finding words in the pieces. ILIKE first, then full text search with a GIN index. Safe to run twice.
--
-- Needs filings_lab.sql first (it reads lab.pieces and lab.filings). Same rules as lab 1: everything is built in the schema lab, nothing else
-- is changed, and there is no percent sign in the file. A LIKE pattern needs a percent sign, so the pattern is built with chr(37), the
-- character with the number 37, which is the percent sign.
-- Run part 1 in one go. After that, every exercise stands alone.

-- ===== Part 1: check the first lab, then add the search column and its index (run this part in one go)
do $$
begin
  if to_regclass('lab.pieces') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces is not there yet.';
  end if;
end
$$;

-- What the database keeps of a text: the words in their stem form (expenditures becomes expenditur), without filler words like "the" and "were".
select to_tsvector('english', 'Capital expenditures were higher than the year before') as words_kept;

-- A generated column keeps the search form of each piece up to date by itself. The GIN index is a list of word, then the pieces that hold it.
alter table lab.pieces add column if not exists fts tsvector generated always as (to_tsvector('english', text)) stored;
create index if not exists lab_pieces_fts_idx on lab.pieces using gin (fts);
analyze lab.pieces;

-- ===== Part 2: ten exercises. Each one stands alone.

-- 1. ILIKE, the first thing everyone tries: pieces that contain a text, whatever the capital letters
select count(*) as pieces
from lab.pieces
where text ilike chr(37) || 'capital expenditure' || chr(37);

-- 2. Its plan. A Seq Scan means it read every piece. A normal index cannot help a pattern that starts with a percent sign.
explain
select count(*) from lab.pieces where text ilike chr(37) || 'capital expenditure' || chr(37);

-- 3. Full text search, as a person types it. websearch_to_tsquery understands quotes, the word or, and a minus sign. Both words must be there.
select count(*) as pieces
from lab.pieces
where fts @@ websearch_to_tsquery('english', 'capital expenditures');

-- 4. Rank the answers. ts_rank_cd scores higher when the words are close together and appear more often. The best five, with their place.
select f.doc, p.page, round(ts_rank_cd(p.fts, q.query)::numeric, 4) as score
from lab.pieces p
join lab.filings f on f.id = p.filing_id
cross join (select websearch_to_tsquery('english', 'capital expenditures') as query) q
where p.fts @@ q.query
order by score desc, f.doc, p.page
limit 5;

-- 5. Show where the words are. ts_headline cuts a short text around the match and puts << and >> around the matching words.
select f.doc, p.page,
       ts_headline('english', p.text, q.query, 'MaxWords=20, MinWords=10, StartSel=<<, StopSel=>>') as snippet
from lab.pieces p
join lab.filings f on f.id = p.filing_id
cross join (select websearch_to_tsquery('english', 'capital expenditures') as query) q
where p.fts @@ q.query
order by ts_rank_cd(p.fts, q.query) desc, f.doc, p.page
limit 3;

-- 6. The role filter in SQL, as in the bot: which access labels hold the matching pieces? A role may read only its own labels.
select f.access, count(*) as pieces
from lab.pieces p
join lab.filings f on f.id = p.filing_id
where p.fts @@ websearch_to_tsquery('english', 'capital expenditures')
group by f.access
order by pieces desc, f.access;

-- 7. A phrase and a distance. The operator <N> means exactly N places apart: <1> is a phrase (the same as phraseto_tsquery), <2> has one
--    word between them ("net operating income"). The sign & means both words, anywhere in the piece.
select (select count(*) from lab.pieces where fts @@ phraseto_tsquery('english', 'net income')) as exact_phrase,
       (select count(*) from lab.pieces where fts @@ to_tsquery('english', 'net <2> income')) as one_word_between,
       (select count(*) from lab.pieces where fts @@ to_tsquery('english', 'net & income')) as both_words_anywhere;

-- 8. Words that the database ignores: a question made only of filler words matches nothing (and gives a notice, not an error)
select count(*) as pieces
from lab.pieces
where fts @@ websearch_to_tsquery('english', 'the and of');

-- 9. Why ILIKE and full text search give different counts for one question
select (select count(*) from lab.pieces where text ilike chr(37) || 'capital expenditure' || chr(37)) as ilike_text,
       (select count(*) from lab.pieces where fts @@ phraseto_tsquery('english', 'capital expenditure')) as phrase_with_stems,
       (select count(*) from lab.pieces where fts @@ websearch_to_tsquery('english', 'capital expenditure')) as both_words;

-- 10. The plan with the index. On 11,164 pieces look for Bitmap Index Scan on lab_pieces_fts_idx. On a tiny table Postgres may still read everything.
explain
select count(*) from lab.pieces where fts @@ websearch_to_tsquery('english', 'capital expenditures');
'''},
    {"path": 'db/functions_lab.sql',
     "text": r'''-- Turn 5, SQL lab 3 of 6: functions, a view and a materialized view. Part 2 adds a similarity cut-off for vectors. Safe to run twice.
--
-- Needs filings_lab.sql first. Everything is built in the schema lab; no percent sign in this file.
-- Part 1 needs no pgvector. Part 2 starts at the line "from here on: needs pgvector" and needs the vector type, which is already on in your
-- Supabase project (Database, Extensions, vector) and which your own Windows Postgres does not have.
-- Run each numbered exercise one at a time: highlight it and press Run.

do $$
begin
  if to_regclass('lab.pieces') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces is not there yet.';
  end if;
end
$$;

-- ===== Part 1: functions without vectors

-- 1. A SQL function: one place that decides how a citation is written. IMMUTABLE tells Postgres the same input always gives the same output.
create or replace function lab.cite(doc text, page integer)
returns text
language sql immutable
as $$ select '[' || doc || ', page ' || page || ']' $$;

select lab.cite(f.doc, p.page) as citation
from lab.pieces p
join lab.filings f on f.id = p.filing_id
order by f.doc, p.page
limit 3;

-- 2. A SQL function that returns a table, with a default for its argument: the n companies with the most pieces
create or replace function lab.top_companies(n integer default 5)
returns table (company text, filings bigint, pieces bigint)
language sql stable
as $$
  select c.name, count(distinct f.id), count(*)
  from lab.companies c
  join lab.filings f on f.company_id = c.id
  join lab.pieces p on p.filing_id = f.id
  group by c.name
  order by count(*) desc, c.name
  limit n
$$;

select * from lab.top_companies(3);

-- 3. A plpgsql function: it can decide and it can stop with a plain message. This one reads a whole page the way the bot's page reader does.
create or replace function lab.page_text(wanted_doc text, wanted_page integer)
returns text
language plpgsql stable
as $$
declare
  found_text text;
begin
  select string_agg(p.text, ' ' order by p.piece) into found_text
  from lab.pieces p
  join lab.filings f on f.id = p.filing_id
  where f.doc = wanted_doc and p.page = wanted_page;
  if found_text is null then
    raise exception using message = 'no page ' || wanted_page || ' in the filing ' || wanted_doc, errcode = 'no_data_found';
  end if;
  return found_text;
end
$$;

select length(lab.page_text(f.doc, p.page)) as characters_on_the_page
from lab.pieces p
join lab.filings f on f.id = p.filing_id
order by f.doc, p.page
limit 1;

-- 4. A function that cannot fail: text goes in, JSON comes out, or null when the text is not JSON (the jsonb lab uses it)
create or replace function lab.try_jsonb(value text)
returns jsonb
language plpgsql immutable
as $$
begin
  return value::jsonb;
exception when others then
  return null;
end
$$;

select lab.try_jsonb('{"doc": "3M_2018_10K", "page": 60}') as good_json, lab.try_jsonb('not json at all') as not_json;

-- 5. A view is a saved query. The 11 views of your SQL report work the same way.
create or replace view lab.filing_overview as
select c.name as company, f.doc, f.year, f.type, f.access,
       count(p.point_id) as pieces, coalesce(max(p.page), 0) as last_page
from lab.filings f
join lab.companies c on c.id = f.company_id
left join lab.pieces p on p.filing_id = f.id
group by c.name, f.doc, f.year, f.type, f.access;

select * from lab.filing_overview order by pieces desc, doc limit 5;

-- 6. A materialized view stores the result, so reading it is fast, and REFRESH brings it up to date again
drop materialized view if exists lab.company_totals;
create materialized view lab.company_totals as
select company, count(*) as filings, sum(pieces) as pieces
from lab.filing_overview
group by company;

create unique index lab_company_totals_idx on lab.company_totals (company);
refresh materialized view concurrently lab.company_totals;

select * from lab.company_totals order by pieces desc, company limit 5;

-- 7. See what you built: the functions and the views of the schema lab, read from the catalog
select p.proname as name, pg_get_function_arguments(p.oid) as arguments, p.provolatile as volatility
from pg_proc p
join pg_namespace n on n.oid = p.pronamespace
where n.nspname = 'lab'
order by p.proname;

-- ===== From here on: needs pgvector (the vector type). If the next line fails on your own computer, stop here: that is expected without pgvector.
create extension if not exists vector;

-- 8. A similarity cut-off. A nearest neighbour search always returns k pieces, even when none of them is any good.
--    With a cut-off the answer can be: nothing is close enough. That is the "I did not find it" of the bot, done in SQL.
--    1 - cosine distance is the cosine similarity: 1 means the same direction, 0 means unrelated.
create or replace function lab.similar_pieces(query vector, min_similarity double precision default 0.5, k integer default 5)
returns table (point_id text, doc text, page integer, similarity double precision)
language sql stable
as $$
  select c.point_id, c.doc, c.page, 1 - (c.embedding <=> query) as similarity
  from filing_chunks c
  where 1 - (c.embedding <=> query) >= min_similarity
  order by c.embedding <=> query, c.point_id
  limit k
$$;

-- 9. Use it. The stand-in for a question is the vector of one stored piece (as in python -m evals.pg_lab), so no embedding model is needed.
--    The piece finds itself first with similarity 1.
select s.point_id, s.doc, s.page, round(s.similarity::numeric, 4) as similarity
from lab.similar_pieces((select embedding from filing_chunks order by point_id limit 1), 0.6, 5) s;

-- 10. How many pieces pass each cut-off level for that stand-in question? Pick the level where the answers stop being good.
with q as (select embedding from filing_chunks order by point_id limit 1)
select levels.level, (select count(*) from filing_chunks c cross join q where 1 - (c.embedding <=> q.embedding) >= levels.level) as pieces_above
from (values (0.9), (0.8), (0.7), (0.6), (0.5)) as levels(level)
order by levels.level desc;
'''},
    {"path": 'db/hybrid_lab.sql',
     "text": r'''-- Turn 5, SQL lab 4 of 6: hybrid search in SQL. Words (full text search) and meaning (vectors) each give a ranked list, and
-- reciprocal rank fusion (RRF) joins the two lists into one. Safe to run twice.
--
-- Needs pgvector, filings_lab.sql and text_search_lab.sql (lab.pieces with its fts column). Everything is built in the schema lab; no percent sign here.
-- Honest note: your own Experiment 1 (results/experiments.md) found that mixing keyword search into the bot made it worse (39 right pages of 85
-- against 51 for meaning only). So this lab is a SQL lesson. It is not a reason to change the bot. Measure first, as you did.

do $$
begin
  if to_regclass('lab.pieces') is null
     or not exists (select 1 from information_schema.columns where table_schema = 'lab' and table_name = 'pieces' and column_name = 'fts') then
    raise exception 'Run db/filings_lab.sql and then db/text_search_lab.sql first: lab.pieces with its fts column is not there yet.';
  end if;
end
$$;

create extension if not exists vector;

-- ===== Part 1: the function (run this part in one go)
-- A score from words and a score from vectors are on different scales, but a place (1st, 2nd, 3rd) means the same in both lists.
-- RRF gives each piece 1 / (60 + place) from each list that holds it and adds the two. The constant 60 is the usual choice: the first places
-- count most, but one list alone cannot win with a place far down.
create or replace function lab.hybrid_search(qtext text, qvec vector, k integer default 5, rrf_constant integer default 60)
returns table (point_id text, doc text, page integer, text_rank integer, vector_rank integer, score double precision)
language sql stable
as $$
  with words as (
    select p.point_id, (row_number() over (order by ts_rank_cd(p.fts, q.query) desc, p.point_id))::integer as rnk
    from lab.pieces p
    cross join (select websearch_to_tsquery('english', qtext) as query) q
    where p.fts @@ q.query
    order by ts_rank_cd(p.fts, q.query) desc, p.point_id
    limit 20
  ),
  meaning as (
    select c.point_id, (row_number() over (order by c.embedding <=> qvec, c.point_id))::integer as rnk
    from filing_chunks c
    order by c.embedding <=> qvec, c.point_id
    limit 20
  ),
  fused as (
    select coalesce(w.point_id, m.point_id) as point_id,
           w.rnk as text_rank,
           m.rnk as vector_rank,
           coalesce(1.0 / (rrf_constant + w.rnk), 0) + coalesce(1.0 / (rrf_constant + m.rnk), 0) as score
    from words w
    full join meaning m on m.point_id = w.point_id
  )
  select f.point_id, fi.doc, p.page, f.text_rank, f.vector_rank, f.score::double precision
  from fused f
  join lab.pieces p on p.point_id = f.point_id
  join lab.filings fi on fi.id = p.filing_id
  order by f.score desc, f.point_id
  limit k
$$;

-- ===== Part 2: exercises. Each one stands alone, but run them in order the first time.

-- 1. Query vectors with RETURNING. Save a question together with its vector and get the new id back in the same statement.
--    In the bot the vector comes from the embedding model. Here the vector of the best matching piece stands in for the question.
drop table if exists lab.query_vectors;
create table lab.query_vectors (
  id         bigint generated always as identity primary key,
  asked_at   timestamptz not null default now(),
  question   text not null,
  embedding  vector(384) not null
);

insert into lab.query_vectors (question, embedding)
select 'capital expenditures', c.embedding
from lab.pieces p
join filing_chunks c on c.point_id = p.point_id
where p.fts @@ websearch_to_tsquery('english', 'capital expenditures')
order by ts_rank_cd(p.fts, websearch_to_tsquery('english', 'capital expenditures')) desc, p.point_id
limit 1
returning id, question;

-- 2. The meaning list alone: the five nearest pieces to the saved vector (cosine distance, the operator <=>)
select c.point_id, c.doc, c.page, round((1 - (c.embedding <=> q.embedding))::numeric, 4) as similarity
from filing_chunks c
cross join (select embedding from lab.query_vectors order by id desc limit 1) q
order by c.embedding <=> q.embedding, c.point_id
limit 5;

-- 3. The words list alone: the five best matches of the question text
select p.point_id, f.doc, p.page, round(ts_rank_cd(p.fts, websearch_to_tsquery('english', 'capital expenditures'))::numeric, 4) as score
from lab.pieces p
join lab.filings f on f.id = p.filing_id
where p.fts @@ websearch_to_tsquery('english', 'capital expenditures')
order by score desc, p.point_id
limit 5;

-- 4. Both lists fused. A piece that both lists found has both places and floats to the top.
select point_id, doc, page, text_rank, vector_rank, round(score::numeric, 5) as score
from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 5);

-- 5. Who contributed to the best ten? Found by both lists, by words only, or by meaning only.
with top_ten as (
  select * from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 10)
)
select count(*) filter (where text_rank is not null and vector_rank is not null) as found_by_both,
       count(*) filter (where text_rank is not null and vector_rank is null) as words_only,
       count(*) filter (where text_rank is null and vector_rank is not null) as meaning_only
from top_ten;

-- 6. The constant. With 1 the first places win clearly. With 1000 every place counts nearly the same, so a piece found by both lists wins.
select 1 as constant, point_id, round(score::numeric, 5) as score
from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 3, 1)
union all
select 1000, point_id, round(score::numeric, 5)
from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 3, 1000)
order by constant, score desc, point_id;
'''},
    {"path": 'db/jsonb_lab.sql',
     "text": r'''-- Turn 5, SQL lab 5 of 6: JSONB. The request log keeps the pages the bot cited as JSON (requests.citations). This lab counts them,
-- unpacks them, joins them to lab.filings and indexes them. Safe to run twice.
--
-- Needs filings_lab.sql and functions_lab.sql first (it uses lab.filings and the function lab.try_jsonb). It COPIES some columns of your request log
-- into lab.requests_copy and only reads the real table requests. The question and the answer text are not copied: only the counts and the citations.
-- Everything is built in the schema lab; no percent sign in this file.

do $$
begin
  if to_regclass('lab.filings') is null then
    raise exception 'Run db/filings_lab.sql first: lab.filings is not there yet.';
  end if;
  if to_regprocedure('lab.try_jsonb(text)') is null then
    raise exception 'Run db/functions_lab.sql first: the function lab.try_jsonb is not there yet.';
  end if;
end
$$;

-- ===== Part 1: the copy (run this part in one go)
drop table if exists lab.requests_copy;
create table lab.requests_copy as
select id, created_at, source, role, mode, found, cost_cents, blocked, citations, steps
from requests;
alter table lab.requests_copy add primary key (id);

-- jsonb_path_ops is the small and fast operator class for the question "does this JSON contain that JSON" (the operator @>)
create index lab_requests_citations_gin on lab.requests_copy using gin (citations jsonb_path_ops);
analyze lab.requests_copy;

select count(*) as requests_copied from lab.requests_copy;

-- ===== Part 2: nine exercises. Each one stands alone.
-- A citation looks like {"doc": "3M_2018_10K", "page": 60}, and citations is a JSON list of them.

-- 1. jsonb_array_length counts the items of a JSON list: how many citations does an answer have? (a blocked answer has none)
select case when jsonb_typeof(citations) = 'array' then jsonb_array_length(citations) else 0 end as citations_in_answer,
       count(*) as answers
from lab.requests_copy
group by 1
order by 1;

-- 2. Unnest: one record for each citation. jsonb_array_elements turns a JSON list into records, and ->> reads one field as text.
select c.item ->> 'doc' as doc,
       case when c.item ->> 'page' ~ '^[0-9]+$' then (c.item ->> 'page')::integer end as page,
       count(*) as times_cited
from lab.requests_copy r
cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
group by 1, 2
order by times_cited desc, doc, page
limit 10;

-- 3. Join JSON to real tables: which companies were cited most? The doc inside the JSON is the key into lab.filings.
select co.name as company, count(*) as times_cited
from lab.requests_copy r
cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
join lab.filings f on f.doc = c.item ->> 'doc'
join lab.companies co on co.id = f.company_id
group by co.name
order by times_cited desc, company
limit 10;

-- 4. Containment: the answers that cited one filing. The operator @> asks "does the JSON on the left hold the JSON on the right?"
--    Change the doc name to one that your own log cites (exercise 2 shows them).
select count(*) as answers_citing
from lab.requests_copy
where citations @> '[{"doc": "3M_2018_10K"}]'::jsonb;

-- 5. The same question with a plan: with the GIN index of part 1 Postgres can find the answers without reading every record.
--    On a small log it may still read everything, because that is cheaper.
explain
select count(*) from lab.requests_copy where citations @> '[{"doc": "3M_2018_10K"}]'::jsonb;

-- 6. Build JSON from the other direction: for each filing, the list of pages that answers cited, as one JSON list
select c.item ->> 'doc' as doc,
       jsonb_agg(distinct (c.item ->> 'page')::integer order by (c.item ->> 'page')::integer) as cited_pages,
       count(*) as times_cited
from lab.requests_copy r
cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
where c.item ->> 'page' ~ '^[0-9]+$'
group by 1
order by times_cited desc, doc
limit 5;

-- 7. A JSON path query (SQL/JSON, Postgres 12 and later): every doc named in the citations of the latest answers, as one list per answer
select r.id, jsonb_path_query_array(r.citations, '$[*].doc') as docs
from lab.requests_copy r
where jsonb_typeof(r.citations) = 'array' and jsonb_array_length(r.citations) > 0
order by r.id desc
limit 5;

-- 8. The agent steps are JSON too: how many tool steps does an answer take, plain mode against agent mode?
select mode,
       count(*) as answers,
       round(avg(case when jsonb_typeof(steps) = 'array' then jsonb_array_length(steps) else 0 end), 2) as average_steps
from lab.requests_copy
group by mode
order by mode;

-- 9. The safe cast from lab 3: text that should be JSON, turned into JSON, or into null when it is not (no error, so a query never stops halfway)
select lab.try_jsonb('[{"doc": "x", "page": 1}]') is not null as good_json_is_kept,
       lab.try_jsonb('[{"doc": ') is null as broken_json_gives_null;
'''},
    {"path": 'db/write_lab.sql',
     "text": r'''-- Turn 5, SQL lab 6 of 6: writing data. INSERT with RETURNING, UPDATE, DELETE, upsert, constraints, a move between tables and a
-- transaction that is rolled back. Safe to run twice.
--
-- Needs filings_lab.sql first. It writes only into new tables of the schema lab (lab.piece_notes and the logs below), never into
-- your real tables. The notes are a small review log: "was this the right page for the question?". Same rules as the other labs: no percent sign here.
-- Part 1 builds the tables and runs the exercises in one go, in order. Every later exercise changes the notes, so run them in order the first time.
-- To start again: run this file again from the top (it drops its own tables first).

do $$
begin
  if to_regclass('lab.pieces') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces is not there yet.';
  end if;
end
$$;

-- ===== Part 1: the tables
drop table if exists lab.archived_notes;
drop table if exists lab.piece_notes;

-- A table with rules. REFERENCES ... ON DELETE CASCADE: when a piece goes, its notes go with it. CHECK and UNIQUE refuse bad records.
create table lab.piece_notes (
  id          bigint generated always as identity primary key,
  point_id    text not null references lab.pieces (point_id) on delete cascade,
  note        text not null check (length(note) between 3 and 200),
  kind        text not null default 'other' check (kind in ('wrong_page', 'good_page', 'other')),
  created_at  timestamptz not null default now(),
  unique (point_id, note)
);
create index lab_piece_notes_point_idx on lab.piece_notes (point_id);

create table lab.archived_notes (
  point_id     text not null,
  note         text not null,
  kind         text not null,
  archived_at  timestamptz not null default now()
);

-- ===== Part 2: nine exercises, in order

-- 1. INSERT ... RETURNING: the database makes the id and the time, and hands them back in the same statement (no second query)
insert into lab.piece_notes (point_id, note, kind)
select point_id, 'right page for the capex question', 'good_page'
from lab.pieces
order by point_id
limit 1
returning id, point_id, kind, created_at;

-- 2. Several records in one statement: INSERT ... SELECT. The kind is left out, so the default 'other' is used.
insert into lab.piece_notes (point_id, note)
select point_id, 'page looked wrong in the review'
from lab.pieces
order by point_id
limit 3 offset 1
returning id, point_id, kind;

-- 3. Upsert: INSERT ... ON CONFLICT. The same note on the same piece exists already, so the old record is updated instead of a second one being made.
insert into lab.piece_notes (point_id, note, kind)
select point_id, 'page looked wrong in the review', 'wrong_page'
from lab.pieces
order by point_id
limit 2 offset 1
on conflict (point_id, note) do update set kind = excluded.kind
returning id, point_id, kind;

-- 4. UPDATE ... FROM with RETURNING: change the records that match a join and see which ones changed
update lab.piece_notes n
set note = n.note || ' (checked)'
from lab.pieces p
where p.point_id = n.point_id and n.kind = 'wrong_page'
returning n.id, n.note;

-- 5. DELETE with a condition and RETURNING: remove the notes that were checked, and see what went (the text is searched with strpos, so no percent sign)
delete from lab.piece_notes
where strpos(note, '(checked)') > 0
returning id, kind;

-- 6. A move between tables in one statement: a data-modifying CTE. The DELETE returns what it removed, and the INSERT stores it in the archive.
with moved as (
  delete from lab.piece_notes
  where kind = 'good_page'
  returning point_id, note, kind
)
insert into lab.archived_notes (point_id, note, kind)
select point_id, note, kind from moved
returning point_id, kind;

-- 7. Constraints in your own table. The block tries three forbidden notes and writes the answer of the database into lab.write_log.
drop table if exists lab.write_log;
create table lab.write_log (step integer, tried text, answer text);

do $$
declare
  one_piece text;
begin
  select point_id into one_piece from lab.pieces order by point_id limit 1;
  begin
    insert into lab.piece_notes (point_id, note) values (one_piece, 'x');
    insert into lab.write_log values (1, 'a note of one character', 'it worked (not expected)');
  exception when check_violation then
    insert into lab.write_log values (1, 'a note of one character', 'refused: check violation');
  end;
  begin
    insert into lab.piece_notes (point_id, note, kind) values (one_piece, 'a fine note', 'maybe');
    insert into lab.write_log values (2, 'a kind that is not on the list', 'it worked (not expected)');
  exception when check_violation then
    insert into lab.write_log values (2, 'a kind that is not on the list', 'refused: check violation');
  end;
  begin
    insert into lab.piece_notes (point_id, note) values ('no_such_piece', 'a note for a piece that is not there');
    insert into lab.write_log values (3, 'a note for a piece that does not exist', 'it worked (not expected)');
  exception when foreign_key_violation then
    insert into lab.write_log values (3, 'a note for a piece that does not exist', 'refused: foreign key violation');
  end;
end
$$;

select step, tried, answer from lab.write_log order by step;

-- 8. A transaction you can undo, and a cascade. The block adds a note, deletes the piece (its notes go too, ON DELETE CASCADE), counts, and then
--    raises an error on purpose: everything inside the inner block is rolled back. The counts are kept in variables, which a rollback does not touch.
drop table if exists lab.rollback_log;
create table lab.rollback_log (step text, notes bigint, pieces bigint);

do $$
declare
  victim text;
  notes_before bigint;
  pieces_before bigint;
  notes_inside bigint;
  pieces_inside bigint;
begin
  select point_id into victim from lab.pieces order by point_id limit 1;
  insert into lab.piece_notes (point_id, note, kind) values (victim, 'a note that will vanish with its piece', 'other');
  select count(*) into notes_before from lab.piece_notes;
  select count(*) into pieces_before from lab.pieces;
  begin
    delete from lab.pieces where point_id = victim;
    select count(*) into notes_inside from lab.piece_notes;
    select count(*) into pieces_inside from lab.pieces;
    raise exception 'undo on purpose';
  exception when raise_exception then
    null;
  end;
  insert into lab.rollback_log values ('1 before', notes_before, pieces_before);
  insert into lab.rollback_log values ('2 inside the block', notes_inside, pieces_inside);
  insert into lab.rollback_log select '3 after the rollback', (select count(*) from lab.piece_notes), (select count(*) from lab.pieces);
end
$$;

select step, notes, pieces from lab.rollback_log order by step;

-- 9. TRUNCATE empties a table at once, and RESTART IDENTITY starts the ids again from 1. Then the first insert gets id 1 again.
truncate lab.piece_notes restart identity;

insert into lab.piece_notes (point_id, note)
select point_id, 'first note after the truncate'
from lab.pieces
order by point_id
limit 1
returning id;
'''},
    {"path": 'db/psycopg2_lab.py',
     "text": r'''"""Turn 5: psycopg2, the plain Postgres driver, step by step on two small tables of your own in the schema lab.

    python -m db.psycopg2_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.psycopg2_lab --clean     drop the two tables of this lab (lab.py_notes and lab.py_pages)

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. db\\sqlalchemy_lab.py teaches the same ideas with SQLAlchemy.

What each step shows, in the order it runs:
  1. A value goes in as a bound value (the %s marker and a tuple), never inside the text of the statement.
  2. A table name cannot be a bound value. psycopg2.sql.Identifier quotes it, so even a hostile name stays a name.
  3. INSERT ... RETURNING: the new id comes back in the same call (fetchone).
  4. execute_values: many records in one call. db\\pgvector.py copies the 11,164 pieces with the same helper.
  5. Nothing is kept until commit. rollback throws the work away.
  6. An error stops the transaction. Catch the exact error class, call rollback, and go on.
  7. A server side cursor reads a large table in chunks, so the whole table never sits in memory at once.
  8. A hostile text is stored as plain text, because it is a bound value.
Every statement is a fixed text. The only part that is ever put into a text is the schema name, and that goes through Identifier.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
TABLES = ("py_notes", "py_pages")

CREATE_SCHEMA = "create schema if not exists {schema}"
CREATE_NOTES = (
    "create table if not exists {schema}.py_notes ("
    "id bigint generated always as identity primary key, "
    "point_id text not null, "
    "note text not null check (length(note) between 3 and 200), "
    "created_at timestamptz not null default now(), "
    "unique (point_id, note))"
)
CREATE_PAGES = "create table if not exists {schema}.py_pages (id integer primary key, doc text not null, page integer not null)"
COUNT_NOTES = "select count(*) from {schema}.py_notes"
COUNT_FOR_POINT = "select count(*) from {schema}.py_notes where point_id = %s"
INSERT_RETURNING = (
    "insert into {schema}.py_notes (point_id, note) values (%s, %s) "
    "on conflict (point_id, note) do update set note = excluded.note returning id, created_at"
)
INSERT_PLAIN = "insert into {schema}.py_notes (point_id, note) values (%s, %s)"
INSERT_MANY = "insert into {schema}.py_notes (point_id, note) values %s on conflict (point_id, note) do nothing"
INSERT_PAGES = (
    "insert into {schema}.py_pages (id, doc, page) "
    "select g, 'doc_' || (g / 100)::text, g - (g / 100) * 100 from generate_series(1, 5000) as g "
    "on conflict (id) do nothing"
)
READ_PAGES = "select id, page from {schema}.py_pages order by id"
READ_NOTE = "select note from {schema}.py_notes where point_id = %s and note = %s"
DROP_TABLE = "drop table if exists {schema}.{name}"


def check_schema(schema):
    """The lab writes only into the schema lab (the tests use a schema that starts with pytest_). Anything else is refused."""
    if schema != SCHEMA and not re.fullmatch(r"pytest_[a-z0-9_]{1,40}", schema or ""):
        raise ValueError("this lab writes only into the schema lab")
    return schema


def fill(template, schema, **names):
    """The statement text with the schema (and a table name, when one is given) quoted as identifiers. The values still go in as bound values."""
    from psycopg2 import sql

    return sql.SQL(template).format(schema=sql.Identifier(check_schema(schema)), **{key: sql.Identifier(value) for key, value in names.items()})


def connect(url=None):
    """A psycopg2 connection to DATABASE_URL (or to url). The address is turned from the SQLAlchemy form into the plain form that psycopg2 reads."""
    import psycopg2

    address = dbengine.normalize_url(url if url is not None else dbengine.database_url())
    if not address:
        raise dbengine.DatabaseError("DATABASE_URL is not set. Put it in .env (laptop).")
    return psycopg2.connect(address.replace(dbengine.DRIVER + "://", "postgresql://", 1), **dbengine.connect_arguments(address))


def count_notes(cursor, schema):
    statement = fill(COUNT_NOTES, schema)
    cursor.execute(statement)
    return cursor.fetchone()[0]


def prepare(connection, schema):
    cursor = connection.cursor()
    for template in (CREATE_SCHEMA, CREATE_NOTES, CREATE_PAGES):
        statement = fill(template, schema)
        cursor.execute(statement)
    connection.commit()
    cursor.close()


def step_1_bound_values(connection, schema, say):
    cursor = connection.cursor()
    statement = fill(COUNT_FOR_POINT, schema)
    cursor.execute(statement, ("p-not-there",))
    found = cursor.fetchone()[0]
    connection.commit()
    say("1. bound value: counted the notes of one point id with the %s marker and a tuple. Found " + str(found) + ". The value never touched the text of the statement.")
    return {"count_for_unknown_point": found}


def step_2_identifier(connection, schema, say):
    from psycopg2 import sql

    plain = sql.Identifier("py_notes").as_string(connection)
    hostile = sql.Identifier('x"; drop table lab.py_notes; --').as_string(connection)
    say("2. identifier: py_notes is written as " + plain + " and a hostile name is written as " + hostile + ". The quotes keep it one name.")
    return {"plain": plain, "hostile": hostile}


def step_3_insert_returning(connection, schema, say):
    cursor = connection.cursor()
    statement = fill(INSERT_RETURNING, schema)
    cursor.execute(statement, ("p1", "first note from psycopg2"))
    new_id, created = cursor.fetchone()
    connection.commit()
    say("3. RETURNING: the insert gave back id " + str(new_id) + " and the time " + created.isoformat(timespec="seconds") + " in the same call.")
    return {"id": new_id, "created": created}


def step_4_execute_values(connection, schema, say):
    from psycopg2.extras import execute_values

    cursor = connection.cursor()
    statement = fill(INSERT_MANY, schema)
    records = [(f"p{number}", f"bulk note {number}") for number in range(1, 101)]
    execute_values(cursor, statement, records, page_size=40)
    connection.commit()
    total = count_notes(cursor, schema)
    say("4. execute_values: 100 notes sent in 3 calls (40 at a time). The table holds " + str(total) + " notes now.")
    return {"notes": total}


def step_5_commit_and_rollback(connection, schema, say):
    cursor = connection.cursor()
    before = count_notes(cursor, schema)
    statement = fill(INSERT_PLAIN, schema)
    cursor.execute(statement, ("p999", "a note that is thrown away"))
    inside = count_notes(cursor, schema)
    connection.rollback()
    after = count_notes(cursor, schema)
    connection.commit()
    say("5. rollback: " + str(before) + " notes before, " + str(inside) + " inside the transaction, " + str(after) + " after rollback. Nothing was kept.")
    return {"before": before, "inside": inside, "after": after}


def step_6_errors(connection, schema, say):
    from psycopg2 import errors

    cursor = connection.cursor()
    statement = fill(INSERT_PLAIN, schema)
    caught = []
    for point_id, note in (("p1", "first note from psycopg2"), ("p2", "x")):  # the same note twice, then a note that is too short
        try:
            cursor.execute(statement, (point_id, note))
        except (errors.UniqueViolation, errors.CheckViolation) as err:
            caught.append(type(err).__name__)
            connection.rollback()  # after an error the transaction is dead until a rollback
    cursor.execute(fill(COUNT_NOTES, schema))
    still_works = cursor.fetchone()[0] > 0
    connection.commit()
    say("6. errors: caught " + " and ".join(caught) + ", called rollback each time, and the connection still works: " + ("yes" if still_works else "no") + ".")
    return {"caught": caught, "still_works": still_works}


def step_7_server_side_cursor(connection, schema, say):
    cursor = connection.cursor()
    statement = fill(INSERT_PAGES, schema)
    cursor.execute(statement)
    connection.commit()
    named = connection.cursor(name="lab_py_pages")  # a name makes it a server side cursor: the records stay in Postgres until they are asked for
    statement = fill(READ_PAGES, schema)
    named.execute(statement)
    total, chunks = 0, 0
    while True:
        chunk = named.fetchmany(1000)
        if not chunk:
            break
        chunks += 1
        total += len(chunk)
    named.close()
    connection.commit()
    say("7. server side cursor: read " + str(total) + " records in " + str(chunks) + " chunks of 1000, never all at once.")
    return {"records": total, "chunks": chunks}


def step_8_hostile_text(connection, schema, say):
    cursor = connection.cursor()
    hostile = "x'); drop table " + schema + ".py_notes; --"
    statement = fill(INSERT_RETURNING, schema)
    cursor.execute(statement, ("p-hostile", hostile))
    cursor.fetchone()
    statement = fill(READ_NOTE, schema)
    cursor.execute(statement, ("p-hostile", hostile))
    stored = cursor.fetchone()[0]
    total = count_notes(cursor, schema)
    connection.commit()
    say("8. hostile text: stored as plain text (" + stored + "). The table is still there with " + str(total) + " notes.")
    return {"stored": stored, "same": stored == hostile, "notes": total}


STEPS = (step_1_bound_values, step_2_identifier, step_3_insert_returning, step_4_execute_values,
         step_5_commit_and_rollback, step_6_errors, step_7_server_side_cursor, step_8_hostile_text)


def run(connection, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    prepare(connection, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(connection, schema, say)
    return found


def clean(connection, schema=SCHEMA):
    """Drop the two tables of this lab. Nothing else."""
    cursor = connection.cursor()
    for name in TABLES:
        statement = fill(DROP_TABLE, schema, name=name)
        cursor.execute(statement)
    connection.commit()
    cursor.close()


def main(argv=None, connection=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="psycopg2, step by step, on two small tables in the schema lab (Turn 5).")
    parser.add_argument("--clean", action="store_true", help="drop lab.py_notes and lab.py_pages")
    args = parser.parse_args(argv)
    print(FLAGS)
    own = connection is None
    try:
        if own:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            connection = connect()
        if args.clean:
            clean(connection)
            print("Dropped lab.py_notes and lab.py_pages.")
            return 0
        run(connection)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.py_notes order by id limit 10;")
        print("Take it away again with:  python -m db.psycopg2_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    finally:
        if own and connection is not None:
            connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'db/sqlalchemy_lab.py',
     "text": r'''"""Turn 5: SQLAlchemy, step by step, on one small table of your own, lab.sa_notes. Core first (statements), then the ORM (a class and a Session).

    python -m db.sqlalchemy_lab           run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.sqlalchemy_lab --clean   drop lab.sa_notes

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. db\\psycopg2_lab.py teaches the same ideas with plain psycopg2.

What each step shows, in the order it runs:
  1. A class (Note) describes a table. create_all makes the table, and the Inspector reads it back.
  2. Core: insert(...).returning(...) with an upsert (ON CONFLICT DO UPDATE). The new id comes back in the same call.
  3. What SQLAlchemy really sends: the text of a statement has markers, the values travel apart. text() takes the same markers by hand.
  4. ORM: add objects to a Session, flush gives them their ids (an INSERT ... RETURNING under the hood), commit keeps them.
  5. A query with a group and a count, and a query that gives back one object.
  6. The unit of work: change an attribute and commit, and SQLAlchemy writes the UPDATE; delete an object and it writes the DELETE.
  7. An error (IntegrityError) and rollback: after an error the Session must be rolled back; a rolled back object is never stored.
  8. The same count in two ways, ORM and Core, to show that they are one engine underneath.
The class is written once with the schema lab. The tests tell the engine that lab is called something else (schema_translate_map).
"""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Identity, Text, UniqueConstraint, delete, func, inspect, select, text  # noqa: E402
from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column  # noqa: E402
from sqlalchemy.schema import CreateSchema  # noqa: E402

from db import engine as dbengine  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"


class LabBase(DeclarativeBase):
    pass


class Note(LabBase):
    """One review note on one piece. The table lives in the schema lab."""

    __tablename__ = "sa_notes"
    __table_args__ = (UniqueConstraint("point_id", "note"), CheckConstraint("length(note) between 3 and 200"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    point_id: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text, default="other")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def check_schema(schema):
    """The lab writes only into the schema lab (the tests use a schema that starts with pytest_). Anything else is refused."""
    if schema != SCHEMA and not re.fullmatch(r"pytest_[a-z0-9_]{1,40}", schema or ""):
        raise ValueError("this lab writes only into the schema lab")
    return schema


def bound(engine, schema):
    """The engine, told that the schema lab is called something else. Only the tests do that."""
    check_schema(schema)
    return engine if schema == SCHEMA else engine.execution_options(schema_translate_map={SCHEMA: schema})


def step_1_create_and_inspect(engine, schema, say):
    with engine.begin() as connection:
        if schema not in inspect(connection).get_schema_names():
            connection.execute(CreateSchema(schema))
    LabBase.metadata.create_all(engine)
    columns = [column["name"] for column in inspect(engine).get_columns("sa_notes", schema=schema)]
    say("1. create_all made " + schema + ".sa_notes from the class Note. The Inspector reads its columns back: " + ", ".join(columns) + ".")
    return {"columns": columns}


def step_2_core_upsert_returning(engine, schema, say):
    statement = pg_insert(Note.__table__).values(point_id="p1", note="first note from SQLAlchemy", kind="good_page")
    statement = statement.on_conflict_do_update(index_elements=["point_id", "note"], set_={"kind": "good_page"}).returning(Note.id)
    with engine.begin() as connection:
        new_id = connection.execute(statement).scalar_one()
    say("2. Core upsert: the id that came back is " + str(new_id) + ". Run it again and it is the same id: the second call updates, it does not add.")
    return {"id": new_id}


def step_3_what_is_sent(engine, schema, say):
    statement = select(Note.id).where(Note.kind == "good_page")
    sent = str(statement).replace("\n", " ")
    params = statement.compile().params
    with engine.connect() as connection:
        record = connection.execute(text("select length(:note) as characters, upper(:kind) as shouted"), {"note": "first note", "kind": "good_page"}).mappings().one()
    say("3. what is sent: the text has markers (" + sent + "), the values go apart (" + str(params) + "). By hand with text(): " + str(dict(record)) + ".")
    return {"sent": sent, "params": params, "by_hand": dict(record)}


def step_4_orm_session(engine, schema, say):
    with Session(engine) as session:
        session.execute(delete(Note).where(Note.point_id.startswith("orm-")))
        notes = [Note(point_id="orm-" + str(number), note="orm note " + str(number), kind="other" if number > 1 else "good_page") for number in (1, 2, 3)]
        session.add_all(notes)
        session.flush()
        ids = [item.id for item in notes]
        session.commit()
    say("4. ORM: three objects were added. flush gave them the ids " + ", ".join(str(item) for item in ids) + " and commit kept them.")
    return {"ids": ids}


def step_5_queries(engine, schema, say):
    with Session(engine) as session:
        grouped = session.execute(select(Note.kind, func.count()).group_by(Note.kind).order_by(Note.kind)).all()
        counts = {kind: count for kind, count in grouped}
        one = session.scalars(select(Note).where(Note.point_id == "orm-2")).one()
        found = one.note
    say("5. queries: notes per kind " + str(counts) + ". One object by point id: '" + found + "'.")
    return {"counts": counts, "one": found}


def step_6_unit_of_work(engine, schema, say):
    with Session(engine) as session:
        note = session.scalars(select(Note).where(Note.point_id == "orm-2")).one()
        note.kind = "wrong_page"
        session.commit()
        kind_after = session.scalars(select(Note.kind).where(Note.point_id == "orm-2")).one()
        gone = session.scalars(select(Note).where(Note.point_id == "orm-3")).one()
        session.delete(gone)
        session.commit()
        left = session.scalar(select(func.count()).select_from(Note).where(Note.point_id == "orm-3"))
    say("6. unit of work: orm-2 changed kind to " + kind_after + " (one UPDATE), orm-3 was deleted (one DELETE): " + str(left) + " left.")
    return {"kind_after": kind_after, "left": left}


def step_7_error_and_rollback(engine, schema, say):
    with Session(engine) as session:
        session.add(Note(point_id="orm-1", note="orm note 1"))  # the same point id and note as in step 4
        try:
            session.commit()
            error = ""
        except IntegrityError as err:
            error = type(err.orig).__name__
            session.rollback()
        session.add(Note(point_id="orm-9", note="a note that is thrown away"))
        session.rollback()
        thrown_away = session.scalar(select(func.count()).select_from(Note).where(Note.point_id == "orm-9"))
    say("7. error: the duplicate was refused (" + error + "), the Session was rolled back, and the rolled back note was stored " + str(thrown_away) + " times.")
    return {"error": error, "thrown_away": thrown_away}


def step_8_two_ways(engine, schema, say):
    with Session(engine) as session:
        by_orm = session.scalar(select(func.count()).select_from(Note))
    with engine.connect() as connection:
        by_core = connection.execute(select(func.count()).select_from(Note.__table__)).scalar_one()
    say("8. two ways: the ORM counted " + str(by_orm) + " notes and Core counted " + str(by_core) + ". One engine, one connection pool, one table.")
    return {"orm": by_orm, "core": by_core}


STEPS = (step_1_create_and_inspect, step_2_core_upsert_returning, step_3_what_is_sent, step_4_orm_session,
         step_5_queries, step_6_unit_of_work, step_7_error_and_rollback, step_8_two_ways)


def run(engine, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    engine = bound(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(engine, schema, say)
    return found


def clean(engine, schema=SCHEMA):
    """Drop the table of this lab. Nothing else."""
    Note.__table__.drop(bound(engine, schema), checkfirst=True)


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="SQLAlchemy, step by step, on one small table in the schema lab (Turn 5).")
    parser.add_argument("--clean", action="store_true", help="drop lab.sa_notes")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        if engine is None:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            engine = dbengine.get_engine(read_only=False)
        if args.clean:
            clean(engine)
            print("Dropped lab.sa_notes.")
            return 0
        run(engine)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.sa_notes order by id;")
        print("Take it away again with:  python -m db.sqlalchemy_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'scripts/push_list.py',
     "text": r'''"""Turn 5: the push list. It says what is changed and not yet in Git, sorted by turn, and what the commit guard would stop. It only reads.

    python scripts\\push_list.py              the list
    python scripts\\push_list.py --commands   the same, and the Git commands you could run (they are only printed, never run)

It never runs git add, git commit or git push: those are yours. It refuses to run when the top folder of Git is not this project, so it can
never describe the parent folder VS_Code_RAG by mistake. The checks of the commit guard (scripts\\guard_commit.py) are used as they are.
It costs nothing and makes no network call.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import guard_commit  # noqa: E402

FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
READ_ONLY_GIT = ("rev-parse", "status", "ls-files")  # the only Git commands this file ever runs
KNOWN_ROOT_FILES = ("config.py", "README.md", "env.example", "requirements.txt", "requirements-ci.txt", ".gitignore", ".pre-commit-config.yaml")
LINE_LIMIT = 700  # characters of one printed git add line
MARK = {"ok": "fine", "check": "LOOK", "stop": "STOP"}  # how a verdict is shown


def git(arguments, root=ROOT):
    """The output of one read only Git command. Anything that could change the repository is refused here, before it can run."""
    if not arguments or arguments[0] not in READ_ONLY_GIT:
        raise ValueError("this script only reads: refused git " + " ".join(str(item) for item in arguments[:1]))
    done = subprocess.run(["git"] + list(arguments), cwd=str(root), capture_output=True, check=True)
    return done.stdout.decode("utf-8", errors="replace")


def toplevel(root=ROOT):
    return Path(git(["rev-parse", "--show-toplevel"], root).strip()).resolve()


def changes(root=ROOT):
    """[(code, path)] of what Git sees as changed or new: code is 'new', 'changed' or 'deleted'. Ignored files are not listed by Git."""
    found = []
    items = [item for item in git(["status", "--porcelain=v1", "-z", "-uall"], root).split("\0") if item]
    skip = False
    for item in items:
        if skip:  # the old name that follows a rename or a copy
            skip = False
            continue
        code, path = item[:2], item[3:]
        if "R" in code or "C" in code:
            skip = True
        if code == "??" or "A" in code:
            found.append(("new", path))
        elif "D" in code:
            found.append(("deleted", path))
        else:
            found.append(("changed", path))
    return found


def manifests(root=ROOT):
    """{turn: {'modified': [...], 'created': [...]}} from the backups of the patch files (.patches_backup\\turnN\\manifest.json)."""
    found = {}
    for folder in sorted(Path(root, ".patches_backup").glob("turn*")):
        number = re.fullmatch(r"turn(\d+)", folder.name)
        if not number or not (folder / "manifest.json").is_file():
            continue
        try:
            data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found[int(number.group(1))] = {"modified": list(data.get("modified", [])), "created": list(data.get("created", []))}
    return found


def turn_title(number, root=ROOT):
    try:
        for line in Path(root, "patches", f"apply_turn{number}.py").read_text(encoding="utf-8").splitlines()[:60]:
            found = re.match(r"TITLE = (['\"])(.*)\1\s*$", line)
            if found:
                return found.group(2)
    except OSError:
        pass
    return f"turn {number}"


def verdict(path, code="new", root=ROOT):
    """('stop', why) when the commit guard would stop it, ('check', why) when it is your call, otherwise ('ok', ''). A deleted file is always fine."""
    if code == "deleted":
        return "ok", ""
    problems = guard_commit.check_file(path, root)
    if problems:
        return "stop", problems[0].split(": ", 1)[-1][:150]
    name = path.replace("\\", "/")
    if code == "new" and "/" not in name and name.endswith(".py") and name not in KNOWN_ROOT_FILES and not name.startswith("apply_"):
        return "check", "a new script in the project folder itself; move it into db or scripts, or leave it out"
    return "ok", ""


def cost_note(root=ROOT):
    """A sentence when the cost in the README is not the cost in the ledger any more, otherwise an empty text."""
    try:
        cents = float(json.loads(Path(root, "data", "ledger.json").read_text(encoding="utf-8"))["cents"])
        said = re.search(r"has cost ([0-9]+(?:\.[0-9]+)?) US cents", Path(root, "README.md").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if said and abs(float(said.group(1)) - cents) >= 0.3:
        return f"The README says {said.group(1)} US cents, the ledger says {cents:.1f}. Change the number in the README before you push."
    return ""


def groups(found, made, root=ROOT):
    """[(title, [(code, path)])]: each changed file under the first turn that lists it, then the rest."""
    by_path = {path: code for code, path in found}
    taken, result = set(), []
    for number in sorted(made):
        own_patch = [f"patches/apply_turn{number}.py"]  # the patch file belongs to its turn
        listed = [path for path in made[number]["modified"] + made[number]["created"] + own_patch if path in by_path and path not in taken]
        taken.update(listed)
        if listed:
            result.append((f"Turn {number}: {turn_title(number, root)}", [(by_path[path], path) for path in sorted(listed)]))
    rest = [(code, path) for code, path in found if path not in taken]
    if rest:
        result.append(("Other changes (not made by a patch file)", sorted(rest, key=lambda item: item[1])))
    return result


def add_lines(paths):
    """git add lines with each path in double quotes (PowerShell safe), cut so that no line gets too long."""
    lines, current = [], []
    for path in paths:
        if current and len(" ".join(current)) + len(path) > LINE_LIMIT:
            lines.append("git add " + " ".join(current))
            current = []
        current.append('"' + path + '"')
    if current:
        lines.append("git add " + " ".join(current))
    return lines


def main(argv=None, root=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="What is changed and not in Git yet, by turn, and what the commit guard would stop (reads only).")
    parser.add_argument("--commands", action="store_true", help="also print the Git commands (they are only printed, never run)")
    parser.add_argument("--root", default=str(ROOT), help="the project folder (default: the folder above scripts)")
    args = parser.parse_args(argv)
    root = Path(root or args.root).resolve()
    print(FLAGS)
    try:
        top = toplevel(root)
    except (OSError, subprocess.CalledProcessError):
        print("Git could not be asked here. Is Git installed, and is this folder a Git repository?")
        return 2
    if os.path.normcase(str(top)) != os.path.normcase(str(root)):  # on Windows C: and c: are the same folder
        print("Stop: the top folder of Git is " + str(top) + ", not this project (" + str(root) + "). I will not describe a different repository.")
        return 2
    found = changes(root)
    if not found:
        print("Nothing is changed. There is nothing to push.")
        return 0
    judged = {path: verdict(path, code, root) for code, path in found}
    stop = [path for path, (kind, _) in judged.items() if kind == "stop"]
    look = [path for path, (kind, _) in judged.items() if kind == "check"]
    ready = {path for path, (kind, _) in judged.items() if kind == "ok"}
    made = manifests(root)
    print("Project: " + str(root))
    print(f"{len(found)} changed or new files: {len(ready)} fine, {len(look)} for you to look at, {len(stop)} that the guard would stop.")
    for title, listed in groups(found, made, root):
        print("")
        print(title)
        for code, path in listed:
            kind, why = judged[path]
            print(f"  {code:<8} {MARK[kind]:<6} {path}" + (("   <- " + why) if why else ""))
    note = cost_note(root)
    if note:
        print("")
        print("Number to fix: " + note)
    if stop:
        print("")
        print("Do not add the STOP files. The guard blocks them on purpose (keys, PDFs, question files, saved runs, big files). If one is a mistake, move it out of the folder.")
    if args.commands:
        print("")
        print("Commands you could run, one turn at a time. Nothing below was run. Look at git diff first.")
        print("A file that several turns changed is listed once, under the first of them, and git add takes the whole file.")
        for title, listed in groups(found, made, root):
            paths = [path for code, path in listed if path in ready and code != "deleted"]
            gone = [path for code, path in listed if code == "deleted" and judged[path][0] == "ok"]
            if not paths and not gone:
                continue
            print("")
            print("# " + title)
            for line in add_lines(paths + gone):
                print(line)
            print('git commit -m "' + title.replace('"', "") + '"')
        print("")
        print("Push only when you have decided to: git push. This script never pushes.")
    else:
        print("")
        print("To see the Git commands for each turn: python scripts\\push_list.py --commands (they are printed, never run).")
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'tests/test_sql_lab.py',
     "text": '"""Turn 5: the SQL lab (six .sql files, db\\\\psycopg2_lab.py and db\\\\sqlalchemy_lab.py), the key check of the SQL report and the push list.\n\nThree kinds of test:\n  1. No database (always run): the lab files are plain text that only builds and changes the schema lab; the Python labs refuse any other\n     schema; the push list can only run read only Git commands; the kinds of Supabase key are told apart and never shown.\n  2. A real Postgres on this computer (TEST_DATABASE_URL, like tests\\\\test_db_views.py), without pgvector: labs 1, 2, 3 (part 1), 5 and 6 on nine\n     made-up pieces, in a transaction that is rolled back; the two Python labs in a schema that is dropped again at the end.\n  3. A real pgvector (for example the pgvector/pgvector image on GitHub): the similarity cut-off and the hybrid search.\nA hosted database is never touched: the tests refuse any address that is not on this computer.\n\n    $env:TEST_DATABASE_URL = \'postgresql+psycopg2://postgres@localhost:55432/postgres\'        (PowerShell; your own local Postgres)\n    python -m pytest -q tests\\\\test_sql_lab.py\n"""\nimport base64\nimport json\nimport math\nimport os\nimport re\nimport shutil\nimport subprocess\nimport sys\nfrom pathlib import Path\n\nimport pytest\n\nROOT = Path(__file__).resolve().parent.parent\nsys.path.insert(0, str(ROOT))\nsys.path.insert(0, str(ROOT / "scripts"))\n\nimport config  # noqa: E402\nimport push_list  # noqa: E402\nfrom db import engine as dbe  # noqa: E402\n\nLAB = ROOT / "db"\nLAB_FILES = ("filings_lab.sql", "text_search_lab.sql", "functions_lab.sql", "hybrid_lab.sql", "jsonb_lab.sql", "write_lab.sql")\nVECTOR_MARK = "-- ===== From here on: needs pgvector"\nURL = os.getenv("TEST_DATABASE_URL", "")\nREAL_TABLES = ("requests", "eval_runs", "filing_chunks")\n\n\ndef text_of(name):\n    return (LAB / name).read_text(encoding="utf-8")\n\n\ndef code_of(name):\n    """The file without its comments."""\n    return "\\n".join(line.split("--", 1)[0] for line in text_of(name).splitlines())\n\n\nWRITES = (\n    r"insert\\s+into\\s+(\\S+)", r"delete\\s+from\\s+(\\S+)", r"(?<![\\w.])update\\s+(?!set\\b)(\\S+)", r"truncate(?:\\s+table)?\\s+(\\S+)",\n    r"drop\\s+(?:table|view|materialized\\s+view|function|index|schema|type)(?:\\s+if\\s+exists)?\\s+(\\S+)",\n    r"alter\\s+table(?:\\s+if\\s+exists)?(?:\\s+only)?\\s+(\\S+)",\n    r"create\\s+(?:or\\s+replace\\s+)?(?:unlogged\\s+)?(?:table|view|materialized\\s+view|function)(?:\\s+if\\s+not\\s+exists)?\\s+(\\S+)",\n    r"create\\s+(?:unique\\s+)?index(?:\\s+concurrently)?(?:\\s+if\\s+not\\s+exists)?\\s+\\S+\\s+on\\s+(?:only\\s+)?(\\S+)",\n    r"refresh\\s+materialized\\s+view(?:\\s+concurrently)?\\s+(\\S+)", r"create\\s+schema(?:\\s+if\\s+not\\s+exists)?\\s+(\\S+)",\n)\n\n\ndef write_targets(name):\n    found = []\n    code = code_of(name).lower()\n    for pattern in WRITES:\n        for match in re.finditer(pattern, code):\n            found.append(re.split(r"[\\s;(,]", match.group(1))[0])\n    return found\n\n\n# ---------- 1. no database: the files ----------\n\ndef test_the_six_lab_files_are_there_in_order_and_each_says_what_it_needs_first():\n    for number, name in enumerate(LAB_FILES, 1):\n        head = text_of(name).split("\\n\\n", 1)[0]\n        assert head.startswith(f"-- Turn 5, SQL lab {number} of 6:"), name\n        assert "Safe to run twice" in head, name\n        if number > 1:\n            assert "Needs" in head or "needs" in head, name\n    assert len(set(LAB_FILES)) == 6\n\n\ndef test_the_lab_files_are_plain_ascii_with_no_percent_sign_and_no_triple_quote():\n    for name in LAB_FILES:\n        text = text_of(name)\n        assert chr(37) not in text, name  # the database driver reads a percent sign as a marker\n        assert all(ord(character) < 128 for character in text), name\n        assert "\'\'\'" not in text, name\n\n\ndef test_every_statement_that_writes_or_drops_something_names_the_schema_lab():\n    for name in LAB_FILES:\n        targets = write_targets(name)\n        assert targets, name\n        for target in targets:\n            assert target == "lab" or target.startswith("lab."), name + ": " + target\n\n\ndef test_the_lab_files_never_change_the_real_tables_roles_or_settings():\n    for name in LAB_FILES:\n        code = code_of(name).lower()\n        for table in REAL_TABLES:\n            for pattern in WRITES:\n                for match in re.finditer(pattern, code):\n                    assert not match.group(1).startswith(table), name + ": " + match.group(0)\n        assert not re.search(r"\\b(grant|revoke|vacuum|copy|alter\\s+system|(create|alter|drop)\\s+role)\\b", code), name\n\n\ndef test_the_lab_files_hold_the_lessons_they_promise():\n    wanted = {\n        "filings_lab.sql": ("references lab.companies", "unique", "foreign_key_violation", "rank() over", "explain analyze"),\n        "text_search_lab.sql": ("ilike", "tsvector", "using gin", "websearch_to_tsquery", "ts_rank_cd", "ts_headline"),\n        "functions_lab.sql": ("language sql", "language plpgsql", "materialized view", "lab.similar_pieces", "<=>"),\n        "hybrid_lab.sql": ("full join", "1.0 / (rrf_constant", "returning id", "lab.hybrid_search"),\n        "jsonb_lab.sql": ("jsonb_array_elements", "@>", "jsonb_path_ops", "jsonb_path_query_array", "lab.try_jsonb"),\n        "write_lab.sql": ("on conflict", "returning", "on delete cascade", "check (", "truncate", "restart identity", "with moved as"),\n    }\n    for name, words in wanted.items():\n        text = text_of(name).lower()\n        for word in words:\n            assert word in text, name + ": " + word\n\n\ndef test_the_vector_part_of_the_functions_lab_comes_after_one_clear_marker():\n    text = text_of("functions_lab.sql")\n    assert text.count(VECTOR_MARK) == 1\n    before, after = text.split(VECTOR_MARK)\n    code_before = "\\n".join(line.split("--", 1)[0] for line in before.splitlines()).lower()\n    assert "vector" not in code_before, "part 1 must run without pgvector"\n    assert "create extension if not exists vector" in after\n\n\n# ---------- 1. no database: the two Python labs ----------\n\ndef test_the_python_labs_refuse_every_schema_except_lab_and_the_test_schemas():\n    pytest.importorskip("sqlalchemy")\n    pytest.importorskip("psycopg2")\n    from db import psycopg2_lab, sqlalchemy_lab\n\n    for module in (psycopg2_lab, sqlalchemy_lab):\n        assert module.check_schema("lab") == "lab" and module.check_schema("pytest_something_1") == "pytest_something_1"\n        for wrong in ("public", "practice", "information_schema", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):\n            with pytest.raises(ValueError):\n                module.check_schema(wrong)\n    assert len(psycopg2_lab.STEPS) == 8 and len(sqlalchemy_lab.STEPS) == 8\n\n\ndef test_the_python_labs_only_put_the_schema_into_a_statement_and_quote_it_as_an_identifier():\n    pytest.importorskip("psycopg2")\n    from psycopg2 import sql\n\n    from db import psycopg2_lab\n\n    statement = psycopg2_lab.fill("select count(*) from {schema}.py_notes where point_id = %s", "pytest_a_1")\n    assert isinstance(statement, sql.Composed)\n    assert [type(part).__name__ for part in statement.seq] == ["SQL", "Identifier", "SQL"], "the schema is the only part that is made into an identifier"\n    assert statement.seq[1].strings == ("pytest_a_1",) and statement.seq[2].string.endswith("where point_id = %s")\n    with pytest.raises(ValueError):\n        psycopg2_lab.fill("select 1 from {schema}.py_notes", "public")\n\n\ndef test_a_python_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):\n    pytest.importorskip("sqlalchemy")\n    pytest.importorskip("psycopg2")\n    from db import psycopg2_lab, sqlalchemy_lab\n\n    monkeypatch.setattr(config, "DATABASE_URL", None, raising=False)\n    for module in (psycopg2_lab, sqlalchemy_lab):\n        assert module.main([]) == 2\n        out = capsys.readouterr().out\n        assert "DATABASE_URL is not set" in out and out.startswith("COLAB: no")\n\n\ndef test_the_psycopg2_address_is_made_from_the_sqlalchemy_one(monkeypatch):\n    pytest.importorskip("psycopg2")\n    from db import psycopg2_lab\n\n    seen = {}\n\n    def fake_connect(address, **options):\n        seen["address"], seen["options"] = address, options\n        return object()\n\n    import psycopg2\n\n    monkeypatch.setattr(psycopg2, "connect", fake_connect)\n    psycopg2_lab.connect("postgres://someone:pw@db.example.com:5432/postgres")\n    assert seen["address"].startswith("postgresql://someone:pw@") and "+psycopg2" not in seen["address"]\n    assert seen["options"]["connect_timeout"] == dbe.CONNECT_SECONDS and seen["options"]["sslmode"] == "require"\n\n\n# ---------- 1. no database: the push list ----------\n\ndef test_the_push_list_can_only_run_read_only_git_commands():\n    source = (ROOT / "scripts" / "push_list.py").read_text(encoding="utf-8")\n    assert push_list.READ_ONLY_GIT == ("rev-parse", "status", "ls-files")\n    assert not re.search(r"git\\(\\s*[\\[(]\\s*[\\"\'](add|commit|push|reset|checkout|clean|rm|stash|restore|rebase|merge|pull|fetch|tag|branch|mv|apply)[\\"\']", source)\n    for forbidden in ("add", "commit", "push", "reset", "checkout", "clean", "rm", "stash", "restore", "branch"):\n        with pytest.raises(ValueError):\n            push_list.git([forbidden, "x"])\n    with pytest.raises(ValueError):\n        push_list.git([])\n\n\ndef test_the_push_list_cuts_long_git_add_lines_and_quotes_every_path():\n    lines = push_list.add_lines([f"dir/file_{number:03d}.py" for number in range(120)])\n    assert len(lines) > 1 and all(line.startswith("git add ") and len(line) < 900 for line in lines)\n    assert push_list.add_lines(["a b/c.py"]) == [\'git add "a b/c.py"\']\n    assert push_list.add_lines([]) == []\n\n\n# ---------- 1. no database: the kind of the Supabase key ----------\n\ndef fake_jwt(role):\n    def part(data):\n        return base64.urlsafe_b64encode(json.dumps(data).encode("utf-8")).decode("ascii").rstrip("=")\n\n    return ".".join([part({"alg": "HS256", "typ": "JWT"}), part({"iss": "supabase", "role": role}), "sig" + "n" * 20])\n\n\ndef test_the_kind_of_a_supabase_key_is_read_from_its_shape_and_the_key_is_never_returned():\n    from db import sql_report\n\n    assert sql_report.key_kind(fake_jwt("service_role")) == ("a service_role key", True)\n    assert sql_report.key_kind(fake_jwt("anon")) == ("an anon key", False)\n    assert sql_report.key_kind("sb_secret_" + "x" * 30) == ("a secret key", True)\n    assert sql_report.key_kind("sb_publishable_" + "x" * 30) == ("a publishable key", False)\n    assert sql_report.key_kind("") == ("not set", None) and sql_report.key_kind(None) == ("not set", None)\n    assert sql_report.key_kind("just some text")[1] is None and sql_report.key_kind("a.b.c")[1] is None\n    assert sql_report.key_kind(fake_jwt("authenticated"))[1] is None\n    assert sql_report.key_kind("x." + base64.urlsafe_b64encode(b"[1, 2]").decode() + ".y")[1] is None  # a JSON list, not an object\n    for key in (fake_jwt("anon"), "sb_secret_" + "x" * 30):\n        assert key not in " ".join(str(item) for item in sql_report.key_kind(key))\n\n\ndef facts(key_bypasses, kind, tables=(), login_bypasses=True, postgres=True):\n    return {"key_kind": kind, "key_bypasses": key_bypasses, "postgres": postgres, "login": "postgres" if postgres else None,\n            "login_bypasses": login_bypasses if postgres else None, "tables": [dict(item) for item in tables]}\n\n\ndef test_the_verdict_says_when_switching_on_rls_is_safe_when_it_would_break_the_log_and_when_it_cannot_say():\n    from db import sql_report\n\n    open_table = {"table_name": "requests", "rls_on": False, "anon_can_read": True}\n    closed_table = {"table_name": "eval_runs", "rls_on": True, "anon_can_read": False}\n    safe = "\\n".join(sql_report.security_lines(facts(True, "a service_role key", [open_table, closed_table])))\n    assert "is safe for the app" in safe and "WARNING: requests can be read with the anon key" in safe and "eval_runs" in safe\n    assert "WARNING: eval_runs" not in safe\n    stop = "\\n".join(sql_report.security_lines(facts(False, "an anon key", [open_table])))\n    assert "Do NOT switch RLS on" in stop and "is safe for the app" not in stop\n    unknown = "\\n".join(sql_report.security_lines(facts(None, "a key of an unknown kind")))\n    assert "cannot say" in unknown and "is safe for the app" not in unknown\n    missing = "\\n".join(sql_report.security_lines(facts(None, "not set")))\n    assert "SUPABASE_KEY is not set" in missing and "local files" in missing\n    sqlite = "\\n".join(sql_report.security_lines(facts(True, "a secret key", postgres=False)))\n    assert "not Postgres" in sqlite\n\n\ndef test_the_security_check_shows_the_kind_of_the_key_and_never_the_key(monkeypatch, capsys):\n    from db import sql_report\n\n    key = fake_jwt("anon")\n    monkeypatch.setattr(config, "SUPABASE_KEY", key, raising=False)\n    engine = dbe.make_engine("sqlite://")\n    assert sql_report.main(["--security"], engine=engine) == 0\n    out = capsys.readouterr().out\n    assert out.startswith("COLAB: no") and "an anon key" in out and "Do NOT switch RLS on" in out\n    assert key not in out and key.split(".")[1] not in out and key.split(".")[2] not in out\n\n\n# ---------- 1. no database: the page and the README ----------\n\ndef test_the_sql_report_page_lists_the_lab_and_the_readme_names_every_new_file():\n    page = (ROOT / "app" / "sql_report_page.py").read_text(encoding="utf-8")\n    readme = (ROOT / "README.md").read_text(encoding="utf-8")\n    for name in LAB_FILES + ("psycopg2_lab.py", "sqlalchemy_lab.py"):\n        assert name in page, name\n    for name in ("filings_lab", "psycopg2_lab", "sqlalchemy_lab", "push_list", "rerank_test"):\n        assert name in readme, name\n\n\n# ---------- 2 and 3. a real Postgres on this computer ----------\n\ndef local_database():\n    if not URL:\n        return False\n    from sqlalchemy.engine import make_url\n\n    return (make_url(dbe.normalize_url(URL)).host or "") in dbe.LOCAL_HOSTS\n\n\nneeds_postgres = pytest.mark.skipif(not local_database(), reason="set TEST_DATABASE_URL to a Postgres on this computer to run the labs")\n\n\ndef fake_vector(seed, size=384):\n    """A vector of 384 numbers. The same seed gives the same vector, and two seeds that differ give vectors that point in other directions."""\n    return "[" + ",".join(format(math.sin((number + 1) * seed), ".6f") for number in range(size)) + "]"\n\n\nPIECES = [  # point_id, doc, company, year, type, page, piece, text, access, seed of the vector\n    ("p1", "3M_2018_10K", "3M", 2018, "10K", 59, 0, "Capital expenditures were 1,577 million in 2018 and the company expects capital expenditures to be higher next year.", "public", 1.0),\n    ("p2", "3M_2018_10K", "3M", 2018, "10K", 60, 0, "Capital expenditures, also called purchases of property, plant and equipment, totaled 1,577 million. Capital expenditures matter.", "public", 2.0),\n    ("p3", "3M_2018_10K", "3M", 2018, "10K", 60, 1, "Net income attributable to 3M was 5,349 million in 2018.", "public", 3.0),\n    ("p4", "3M_2018_10K", "3M", 2018, "10K", 61, 0, "The board declared a dividend of 1.44 per share every quarter.", "public", 4.0),\n    ("p5", "3M_2019_10K", "3M", 2019, "10K", 40, 0, "Net income was 4,570 million in 2019. Capital expenditures of 1,750 million were spent on new plants.", "public", 5.0),\n    ("p6", "3M_2019_10K", "3M", 2019, "10K", 41, 0, "Restructuring charges reduced net operating income.", "public", 6.0),\n    ("p7", "Apple_2020_10K", "Apple", 2020, "10K", 22, 0, "Net sales were 274,515 million. Capital expenditure for property and equipment was 7,309 million.", "public", 7.0),\n    ("p8", "Apple_2020_10K", "Apple", 2020, "10K", 23, 0, "Services net sales increased.", "public", 8.0),\n    ("p9", "HR_2020_policy", "Acme Internal", 2020, "policy", 1, 0, "Salary bands are confidential. Capital expenditures are not discussed here.", "hr", 9.0),\n]\nREQUESTS = [\n    dict(role="guest", mode="plain", found=True, citations=[{"doc": "3M_2018_10K", "page": 60}, {"doc": "3M_2018_10K", "page": 59}], steps=[], cost_cents=1.2, blocked=""),\n    dict(role="guest", mode="plain", found=True, citations=[{"doc": "3M_2018_10K", "page": 60}], steps=[], cost_cents=1.0, blocked=""),\n    dict(role="staff", mode="agent", found=True, citations=[{"doc": "Apple_2020_10K", "page": 22}], steps=[{"tool": "search"}, {"tool": "calculate"}], cost_cents=3.0, blocked=""),\n    dict(role="guest", mode="plain", found=False, citations=[], steps=[], cost_cents=0.5, blocked="advice"),\n]\n\n\ndef vector_ready(connection):\n    """True when this server has pgvector and it is on in the transaction of the test (switched on here, and rolled back at the end)."""\n    from sqlalchemy import text\n\n    if connection.execute(text("select count(*) from pg_extension where extname = \'vector\'")).scalar():\n        return True\n    if not connection.execute(text("select count(*) from pg_available_extensions where name = \'vector\'")).scalar():\n        return False\n    try:\n        with connection.begin_nested():\n            connection.exec_driver_sql("create extension vector")\n        return True\n    except Exception:  # noqa: BLE001 - the login may not create extensions: then the vector tests are skipped\n        return False\n\n\n@pytest.fixture\ndef pg():\n    """An open transaction with the schema pytest_lab as first place of the search path, a stand-in filing_chunks and the real requests table. Rolled back at the end."""\n    pytest.importorskip("sqlalchemy")\n    pytest.importorskip("psycopg2")\n    from sqlalchemy import create_engine, text\n\n    engine = create_engine(dbe.normalize_url(URL))\n    connection = engine.connect()\n    transaction = connection.begin()\n    try:\n        connection.exec_driver_sql("create schema pytest_lab")\n        connection.exec_driver_sql("set local search_path = pytest_lab, public")\n        connection.vector = vector_ready(connection)\n        column = "embedding vector(384) not null" if connection.vector else "embedding text"\n        connection.exec_driver_sql(\n            "create table filing_chunks (point_id text primary key, doc text not null default \'\', company text not null default \'\', year integer not null default 0, "\n            "period text not null default \'\', type text not null default \'\', page integer not null default 0, piece integer not null default 0, "\n            "text text not null default \'\', source text not null default \'\', access text not null default \'\', " + column + ", copied_at timestamptz not null default now())")\n        for point_id, doc, company, year, kind, page, piece, body, access, seed in PIECES:\n            connection.execute(\n                text("insert into filing_chunks (point_id, doc, company, year, period, type, page, piece, text, access, embedding) "\n                     "values (:point_id, :doc, :company, :year, \'FY\', :type, :page, :piece, :text, :access, " + ("cast(:embedding as vector)" if connection.vector else ":embedding") + ")"),\n                dict(point_id=point_id, doc=doc, company=company, year=year, type=kind, page=page, piece=piece, text=body, access=access, embedding=fake_vector(seed)))\n        connection.exec_driver_sql((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))\n        for record in REQUESTS:\n            connection.execute(\n                text("insert into requests (role, mode, found, citations, steps, cost_cents, blocked) "\n                     "values (:role, :mode, :found, cast(:citations as jsonb), cast(:steps as jsonb), :cost_cents, :blocked)"),\n                dict(record, citations=json.dumps(record["citations"]), steps=json.dumps(record["steps"])))\n    except BaseException:\n        transaction.rollback()\n        connection.close()\n        engine.dispose()\n        raise\n    yield connection\n    transaction.rollback()\n    connection.close()\n    engine.dispose()\n\n\ndef run_lab(connection, name, vector=None):\n    """Run one lab file. Without pgvector only the part before the vector marker runs."""\n    script = text_of(name)\n    if not connection.vector if vector is None else not vector:\n        script = script.split(VECTOR_MARK)[0]\n    connection.exec_driver_sql(script)\n\n\ndef build(connection, upto):\n    """Run the labs in order up to and including the one named (the later labs need the earlier ones)."""\n    for name in LAB_FILES[: LAB_FILES.index(upto) + 1]:\n        if name == "hybrid_lab.sql" and not connection.vector:\n            continue\n        run_lab(connection, name)\n\n\ndef fetch(connection, sql, **params):\n    from sqlalchemy import text\n\n    return [dict(item) for item in connection.execute(text(sql), params).mappings().all()]\n\n\ndef need_vector(connection):\n    if not connection.vector:\n        pytest.skip("this Postgres has no pgvector (GitHub runs these in the job pgvector)")\n\n\n@needs_postgres\ndef test_lab_1_builds_the_three_tables_with_their_keys_and_the_exercises_answer_as_worked_out_by_hand(pg):\n    run_lab(pg, "filings_lab.sql")\n    assert fetch(pg, "select (select count(*) from lab.companies) as c, (select count(*) from lab.filings) as f, (select count(*) from lab.pieces) as p") == [{"c": 3, "f": 4, "p": 9}]\n    kinds = {item["contype"]: item["n"] for item in fetch(pg, "select c.contype, count(*) as n from pg_constraint c join pg_namespace s on s.oid = c.connamespace where s.nspname = \'lab\' group by 1")}\n    assert kinds["p"] == 3 and kinds["f"] == 2 and kinds["u"] == 2\n    assert fetch(pg, "select company, pieces from (select c.name as company, count(*) as pieces from lab.companies c join lab.filings f on f.company_id = c.id join lab.pieces p on p.filing_id = f.id group by 1) x order by 2 desc, 1") == [\n        {"company": "3M", "pieces": 6}, {"company": "Apple", "pieces": 2}, {"company": "Acme Internal", "pieces": 1}]\n    assert fetch(pg, "select step, answer from lab.lesson_log order by step") == [\n        {"step": 1, "answer": "refused: foreign key violation"}, {"step": 2, "answer": "refused: unique violation"}, {"step": 3, "answer": "refused: not null violation"}]\n    assert fetch(pg, "select count(*) as n from lab.companies c where not exists (select 1 from lab.filings f where f.company_id = c.id)") == [{"n": 0}]\n    run_lab(pg, "filings_lab.sql")  # safe to run twice\n    assert fetch(pg, "select count(*) as p from lab.pieces") == [{"p": 9}]\n\n\n@needs_postgres\ndef test_lab_1_leaves_the_real_tables_as_they_were(pg):\n    before = {name: fetch(pg, "select count(*) as n from " + name)[0]["n"] for name in ("requests", "filing_chunks", "eval_runs")}\n    columns = fetch(pg, "select column_name from information_schema.columns where table_schema = \'pytest_lab\' and table_name = \'requests\' order by ordinal_position")\n    for name in LAB_FILES:\n        if name == "hybrid_lab.sql" and not pg.vector:\n            continue\n        build(pg, name)\n    after = {name: fetch(pg, "select count(*) as n from " + name)[0]["n"] for name in ("requests", "filing_chunks", "eval_runs")}\n    assert before == after == {"requests": 4, "filing_chunks": 9, "eval_runs": 0}\n    assert fetch(pg, "select column_name from information_schema.columns where table_schema = \'pytest_lab\' and table_name = \'requests\' order by ordinal_position") == columns\n\n\n@needs_postgres\ndef test_a_lab_that_needs_the_first_lab_says_so_in_one_plain_sentence(pg):\n    from sqlalchemy.exc import DBAPIError\n\n    for name in ("text_search_lab.sql", "functions_lab.sql", "write_lab.sql"):\n        with pytest.raises(DBAPIError) as caught:\n            with pg.begin_nested():\n                run_lab(pg, name)\n        assert "Run db/filings_lab.sql first" in str(caught.value)\n    with pytest.raises(DBAPIError) as caught:\n        with pg.begin_nested():\n            run_lab(pg, "jsonb_lab.sql")\n    assert "filings_lab.sql first" in str(caught.value)\n\n\n@needs_postgres\ndef test_lab_2_finds_the_same_pieces_with_ilike_and_with_full_text_search_and_ranks_them(pg):\n    build(pg, "text_search_lab.sql")\n    assert fetch(pg, "select count(*) as n from lab.pieces where text ilike chr(37) || \'capital expenditure\' || chr(37)") == [{"n": 5}]\n    assert fetch(pg, "select count(*) as n from lab.pieces where fts @@ websearch_to_tsquery(\'english\', \'capital expenditures\')") == [{"n": 5}]\n    assert fetch(pg, "select count(*) as n from lab.pieces where fts @@ websearch_to_tsquery(\'english\', \'the and of\')") == [{"n": 0}]\n    assert fetch(pg, "select (select count(*) from lab.pieces where fts @@ phraseto_tsquery(\'english\', \'net income\')) as phrase, "\n                     "(select count(*) from lab.pieces where fts @@ to_tsquery(\'english\', \'net <2> income\')) as one_between, "\n                     "(select count(*) from lab.pieces where fts @@ to_tsquery(\'english\', \'net & income\')) as both") == [{"phrase": 2, "one_between": 1, "both": 3}]\n    top = fetch(pg, "select p.point_id from lab.pieces p where p.fts @@ websearch_to_tsquery(\'english\', \'capital expenditures\') "\n                    "order by ts_rank_cd(p.fts, websearch_to_tsquery(\'english\', \'capital expenditures\')) desc, p.point_id limit 2")\n    assert [item["point_id"] for item in top] == ["p1", "p2"], "the two pieces that say it twice come first"\n    assert fetch(pg, "select count(*) as n from pg_indexes where schemaname = \'lab\' and indexname = \'lab_pieces_fts_idx\' and indexdef like \'" + chr(37) + "gin" + chr(37) + "\'") == [{"n": 1}]\n    assert fetch(pg, "select is_generated from information_schema.columns where table_schema = \'lab\' and table_name = \'pieces\' and column_name = \'fts\'") == [{"is_generated": "ALWAYS"}]\n\n\n@needs_postgres\ndef test_lab_3_functions_return_what_the_page_reader_and_the_views_return(pg):\n    from sqlalchemy.exc import DBAPIError\n\n    build(pg, "functions_lab.sql")\n    assert fetch(pg, "select lab.cite(\'3M_2018_10K\', 60) as c") == [{"c": "[3M_2018_10K, page 60]"}]\n    assert fetch(pg, "select * from lab.top_companies(2)") == [{"company": "3M", "filings": 2, "pieces": 6}, {"company": "Apple", "filings": 1, "pieces": 2}]\n    assert len(fetch(pg, "select * from lab.top_companies()")) == 3\n    assert fetch(pg, "select lab.page_text(\'3M_2018_10K\', 60) as t")[0]["t"] == PIECES[1][7] + " " + PIECES[2][7]\n    with pytest.raises(DBAPIError) as caught:\n        with pg.begin_nested():\n            pg.exec_driver_sql("select lab.page_text(\'3M_2018_10K\', 999)")\n    assert "no page 999 in the filing 3M_2018_10K" in str(caught.value)\n    assert fetch(pg, "select lab.try_jsonb(\'not json\') is null as bad, lab.try_jsonb(\'[1]\') is not null as good") == [{"bad": True, "good": True}]\n    assert len(fetch(pg, "select * from lab.filing_overview")) == 4\n    assert fetch(pg, "select pieces from lab.company_totals where company = \'3M\'") == [{"pieces": 6}]\n\n\n@needs_postgres\ndef test_lab_3_the_similarity_cut_off_gives_back_fewer_pieces_when_nothing_is_close(pg):\n    need_vector(pg)\n    build(pg, "functions_lab.sql")\n    close = fetch(pg, "select point_id from lab.similar_pieces(cast(:q as vector), 0.99, 5)", q=fake_vector(2.0))\n    assert close == [{"point_id": "p2"}], "only the piece with the very same vector passes a high cut-off"\n    assert len(fetch(pg, "select point_id from lab.similar_pieces(cast(:q as vector), -1, 5)", q=fake_vector(2.0))) == 5, "with no cut-off the search always gives k pieces"\n    assert fetch(pg, "select count(*) as n from lab.similar_pieces(cast(:q as vector), 0.99, 5)", q=fake_vector(123.456)) == [{"n": 0}]\n    top = fetch(pg, "select point_id, similarity from lab.similar_pieces(cast(:q as vector), 0.5, 3)", q=fake_vector(5.0))\n    assert top[0]["point_id"] == "p5" and abs(top[0]["similarity"] - 1.0) < 1e-6\n\n\n@needs_postgres\ndef test_lab_4_the_hybrid_search_fuses_the_two_lists_and_a_piece_found_by_both_comes_first(pg):\n    need_vector(pg)\n    build(pg, "hybrid_lab.sql")\n    assert fetch(pg, "select id, question from lab.query_vectors") == [{"id": 1, "question": "capital expenditures"}]\n    records = fetch(pg, "select * from lab.hybrid_search(\'capital expenditures\', cast(:q as vector), 5)", q=fake_vector(1.0))\n    assert len(records) == 5 and records[0]["point_id"] == "p1" and records[0]["text_rank"] == 1 and records[0]["vector_rank"] == 1\n    scores = [item["score"] for item in records]\n    assert scores == sorted(scores, reverse=True) and abs(records[0]["score"] - 2.0 / 61) < 1e-9\n    assert all(item["text_rank"] is not None or item["vector_rank"] is not None for item in records)\n    wide = fetch(pg, "select point_id, text_rank, vector_rank from lab.hybrid_search(\'zzzz nothing\', cast(:q as vector), 3)", q=fake_vector(7.0))\n    assert [item["point_id"] for item in wide][0] == "p7" and all(item["text_rank"] is None for item in wide), "a question no word matches is still answered by meaning"\n\n\n@needs_postgres\ndef test_lab_5_the_citations_in_the_log_are_counted_unpacked_and_joined_to_the_filings(pg):\n    build(pg, "jsonb_lab.sql")\n    assert fetch(pg, "select count(*) as n from lab.requests_copy") == [{"n": 4}]\n    columns = {item["column_name"] for item in fetch(pg, "select column_name from information_schema.columns where table_schema = \'lab\' and table_name = \'requests_copy\'")}\n    assert "question" not in columns and "answer" not in columns and "citations" in columns\n    assert fetch(pg, "select jsonb_array_length(citations) as n, count(*) as answers from lab.requests_copy group by 1 order by 1") == [\n        {"n": 0, "answers": 1}, {"n": 1, "answers": 2}, {"n": 2, "answers": 1}]\n    cited = fetch(pg, "select c.item ->> \'doc\' as doc, (c.item ->> \'page\')::integer as page, count(*) as n from lab.requests_copy r, jsonb_array_elements(r.citations) as c(item) group by 1, 2 order by 3 desc, 1, 2")\n    assert cited[0] == {"doc": "3M_2018_10K", "page": 60, "n": 2} and len(cited) == 3\n    assert fetch(pg, "select co.name as company, count(*) as n from lab.requests_copy r, jsonb_array_elements(r.citations) as c(item) "\n                     "join lab.filings f on f.doc = c.item ->> \'doc\' join lab.companies co on co.id = f.company_id group by 1 order by 2 desc") == [\n        {"company": "3M", "n": 3}, {"company": "Apple", "n": 1}]\n    assert fetch(pg, "select count(*) as n from lab.requests_copy where citations @> \'[{\\"doc\\": \\"3M_2018_10K\\"}]\'::jsonb") == [{"n": 2}]\n    assert fetch(pg, "select mode, round(avg(jsonb_array_length(steps)), 2)::float as steps from lab.requests_copy group by 1 order by 1") == [\n        {"mode": "agent", "steps": 2.0}, {"mode": "plain", "steps": 0.0}]\n    assert fetch(pg, "select count(*) as n from pg_indexes where schemaname = \'lab\' and indexname = \'lab_requests_citations_gin\'") == [{"n": 1}]\n\n\n@needs_postgres\ndef test_lab_6_writes_only_into_its_own_tables_and_a_rolled_back_block_leaves_the_pieces_as_they_were(pg):\n    build(pg, "write_lab.sql")\n    assert fetch(pg, "select id, note from lab.piece_notes") == [{"id": 1, "note": "first note after the truncate"}], "the truncate restarted the ids"\n    assert fetch(pg, "select point_id, kind from lab.archived_notes") == [{"point_id": "p1", "kind": "good_page"}], "the note moved by the data-modifying CTE"\n    assert fetch(pg, "select step, answer from lab.write_log order by step") == [\n        {"step": 1, "answer": "refused: check violation"}, {"step": 2, "answer": "refused: check violation"}, {"step": 3, "answer": "refused: foreign key violation"}]\n    assert fetch(pg, "select step, notes, pieces from lab.rollback_log order by step") == [\n        {"step": "1 before", "notes": 2, "pieces": 9}, {"step": "2 inside the block", "notes": 1, "pieces": 8}, {"step": "3 after the rollback", "notes": 2, "pieces": 9}]\n    assert fetch(pg, "select count(*) as n from lab.pieces") == [{"n": 9}]\n    run_lab(pg, "write_lab.sql")  # safe to run twice\n    assert fetch(pg, "select count(*) as n from lab.piece_notes") == [{"n": 1}]\n\n\n@needs_postgres\ndef test_the_psycopg2_lab_runs_its_eight_steps_twice_and_keeps_to_its_schema():\n    pytest.importorskip("psycopg2")\n    import psycopg2\n\n    from db import psycopg2_lab\n\n    address = dbe.normalize_url(URL).replace("postgresql+psycopg2://", "postgresql://", 1)\n    schema = "pytest_pylab_" + str(os.getpid())\n    connection = psycopg2.connect(address)\n    messages = []\n    try:\n        first = psycopg2_lab.run(connection, schema=schema, say=messages.append)\n        second = psycopg2_lab.run(connection, schema=schema, say=lambda text: None)\n        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]\n        assert first["step_3_insert_returning"]["id"] == second["step_3_insert_returning"]["id"], "the upsert gives the same id the second time"\n        assert first["step_2_identifier"]["hostile"].startswith(\'"x""\')\n        assert first["step_5_commit_and_rollback"]["after"] == first["step_5_commit_and_rollback"]["before"] and first["step_5_commit_and_rollback"]["inside"] == first["step_5_commit_and_rollback"]["before"] + 1\n        assert first["step_6_errors"] == {"caught": ["UniqueViolation", "CheckViolation"], "still_works": True}\n        assert first["step_7_server_side_cursor"] == {"records": 5000, "chunks": 5}\n        assert first["step_8_hostile_text"]["same"] and first["step_8_hostile_text"]["notes"] == 102\n        cursor = connection.cursor()\n        cursor.execute("select table_name from information_schema.tables where table_schema = %s order by 1", (schema,))\n        assert [item[0] for item in cursor.fetchall()] == ["py_notes", "py_pages"]\n        psycopg2_lab.clean(connection, schema=schema)\n        cursor.execute("select count(*) from information_schema.tables where table_schema = %s", (schema,))\n        assert cursor.fetchone()[0] == 0\n    finally:\n        connection.rollback()\n        connection.autocommit = True\n        connection.cursor().execute("drop schema if exists " + schema + " cascade")\n        connection.close()\n\n\n@needs_postgres\ndef test_the_sqlalchemy_lab_runs_its_eight_steps_twice_and_keeps_to_its_schema():\n    pytest.importorskip("sqlalchemy")\n    pytest.importorskip("psycopg2")\n    from sqlalchemy import text\n\n    from db import sqlalchemy_lab\n\n    engine = dbe.make_engine(URL, read_only=False)\n    schema = "pytest_salab_" + str(os.getpid())\n    messages = []\n    try:\n        first = sqlalchemy_lab.run(engine, schema=schema, say=messages.append)\n        second = sqlalchemy_lab.run(engine, schema=schema, say=lambda line: None)\n        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]\n        assert first["step_1_create_and_inspect"]["columns"] == ["id", "point_id", "note", "kind", "created_at"]\n        assert first["step_2_core_upsert_returning"]["id"] == second["step_2_core_upsert_returning"]["id"]\n        assert first["step_3_what_is_sent"]["params"] == {"kind_1": "good_page"} and ":kind_1" in first["step_3_what_is_sent"]["sent"]\n        assert first["step_5_queries"]["counts"] == {"good_page": 2, "other": 2} and first["step_6_unit_of_work"] == {"kind_after": "wrong_page", "left": 0}\n        assert first["step_7_error_and_rollback"] == {"error": "UniqueViolation", "thrown_away": 0}\n        assert first["step_8_two_ways"] == {"orm": 3, "core": 3}\n        with engine.connect() as connection:\n            assert connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema}).scalar() == 1\n        sqlalchemy_lab.clean(engine, schema=schema)\n        with engine.connect() as connection:\n            assert connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema}).scalar() == 0\n    finally:\n        with engine.begin() as connection:\n            connection.exec_driver_sql("drop schema if exists " + schema + " cascade")\n        engine.dispose()\n\n\n@needs_postgres\ndef test_the_security_facts_come_from_the_catalog_of_a_real_postgres(pg):\n    from db import sql_report\n\n    if fetch(pg, "select to_regclass(\'public.requests\') is not null as there")[0]["there"]:\n        pytest.skip("a public.requests table exists in this database already")\n    pg.exec_driver_sql("create table public.requests (id integer)")\n    found = sql_report.security_facts(pg)\n    assert found["login_bypasses"] is True, "the test login is a superuser, which bypasses RLS"\n    assert [item["table_name"] for item in found["tables"]] == ["requests"] and found["tables"][0]["rls_on"] is False\n    pg.exec_driver_sql("alter table public.requests enable row level security")\n    assert sql_report.security_facts(pg)["tables"][0]["rls_on"] is True\n    if not fetch(pg, "select count(*) as n from pg_roles where rolname = \'anon\'")[0]["n"]:\n        assert found["tables"][0]["anon_can_read"] is False\n        pg.exec_driver_sql("create role anon nologin")\n        pg.exec_driver_sql("grant select on public.requests to anon")\n        assert sql_report.security_facts(pg)["tables"][0]["anon_can_read"] is True\n\n\n# ---------- the push list on a made-up repository ----------\n\ndef make_repo(tmp_path):\n    """A small Git repository with one committed file, one changed file, new files that are fine and new files that the guard must stop."""\n    if shutil.which("git") is None:\n        pytest.skip("Git is not installed here")\n\n    def run(*arguments):\n        subprocess.run(["git"] + list(arguments), cwd=str(tmp_path), check=True, capture_output=True)\n\n    run("init", "-q")\n    run("config", "user.email", "test@example.com")\n    run("config", "user.name", "Test")\n    run("config", "commit.gpgsign", "false")  # a signing rule in your own Git settings must not stop the made-up commit\n    (tmp_path / "a.py").write_text("print(1)\\n", encoding="utf-8")\n    (tmp_path / "gone.py").write_text("print(0)\\n", encoding="utf-8")\n    run("add", "a.py", "gone.py")\n    run("commit", "-q", "-m", "first")\n    (tmp_path / "a.py").write_text("print(2)\\n", encoding="utf-8")\n    (tmp_path / "gone.py").unlink()\n    (tmp_path / "db").mkdir()\n    (tmp_path / "db" / "new_lab.sql").write_text("select 1;\\n", encoding="utf-8")\n    (tmp_path / "scratch_practice.py").write_text("print(3)\\n", encoding="utf-8")\n    (tmp_path / ".env").write_text("A=1\\n", encoding="utf-8")\n    (tmp_path / "data" / "pdfs").mkdir(parents=True)\n    (tmp_path / "data" / "pdfs" / "x.pdf").write_bytes(b"\\x25PDF")\n    (tmp_path / "patches").mkdir()\n    (tmp_path / "patches" / "apply_turn1.py").write_text("TITLE = \'a made-up first turn\'\\n", encoding="utf-8")\n    (tmp_path / ".patches_backup" / "turn1").mkdir(parents=True)\n    (tmp_path / ".patches_backup" / "turn1" / "manifest.json").write_text(json.dumps({"modified": ["a.py"], "created": ["db/new_lab.sql"]}), encoding="utf-8")\n    (tmp_path / ".patches_backup" / "turn1_undone_20260101_000000").mkdir()\n    (tmp_path / ".patches_backup" / "turn1_undone_20260101_000000" / "manifest.json").write_text(json.dumps({"modified": ["gone.py"], "created": []}), encoding="utf-8")\n    return tmp_path\n\n\ndef staged(tmp_path):\n    return subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=str(tmp_path), capture_output=True, check=True).stdout.decode()\n\n\ndef test_the_push_list_groups_by_turn_marks_what_the_guard_stops_and_changes_nothing(tmp_path, capsys):\n    repo = make_repo(tmp_path)\n    assert push_list.main(["--root", str(repo)]) == 1\n    out = capsys.readouterr().out\n    assert out.startswith("COLAB: no") and "Turn 1: a made-up first turn" in out\n    section = out.split("Turn 1: a made-up first turn")[1].split("Other changes")[0]\n    assert "a.py" in section and "db/new_lab.sql" in section and "gone.py" not in section\n    assert re.search(r"new\\s+STOP\\s+\\.env", out) and re.search(r"STOP\\s+data/pdfs/x\\.pdf", out)\n    assert re.search(r"new\\s+LOOK\\s+scratch_practice\\.py", out) and re.search(r"deleted\\s+fine\\s+gone\\.py", out)\n    assert "git add" not in out and "--commands" in out\n    assert staged(repo) == "", "the list never adds anything"\n\n\ndef test_the_push_list_prints_commands_for_the_fine_files_only_and_never_runs_them(tmp_path, capsys):\n    repo = make_repo(tmp_path)\n    push_list.main(["--root", str(repo), "--commands"])\n    out = capsys.readouterr().out\n    assert \'git add "a.py" "db/new_lab.sql"\' in out and \'git commit -m "Turn 1: a made-up first turn"\' in out\n    assert \'".env"\' not in out and "x.pdf" not in out.split("Commands you could run")[1] and "scratch_practice" not in out.split("Commands you could run")[1]\n    assert "Push only when you have decided to" in out\n    assert staged(repo) == "" and subprocess.run(["git", "log", "--oneline"], cwd=str(repo), capture_output=True).stdout.decode().count("\\n") == 1\n\n\ndef test_the_push_list_refuses_to_describe_a_repository_above_the_project_folder(tmp_path, capsys):\n    repo = make_repo(tmp_path)\n    inner = repo / "inner_project"\n    inner.mkdir()\n    assert push_list.main(["--root", str(inner)]) == 2\n    assert "not this project" in capsys.readouterr().out\n    assert staged(repo) == ""\n\n\ndef test_the_push_list_says_when_the_readme_cost_is_not_the_ledger_cost(tmp_path, capsys):\n    repo = make_repo(tmp_path)\n    (repo / "data").mkdir(exist_ok=True)\n    (repo / "data" / "ledger.json").write_text(json.dumps({"cents": 51.3, "calls": 5}), encoding="utf-8")\n    (repo / "README.md").write_text("The whole project has cost 49.4 US cents of Claude calls so far.\\n", encoding="utf-8")\n    push_list.main(["--root", str(repo)])\n    assert "The README says 49.4 US cents, the ledger says 51.3" in capsys.readouterr().out\n    (repo / "README.md").write_text("The whole project has cost 51.3 US cents of Claude calls so far.\\n", encoding="utf-8")\n    push_list.main(["--root", str(repo)])\n    assert "Number to fix" not in capsys.readouterr().out\n'},
]

NEXT = ['Check the new tests on your own Windows Postgres (it has no pgvector, so the vector parts are skipped): $env:TEST_DATABASE_URL = '
 "'postgresql+psycopg2://postgres@localhost:55432/postgres' and then python -m pytest -q tests\\test_sql_lab.py",
 'Supabase, SQL Editor: run the six files in this order: db\\filings_lab.sql, text_search_lab.sql, functions_lab.sql, hybrid_lab.sql, jsonb_lab.sql, '
 'write_lab.sql. Each says what it needs first and is safe to run twice. The editor may ask for a confirmation because of DROP: every DROP starts '
 'with lab.',
 'python -m db.psycopg2_lab and python -m db.sqlalchemy_lab run eight steps each on DATABASE_URL (the login must be allowed to write). Add --clean '
 'to drop their tables.',
 'Before you click Enable RLS on requests or eval_runs in Supabase: python -m db.sql_report --security. It prints the kind of the key, never the '
 'key. The online app has its own copy of the key in its Secrets box, which must be the same kind.',
 'python scripts\\push_list.py shows what is changed and not in Git yet, by turn. Add --commands to print the git add lines. They are only printed, '
 'never run.',
 'Not run by me: your Supabase, your Windows Postgres and your 11,164 real pieces. I ran the labs and the tests on a Postgres 16 with pgvector 0.6.0 '
 'on my side.',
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
