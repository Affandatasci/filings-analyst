"""Turn 2: the SQL report. It reads the 11 views of db\\schema.sql (the Turn 2 block) and prints them. Free: no Claude call.

    python -m db.sql_report                         the report: cost per answer, slowest 1 in 20, weekly drift of the live answers and of the scores
    python -m db.sql_report --list                  the 11 views and what each one tells you (no database needed)
    python -m db.sql_report --view v_cost_per_task  one view as a table (--limit 30 shows 30 lines)
    python -m db.sql_report --sql v_weekly_drift    the SQL behind one view (no database needed)
    python -m db.sql_report --recent 10             the last 10 requests: time, role, mode, cents, seconds, flags (never the words)
    python -m db.sql_report --recent 10 --role hr --mode agent
    python -m db.sql_report --mentions dividend     how many logged questions contain a word (a number, never the questions)
    python -m db.sql_report --check                 does DATABASE_URL work
    python -m db.sql_report --security              is it safe to switch RLS on for requests and eval_runs? (turn 5; it never prints a key)

It needs DATABASE_URL (db\\engine.py) and only reads: every transaction is READ ONLY. Run the Turn 2 block of db\\schema.sql in the
Supabase SQL Editor once first, after the Turn 1 block. Nothing typed on the command line becomes SQL text: the view is picked from a
fixed list, and every other value is a bound parameter.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db import queries  # noqa: E402
from db.engine import DatabaseError, check, database_url, describe_error, get_engine, safe_url, session_scope  # noqa: E402
from db.views import TITLES, VIEW_NAMES, view_sources  # noqa: E402
from sqlalchemy import text  # noqa: E402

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


# ---------- turn 5: is it safe to click Enable RLS on requests and eval_runs? ----------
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
    pick.add_argument("--security", action="store_true", help="is it safe to switch RLS on for requests and eval_runs? (reads the kind of the key, never prints it)")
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

    if args.security:  # turn 5: the key check, the part about the key needs no database
        return run_security(engine)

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
