"""Turn 2: the database layer. SQLAlchemy over psycopg2, used to read the Postgres tables and the views of db\\schema.sql.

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
