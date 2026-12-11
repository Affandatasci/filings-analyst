"""Turn 12: the async side of the database layer: SQLAlchemy 2 over asyncpg (the sync side is db\\engine.py, SQLAlchemy over psycopg2).

    python -m db.async_engine        say which database DATABASE_URL points at (the password is never shown) and whether the async engine reaches it

Why: the engine of db\\engine.py waits for every answer of the database before it does anything else. An async engine can do other work while it waits, so a page that needs
20 queries asks all 20 together. Streamlit and the bot do not need this. A web service (FastAPI, a webhook for WhatsApp or email) does.
Needs:  pip install asyncpg greenlet   (SQLAlchemy needs greenlet to run its sync parts inside async code)

The same three rules as db\\engine.py: (1) only reading unless read_only is False, (2) no SQL text made from anything a person typed, (3) nothing that reaches a screen or a log holds
the password or the address. Three things are different with asyncpg:
  1. psycopg2 words in the address (sslmode, connect_timeout, application_name) are not accepted by asyncpg. They are taken out of the address and given as asyncpg arguments.
  2. A pooler in transaction mode (Supabase port 6543) cannot keep prepared statements. For any database that is not on this computer the statement cache is switched off.
  3. An async engine belongs to the event loop that first used it. Make it inside the function that runs in asyncio.run, and dispose it before the loop ends.
     That is why there is no cache of engines here, unlike get_engine in db\\engine.py.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402

DRIVER = "postgresql+asyncpg"
PSYCOPG2_WORDS = ("sslmode", "connect_timeout", "application_name")
APPLICATION_NAME = "filings_analyst_async"


def async_url(url):
    """The address as a SQLAlchemy URL for asyncpg. postgres://, postgresql:// and postgresql+psycopg2:// all become postgresql+asyncpg://, and the psycopg2 words are taken out."""
    from sqlalchemy.engine import make_url

    parsed = make_url(dbengine.normalize_url(url))
    if not parsed.drivername.startswith("postgresql"):
        raise dbengine.DatabaseError("The async engine is for Postgres only.")
    return parsed.set(drivername=DRIVER).difference_update_query(PSYCOPG2_WORDS)


def connect_arguments(url):
    """What asyncpg gets besides the address: a time limit for connecting, a name for the connection, SSL for any database that is not on this computer (Supabase needs it),
    and no statement cache for such a database (a pooler in transaction mode cannot keep prepared statements). An address that asks for sslmode itself is obeyed."""
    from sqlalchemy.engine import make_url

    original = make_url(dbengine.normalize_url(url)) if isinstance(url, str) else url
    host = original.host or ""
    local = host in dbengine.LOCAL_HOSTS
    options = {"timeout": dbengine.CONNECT_SECONDS, "server_settings": {"application_name": APPLICATION_NAME}, "ssl": original.query.get("sslmode") or ("disable" if local else "require")}
    if not local:
        options["statement_cache_size"] = 0
        options["prepared_statement_cache_size"] = 0
    return options


def make_async_engine(url=None, read_only=True, pool_size=2):
    """A new AsyncEngine. On Postgres every transaction is READ ONLY unless read_only is False. pool_size is how many queries can really run together."""
    address = dbengine.normalize_url(url if url is not None else dbengine.database_url())
    if not address:
        raise dbengine.DatabaseError("DATABASE_URL is not set. Put it in .env (laptop) or in the app Secrets (online).")
    from sqlalchemy.ext.asyncio import create_async_engine

    options = {"pool_size": pool_size, "max_overflow": 1, "pool_pre_ping": True, "pool_recycle": 300, "connect_args": connect_arguments(address)}
    if read_only:
        options["execution_options"] = {"postgresql_readonly": True}
    return create_async_engine(async_url(address), **options)


def describe_error(err):
    """A short plain phrase for a failed async call. Never the raw message: it can hold the host and the user name."""
    text = str(getattr(err, "orig", None) or err).lower()
    if isinstance(err, ConnectionError) or "connect call failed" in text:
        return "the database could not be reached"
    if isinstance(err, TimeoutError):
        return "the database did not answer in time"
    return dbengine.describe_error(err)


async def check(url=None, engine=None):
    """(True, "connected ...") or (False, a plain reason). Never raises."""
    own = engine is None
    try:
        from sqlalchemy import text

        engine = engine or make_async_engine(url)
        async with engine.connect() as connection:
            await connection.execute(text("select 1"))
        version = ".".join(str(part) for part in (engine.dialect.server_version_info or ())[:2])
        return True, "connected (" + engine.dialect.name + " with " + engine.dialect.driver + (" " + version if version else "") + ")"
    except dbengine.DatabaseError as err:
        return False, str(err)
    except Exception as err:  # noqa: BLE001
        return False, describe_error(err)
    finally:
        if own and engine is not None:
            await engine.dispose()


def main(argv=None):
    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents")
    try:
        import asyncpg  # noqa: F401
        import greenlet  # noqa: F401
    except ImportError:
        print("PROBLEM: asyncpg or greenlet is not installed here. Install them with:  pip install asyncpg greenlet")
        return 1
    if not dbengine.database_url():
        print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
        return 2
    print("Address: " + dbengine.safe_url(dbengine.database_url()))
    ok, message = asyncio.run(check())
    print(("OK: " if ok else "PROBLEM: ") + message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
