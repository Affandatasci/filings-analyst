# The database labs (turn 12)

Five Python labs and one more SQL file. They teach the parts of Postgres that a real project needs and that the earlier labs did not reach:
changing a table in numbered steps, transactions and locks, finding a slow query, loading a lot of data fast, and async code.
Everything here is free: no Claude call, no paid tool, nothing is downloaded by the labs.

## What is safe

- Every lab writes only into the schema `lab` (the tests use a scratch schema that starts with `pytest_` and drop it at the end).
- None of them touches `requests`, `eval_runs` or `filing_chunks`, and none of them changes a setting of the server, a role or an extension.
- Each lab can be run again and again: it drops and makes its own tables first.
- Each lab has a flag `--clean` that takes its tables away again.
- The database address comes from `DATABASE_URL` in `.env`, as everywhere in the project. It is never printed and never written in a file.

## The labs

| Command | What it shows | Tables it makes (schema `lab`) |
|---|---|---|
| `python -m db.alembic_lab` | Alembic in eight steps: history, upgrade, upgrade to the newest revision, a check that the database matches the model, downgrade, the SQL on its own, `stamp` | `al_notes`, `alembic_version` |
| `python -m db.transactions_lab` | all or nothing, isolation levels, a lost update, `SELECT ... FOR UPDATE`, `NOWAIT` and `SKIP LOCKED`, a deadlock, a write skew, advisory locks and time limits | `tx_accounts`, `tx_jobs`, `tx_duty` |
| `python -m db.slow_query_lab` | `EXPLAIN (ANALYZE, BUFFERS)` on 100,000 made-up events: a full read, an index, a function on a column, old statistics, an unused index, the N plus 1 problem | `sq_events`, `sq_docs` |
| `python -m db.bulk_load_lab` | records loaded one statement at a time and with `executemany` (100, scaled to 1,000), then 20,000 with `execute_values`, `COPY` and a staging table with `ON CONFLICT` | `bulk_pages`, `bulk_stage`, `bulk_indexed` |
| `python -m db.async_lab` | SQLAlchemy over asyncpg: `asyncio.gather`, the `MissingGreenlet` trap, streaming, time limits, `run_sync` | `as_notes` |
| `db\gaps_lab.sql` | cross-sell, month on month growth, weighted text search with `setweight` (fourteen exercises, run in the SQL Editor) | `gap_orders`, `gap_search` |

Each step of a Python lab prints one numbered line that says what was done and what was found, so the output reads as a short lesson.
After the last step the lab says how to look at the data yourself and how to take it away.

## Where to run them

- Your own Postgres: put its address in `.env` as `DATABASE_URL`, or run the tests with `TEST_DATABASE_URL` (see the last section).
- Supabase: Project Settings, Database, Connection string. Copy it into `.env` as `DATABASE_URL`.
  The async engine turns the address into an asyncpg address by itself. For a database that is not on your computer it asks for SSL and switches off the statement cache,
  because a pooler in transaction mode (Supabase port 6543) cannot keep prepared statements.
- The labs were run and tested on a local Postgres 16. They have not been run on Supabase yet: the transactions lab needs several connections that stay the same from one statement to the next, so use the session address (port 5432) for it.
- `pg_stat_statements` is on in Supabase (the Query Performance report reads it). On your own Postgres it needs a change of server settings, so the slow query lab only says so and does not change it.

## Alembic in this project

Alembic changes the shape of a database in numbered steps (revisions) that can go forward and backward. The files:

- `alembic.ini`: the settings. It holds no database address.
- `db\migrations\env.py`: how Alembic finds the database, the schema and the model. It refuses every schema except `lab` and a schema that starts with `pytest_`.
- `db\migrations\versions\`: three revisions of one small table: `0001_create_notes`, `0002_add_kind_and_index`, `0003_backfill_and_check`.

Commands, from the project folder:

    alembic upgrade head                 make the schema lab match the newest revision
    alembic current                      the revision the schema lab is at
    alembic history                      the revisions, newest first
    alembic check                        say whether the database and the model differ
    alembic downgrade -1                 undo the last revision
    alembic upgrade base:head --sql      only print the SQL, run nothing (no database needed)
    alembic revision -m "what it does"   a new, empty revision to fill in

`db\schema.sql` is still how the real tables are made. Alembic is used here only on the lab table: moving the real tables to it is a decision for another day.

## The async part

- `db\async_engine.py` makes the async engine: `make_async_engine()` is read only unless it is asked for more, uses a small pool and names itself `filings_analyst_async` in the server's list of connections. `python -m db.async_engine` checks that it can connect.
- An async engine belongs to the event loop it was made in. Make it inside `asyncio.run(...)` and call `await engine.dispose()` at the end.
- After a commit an async session cannot load an expired value by itself and raises `MissingGreenlet`. Either `await session.refresh(obj)` or make the session with `expire_on_commit=False`.

## The three more RAGAS marks

`python -m evals.frameworks` marked every answer with four numbers (turn 6). Turn 12 adds three RAGAS marks, from 0 to 1, higher is better:

- answer relevancy: does the answer address the question that was asked? The free Groq model turns the answer back into questions and the local embedding model of the search compares them with the real question.
- context precision: are the pieces that help ranked above the pieces that do not?
- context recall: is every statement of the reference answer found in the pieces?

The judge has no verdict for these three, so they are shown and averaged, never set against the judge. They are on by default; `--no-extra` leaves them out and `--fill` gives them to questions that were marked before turn 12 (the first four marks come from the cache, so only the new calls are made).
They need no Claude call. Answer relevancy needs the embedding model already on the computer: nothing is downloaded.

## The tests

    python -m pytest -q tests\test_alembic_lab.py tests\test_transactions_lab.py tests\test_slow_query_lab.py tests\test_bulk_load_lab.py tests\test_async_lab.py tests\test_sql_gaps.py tests\test_ragas_more.py

A test that needs Postgres is skipped, not failed, when the server is switched off or its address is not given. To run them all, start your Postgres and then, in PowerShell:

    $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'
    python -m pytest -q .

The shared helpers of these tests are in `tests\pg_helper.py`. The tests of the RAGAS part that run the real library are skipped when RAGAS is not installed (`requirements-evals.txt`).
