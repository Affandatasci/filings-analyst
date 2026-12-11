#!/usr/bin/env python3
# apply_turn12.py: Alembic migrations, transactions and locks, slow query hunting, bulk loading, async SQLAlchemy with asyncpg, a SQL top-up and three more RAGAS marks
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn12.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn12.py --check      say what would change, write nothing
#     python patches\apply_turn12.py --undo       put everything back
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
TURN = 12
TITLE = 'Alembic migrations, transactions and locks, slow query hunting, bulk loading, async SQLAlchemy with asyncpg, a SQL top-up and three more RAGAS marks'
INTRO = ['1. alembic.ini, db\\migrations (env.py, script.py.mako and three revisions) and db\\alembic_lab.py: Alembic, the tool that changes the shape of a '
 'database in numbered steps that can go forward and backward. python -m db.alembic_lab runs eight steps on one small table called lab.al_notes. The '
 'environment refuses every schema except lab and a schema that starts with pytest_, so the real tables are never touched.',
 '2. db\\transactions_lab.py: a lost update, SELECT FOR UPDATE, NOWAIT and SKIP LOCKED, a deadlock, a write skew that only SERIALIZABLE stops, and '
 'statement_timeout and lock_timeout, in eight steps on three tables of its own.',
 '3. db\\slow_query_lab.py: EXPLAIN (ANALYZE, BUFFERS) on 100,000 made-up events: a full read against an index, a function on a column that hides '
 'the index, old statistics, an unused index, pg_stat_statements and the N plus 1 problem.',
 '4. db\\bulk_load_lab.py: records loaded one statement at a time and with executemany (100 of them, scaled to 1,000), then 20,000 with '
 'execute_values, COPY from memory and from a file, with the indexes before or after, and through a staging table with ON CONFLICT. A checksum is '
 'compared after every load.',
 '5. db\\async_engine.py and db\\async_lab.py: SQLAlchemy over asyncpg (the address is made for asyncpg, a pooler is told not to keep prepared '
 'statements, the engine is read only unless asked otherwise), and a lab of eight steps on lab.as_notes.',
 '6. db\\gaps_lab.sql: three gaps of my SQL closed in fourteen exercises: cross-sell (pairs, confidence, lift, who is the next sale), month on month '
 'growth (lag, the empty month, the running total, growth of each service) and weighted text search (setweight and ts_rank_cd). It needs '
 'db\\filings_lab.sql first.',
 '7. evals\\frameworks.py: three more RAGAS marks next to the four it had: answer relevancy, context precision and context recall (a free Groq model '
 'marks them, the local embedding model of the search compares the questions). They are on unless you add --no-extra, and --fill gives them to '
 'questions that were marked before. The old four marks and the old defaults of every function are unchanged.',
 '8. requirements.txt and requirements-ci.txt (alembic, asyncpg, greenlet), the SQL report page (the new labs in its list), the CI job pgvector (the '
 'new test files), the README (a new section, two folder lines and one honest limit), docs\\database.md, and one small change in '
 'tests\\test_sql_lab.py: the test of lab 1 counted every constraint in the schema lab, so a table left there by one of the new labs would have '
 'broken it. It now counts those of the four tables of filings_lab.sql only.',
 '9. Eight new test files and one helper (tests\\pg_helper.py). A test that needs Postgres is skipped, not failed, when the server is switched off '
 'or is not on this computer. This patch makes no Claude call and downloads nothing: install the three libraries yourself with  pip install alembic '
 'asyncpg greenlet']

REQUIRES = [
    ('db/psycopg2_lab.py', r'''def check_schema''', 'Turn 12 needs turn 5 first: db\\psycopg2_lab.py is missing. Run python patches\\apply_turn5.py first (and the turns before it, if they are not applied).'),
    ('db/engine.py', r'''def describe_error''', 'Turn 12 needs turn 2 first: db\\engine.py is missing. Run python patches\\apply_turn2.py first (and turn 1 before it).'),
    ('evals/frameworks.py', r'''def ragas_marks''', 'Turn 12 needs turn 6 first: evals\\frameworks.py is missing. Run python patches\\apply_turn6.py first (and the turns before it).'),
    ('app/sql_report_page.py', r'''LAB = (''', 'Turn 12 needs turn 5 first: the SQL lab list of the SQL report page is missing. Run python patches\\apply_turn5.py first.'),
]

EDITS = [
    {"id": 'frameworks: three more RAGAS marks in the docstring', "path": 'evals/frameworks.py',
     "old": r'''Read it as: how far two well known tools agree with a judge that was checked against your own marks. It is not a score of the bot.
''',
     "new": r'''Read it as: how far two well known tools agree with a judge that was checked against your own marks. It is not a score of the bot.

Turn 12 adds three more RAGAS marks to every answer that RAGAS marks. They are numbers from 0 to 1 and the judge has no verdict for them, so they are shown and averaged, not scored for agreement:
    RAGAS answer relevancy   does the answer address the question that was asked? The free Groq model turns the answer back into questions, and the same local embedding model that the
                             search uses (config.EMBED_MODEL) compares each one with the real question. That model must already be on this computer: nothing is downloaded
    RAGAS context precision  are the pieces that help ranked above the pieces that do not? One call for each piece, using the reference answer
    RAGAS context recall     is every statement of the reference answer found in the pieces? One call
    --no-extra leaves the three out. --fill gives them to questions that were marked before turn 12 (their first four marks come from the cache, so only the new calls are made)
'''},
    {"id": 'frameworks: the size of the extra calls', "path": 'evals/frameworks.py',
     "old": r'''CALLS_PER_QUESTION, TOKENS_PER_QUESTION = 11, 10000  # a rough size, measured on the structure of the four metrics, not on Groq
''',
     "new": r'''CALLS_PER_QUESTION, TOKENS_PER_QUESTION = 11, 10000  # a rough size, measured on the structure of the four metrics, not on Groq
EXTRA_CALLS, EXTRA_TOKENS = 7, 6000  # turn 12: relevancy asks once (the same question twice more comes from the cache), precision once for each of the 5 pieces, recall once
'''},
    {"id": 'frameworks: the names of the extra marks', "path": 'evals/frameworks.py',
     "old": r'''CORRECT_CRITERIA = (
    "Decide whether the actual output''',
     "new": r'''EXTRA_MARKS = (  # turn 12: three more RAGAS marks. Numbers from 0 to 1, higher is better. The judge has no verdict for them: they are shown and averaged, not scored for agreement
    ("ragas_relevancy", "RAGAS answer relevancy"),
    ("ragas_precision", "RAGAS context precision"),
    ("ragas_recall", "RAGAS context recall"),
)
EXTRA_NAMES = tuple(name for name, _ in EXTRA_MARKS)
CORRECT_CRITERIA = (
    "Decide whether the actual output'''},
    {"id": 'frameworks: the embeddings and the extra marks', "path": 'evals/frameworks.py',
     "old": r'''def attempt(jobs):
''',
     "new": r'''def ragas_embeddings(embed_fn=None):
    """Turn 12: what RAGAS asks for to compare questions (answer relevancy). The local model of the search (config.EMBED_MODEL) does it, so nothing is sent anywhere and, because
    nothing is downloaded without your OK, the model must already be on this computer. embed_fn(list of texts) gives a list of vectors; the tests pass a small fake."""
    from ragas.embeddings.base import BaseRagasEmbedding

    if embed_fn is None:
        from ingest import embed

        if not embed.model_on_disk():
            raise FrameworkError(f"the embedding model {config.EMBED_MODEL} is not on this computer, and nothing is downloaded without your OK (the search needs the same model)")
        embed_fn = embed.embed_texts

    class LocalEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return self.embed_texts([text])[0]

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

        def embed_texts(self, texts, **kwargs):  # one call of the model for all the texts
            return [[float(value) for value in vector] for vector in embed_fn(list(texts))]

        async def aembed_texts(self, texts, **kwargs):
            return self.embed_texts(texts)

    return LocalEmbeddings()


def ragas_extra_marks(chat, question, answer, reference, contexts, wanted=EXTRA_NAMES, embed_fn=None):
    """Turn 12: {mark: score} for the three more RAGAS marks, and {mark: reason} for the marks that failed. A failed mark never loses the others."""
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall

    llm = ragas_model(chat)
    metrics = {
        "ragas_relevancy": lambda: asyncio.run(AnswerRelevancy(llm=llm, embeddings=ragas_embeddings(embed_fn)).ascore(user_input=question, response=answer)).value,
        "ragas_precision": lambda: asyncio.run(ContextPrecision(llm=llm).ascore(user_input=question, reference=reference, retrieved_contexts=contexts)).value,
        "ragas_recall": lambda: asyncio.run(ContextRecall(llm=llm).ascore(user_input=question, retrieved_contexts=contexts, reference=reference)).value,
    }
    return attempt({name: metrics[name] for name in wanted})


def attempt(jobs):
'''},
    {"id": 'frameworks: mark_with_libraries takes extra', "path": 'evals/frameworks.py',
     "old": r'''def mark_with_libraries(chat, question, answer, reference, contexts, libraries=LIBRARIES):
    """All the marks for one answer, from the libraries that are asked for. Returns (scores, reasons)."""
''',
     "new": r'''def mark_with_libraries(chat, question, answer, reference, contexts, libraries=LIBRARIES, extra=False, embed_fn=None):
    """All the marks for one answer, from the libraries that are asked for. Returns (scores, reasons).
    extra=True (turn 12) adds the three more RAGAS marks when RAGAS is asked for. The default is False, so a call made the old way gives the old four marks."""
'''},
    {"id": 'frameworks: mark_with_libraries adds the extra marks', "path": 'evals/frameworks.py',
     "old": r'''            scores.update(more)
            reasons.update(why)
    return scores, reasons


# ---------- saved marks, the plan, the table ----------
''',
     "new": r'''            scores.update(more)
            reasons.update(why)
    if extra and "ragas" in libraries:
        more, why = ragas_extra_marks(chat, question, answer, reference, contexts, embed_fn=embed_fn)
        scores.update(more)
        reasons.update(why)
    return scores, reasons


# ---------- saved marks, the plan, the table ----------
'''},
    {"id": 'frameworks: the plan knows the extra marks', "path": 'evals/frameworks.py',
     "old": r'''def plan_lines(path, run, items, chosen, saved, model, have, libraries):
    asked = len(run.get("cases", []))
    lines = [''',
     "new": r'''def missing_extra(scores):
    """Turn 12: True when a question was marked without all three more RAGAS marks (a question marked before turn 12, or one where a mark failed)."""
    return any(name not in scores for name in EXTRA_NAMES)


def extra_summary(saved):
    """Turn 12: one plain line with the mean of each of the three more RAGAS marks over the questions that have it, or an empty text when none has."""
    parts = []
    for name, label in EXTRA_MARKS:
        values = [scores[name] for scores in saved["scores"].values() if name in scores]
        if values:
            parts.append(f"{label} {sum(values) / len(values):.2f} ({len(values)} {agreement.noun(len(values), 'question')})")
    if not parts:
        return ""
    return "The three more RAGAS marks, the mean over the questions that have them: " + "; ".join(parts) + ". The judge has no verdict to compare them with: read them as numbers from 0 to 1, higher is better."


def plan_lines(path, run, items, chosen, saved, model, have, libraries, extra=False):
    asked = len(run.get("cases", []))
    calls, tokens = CALLS_PER_QUESTION + (EXTRA_CALLS if extra else 0), TOKENS_PER_QUESTION + (EXTRA_TOKENS if extra else 0)
    lines = ['''},
    {"id": 'frameworks: the size of the plan', "path": 'evals/frameworks.py',
     "old": r'''        f"Groq model: {model}. About {CALLS_PER_QUESTION} calls and {TOKENS_PER_QUESTION // 1000} thousand tokens a question. For {len(chosen)} {agreement.noun(len(chosen), 'question')}: about {CALLS_PER_QUESTION * len(chosen)} calls and "
        f"{TOKENS_PER_QUESTION * len(chosen) // 1000} thousand tokens. The free plan has a limit for each day; when Groq says stop the run saves its work and you run it again later.",
''',
     "new": r'''        f"Groq model: {model}. About {calls} calls and {tokens // 1000} thousand tokens a question. For {len(chosen)} {agreement.noun(len(chosen), 'question')}: about {calls * len(chosen)} calls and "
        f"{tokens * len(chosen) // 1000} thousand tokens. The free plan has a limit for each day; when Groq says stop the run saves its work and you run it again later.",
'''},
    {"id": 'frameworks: what the plan says about the extra marks', "path": 'evals/frameworks.py',
     "old": r'''    if not all(have[name] for name in libraries):
        lines.append("Missing library: " + INSTALL)
''',
     "new": r'''    if not all(have[name] for name in libraries):
        lines.append("Missing library: " + INSTALL)
    if extra:
        lines.append(f"Three more RAGAS marks are on (answer relevancy, context precision, context recall). They use the local embedding model {config.EMBED_MODEL}, which must already be on this computer. Leave them out with --no-extra.")
        before = sum(1 for scores in saved["scores"].values() if missing_extra(scores))
        if before:
            lines.append(f"Questions marked earlier that lack them: {before}. Add --fill to give them the three marks too (their first four marks come from the cache).")
'''},
    {"id": 'frameworks: the line of each question shows the extra marks', "path": 'evals/frameworks.py',
     "old": r'''    for name, kind, _, label in METRICS:
        if name in scores:''',
     "new": r'''    for name, kind, _, label in METRICS + tuple((key, None, None, words) for key, words in EXTRA_MARKS):
        if name in scores:'''},
    {"id": 'frameworks: the flags --no-extra and --fill', "path": 'evals/frameworks.py',
     "old": r'''    parser.add_argument("--only", choices=LIBRARIES, help="only DeepEval or only RAGAS")
''',
     "new": r'''    parser.add_argument("--only", choices=LIBRARIES, help="only DeepEval or only RAGAS")
    parser.add_argument("--no-extra", action="store_true", help="leave out the three more RAGAS marks of turn 12 (answer relevancy, context precision, context recall)")
    parser.add_argument("--fill", action="store_true", help="also mark the questions that were marked before turn 12, so that they get the three more RAGAS marks (their first four marks come from the cache)")
'''},
    {"id": 'frameworks: the extra marks are on unless left out', "path": 'evals/frameworks.py',
     "old": r'''    libraries = (args.only,) if args.only else LIBRARIES
    have = installed()
''',
     "new": r'''    libraries = (args.only,) if args.only else LIBRARIES
    extra = not args.no_extra and "ragas" in libraries  # turn 12: the three more RAGAS marks
    have = installed()
'''},
    {"id": 'frameworks: --fill picks the earlier questions again', "path": 'evals/frameworks.py',
     "old": r'''    done = {case_id for case_id in saved["scores"] if case_id not in saved["errors"]}
''',
     "new": r'''    done = {case_id for case_id in saved["scores"] if case_id not in saved["errors"] and not (args.fill and extra and missing_extra(saved["scores"][case_id]))}
'''},
    {"id": 'frameworks: the plan is told about the extra marks', "path": 'evals/frameworks.py',
     "old": r'''        print("\n".join(plan_lines(str(path), run, items, chosen, saved, model, have, libraries)))
''',
     "new": r'''        print("\n".join(plan_lines(str(path), run, items, chosen, saved, model, have, libraries, extra=extra)))
'''},
    {"id": 'frameworks: the real marking asks for the extra marks', "path": 'evals/frameworks.py',
     "old": r'''        libraries = tuple(name for name in libraries if have[name])
        mark_fn = lambda *call: mark_with_libraries(*call, libraries=libraries)  # noqa: E731
''',
     "new": r'''        libraries = tuple(name for name in libraries if have[name])
        extra = extra and "ragas" in libraries
        mark_fn = lambda *call: mark_with_libraries(*call, libraries=libraries, extra=extra)  # noqa: E731
'''},
    {"id": 'frameworks: a second pass keeps the earlier marks', "path": 'evals/frameworks.py',
     "old": r'''        saved["scores"][item["id"]] = scores
''',
     "new": r'''        saved["scores"][item["id"]] = {**saved["scores"].get(item["id"], {}), **scores}  # turn 12: a second pass (--fill) keeps the marks that were saved before
'''},
    {"id": 'frameworks: the mean of the extra marks at the end', "path": 'evals/frameworks.py',
     "old": r'''    print(f"Saved: {results_path(path)} (private, never pushed).")
''',
     "new": r'''    more = extra_summary(saved)
    if more:
        print("\n" + more)
    print(f"Saved: {results_path(path)} (private, never pushed).")
'''},
    {"id": 'test of lab 1: count the constraints of the four tables of filings_lab.sql only, so that the tables of the new labs in the schema lab cannot disturb it', "path": 'tests/test_sql_lab.py',
     "old": r'''where s.nspname = 'lab' group by 1''',
     "new": r'''join pg_class t on t.oid = c.conrelid where s.nspname = 'lab' and t.relname in ('companies', 'filings', 'pieces', 'lesson_log') group by 1'''},
    {"id": 'SQL report page: the labs of turn 12', "path": 'app/sql_report_page.py',
     "old": r'''    ("db/sqlalchemy_lab.py", "the same ideas with SQLAlchemy: Core, the ORM, what is sent to the database, the unit of work"),
)
''',
     "new": r'''    ("db/sqlalchemy_lab.py", "the same ideas with SQLAlchemy: Core, the ORM, what is sent to the database, the unit of work"),
    ("db/gaps_lab.sql", "cross-sell, month on month growth and weighted text search with setweight (turn 12)"),
    ("db/alembic_lab.py", "Alembic migrations: upgrade, downgrade, a drift check, the SQL on its own, stamp (turn 12)"),
    ("db/transactions_lab.py", "transactions and locks: a lost update, FOR UPDATE, a deadlock, a write skew, time limits (turn 12)"),
    ("db/slow_query_lab.py", "EXPLAIN ANALYZE, indexes, statistics, an unused index and the N plus 1 problem (turn 12)"),
    ("db/bulk_load_lab.py", "loading fast: execute_values, COPY, a staging table and an upsert (turn 12)"),
    ("db/async_lab.py", "async SQLAlchemy over asyncpg: gather, the traps, streaming and time limits (turn 12)"),
)
'''},
    {"id": 'SQL report page: the caption', "path": 'app/sql_report_page.py',
     "old": r'''Six SQL files and two Python files that I wrote to learn Postgres on my own filings.''',
     "new": r'''Seven SQL files and seven Python files that I wrote to learn Postgres on my own filings.'''},
    {"id": 'CI: the database tests of turn 12 on the pgvector image', "path": '.github/workflows/checks.yml',
     "old": r'''        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py tests/test_search_backend.py tests/test_sql_lab.py
''',
     "new": r'''        run: python -m pytest -q tests/test_pgvector.py tests/test_sql_practice.py tests/test_db_views.py tests/test_search_backend.py tests/test_sql_lab.py tests/test_sql_gaps.py tests/test_alembic_lab.py tests/test_transactions_lab.py tests/test_slow_query_lab.py tests/test_bulk_load_lab.py tests/test_async_lab.py
'''},
    {"id": 'CI: the name of that step', "path": '.github/workflows/checks.yml',
     "old": r'''      - name: The vector tests, the SQL practice, the views and the SQL lab on a Postgres with pgvector
''',
     "new": r'''      - name: The vector tests, the SQL practice, the views, the SQL lab and the database labs of turn 12 on a Postgres with pgvector
'''},
    {"id": 'README: databases in depth', "path": 'README.md',
     "old": r'''

## Run it yourself
''',
     "new": r'''

## Databases in depth

Five Python labs and one more SQL file, all built on a schema called `lab` (the tests use a scratch schema that is dropped at the end). None of them calls Claude or a paid service, and none of them changes `requests`, `eval_runs` or `filing_chunks`.

- `python -m db.alembic_lab` changes a table through numbered revisions (`db\migrations`, `alembic.ini`): upgrade, downgrade, a check that the database still matches the model, the SQL on its own, and `stamp` for a database that exists already. `db\schema.sql` is still how the real tables are made.
- `python -m db.transactions_lab` shows a lost update, `SELECT ... FOR UPDATE`, `NOWAIT` and `SKIP LOCKED`, a deadlock, a write skew that only SERIALIZABLE stops, and the two time limits.
- `python -m db.slow_query_lab` reads `EXPLAIN (ANALYZE, BUFFERS)` on 100,000 made-up events: a full read against an index, a function on a column that hides the index, old statistics, an index nobody uses, and the N plus 1 problem of an ORM.
- `python -m db.bulk_load_lab` loads records one statement at a time and with `executemany` (100 of them, scaled to 1,000), then 20,000 with `execute_values`, with `COPY` and through a staging table with `ON CONFLICT`, and compares a checksum after every load.
- `python -m db.async_lab` is SQLAlchemy over asyncpg: twenty queries together, the `MissingGreenlet` trap, streaming and time limits. `db\async_engine.py` is the async engine.
- `db\gaps_lab.sql` closes three gaps in my SQL: cross-sell (which services are bought together, with confidence and lift), month on month growth (and the empty month that `lag` gets wrong) and weighted text search with `setweight`.
- `python -m evals.frameworks` adds three RAGAS marks to the four it had: answer relevancy, context precision and context recall. They are numbers with no judge verdict to be compared with, and answer relevancy needs the local embedding model that the search uses.

The tests for all of this run on a Postgres on my own computer and are skipped when it is switched off. `docs\database.md` explains how the parts fit together. Alembic, asyncpg and greenlet are in `requirements.txt`.

## Run it yourself
'''},
    {"id": 'README: the evals folder', "path": 'README.md',
     "old": r'''attacks on the agent's tools, a failure drill
''',
     "new": r'''attacks on the agent's tools, a failure drill, three more RAGAS marks
'''},
    {"id": 'README: the db folder', "path": 'README.md',
     "old": r'''the six SQL lab files from `filings_lab.sql` to `write_lab.sql`) and the SQLAlchemy and psycopg2 code (`python -m db.sql_report`, `db.pgvector`, `db.practice`, `db.psycopg2_lab`, `db.sqlalchemy_lab`)''',
     "new": r'''the six SQL lab files from `filings_lab.sql` to `write_lab.sql`, the SQL top-up `gaps_lab.sql`, the Alembic revisions in `migrations`) and the SQLAlchemy and psycopg2 code (`python -m db.sql_report`, `db.pgvector`, `db.practice`, `db.psycopg2_lab`, `db.sqlalchemy_lab`, `db.alembic_lab`, `db.transactions_lab`, `db.slow_query_lab`, `db.bulk_load_lab`, `db.async_lab`, `db.async_engine`)'''},
    {"id": 'README: an honest limit', "path": 'README.md',
     "old": r'''A closed-book score can also reflect memory of public data, not skill.
''',
     "new": r'''A closed-book score can also reflect memory of public data, not skill.
- The database labs of turn 12 run on made-up data in a schema of their own. I have not used Alembic on the real tables, the shop of the SQL top-up is not real sales data, and the three more RAGAS marks have not been run on the full test set.
'''},
]

APPENDS = [
    {"id": 'requirements.txt: Alembic and asyncpg', "path": 'requirements.txt', "marker": r'''alembic''',
     "text": r'''
# turn 12: Alembic (migrations) and asyncpg with greenlet (async SQLAlchemy)
alembic
asyncpg
greenlet
'''},
    {"id": 'requirements-ci.txt: Alembic and asyncpg', "path": 'requirements-ci.txt', "marker": r'''alembic''',
     "text": r'''# turn 12: the migration tool and the async driver, so that the tests of turn 12 run on GitHub too
alembic
asyncpg
greenlet
'''},
]

REPLACES = [
]

NEW_FILES = [
    {"path": 'alembic.ini',
     "text": r'''# Turn 12: the settings of Alembic, the tool that changes the shape of a database step by step (the revisions in db\migrations\versions).
# There is no database address in this file. It comes from DATABASE_URL (.env), like everywhere in the project, and it is never printed.
# Only the schema lab is changed: db\migrations\env.py refuses every other schema, so the real tables are never touched.
#
# Run these from the project folder (pip install alembic first):
#     alembic upgrade head                      make the schema lab match the newest revision
#     alembic current                           the revision the schema lab is at
#     alembic history                           the list of revisions, newest first
#     alembic check                             say whether the database and the model differ (nothing is changed)
#     alembic downgrade -1                      undo the last revision
#     alembic upgrade base:head --sql           only print the SQL, run nothing (no database needed)
# db\alembic_lab.py does the same from Python in eight steps that explain themselves:  python -m db.alembic_lab

[alembic]
script_location = db/migrations
'''},
    {"path": 'db/migrations/env.py',
     "text": r'''"""Turn 12: how Alembic finds the database, the schema and the model. Alembic runs this file for every command (upgrade, downgrade, current, history).

Three rules, the same as in the rest of db\\:
  1. The address comes from DATABASE_URL (config.py reads .env), or the lab hands over a connection. It is never written in this file.
  2. Only the schema lab is changed (the tests use a schema that starts with pytest_). Any other schema is refused before a statement runs.
  3. Only the table al_notes and the table of Alembic itself (alembic_version) are looked at. The other tables of the schema are left alone.
A schema other than lab can be asked for on the command line:  alembic -x schema=pytest_try upgrade head  (only a pytest_ schema is accepted).
"""
import logging
import sys
from pathlib import Path

from alembic import context
from alembic.util import CommandError
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.schema import CreateSchema

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from db import alembic_lab  # noqa: E402
from db import engine as dbengine  # noqa: E402

config = context.config
if not config.attributes.get("quiet"):  # the alembic command shows what it runs; db\\alembic_lab.py says it in its own words and sets quiet
    logging.basicConfig(format="{levelname} {name}: {message}", style="{", level=logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.INFO)
asked = config.attributes.get("schema") or context.get_x_argument(as_dictionary=True).get("schema") or alembic_lab.SCHEMA
try:
    schema = alembic_lab.check_schema(asked)
except ValueError as err:
    raise CommandError(str(err) + " (only lab, or a schema that starts with pytest_, is accepted)") from None
SETTINGS = dict(
    target_metadata=alembic_lab.model_metadata(schema),
    version_table_schema=schema,  # the revision of the database is written in schema.alembic_version, and the revisions read the schema from there
    include_schemas=True,
    include_name=alembic_lab.name_filter(schema),
    compare_type=True,
)


def migrate(connection):
    """Make the schema when it is not there yet, then run the revisions. The caller keeps the transaction: it is committed when the caller says so."""
    if schema not in inspect(connection).get_schema_names():
        connection.execute(CreateSchema(schema))
    context.configure(connection=connection, **SETTINGS)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_offline():
    """--sql: no database. Alembic only writes the SQL it would run."""
    context.configure(url=dbengine.DRIVER + "://", literal_binds=True, dialect_opts={"paramstyle": "named"}, **SETTINGS)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    given = config.attributes.get("connection")
    if given is not None:  # db\alembic_lab.py hands over its own connection (and its own transaction)
        migrate(given)
        return
    try:
        engine = dbengine.make_engine(dbengine.database_url(), read_only=False)
    except dbengine.DatabaseError as err:
        raise CommandError(str(err)) from None
    try:
        with engine.begin() as connection:  # begin() commits at the end, so a failed revision leaves nothing behind
            migrate(connection)
    except OperationalError as err:  # a lost or refused connection: one plain phrase, because the raw text holds the host and the user name
        raise CommandError(dbengine.describe_error(err)) from None
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
'''},
    {"path": 'db/migrations/script.py.mako',
     "text": r'''"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}
"""
from alembic import op
import sqlalchemy as sa
${imports if imports else ""}

# revision identifiers, used by Alembic (keep the id at 32 characters or less: the version table holds it in 32).
revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}
branch_labels = ${repr(branch_labels)}
depends_on = ${repr(depends_on)}


def schema_name():
    """The schema of the table is the schema that holds the version table. env.py checked that it is lab (or a pytest_ schema)."""
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    schema = schema_name()  # pass schema=schema to every op that makes or changes a table
    ${upgrades if upgrades else "pass"}


def downgrade():
    schema = schema_name()
    ${downgrades if downgrades else "pass"}
'''},
    {"path": 'db/migrations/versions/0001_create_notes.py',
     "text": r'''"""create the table al_notes

Revision ID: 0001_create_notes
Revises: nothing (the first revision)

One review note on one piece of a filing: an id, the point id, the note and the time. The id is made by the database (an identity column).
Downgrade drops the table, and the notes in it go with it.
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_create_notes"
down_revision = None
branch_labels = None
depends_on = None


def schema_name():
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    op.create_table(
        "al_notes",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("point_id", sa.Text(), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("length(note) between 3 and 200", name="al_notes_note_length"),
        sa.UniqueConstraint("point_id", "note", name="al_notes_point_note_key"),
        schema=schema_name(),
    )


def downgrade():
    op.drop_table("al_notes", schema=schema_name())
'''},
    {"path": 'db/migrations/versions/0002_add_kind_and_index.py',
     "text": r'''"""add the column kind and an index on it

Revision ID: 0002_add_kind_and_index
Revises: 0001_create_notes

A new column that must not be empty needs a default, or the notes that are already there would break the rule. The default is other.
Downgrade drops the index and then the column, and the values in the column are lost.
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_add_kind_and_index"
down_revision = "0001_create_notes"
branch_labels = None
depends_on = None


def schema_name():
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    schema = schema_name()
    op.add_column("al_notes", sa.Column("kind", sa.Text(), nullable=False, server_default="other"), schema=schema)
    op.create_index("al_notes_kind_idx", "al_notes", ["kind"], schema=schema)


def downgrade():
    schema = schema_name()
    op.drop_index("al_notes_kind_idx", table_name="al_notes", schema=schema)
    op.drop_column("al_notes", "kind", schema=schema)
'''},
    {"path": 'db/migrations/versions/0003_backfill_and_check.py',
     "text": r'''"""fill kind from the text of the notes, then allow only three kinds

Revision ID: 0003_backfill_and_check
Revises: 0002_add_kind_and_index

A data migration: the notes that are already in the table get their kind from their text, and only then is the rule added, so no old note
can break it. The order matters. Downgrade removes the rule and leaves the values, because the old kind of each note is not known any more.
"""
from alembic import op
import sqlalchemy as sa

revision = "0003_backfill_and_check"
down_revision = "0002_add_kind_and_index"
branch_labels = None
depends_on = None


def schema_name():
    found = op.get_context().version_table_schema
    if not found:
        raise RuntimeError("Run the revisions through db\\migrations\\env.py (the alembic command or db\\alembic_lab.py): it sets the schema.")
    return found


def upgrade():
    schema = schema_name()
    notes = sa.table("al_notes", sa.column("kind", sa.Text()), sa.column("note", sa.Text()), schema=schema)
    op.execute(notes.update().where(notes.c.note.contains("right page")).values(kind="good_page"))
    op.execute(notes.update().where(notes.c.note.contains("wrong page")).values(kind="wrong_page"))
    op.create_check_constraint("al_notes_kind_values", "al_notes", "kind in ('wrong_page', 'good_page', 'other')", schema=schema)


def downgrade():
    op.drop_constraint("al_notes_kind_values", "al_notes", type_="check", schema=schema_name())
'''},
    {"path": 'db/alembic_lab.py',
     "text": r'''"""Turn 12: Alembic, step by step, on one small table of your own, lab.al_notes. Alembic changes the shape of a database in numbered steps (revisions) that can be run forward and backward.

    python -m db.alembic_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.alembic_lab --clean     drop lab.al_notes and lab.alembic_version

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. It needs one library:  pip install alembic
db\\schema.sql is still how the real tables are made. This lab is where I learn what a migration tool does, on a table that can be thrown away.
The revisions are in db\\migrations\\versions: 0001 makes the table, 0002 adds a column and an index, 0003 fills the column from the text of the notes and adds a rule.
The same revisions run from the command line too (see alembic.ini):  alembic upgrade head

What each step shows, in the order it runs:
  1. The history: the revisions in order, read from the files. Nothing is run.
  2. upgrade to the first revision: the table is made, and Alembic writes the revision in lab.alembic_version. Three notes are added by hand.
  3. upgrade to head: the next two revisions run. A column and an index are added, the old notes get their kind from their text, and a rule is added.
  4. check: the database is compared with the model in this file (autogenerate). No difference. Then a column is added by hand and the difference is seen.
  5. downgrade by one: only the last revision is undone. The rule goes, the data stays.
  6. downgrade to base and up again: a downgrade that drops a table drops the data too.
  7. sql only: Alembic writes the SQL of all revisions without a database and runs none of it.
  8. stamp: tell Alembic where a database is without running anything (how a database that exists already is taken over).
Every step is one transaction: all of it is kept, or none of it. Postgres can undo even a change of the shape of a table.
"""
import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, CheckConstraint, Column, DateTime, Identity, Index, MetaData, String, Table, Text, UniqueConstraint, func, insert, inspect, select  # noqa: E402

from db import engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "lab"
TABLE = "al_notes"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
FIRST, SECOND, HEAD = "0001_create_notes", "0002_add_kind_and_index", "0003_backfill_and_check"
NOTES = (
    {"point_id": "p1", "note": "right page for the capex question"},
    {"point_id": "p2", "note": "wrong page: this is the notes section"},
    {"point_id": "p3", "note": "page looked fine to me"},
)


# ---------- the model: what the table should look like after the last revision ----------

def model_metadata(schema=SCHEMA):
    """The table al_notes as it should be after the last revision. Autogenerate compares the database with this. The schema is checked first."""
    metadata = MetaData()
    Table(
        TABLE, metadata,
        Column("id", BigInteger, Identity(), primary_key=True),
        Column("point_id", Text, nullable=False),
        Column("note", Text, nullable=False),
        Column("kind", Text, nullable=False, server_default="other"),
        Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
        CheckConstraint("length(note) between 3 and 200", name="al_notes_note_length"),
        CheckConstraint("kind in ('wrong_page', 'good_page', 'other')", name="al_notes_kind_values"),
        UniqueConstraint("point_id", "note", name="al_notes_point_note_key"),
        Index("al_notes_kind_idx", "kind"),
        schema=check_schema(schema),
    )
    return metadata


def note_table(schema=SCHEMA):
    return model_metadata(schema).tables[schema + "." + TABLE]


def version_table(schema=SCHEMA):
    """The table where Alembic writes the revision a database is at."""
    return Table("alembic_version", MetaData(), Column("version_num", String(32), nullable=False, primary_key=True), schema=check_schema(schema))


def name_filter(schema):
    """For autogenerate: look only at the schema asked for and, in it, only at the table al_notes. The other tables of the schema are not ours."""

    def include_name(name, type_, parent_names):
        if type_ == "schema":
            return name == schema
        if type_ == "table":
            return name == TABLE
        return True

    return include_name


# ---------- helpers ----------

def make_config(schema, connection=None):
    """The Alembic settings: alembic.ini, with the folder of the revisions given as a full path (so it works from any folder)."""
    from alembic.config import Config

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "db" / "migrations").replace(chr(37), chr(37) * 2))
    config.attributes["schema"] = check_schema(schema)
    config.attributes["quiet"] = True  # env.py then does not switch on the logging of the alembic command
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def revisions(schema=SCHEMA):
    """[(revision, the one before it, what it does)], oldest first, read from the files in db\\migrations\\versions."""
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(make_config(schema))
    return [(item.revision, item.down_revision, " ".join((item.doc or "").split())) for item in reversed(list(script.walk_revisions()))]


def current(engine, schema=SCHEMA):
    """The revision written in schema.alembic_version, or None when the database has none."""
    from alembic.runtime.migration import MigrationContext

    with engine.connect() as connection:
        return MigrationContext.configure(connection, opts={"version_table_schema": check_schema(schema)}).get_current_revision()


def go(engine, schema, name, revision, **options):
    """Run one Alembic command (upgrade, downgrade or stamp) in one transaction."""
    from alembic import command

    with engine.begin() as connection:
        getattr(command, name)(make_config(schema, connection), revision, **options)


def columns(engine, schema=SCHEMA):
    return [item["name"] for item in inspect(engine).get_columns(TABLE, schema=schema)]


def rules(engine, schema=SCHEMA):
    """The names of the CHECK rules of the table."""
    return sorted(item["name"] for item in inspect(engine).get_check_constraints(TABLE, schema=schema))


def index_names(engine, schema=SCHEMA):
    """The names of the indexes that were made as indexes (the one behind the UNIQUE rule is not counted: it comes with the rule)."""
    return sorted(item["name"] for item in inspect(engine).get_indexes(TABLE, schema=schema) if not item.get("duplicates_constraint"))


def has_table(engine, schema=SCHEMA):
    return inspect(engine).has_table(TABLE, schema=schema)


def add_notes(engine, schema=SCHEMA):
    with engine.begin() as connection:
        connection.execute(insert(note_table(schema)), list(NOTES))


def kinds(engine, schema=SCHEMA):
    table = note_table(schema)
    with engine.connect() as connection:
        return {note: kind for note, kind in connection.execute(select(table.c.note, table.c.kind).order_by(table.c.id))}


def differences(engine, schema=SCHEMA):
    """What autogenerate finds when it compares the database with the model, as short texts such as 'remove_column scratch'. An empty list means they agree."""
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"compare_type": True, "include_schemas": True, "include_name": name_filter(schema), "version_table_schema": schema}
        )
        found = compare_metadata(context, model_metadata(schema))
    texts = []
    for item in found:
        for part in item if isinstance(item, list) else [item]:
            subject = part[3] if len(part) > 3 and hasattr(part[3], "name") else part[1] if hasattr(part[1], "name") else part[-1]
            texts.append(str(part[0]) + " " + str(getattr(subject, "name", subject)))
    return texts


def change_by_hand(engine, schema, add):
    """Add (or remove) a column called scratch with Alembic's own operations, outside any revision: the kind of change that makes a database drift away from its model."""
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    with engine.begin() as connection:
        operations = Operations(MigrationContext.configure(connection))
        if add:
            operations.add_column(TABLE, Column("scratch", Text()), schema=schema)
        else:
            operations.drop_column(TABLE, "scratch", schema=schema)


def sql_only(schema=SCHEMA):
    """The SQL of all revisions as text. Nothing connects to a database."""
    from alembic import command

    config = make_config(schema)
    config.output_buffer = io.StringIO()
    command.upgrade(config, "base:head", sql=True)
    return config.output_buffer.getvalue()


# ---------- the eight steps ----------

def step_1_history(engine, schema, say):
    found = revisions(schema)
    say("1. history: " + str(len(found)) + " revisions, oldest first: " + "; ".join(number + " (" + what + ")" for number, _, what in found) + ". Nothing was run: the files were only read.")
    return {"revisions": [number for number, _, _ in found], "chain": [before for _, before, _ in found]}


def step_2_first_revision(engine, schema, say):
    go(engine, schema, "upgrade", FIRST)
    found = {"current": current(engine, schema), "columns": columns(engine, schema)}
    add_notes(engine, schema)
    say("2. upgrade to the first revision: lab.alembic_version says " + str(found["current"]) + ", and the table has the columns " + ", ".join(found["columns"]) + ". Three notes were added by hand.")
    return found


def step_3_upgrade_to_head(engine, schema, say):
    go(engine, schema, "upgrade", "head")
    found = {"current": current(engine, schema), "columns": columns(engine, schema), "rules": rules(engine, schema), "indexes": index_names(engine, schema), "kinds": kinds(engine, schema)}
    say("3. upgrade to head: now at " + str(found["current"]) + ". New column kind and its index (" + ", ".join(found["indexes"]) + "), a rule on kind (" + ", ".join(found["rules"]) + "). "
        "The three old notes got their kind from their text, in order: " + ", ".join(found["kinds"].values()) + ".")
    return found


def step_4_check_for_drift(engine, schema, say):
    agree = differences(engine, schema)
    change_by_hand(engine, schema, add=True)
    drift = differences(engine, schema)
    change_by_hand(engine, schema, add=False)
    after = differences(engine, schema)
    say("4. check: the database and the model have " + str(len(agree)) + " differences. After a column was added by hand the check says: " + ", ".join(drift) + ". The column was dropped again: " + str(len(after)) + " differences.")
    return {"agree": agree, "drift": drift, "after": after}


def step_5_downgrade_one(engine, schema, say):
    go(engine, schema, "downgrade", "-1")
    found = {"current": current(engine, schema), "rules": rules(engine, schema), "kinds": kinds(engine, schema)}
    say("5. downgrade by one: now at " + str(found["current"]) + ". The rule on kind is gone (rules left: " + ", ".join(found["rules"]) + "), the three notes and their kinds are still there.")
    return found


def step_6_round_trip(engine, schema, say):
    go(engine, schema, "downgrade", "base")
    gone = not has_table(engine, schema)
    at_base = current(engine, schema)
    go(engine, schema, "upgrade", "head")
    found = {"table_gone": gone, "current_at_base": at_base, "current": current(engine, schema), "notes": len(kinds(engine, schema))}
    say("6. downgrade to base: the table was gone (" + ("yes" if gone else "no") + ") and its three notes with it. upgrade head made the table again: " + str(found["notes"]) + " notes in it, at " + str(found["current"]) + ".")
    return found


def step_7_sql_only(engine, schema, say):
    text_ = sql_only(schema)
    statements = [line for line in text_.splitlines() if line.strip().endswith(";")]
    first = next((line.strip().rstrip(" (") for line in text_.splitlines() if line.strip().upper().startswith("CREATE TABLE " + schema.upper() + "." + TABLE.upper())), "")
    found = {"statements": len(statements), "has_create": bool(first), "writes_version": "alembic_version" in text_}
    say("7. sql only: Alembic wrote " + str(len(statements)) + " statements for all revisions and ran none of them (no database was asked). One of them: " + (first or "(none found)") + ".")
    return found


def step_8_stamp(engine, schema, say):
    go(engine, schema, "stamp", "base")
    unknown = current(engine, schema)
    refused = ""
    try:
        go(engine, schema, "upgrade", "head")  # Alembic thinks the database is empty and tries to make the table that is there
    except Exception as err:  # noqa: BLE001 - the kind of error is the lesson; the text can hold the host, so only the class name is kept
        refused = type(getattr(err, "orig", None) or err).__name__
    go(engine, schema, "stamp", "head")
    found = {"unknown": unknown, "refused": refused, "current": current(engine, schema), "table_kept": has_table(engine, schema)}
    say("8. stamp: stamp base wrote 'no revision' without touching the table (current: " + str(unknown) + "). upgrade then tried to make the table again and the database said no (" + (refused or "it did not") + "). "
        "stamp head told Alembic the truth, current: " + str(found["current"]) + ".")
    return found


STEPS = (step_1_history, step_2_first_revision, step_3_upgrade_to_head, step_4_check_for_drift,
         step_5_downgrade_one, step_6_round_trip, step_7_sql_only, step_8_stamp)


def run(engine, schema=SCHEMA, say=print):
    """Clean the lab tables, then run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    clean(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(engine, schema, say)
    return found


def clean(engine, schema=SCHEMA):
    """Drop the table of this lab and the table where Alembic writes the revision. Nothing else."""
    check_schema(schema)
    note_table(schema).drop(engine, checkfirst=True)
    version_table(schema).drop(engine, checkfirst=True)


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Alembic, step by step, on one small table in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.al_notes and lab.alembic_version")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        import alembic  # noqa: F401
    except ImportError:
        print("PROBLEM: the library alembic is not installed here. Install it with:  pip install alembic")
        return 1
    try:
        if engine is None:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            engine = dbengine.get_engine(read_only=False)
        if args.clean:
            clean(engine)
            print("Dropped lab.al_notes and lab.alembic_version.")
            return 0
        run(engine)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.al_notes order by id;   and the revision:  select * from lab.alembic_version;")
        print("Take it away again with:  python -m db.alembic_lab --clean")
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
    {"path": 'db/transactions_lab.py',
     "text": r'''"""Turn 12: transactions and locks, step by step, with two connections to the same database and three small tables of your own in the schema lab.

    python -m db.transactions_lab            run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.transactions_lab --clean    drop the three tables of this lab (lab.tx_accounts, lab.tx_jobs and lab.tx_duty)

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. It needs about ten seconds on a local Postgres, more on a hosted one.
Every statement is a fixed text. The only part that is ever put into a text is the schema name, and that goes through psycopg2.sql.Identifier (db\\psycopg2_lab.py).

What each step shows, in the order it runs:
  1. All or nothing: money leaves one account, the second step fails, and rollback gives it back. The total never changes.
  2. Two isolation levels: another connection commits a change while this one is reading. READ COMMITTED sees it at once, REPEATABLE READ keeps its snapshot.
  3. The lost update: two connections read the same balance, both add 100, and one of the two additions is lost.
  4. The fix: SELECT ... FOR UPDATE makes the second connection wait for the first, and then it reads the new balance.
  5. NOWAIT and SKIP LOCKED: refuse to wait, or take only the records nobody else holds (how two workers share one queue).
  6. A deadlock: two connections lock the same two accounts in opposite order. Postgres stops one of them. The cure is one order for everybody.
  7. Write skew: two connections each check a rule and then change a different record, and together they break the rule. SERIALIZABLE stops one and the program tries again.
  8. Guards: an advisory lock (a lock on a number of your own), a lock timeout and a statement timeout, so nothing waits for ever.
Locks wait for the end of a transaction, so a transaction that stays open (a forgotten commit) is the usual cause of a database that seems frozen.
On a pooler in transaction mode (Supabase port 6543) keep every lock inside one transaction, as this lab does.
"""
import argparse
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402
from db import psycopg2_lab  # noqa: E402
from db.psycopg2_lab import check_schema, fill  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
TABLES = ("tx_accounts", "tx_jobs", "tx_duty")
WAIT_SECONDS = 20  # a step that is not finished after this long is a bug in the lab, and says so
ADVISORY_KEY = 424242

CREATE_SCHEMA = "create schema if not exists {schema}"
DROP_TABLE = "drop table if exists {schema}.{name}"
CREATE_ACCOUNTS = "create table {schema}.tx_accounts (id integer primary key, owner text not null, cents bigint not null check (cents >= 0))"
CREATE_JOBS = "create table {schema}.tx_jobs (id integer primary key, name text not null, taken_by text)"
CREATE_DUTY = "create table {schema}.tx_duty (owner text primary key, on_duty boolean not null)"
SEED_ACCOUNTS = "insert into {schema}.tx_accounts (id, owner, cents) values (1, 'ana', 10000), (2, 'ben', 5000)"
SEED_JOBS = "insert into {schema}.tx_jobs (id, name) select g, 'job ' || g::text from generate_series(1, 4) as g"
SEED_DUTY = "insert into {schema}.tx_duty (owner, on_duty) values ('ana', true), ('ben', true)"
READ_BALANCE = "select cents from {schema}.tx_accounts where owner = %s"
READ_BALANCE_LOCKED = "select cents from {schema}.tx_accounts where owner = %s for update"
READ_BALANCE_NOWAIT = "select cents from {schema}.tx_accounts where owner = %s for update nowait"
TOTAL = "select sum(cents) from {schema}.tx_accounts"
MOVE_OUT = "update {schema}.tx_accounts set cents = cents - %s where owner = %s"
MOVE_IN = "update {schema}.tx_accounts set cents = cents + %s where owner = %s"
SET_BALANCE = "update {schema}.tx_accounts set cents = %s where owner = %s"
TOUCH_ID = "update {schema}.tx_accounts set cents = cents where id = %s"
CLAIM_JOBS = "select id from {schema}.tx_jobs where taken_by is null order by id limit 2 for update skip locked"
TAKE_JOB = "update {schema}.tx_jobs set taken_by = %s where id = %s"
COUNT_FREE_JOBS = "select count(*) from {schema}.tx_jobs where taken_by is null"
COUNT_ON_DUTY = "select count(*) from {schema}.tx_duty where on_duty"
GO_OFF_DUTY = "update {schema}.tx_duty set on_duty = false where owner = %s"
ADVISORY = "select pg_try_advisory_xact_lock(%s)"
SET_STATEMENT_TIMEOUT = "set local statement_timeout = '150ms'"
SET_LOCK_TIMEOUT = "set local lock_timeout = '150ms'"
SLEEP = "select pg_sleep(2)"


# ---------- small helpers ----------

@contextmanager
def opened(connect, count=2):
    """`count` new connections that are rolled back and closed at the end, whatever happens."""
    connections = [connect() for _ in range(count)]
    try:
        yield connections
    finally:
        for connection in connections:
            try:
                connection.rollback()
            except Exception:  # noqa: BLE001 - a connection that is already closed cannot be rolled back, and that is fine
                pass
            connection.close()


def one(connection, template, schema, values=()):
    """Run one statement and return its first value, or None when it gives back nothing."""
    cursor = connection.cursor()
    cursor.execute(fill(template, schema), values)
    found = cursor.fetchone() if cursor.description else None
    return found[0] if found else None


def balance(connection, schema, owner):
    return one(connection, READ_BALANCE, schema, (owner,))


def run_statement(connection, template, schema, values=()):
    cursor = connection.cursor()
    cursor.execute(fill(template, schema), values)
    return cursor.rowcount


def reset(connect, schema):
    """Make the three tables again, with their starting records. Every run and several steps start from here."""
    with opened(connect, 1) as (connection,):
        cursor = connection.cursor()
        cursor.execute(fill(CREATE_SCHEMA, schema))
        for name in TABLES:
            cursor.execute(fill(DROP_TABLE, schema, name=name))
        for template in (CREATE_ACCOUNTS, CREATE_JOBS, CREATE_DUTY, SEED_ACCOUNTS, SEED_JOBS, SEED_DUTY):
            cursor.execute(fill(template, schema))
        connection.commit()


def in_thread(function, *args):
    """Start function(*args) in its own thread. The thread keeps its result, or its error, in .outcome."""

    class Worker(threading.Thread):
        outcome = None

        def run(self):
            try:
                self.outcome = function(*args)
            except Exception as err:  # noqa: BLE001 - kept, so the main thread can name it
                self.outcome = err

    worker = Worker(daemon=True)
    worker.start()
    return worker


def finish(worker):
    worker.join(WAIT_SECONDS)
    if worker.is_alive():
        raise RuntimeError("a step of the lab did not finish in " + str(WAIT_SECONDS) + " seconds")
    if isinstance(worker.outcome, Exception):
        raise worker.outcome
    return worker.outcome


def error_name(outcome):
    return type(outcome).__name__ if isinstance(outcome, Exception) else ""


# ---------- the eight steps ----------

def step_1_all_or_nothing(connect, schema, say):
    reset(connect, schema)
    with opened(connect, 1) as (connection,):
        total_before = one(connection, TOTAL, schema)
        run_statement(connection, MOVE_OUT, schema, (2500, "ana"))
        run_statement(connection, MOVE_IN, schema, (2500, "ben"))
        connection.commit()
        kept = (balance(connection, schema, "ana"), balance(connection, schema, "ben"))
        run_statement(connection, MOVE_OUT, schema, (500, "ana"))
        inside = balance(connection, schema, "ana")  # the same transaction sees its own change
        if run_statement(connection, MOVE_IN, schema, (500, "nobody")) != 1:  # no such account: nothing arrived
            connection.rollback()
        after = (balance(connection, schema, "ana"), balance(connection, schema, "ben"))
        total_after = one(connection, TOTAL, schema)
        connection.commit()
    say("1. all or nothing: a transfer of 2,500 was kept (ana " + str(kept[0]) + ", ben " + str(kept[1]) + "). A second transfer took 500 from ana (inside the transaction she had "
        + str(inside) + "), found no account to pay into, and rollback gave it back: ana " + str(after[0]) + ", ben " + str(after[1]) + ". Total " + str(total_before) + " before, " + str(total_after) + " after.")
    return {"kept": kept, "inside": inside, "after": after, "total_before": total_before, "total_after": total_after}


def step_2_isolation_levels(connect, schema, say):
    found = {}
    for level in ("READ COMMITTED", "REPEATABLE READ"):
        reset(connect, schema)
        with opened(connect) as (reader, writer):
            reader.set_session(isolation_level=level)
            first = balance(reader, schema, "ana")
            run_statement(writer, MOVE_IN, schema, (100, "ana"))
            writer.commit()
            second = balance(reader, schema, "ana")  # the same transaction, a later statement
            reader.commit()
            third = balance(reader, schema, "ana")  # a new transaction
        found[level] = (first, second, third)
    say("2. isolation levels: another connection added 100 and committed while this one was reading. READ COMMITTED read " + ", ".join(str(item) for item in found["READ COMMITTED"])
        + " (it sees the new balance at the next statement). REPEATABLE READ read " + ", ".join(str(item) for item in found["REPEATABLE READ"]) + " (the same snapshot until the transaction ends).")
    return found


def step_3_lost_update(connect, schema, say):
    reset(connect, schema)
    with opened(connect) as (first, second):
        seen_first = balance(first, schema, "ana")
        seen_second = balance(second, schema, "ana")  # both read 10000, and both will write what they read plus 100
        run_statement(first, SET_BALANCE, schema, (seen_first + 100, "ana"))
        first.commit()
        run_statement(second, SET_BALANCE, schema, (seen_second + 100, "ana"))
        second.commit()
        final = balance(second, schema, "ana")
        second.commit()
    say("3. lost update: two connections each read " + str(seen_first) + " and each wrote the balance plus 100. The balance is " + str(final) + ", not " + str(seen_first + 200) + ". One addition was lost, and nothing complained.")
    return {"seen": seen_first, "final": final, "lost": seen_first + 200 - final}


def step_4_for_update(connect, schema, say):
    reset(connect, schema)
    with opened(connect) as (first, second):
        seen_first = one(first, READ_BALANCE_LOCKED, schema, ("ana",))  # the record is locked until this transaction ends
        waited = []

        def other():
            started = time.monotonic()
            seen = one(second, READ_BALANCE_LOCKED, schema, ("ana",))  # waits here
            waited.append(time.monotonic() - started)
            run_statement(second, SET_BALANCE, schema, (seen + 100, "ana"))
            second.commit()
            return seen

        worker = in_thread(other)
        time.sleep(0.3)
        run_statement(first, SET_BALANCE, schema, (seen_first + 100, "ana"))
        first.commit()
        seen_second = finish(worker)
        final = balance(first, schema, "ana")
        first.commit()
    say("4. FOR UPDATE: the second connection waited " + format(waited[0], ".1f") + " seconds for the first to commit, then read " + str(seen_second) + " (not " + str(seen_first)
        + ") and added its 100. The balance is " + str(final) + ": both additions are there.")
    return {"seen_first": seen_first, "seen_second": seen_second, "final": final, "waited": waited[0]}


def step_5_nowait_and_skip_locked(connect, schema, say):
    reset(connect, schema)
    with opened(connect) as (first, second):
        one(first, READ_BALANCE_LOCKED, schema, ("ana",))
        refused = ""
        try:
            one(second, READ_BALANCE_NOWAIT, schema, ("ana",))
        except Exception as err:  # noqa: BLE001 - the class name is the lesson
            refused = error_name(err)
            second.rollback()
        first.rollback()
        mine = [item[0] for item in _claim(first, schema)]  # worker one takes the first two jobs and keeps the locks
        theirs = [item[0] for item in _claim(second, schema)]  # worker two skips what is locked and takes the next two
        for worker, jobs, name in ((first, mine, "worker one"), (second, theirs, "worker two")):
            for job in jobs:
                run_statement(worker, TAKE_JOB, schema, (name, job))
            worker.commit()
        left = one(first, COUNT_FREE_JOBS, schema)
        first.commit()
    say("5. NOWAIT and SKIP LOCKED: a second connection that asked for a locked account with NOWAIT was refused at once (" + refused + "). Two workers asked for the next two jobs: worker one got "
        + str(mine) + ", worker two got " + str(theirs) + ". Nobody waited and no job was taken twice. Jobs left: " + str(left) + ".")
    return {"refused": refused, "one": mine, "two": theirs, "left": left}


def _claim(connection, schema):
    cursor = connection.cursor()
    cursor.execute(fill(CLAIM_JOBS, schema))
    return cursor.fetchall()


def _cross(connect, schema, orders):
    """Two threads, each with its own connection: each locks its first account, waits for the other to do the same, then asks for its second account.
    When both start with the same account the second thread cannot even get its first lock until the first is done, so nobody waits for anybody."""
    from psycopg2 import errors

    ready = threading.Barrier(2) if orders[0][0] != orders[1][0] else None

    def work(order):
        connection = connect()
        try:
            run_statement(connection, TOUCH_ID, schema, (order[0],))
            if ready is not None:
                ready.wait(WAIT_SECONDS)
            run_statement(connection, TOUCH_ID, schema, (order[1],))
            connection.commit()
            return "done"
        except errors.DeadlockDetected:
            connection.rollback()
            return "deadlock"
        finally:
            connection.close()

    workers = [in_thread(work, order) for order in orders]
    return [finish(worker) for worker in workers]


def step_6_deadlock(connect, schema, say):
    reset(connect, schema)
    started = time.monotonic()
    crossed = _cross(connect, schema, ((1, 2), (2, 1)))  # opposite order
    seconds = time.monotonic() - started
    reset(connect, schema)
    ordered = _cross(connect, schema, ((1, 2), (1, 2)))  # the same order for both
    say("6. deadlock: ana first and ben second for one connection, ben first and ana second for the other. After about " + format(seconds, ".1f") + " seconds Postgres stopped one of them ("
        + str(crossed.count("deadlock")) + " deadlock, " + str(crossed.count("done")) + " done). With one order for both, the results were " + " and ".join(ordered) + ".")
    return {"crossed": sorted(crossed), "ordered": ordered, "seconds": seconds}


def _go_off_duty(connection, schema, owner, count_first):
    """The rule: at least one person stays on duty. Check the count, then change this person. Returns what was done."""
    seen = count_first if count_first is not None else one(connection, COUNT_ON_DUTY, schema)
    if seen >= 2:
        run_statement(connection, GO_OFF_DUTY, schema, (owner,))
        return "off duty"
    return "stayed on duty"


def step_7_write_skew(connect, schema, say):
    from psycopg2 import errors

    found = {}
    for level in ("REPEATABLE READ", "SERIALIZABLE"):
        reset(connect, schema)
        with opened(connect) as (first, second):
            first.set_session(isolation_level=level)
            second.set_session(isolation_level=level)
            seen_first = one(first, COUNT_ON_DUTY, schema)  # both see two people on duty
            seen_second = one(second, COUNT_ON_DUTY, schema)
            _go_off_duty(first, schema, "ana", seen_first)
            first.commit()
            stopped = False
            tries = 1
            try:
                _go_off_duty(second, schema, "ben", seen_second)
                second.commit()
            except errors.SerializationFailure:
                stopped = True
                second.rollback()
                tries += 1
                _go_off_duty(second, schema, "ben", None)  # the program tries again: now it sees one person on duty
                second.commit()
            left = one(first, COUNT_ON_DUTY, schema)
            first.commit()
        found[level] = {"stopped": stopped, "tries": tries, "on_duty": left}
    plain, strict = found["REPEATABLE READ"], found["SERIALIZABLE"]
    say("7. write skew: both connections saw two people on duty and each sent a different person home. With REPEATABLE READ both went through and " + str(plain["on_duty"])
        + " people are on duty: the rule is broken. With SERIALIZABLE Postgres stopped one (" + ("yes" if strict["stopped"] else "no") + "), the program tried again, saw one person and kept them: "
        + str(strict["on_duty"]) + " on duty after " + str(strict["tries"]) + " tries.")
    return found


def step_8_guards(connect, schema, say):
    from psycopg2 import errors

    reset(connect, schema)
    found = {}
    with opened(connect) as (first, second):
        found["lock_one"] = _advisory(first)
        found["lock_two_while_held"] = _advisory(second)
        first.commit()
        found["lock_two_after_commit"] = _advisory(second)
        second.commit()
        started = time.monotonic()
        cursor = second.cursor()
        cursor.execute(SET_STATEMENT_TIMEOUT)
        try:
            cursor.execute(SLEEP)
            found["statement_timeout"] = ""
        except errors.QueryCanceled as err:
            found["statement_timeout"] = type(err).__name__
            second.rollback()
        found["statement_seconds"] = time.monotonic() - started
        one(first, READ_BALANCE_LOCKED, schema, ("ana",))
        started = time.monotonic()
        cursor = second.cursor()
        cursor.execute(SET_LOCK_TIMEOUT)
        try:
            cursor.execute(fill(READ_BALANCE_LOCKED, schema), ("ana",))
            found["lock_timeout"] = ""
        except errors.LockNotAvailable as err:
            found["lock_timeout"] = type(err).__name__
            second.rollback()
        found["lock_seconds"] = time.monotonic() - started
        first.rollback()
    say("8. guards: an advisory lock on the number " + str(ADVISORY_KEY) + " was taken by the first connection (" + str(found["lock_one"]) + "), refused to the second while it was held (" + str(found["lock_two_while_held"])
        + ") and given after the commit (" + str(found["lock_two_after_commit"]) + "). A query that needed 2 seconds was cut after " + format(found["statement_seconds"], ".1f") + " seconds (" + found["statement_timeout"]
        + "), and a wait for a locked account was cut after " + format(found["lock_seconds"], ".1f") + " seconds (" + found["lock_timeout"] + ").")
    return found


def _advisory(connection):
    cursor = connection.cursor()
    cursor.execute(ADVISORY, (ADVISORY_KEY,))
    return cursor.fetchone()[0]


STEPS = (step_1_all_or_nothing, step_2_isolation_levels, step_3_lost_update, step_4_for_update,
         step_5_nowait_and_skip_locked, step_6_deadlock, step_7_write_skew, step_8_guards)


def run(connect, schema=SCHEMA, say=print):
    """Run the eight steps. connect() must give a new psycopg2 connection each time it is called. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(connect, schema, say)
    return found


def clean(connect, schema=SCHEMA):
    """Drop the three tables of this lab. Nothing else."""
    check_schema(schema)
    with opened(connect, 1) as (connection,):
        cursor = connection.cursor()
        for name in TABLES:
            cursor.execute(fill(DROP_TABLE, schema, name=name))
        connection.commit()


def main(argv=None, connect=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Transactions and locks, step by step, with two connections and three small tables in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.tx_accounts, lab.tx_jobs and lab.tx_duty")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        if connect is None:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            connect = psycopg2_lab.connect
        if args.clean:
            clean(connect)
            print("Dropped lab.tx_accounts, lab.tx_jobs and lab.tx_duty.")
            return 0
        run(connect)
        print("Done. The three tables are still there: select * from lab.tx_accounts;")
        print("Take them away again with:  python -m db.transactions_lab --clean")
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
    {"path": 'db/slow_query_lab.py',
     "text": r'''"""Turn 12: hunting a slow query, step by step, on two small tables of your own in the schema lab: lab.sq_docs (200 documents) and lab.sq_events (100,000 events).

    python -m db.slow_query_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.slow_query_lab --clean     drop lab.sq_events and lab.sq_docs

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. It builds 100,000 events inside the database in one statement (about a second).
Every statement is a SQLAlchemy object (Core or the ORM), never a text made from strings. EXPLAIN and ANALYZE are two small statement classes at the top of this file.

What each step shows, in the order it runs:
  1. Build the two tables, fill them inside the database with generate_series, and ANALYZE them so the planner knows what is in them.
  2. EXPLAIN (ANALYZE, BUFFERS): the plan of a query as data. With no index the planner reads every event (Seq Scan) and throws most of them away.
  3. An index on doc_id, and the same query again: the plan changes to an index scan, and the number of pages read drops.
  4. A function in the WHERE part (a cast of the time to a date) cannot use an index on the time. The same question as a range can.
  5. Statistics: after a change that the planner has not seen, its estimate is far off. ANALYZE brings it back.
  6. The unused index finder: the statistics views say how often each index was used, and an index that is never used only slows every write.
  7. pg_stat_statements: the slowest statements of the whole server, when the extension is on (Supabase has it on; a plain local Postgres does not).
  8. The N plus 1 trap in the ORM: one query for 10 documents and then one more for the events of each. Count the statements, then fix it with selectinload and with a group by.
An index is not free: it is written again on every insert and update, and it takes room. A plan with Seq Scan is not always wrong (a small table is faster to read whole).
"""
import argparse
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, Column, Date, DateTime, ForeignKey, Identity, Index, Integer, MetaData, Table, Text, cast, column, event, func, insert, inspect, literal_column, select, table, update  # noqa: E402
from sqlalchemy.exc import DBAPIError  # noqa: E402
from sqlalchemy.ext.compiler import compiles  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, selectinload  # noqa: E402
from sqlalchemy.schema import CreateSchema  # noqa: E402
from sqlalchemy.sql.base import Executable  # noqa: E402
from sqlalchemy.sql.expression import ClauseElement  # noqa: E402

from db import engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
DOCS, EVENTS = 200, 100000
KINDS = 5


class SlowBase(DeclarativeBase):
    pass


class Doc(SlowBase):
    """A filing. 200 of them, each with 500 events."""

    __tablename__ = "sq_docs"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company: Mapped[str] = mapped_column(Text)
    year: Mapped[int] = mapped_column(Integer)
    events: Mapped[list["Event"]] = relationship(back_populates="doc")


class Event(SlowBase):
    """One question that was asked about a filing: when, what kind, what it cost."""

    __tablename__ = "sq_events"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    doc_id: Mapped[int] = mapped_column(ForeignKey(SCHEMA + ".sq_docs.id"))
    kind: Mapped[str] = mapped_column(Text)
    asked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    cost_cents: Mapped[int] = mapped_column(Integer)
    note: Mapped[str] = mapped_column(Text)
    doc: Mapped["Doc"] = relationship(back_populates="events")


# ---------- EXPLAIN and ANALYZE as statements ----------

class Explain(Executable, ClauseElement):
    """EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) in front of a SELECT. ANALYZE runs the query for real, so only ever give it a SELECT."""

    inherit_cache = False

    def __init__(self, statement):
        self.statement = statement


@compiles(Explain, "postgresql")
def compile_explain(element, compiler, **kw):
    return "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + compiler.process(element.statement, **kw)


class Analyze(Executable, ClauseElement):
    """ANALYZE of one table: the planner counts what is in it again."""

    inherit_cache = False

    def __init__(self, table_):
        self.table = table_


@compiles(Analyze, "postgresql")
def compile_analyze(element, compiler, **kw):
    return "ANALYZE " + compiler.preparer.format_table(element.table)


# ---------- helpers ----------

def bound(engine, schema):
    """The engine, told that the schema lab is called something else. Only the tests do that."""
    check_schema(schema)
    return engine if schema == SCHEMA else engine.execution_options(schema_translate_map={SCHEMA: schema})


def make_index(name, column_name, kind, schema=SCHEMA):
    """An Index on lab.sq_events that is not part of the model, so create_all never makes it by itself and each step makes it when it is time."""
    stand_in = Table("sq_events", MetaData(), Column(column_name, kind), schema=SCHEMA)
    return Index(name, stand_in.c[column_name])


def walk(node):
    yield node
    for child in node.get("Plans", []):
        yield from walk(child)


def read_plan(connection, statement):
    """Run EXPLAIN (ANALYZE, BUFFERS) and keep the numbers that matter: the kind of scan, the estimate, what was found, what was thrown away, the pages and the time."""
    found = connection.execute(Explain(statement)).scalar_one()[0]
    root = found["Plan"]
    scan = next((node for node in walk(root) if "Scan" in node["Node Type"]), root)
    return {
        "scan": scan["Node Type"],
        "estimated": scan["Plan Rows"],
        "found": scan["Actual Rows"],
        "thrown_away": scan.get("Rows Removed by Filter", 0),
        "pages": root.get("Shared Hit Blocks", 0) + root.get("Shared Read Blocks", 0),
        "milliseconds": found["Execution Time"],
        "types": sorted({node["Node Type"] for node in walk(root)}),
    }


def uses_index(plan):
    return any("Index" in kind or "Bitmap" in kind for kind in plan["types"])


def per_doc_query(doc_id=42):
    return select(func.count(), func.sum(Event.cost_cents)).where(Event.doc_id == doc_id)


# ---------- the eight steps ----------

def step_1_build(engine, schema, say, found):
    clean(engine, schema)
    with engine.begin() as connection:
        if schema not in inspect(connection).get_schema_names():
            connection.execute(CreateSchema(schema))
    SlowBase.metadata.create_all(engine)
    number = func.generate_series(1, DOCS).column_valued("number")
    step = func.generate_series(1, EVENTS).column_valued("step")
    with engine.begin() as connection:
        connection.execute(insert(Doc.__table__).from_select(
            ["id", "company", "year"], select(number, func.concat("company ", number), 2015 + func.mod(number, 8))))
        connection.execute(insert(Event.__table__).from_select(
            ["doc_id", "kind", "asked_at", "cost_cents", "note"],
            select(func.mod(step, DOCS) + 1, func.concat("kind_", func.mod(step, KINDS)),
                   literal_column("timestamptz '2025-01-01 00:00:00+00'") + step * literal_column("interval '5 minutes'"),
                   func.mod(step, 97), func.concat("note ", step))))
        connection.execute(Analyze(Doc.__table__))
        connection.execute(Analyze(Event.__table__))
        counted = {
            "docs": connection.execute(select(func.count()).select_from(Doc)).scalar_one(),
            "events": connection.execute(select(func.count()).select_from(Event)).scalar_one(),
        }
    say("1. build: " + str(counted["docs"]) + " documents and " + str(counted["events"]) + " events were made inside the database in two statements, then ANALYZE counted them for the planner.")
    return counted


def step_2_without_an_index(engine, schema, say, found):
    with engine.connect() as connection:
        plan = read_plan(connection, per_doc_query())
    say("2. no index: the planner chose " + plan["scan"] + ". It expected " + str(plan["estimated"]) + " events for one document, found " + str(plan["found"]) + ", and read and threw away "
        + str(plan["thrown_away"]) + " others. " + str(plan["pages"]) + " pages, " + format(plan["milliseconds"], ".1f") + " milliseconds.")
    return plan


def step_3_with_an_index(engine, schema, say, found):
    index = make_index("sq_events_doc_idx", "doc_id", Integer)
    with engine.begin() as connection:
        index.create(connection)
        connection.execute(Analyze(Event.__table__))
    with engine.connect() as connection:
        plan = read_plan(connection, per_doc_query())
    before = found["step_2_without_an_index"]
    say("3. with an index on doc_id: the planner chose " + " and ".join(plan["types"]) + ". It read " + str(plan["pages"]) + " pages (step 2 read " + str(before["pages"]) + ") and threw away "
        + str(plan["thrown_away"]) + " events (step 2: " + str(before["thrown_away"]) + "). " + format(plan["milliseconds"], ".1f") + " milliseconds (step 2: " + format(before["milliseconds"], ".1f")
        + "). The events of one document sit all over the table, so many pages are still read: an index helps most when the answer is a small part of the table that sits together.")
    return plan


def step_4_a_function_defeats_the_index(engine, schema, say, found):
    index = make_index("sq_events_asked_idx", "asked_at", DateTime(timezone=True))
    with engine.begin() as connection:
        index.create(connection)
        connection.execute(Analyze(Event.__table__))
    day = date(2025, 3, 15)
    start = datetime(2025, 3, 15, tzinfo=timezone.utc)
    end = datetime(2025, 3, 16, tzinfo=timezone.utc)
    by_cast = select(func.count()).where(cast(Event.asked_at, Date) == day)
    by_range = select(func.count()).where(Event.asked_at >= start, Event.asked_at < end)
    with engine.connect() as connection:
        slow = read_plan(connection, by_cast)
        fast = read_plan(connection, by_range)
    say("4. a function on the column: asked in a cast to a date, the index on asked_at was not used (" + slow["scan"] + ", " + str(slow["thrown_away"]) + " events thrown away, "
        + str(slow["pages"]) + " pages). The same day as a range used it (" + " and ".join(fast["types"]) + ", " + str(fast["pages"]) + " pages).")
    return {"cast": slow, "range": fast}


def step_5_statistics(engine, schema, say, found):
    rare = select(func.count()).where(Event.kind == "rare")
    with engine.begin() as connection:
        connection.execute(update(Event.__table__).where(Event.id <= 100).values(kind="rare"))  # a change the planner has not seen yet
    with engine.connect() as connection:
        stale = read_plan(connection, rare)
    with engine.begin() as connection:
        connection.execute(Analyze(Event.__table__))
    with engine.connect() as connection:
        fresh = read_plan(connection, rare)
    say("5. statistics: after 100 events were changed to a new kind, the planner expected " + str(stale["estimated"]) + " of them and there were " + str(stale["found"])
        + ". After ANALYZE it expected " + str(fresh["estimated"]) + ". A plan built on a wrong estimate can pick the wrong join and the wrong index.")
    return {"stale": stale["estimated"], "fresh": fresh["estimated"], "actual": fresh["found"]}


def step_6_unused_indexes(engine, schema, say, found):
    index = make_index("sq_events_note_idx", "note", Text)
    with engine.begin() as connection:
        index.create(connection)
    stats = table("pg_stat_user_indexes", column("indexrelid"), column("schemaname"), column("relname"), column("indexrelname"), column("idx_scan"), schema="pg_catalog")
    rules = table("pg_index", column("indexrelid"), column("indisunique"), schema="pg_catalog")
    engine.dispose()  # a connection reports its counters when it ends, so close the idle ones first, or the scans of steps 3 and 4 are not counted yet
    time.sleep(0.3)
    with engine.connect() as connection:
        listed = connection.execute(
            select(stats.c.indexrelname, stats.c.idx_scan, rules.c.indisunique).join(rules, rules.c.indexrelid == stats.c.indexrelid)
            .where(stats.c.schemaname == schema, stats.c.relname == "sq_events").order_by(stats.c.indexrelname)
        ).all()
    used = {name: count for name, count, _ in listed}
    unused = sorted(name for name, count, enforces_a_rule in listed if count == 0 and not enforces_a_rule)
    say("6. unused indexes: scans of each index so far: " + ", ".join(name + " " + str(count) + " times" for name, count in sorted(used.items())) + ". An index that was never used and enforces no rule: "
        + (", ".join(unused) or "none") + ". An index nobody uses still has to be written on every insert, and the server reports its counters only when a connection ends or goes idle.")
    return {"scans": used, "unused": unused}


def step_7_pg_stat_statements(engine, schema, say, found):
    extensions = table("pg_extension", column("extname"), schema="pg_catalog")
    statements = table("pg_stat_statements", column("query"), column("calls"), column("total_exec_time"), column("mean_exec_time"))
    top = []
    with engine.connect() as connection:
        present = connection.execute(select(func.count()).select_from(extensions).where(extensions.c.extname == "pg_stat_statements")).scalar_one() > 0
    if present:
        try:
            with engine.connect() as connection:
                found = connection.execute(select(statements.c.query, statements.c.calls, statements.c.total_exec_time).order_by(statements.c.total_exec_time.desc()).limit(3)).all()
            top = [(" ".join(str(query).split())[:70], int(calls), round(float(total), 1)) for query, calls, total in found]
        except DBAPIError:
            present = False  # the extension is made but the server did not load it at start (shared_preload_libraries)
    if top:
        say("7. pg_stat_statements: the three statements that used the most time on this server: " + "; ".join(str(calls) + " calls, " + str(total) + " ms: " + query for query, calls, total in top) + ".")
    else:
        say("7. pg_stat_statements is not on here. It counts every statement of the server by shape: how often it ran and how long it took in all. Supabase has it on (the Query Performance report reads it); "
            "on your own Postgres it needs shared_preload_libraries and create extension, which a lab must not change. Steps 2 to 6 are the tools that work without it.")
    return {"available": present and bool(top), "top": top}


def count_statements(engine, work):
    """Run work() and count the statements the database was sent."""
    counter = {"count": 0}

    def hit(*arguments):
        counter["count"] += 1

    event.listen(engine, "before_cursor_execute", hit)
    try:
        result = work()
    finally:
        event.remove(engine, "before_cursor_execute", hit)
    return counter["count"], result


def step_8_n_plus_one(engine, schema, say, found):
    def lazy():
        with Session(engine) as session:
            docs = session.scalars(select(Doc).order_by(Doc.id).limit(10)).all()
            return sum(len(doc.events) for doc in docs)  # each doc.events is a statement of its own

    def eager():
        with Session(engine) as session:
            docs = session.scalars(select(Doc).options(selectinload(Doc.events)).order_by(Doc.id).limit(10)).all()
            return sum(len(doc.events) for doc in docs)

    def grouped():
        with Session(engine) as session:
            found = session.execute(select(Doc.id, func.count(Event.id)).join(Event).group_by(Doc.id).order_by(Doc.id).limit(10)).all()
            return sum(count for _, count in found)

    lazy_count, lazy_total = count_statements(engine, lazy)
    eager_count, eager_total = count_statements(engine, eager)
    grouped_count, grouped_total = count_statements(engine, grouped)
    say("8. N plus 1: counting the events of 10 documents took " + str(lazy_count) + " statements with lazy loading (one for the documents, one more for each), " + str(eager_count)
        + " with selectinload and " + str(grouped_count) + " with a group by that never loads an event. All three counted " + str(lazy_total) + " events.")
    return {"lazy": lazy_count, "selectin": eager_count, "grouped": grouped_count, "totals": [lazy_total, eager_total, grouped_total]}


STEPS = (step_1_build, step_2_without_an_index, step_3_with_an_index, step_4_a_function_defeats_the_index,
         step_5_statistics, step_6_unused_indexes, step_7_pg_stat_statements, step_8_n_plus_one)


def run(engine, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step."""
    engine = bound(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(engine, schema, say, found)
    return found


def clean(engine, schema=SCHEMA):
    """Drop the two tables of this lab (their indexes go with them). Nothing else."""
    SlowBase.metadata.drop_all(bound(engine, schema), checkfirst=True)


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Hunting a slow query, step by step, on two tables in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.sq_events and lab.sq_docs")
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
            print("Dropped lab.sq_events and lab.sq_docs.")
            return 0
        run(engine)
        print("Done. Look at a plan yourself in the Supabase SQL Editor:  explain (analyze, buffers) select count(*) from lab.sq_events where doc_id = 42;")
        print("Take the tables away again with:  python -m db.slow_query_lab --clean")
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
    {"path": 'db/bulk_load_lab.py',
     "text": r'''"""Turn 12: loading a lot of data fast, step by step, with plain psycopg2 on three small tables of your own in the schema lab.

    python -m db.bulk_load_lab             run the seven steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.bulk_load_lab --clean     drop lab.bulk_pages, lab.bulk_stage and lab.bulk_indexed

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. db\\pgvector.py copies the 11,164 pieces with the same helpers.
The made-up pieces hold a comma, quotes, a tab, a backslash and a line break on purpose: that is what breaks a COPY that was written by hand.
Every statement is a fixed text. The only part that is ever put into a text is the schema name, and that goes through psycopg2.sql.Identifier (db\\psycopg2_lab.py).
One statement for each record is slow because each one is a round trip to the database. Over the internet a round trip costs far more than the work, so the gap is wider on Supabase than here.

What each step shows, in the order it runs (the slow methods get 100 records, the fast ones 20,000, and the time is also given for 1,000 records so they can be compared):
  1. One statement for each record: execute in a loop, one commit at the end.
  2. executemany: it looks like one call, but psycopg2 still sends one statement for each record.
  3. execute_values: many records in one statement, 1,000 at a time (page_size).
  4. COPY from memory: the fastest way in. The records are written as CSV text and Postgres reads the whole text in one call.
  5. COPY through a file and back out: the same, from a file on disk, and then COPY TO to export. What comes back is equal to what went in.
  6. Indexes: load first and make the indexes after, or make the indexes first. The first is usually faster, and the gap grows with the number of records, because an index is built once
     instead of being changed 20,000 times. With only 20,000 small records the two times can be close.
  7. Staging and ON CONFLICT: load into a table without rules, then move into the real table with an upsert. Run it twice and the second time changes nothing.
After every load a checksum made inside the database (an md5 of all the records) is compared with the checksum of the same records made here: the same bytes arrived.
"""
import argparse
import csv
import hashlib
import io
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema, connect, fill  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
TABLES = ("bulk_pages", "bulk_stage", "bulk_indexed")
SLOW_COUNT = 100
BULK_COUNT = 20000
PAGE_SIZE = 1000
DOCS = ("3M_2018_10K", "Apple_2020_10K", "Acme_2020_policy", "Nike_2019_10K")

CREATE_SCHEMA = "create schema if not exists {schema}"
DROP_TABLE = "drop table if exists {schema}.{name}"
CREATE_PAGES = "create table if not exists {schema}.bulk_pages (id integer primary key, doc text not null, page integer not null, body text not null)"
CREATE_STAGE = "create unlogged table if not exists {schema}.bulk_stage (id integer, doc text, page integer, body text)"
CREATE_INDEXED = "create table {schema}.bulk_indexed (id integer primary key, doc text not null, page integer not null, body text not null)"
INDEX_DOC = "create index bulk_indexed_doc_idx on {schema}.bulk_indexed (doc)"
INDEX_PAGE = "create index bulk_indexed_page_idx on {schema}.bulk_indexed (page)"
EMPTY = "truncate {schema}.{name}"
INSERT_ONE = "insert into {schema}.bulk_pages (id, doc, page, body) values (%s, %s, %s, %s)"
INSERT_MANY = "insert into {schema}.bulk_pages (id, doc, page, body) values %s"
COPY_IN = "copy {schema}.bulk_pages (id, doc, page, body) from stdin with (format csv)"
COPY_OUT = "copy {schema}.bulk_pages (id, doc, page, body) to stdout with (format csv)"
COPY_INDEXED = "copy {schema}.bulk_indexed (id, doc, page, body) from stdin with (format csv)"
COPY_STAGE = "copy {schema}.bulk_stage (id, doc, page, body) from stdin with (format csv)"
CHECKSUM = "select count(*), md5(string_agg(id::text || '|' || doc || '|' || page::text || '|' || body, chr(10) order by id)) from {schema}.bulk_pages"
CHECKSUM_INDEXED = "select count(*), md5(string_agg(id::text || '|' || doc || '|' || page::text || '|' || body, chr(10) order by id)) from {schema}.bulk_indexed"
COUNT_PAGES = "select count(*) from {schema}.bulk_pages"
UPSERT = (
    "insert into {schema}.bulk_pages (id, doc, page, body) select id, doc, page, body from {schema}.bulk_stage "
    "on conflict (id) do update set body = excluded.body where {schema}.bulk_pages.body is distinct from excluded.body"
)


# ---------- the made-up records ----------

def make_records(count, start=1, changed=False):
    """count made-up pieces as (id, doc, page, body). The body is the nasty part: comma, quotes, tab, backslash and a line break."""
    suffix = " (changed)" if changed else ""
    return [(number, DOCS[number % 4], 1 + number % 300, 'record ' + str(number) + ': "quoted", with a comma,\ta tab and a back\\slash\nsecond line' + suffix)
            for number in range(start, start + count)]


def expected_checksum(records):
    """The same md5 that the database makes, made here from the records before they went in."""
    text = chr(10).join(str(number) + "|" + doc + "|" + str(page) + "|" + body for number, doc, page, body in sorted(records))
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def csv_text(records):
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(records)
    buffer.seek(0)
    return buffer


# ---------- helpers ----------

def timed(work):
    started = time.perf_counter()
    result = work()
    return result, time.perf_counter() - started


def per_thousand(seconds, count):
    return seconds * 1000 / count


def stored(cursor, schema, template=CHECKSUM):
    cursor.execute(fill(template, schema))
    return cursor.fetchone()


def prepare(connection, schema):
    cursor = connection.cursor()
    for template in (CREATE_SCHEMA, CREATE_PAGES, CREATE_STAGE):
        cursor.execute(fill(template, schema))
    connection.commit()
    cursor.close()


def empty(connection, schema, name="bulk_pages"):
    cursor = connection.cursor()
    cursor.execute(fill(EMPTY, schema, name=name))
    connection.commit()


def compared(slow, slow_count, seconds, count):
    """How a load compares with step 1, in words that stay true for any measurement: the seconds for 1,000 records of one against the other."""
    ratio = per_thousand(slow, slow_count) / max(per_thousand(seconds, count), 0.000001)
    if ratio >= 1.5:
        return (format(ratio, ".1f") if ratio < 10 else format(ratio, ".0f")) + " times faster than"
    if ratio <= 1 / 1.5:
        return (format(1 / ratio, ".1f") if 1 / ratio < 10 else format(1 / ratio, ".0f")) + " times slower than"
    return "about as fast as"


def line(label, count, seconds):
    return label + ": " + format(count, ",") + " records in " + format(seconds, ".2f") + " seconds, " + format(per_thousand(seconds, count), ".2f") + " seconds for 1,000"


# ---------- the seven steps ----------

def step_1_one_by_one(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(SLOW_COUNT)
    cursor = connection.cursor()
    statement = fill(INSERT_ONE, schema)

    def load():
        for record in records:
            cursor.execute(statement, record)
        connection.commit()

    _, seconds = timed(load)
    count, checksum = stored(cursor, schema)
    connection.commit()
    say("1. " + line("one statement for each record", count, seconds) + ". The checksum in the database is the checksum of the records: " + ("yes" if checksum == expected_checksum(records) else "NO") + ".")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_2_executemany(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(SLOW_COUNT)
    cursor = connection.cursor()
    statement = fill(INSERT_ONE, schema)
    _, seconds = timed(lambda: (cursor.executemany(statement, records), connection.commit()))
    count, checksum = stored(cursor, schema)
    connection.commit()
    slow = found["step_1_one_by_one"]["seconds"]
    say("2. " + line("executemany", count, seconds) + ". That is " + compared(slow, SLOW_COUNT, seconds, count) + " step 1: psycopg2 still sends one statement for each record, only the loop is hidden.")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_3_execute_values(connection, schema, say, found):
    from psycopg2.extras import execute_values

    empty(connection, schema)
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    statement = fill(INSERT_MANY, schema)
    _, seconds = timed(lambda: (execute_values(cursor, statement, records, page_size=PAGE_SIZE), connection.commit()))
    count, checksum = stored(cursor, schema)
    connection.commit()
    slow = found["step_1_one_by_one"]["seconds"]
    say("3. " + line("execute_values (" + str(PAGE_SIZE) + " at a time, " + str(BULK_COUNT // PAGE_SIZE) + " statements)", count, seconds) + ". For 1,000 records that is "
        + compared(slow, SLOW_COUNT, seconds, count) + " step 1.")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_4_copy_from_memory(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    statement = fill(COPY_IN, schema)

    def load():
        cursor.copy_expert(statement, csv_text(records))
        connection.commit()

    _, seconds = timed(load)
    count, checksum = stored(cursor, schema)
    connection.commit()
    before = found["step_3_execute_values"]["seconds"]
    say("4. " + line("COPY from memory", count, seconds) + ". execute_values needed " + format(before, ".2f") + " seconds for the same records. The checksum matches: " + ("yes" if checksum == expected_checksum(records) else "NO") + " (comma, quotes, tab and line break all arrived).")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records)}


def step_5_copy_with_a_file(connection, schema, say, found):
    empty(connection, schema)
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "pieces_in.csv"
        source.write_text(csv_text(records).read(), encoding="utf-8", newline="")

        def load():
            with open(source, "r", encoding="utf-8", newline="") as handle:
                cursor.copy_expert(fill(COPY_IN, schema), handle)
            connection.commit()

        _, seconds = timed(load)
        count, checksum = stored(cursor, schema)
        target = Path(folder) / "pieces_out.csv"
        with open(target, "w", encoding="utf-8", newline="") as handle:
            cursor.copy_expert(fill(COPY_OUT, schema), handle)
        connection.commit()
        with open(target, "r", encoding="utf-8", newline="") as handle:
            exported = [(int(number), doc, int(page), body) for number, doc, page, body in csv.reader(handle)]
    same_back = sorted(exported) == sorted(records)
    say("5. " + line("COPY from a file", count, seconds) + ". COPY TO wrote the table out again: " + str(len(exported)) + " records, equal to what went in: " + ("yes" if same_back else "NO") + ".")
    return {"records": count, "seconds": seconds, "same": checksum == expected_checksum(records), "exported": len(exported), "same_back": same_back}


def step_6_indexes_after_the_load(connection, schema, say, found):
    records = make_records(BULK_COUNT)
    cursor = connection.cursor()
    timings = {}
    for order in ("indexes first", "indexes after"):
        cursor.execute(fill(DROP_TABLE, schema, name="bulk_indexed"))
        cursor.execute(fill(CREATE_INDEXED, schema))
        started = time.perf_counter()
        if order == "indexes first":
            cursor.execute(fill(INDEX_DOC, schema))
            cursor.execute(fill(INDEX_PAGE, schema))
        cursor.copy_expert(fill(COPY_INDEXED, schema), csv_text(records))
        if order == "indexes after":
            cursor.execute(fill(INDEX_DOC, schema))
            cursor.execute(fill(INDEX_PAGE, schema))
        connection.commit()
        timings[order] = time.perf_counter() - started
    count, checksum = stored(cursor, schema, CHECKSUM_INDEXED)
    connection.commit()
    say("6. indexes: with the two indexes made before the load the whole job took " + format(timings["indexes first"], ".2f") + " seconds, with the indexes made after the load "
        + format(timings["indexes after"], ".2f") + " seconds. Both tables hold " + str(count) + " records and the checksum matches: " + ("yes" if checksum == expected_checksum(records) else "NO") + ".")
    return {"timings": timings, "records": count, "same": checksum == expected_checksum(records)}


def step_7_staging_and_upsert(connection, schema, say, found):
    cursor = connection.cursor()
    before = stored(cursor, schema, COUNT_PAGES)[0]  # step 5 left 20,000 records in lab.bulk_pages
    results = []
    for _ in range(2):
        empty(connection, schema, name="bulk_stage")
        staged = make_records(100, start=1, changed=True) + make_records(BULK_COUNT - 100, start=101) + make_records(100, start=BULK_COUNT + 1)
        cursor.copy_expert(fill(COPY_STAGE, schema), csv_text(staged))  # the stage has no rules, so a COPY into it cannot fail on a duplicate
        cursor.execute(fill(UPSERT, schema))
        touched = cursor.rowcount
        connection.commit()
        results.append((touched, stored(cursor, schema, COUNT_PAGES)[0]))
        connection.commit()
    first_touched, first_total = results[0]
    second_touched, second_total = results[1]
    inserted = first_total - before
    say("7. staging and ON CONFLICT: " + str(len(staged)) + " staged records, " + str(before) + " already in the table. The first upsert touched " + str(first_touched) + ": " + str(inserted) + " new, "
        + str(first_touched - inserted) + " changed, the rest left alone. The second upsert touched " + str(second_touched) + " (run it as often as you like). The table holds " + str(second_total) + " records.")
    return {"before": before, "first_touched": first_touched, "inserted": inserted, "second_touched": second_touched, "total": second_total}


STEPS = (step_1_one_by_one, step_2_executemany, step_3_execute_values, step_4_copy_from_memory,
         step_5_copy_with_a_file, step_6_indexes_after_the_load, step_7_staging_and_upsert)


def run(connection, schema=SCHEMA, say=print):
    """Run the seven steps. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    prepare(connection, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(connection, schema, say, found)
    return found


def clean(connection, schema=SCHEMA):
    """Drop the three tables of this lab. Nothing else."""
    check_schema(schema)
    cursor = connection.cursor()
    for name in TABLES:
        cursor.execute(fill(DROP_TABLE, schema, name=name))
    connection.commit()
    cursor.close()


def main(argv=None, connection=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Loading a lot of data fast, step by step, on three small tables in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.bulk_pages, lab.bulk_stage and lab.bulk_indexed")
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
            print("Dropped lab.bulk_pages, lab.bulk_stage and lab.bulk_indexed.")
            return 0
        run(connection)
        print("Done. Look at the data in the Supabase SQL Editor:  select count(*) from lab.bulk_pages;")
        print("Take the tables away again with:  python -m db.bulk_load_lab --clean")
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
    {"path": 'db/async_engine.py',
     "text": r'''"""Turn 12: the async side of the database layer: SQLAlchemy 2 over asyncpg (the sync side is db\\engine.py, SQLAlchemy over psycopg2).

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
'''},
    {"path": 'db/async_lab.py',
     "text": r'''"""Turn 12: async SQLAlchemy over asyncpg, step by step, on one small table of your own, lab.as_notes.

    python -m db.async_lab             run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.async_lab --clean     drop lab.as_notes

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. Needs:  pip install asyncpg greenlet
db\\sqlalchemy_lab.py teaches the same ideas without async. db\\async_engine.py is the engine this lab uses.

What each step shows, in the order it runs:
  1. An async engine, one await, and the driver that answers (asyncpg).
  2. Making the table: create_all is sync code, so it runs through run_sync inside the async connection.
  3. AsyncSession: add objects, flush gives them ids, commit keeps them, then read them back.
  4. The point of async: 20 queries that each wait 0.05 seconds. One after the other they need a second. Together (asyncio.gather) they need a fraction of it.
  5. The trap: after commit an object is expired, and reading an attribute needs a query that a plain attribute read cannot await (MissingGreenlet). Await a refresh, or keep the objects (expire_on_commit=False).
  6. Streaming: 20,000 numbers come in chunks of 1,000 from a server side cursor, never all in memory.
  7. Timeouts: a query that is too slow is cut after 0.3 seconds (asyncio.wait_for), and a second one is cut by the database itself (statement_timeout). The pool still works after both.
  8. run_sync for sync-only tools (the Inspector), and dispose: the idle connections are closed.
An async engine belongs to one event loop: make it inside asyncio.run and dispose it before the loop ends. Two awaits one after the other are still sequential: only gather (or TaskGroup) runs them together.
"""
import argparse
import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Identity, Text, UniqueConstraint, delete, func, inspect, select, text  # noqa: E402
from sqlalchemy.exc import DBAPIError, MissingGreenlet  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column  # noqa: E402
from sqlalchemy.schema import CreateSchema  # noqa: E402

from db import async_engine, engine as dbengine  # noqa: E402
from db.psycopg2_lab import check_schema  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
QUERIES = 20
WAIT = 0.05


class AsyncBase(DeclarativeBase):
    pass


class AsNote(AsyncBase):
    """One review note on one piece, the same shape as lab.sa_notes. The table lives in the schema lab."""

    __tablename__ = "as_notes"
    __table_args__ = (UniqueConstraint("point_id", "note"), CheckConstraint("length(note) between 3 and 200"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    point_id: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text, default="other")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def bound(engine, schema):
    """The engine, told that the schema lab is called something else. Only the tests do that."""
    check_schema(schema)
    return engine if schema == SCHEMA else engine.execution_options(schema_translate_map={SCHEMA: schema})


def column_names(sync_connection, schema):
    return [item["name"] for item in inspect(sync_connection).get_columns("as_notes", schema=schema)]


def schema_names(sync_connection):
    return inspect(sync_connection).get_schema_names()


async def pause(engine):
    """One query that waits 0.05 seconds inside the database, on a connection of its own."""
    async with engine.connect() as connection:
        await connection.execute(select(func.pg_sleep(WAIT)))


# ---------- the eight steps ----------

async def step_1_connect(engine, schema, say):
    async with engine.connect() as connection:
        version = await connection.scalar(select(func.current_setting("server_version")))
    found = {"driver": engine.dialect.driver, "version": str(version).split()[0]}
    say("1. connect: one await on the async engine, answered by the driver " + found["driver"] + " from Postgres " + found["version"] + ".")
    return found


async def step_2_make_the_table(engine, schema, say):
    async with engine.begin() as connection:
        if schema not in await connection.run_sync(schema_names):
            await connection.execute(CreateSchema(schema))
        await connection.run_sync(AsyncBase.metadata.create_all)  # create_all is sync code: run_sync lends it a sync connection
        columns = await connection.run_sync(column_names, schema)
    say("2. create_all through run_sync made " + schema + ".as_notes with the columns " + ", ".join(columns) + ".")
    return {"columns": columns}


async def step_3_async_session(engine, schema, say):
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await session.execute(delete(AsNote).where(AsNote.point_id.startswith("async-")))
        notes = [AsNote(point_id="async-" + str(number), note="async note " + str(number)) for number in (1, 2, 3)]
        session.add_all(notes)
        await session.flush()
        ids = [item.id for item in notes]
        await session.commit()
        back = (await session.scalars(select(AsNote).where(AsNote.point_id.startswith("async-")).order_by(AsNote.id))).all()
    say("3. AsyncSession: three notes were added, flush gave them the ids " + ", ".join(str(item) for item in ids) + ", commit kept them, and a query read " + str(len(back)) + " back.")
    return {"ids": ids, "back": len(back)}


async def step_4_together(engine, schema, say):
    started = time.perf_counter()
    for _ in range(QUERIES):
        await pause(engine)  # an await that is waited for before the next line runs: sequential
    sequential = time.perf_counter() - started
    started = time.perf_counter()
    await asyncio.gather(*(pause(engine) for _ in range(QUERIES)))  # all at once
    together = time.perf_counter() - started
    say("4. together: " + str(QUERIES) + " queries that each wait " + str(WAIT) + " seconds took " + format(sequential, ".2f") + " seconds one after the other and " + format(together, ".2f")
        + " seconds with asyncio.gather. The pool of this engine allows " + str(engine.pool.size() + 1) + " at the same time.")
    return {"sequential": sequential, "together": together, "queries": QUERIES}


async def step_5_the_trap(engine, schema, say):
    error = ""
    async with AsyncSession(engine) as session:  # expire_on_commit is True, the default
        note = AsNote(point_id="async-trap", note="read me after the commit")
        session.add(note)
        await session.commit()
        try:
            note.note  # noqa: B018 - after commit the attribute is expired: reading it needs a query, and a plain read cannot await
        except MissingGreenlet as err:
            error = type(err).__name__
        await session.refresh(note)  # the fix: await the refresh
        fixed = note.note
        await session.delete(note)
        await session.commit()
    say("5. the trap: after commit, reading note.note raised " + (error or "nothing") + ". After await session.refresh(note) it reads '" + fixed + "'. The other cure is AsyncSession(engine, expire_on_commit=False).")
    return {"error": error, "fixed": fixed}


async def step_6_streaming(engine, schema, say):
    chunks, total = 0, 0
    async with engine.connect() as connection:
        result = await connection.stream(select(func.generate_series(1, 20000).column_valued("number")))
        async for part in result.partitions(1000):
            chunks += 1
            total += len(part)
    say("6. streaming: " + str(total) + " numbers came in " + str(chunks) + " chunks of 1000 from a server side cursor, never all at once.")
    return {"total": total, "chunks": chunks}


async def step_7_timeouts(engine, schema, say):
    started = time.perf_counter()
    client = ""
    try:
        async with engine.connect() as connection:
            await asyncio.wait_for(connection.execute(select(func.pg_sleep(2))), timeout=0.3)
    except TimeoutError as err:
        client = type(err).__name__
    client_seconds = time.perf_counter() - started
    started = time.perf_counter()
    server = ""
    try:
        async with engine.connect() as connection:
            await connection.execute(text("set local statement_timeout = '300ms'"))
            await connection.execute(select(func.pg_sleep(2)))
    except DBAPIError as err:
        cause = getattr(err.orig, "__cause__", None) or err.orig  # SQLAlchemy wraps the error of asyncpg; the cause is the real class
        server = type(cause).__name__ if cause is not None else type(err).__name__
    server_seconds = time.perf_counter() - started
    async with engine.connect() as connection:
        alive = await connection.scalar(select(func.count()).select_from(AsNote))
    say("7. timeouts: a query that needed 2 seconds was cut by the program after " + format(client_seconds, ".1f") + " seconds (" + (client or "no error") + ") and by the database after "
        + format(server_seconds, ".1f") + " seconds (" + (server or "no error") + "). The pool still works: the table holds " + str(alive) + " notes.")
    return {"client": client, "client_seconds": client_seconds, "server": server, "server_seconds": server_seconds, "alive": alive}


async def step_8_run_sync_and_dispose(engine, schema, say):
    async with engine.connect() as connection:
        columns = await connection.run_sync(column_names, schema)  # the Inspector is sync-only
    idle_before = engine.pool.checkedin()
    await engine.dispose()  # closes the idle connections; the engine makes new ones when it is used again
    idle_after = engine.pool.checkedin()
    say("8. run_sync and dispose: the Inspector read the columns (" + ", ".join(columns) + ") through run_sync. The pool held " + str(idle_before) + " idle connections, and after dispose "
        + str(idle_after) + ".")
    return {"columns": columns, "idle_before": idle_before, "idle_after": idle_after}


STEPS = (step_1_connect, step_2_make_the_table, step_3_async_session, step_4_together,
         step_5_the_trap, step_6_streaming, step_7_timeouts, step_8_run_sync_and_dispose)


async def run(engine, schema=SCHEMA, say=print):
    """Run the eight steps. Returns what each step found, as a dict keyed by the name of the step. Await it, or use asyncio.run(run(engine))."""
    engine = bound(engine, schema)
    await clean(engine, schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = await step(engine, schema, say)
    return found


async def clean(engine, schema=SCHEMA):
    """Drop the table of this lab. Nothing else."""
    engine = bound(engine, schema)
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync_connection: AsNote.__table__.drop(sync_connection, checkfirst=True))


async def amain(args, engine=None):
    own = engine is None
    try:
        if own:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            engine = async_engine.make_async_engine(read_only=False, pool_size=10)
        if args.clean:
            await clean(engine)
            print("Dropped lab.as_notes.")
            return 0
        await run(engine)
        print("Done. Look at the data in the Supabase SQL Editor:  select * from lab.as_notes order by id;")
        print("Take it away again with:  python -m db.async_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + async_engine.describe_error(err))
        return 1
    finally:
        if own and engine is not None:
            await engine.dispose()
    return 0


def main(argv=None, engine=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Async SQLAlchemy over asyncpg, step by step, on one small table in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.as_notes")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        import asyncpg  # noqa: F401
        import greenlet  # noqa: F401
    except ImportError:
        print("PROBLEM: asyncpg or greenlet is not installed here. Install them with:  pip install asyncpg greenlet")
        return 1
    return asyncio.run(amain(args, engine))


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'db/gaps_lab.sql',
     "text": r'''-- Turn 12, SQL top-up: three gaps closed. Cross-sell (which services are bought together), month on month growth (lag, and the trap of an empty month) and
-- weighted text search (setweight: a match in the title counts more than a match in the text). Safe to run twice.
--
-- Needs filings_lab.sql first (gap 3 reads lab.pieces, lab.filings and lab.companies). Same rules as the six labs: everything is built in the schema lab, nothing
-- else is changed, and there is no percent sign in the file. A growth is shown as a ratio: 0.25 means up by 25 of 100, minus 0.5 means down by half.
-- Gaps 1 and 2 use a small made-up shop in lab.gap_orders: a freelancer who sold five services to eight clients in 2026. The numbers are made up so that every
-- answer can be worked out by hand (the tests do that). Gap 3 uses your own pieces. Exercise 5 also reads the real request log (read only).
-- Run part 1 in one go. After that, every exercise stands alone.

-- ===== Part 1: check the first lab, then build the two tables of this lab (run this part in one go)
do $$
begin
  if to_regclass('lab.pieces') is null or to_regclass('lab.filings') is null or to_regclass('lab.companies') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces, lab.filings and lab.companies are not there yet.';
  end if;
end
$$;

-- The made-up shop: one record for each service in each order. An order can hold several services, and one client can order again later.
-- March 2026 has no order at all. That is on purpose: it is the trap of exercise 7.
drop table if exists lab.gap_orders;
create table lab.gap_orders (
  order_id    integer not null,
  client      text not null,
  ordered_on  date not null,
  product     text not null,
  amount      numeric(10, 2) not null check (amount > 0),
  primary key (order_id, product)
);

insert into lab.gap_orders (order_id, client, ordered_on, product, amount) values
  (1,  'client_a', date '2026-01-05', 'website',     1200),
  (1,  'client_a', date '2026-01-05', 'chatbot',      800),
  (2,  'client_b', date '2026-01-12', 'chatbot',      800),
  (3,  'client_c', date '2026-01-20', 'website',     1200),
  (3,  'client_c', date '2026-01-20', 'chatbot',      800),
  (3,  'client_c', date '2026-01-20', 'care_plan',    150),
  (4,  'client_a', date '2026-02-03', 'whatsapp',     600),
  (5,  'client_d', date '2026-02-10', 'website',     1200),
  (5,  'client_d', date '2026-02-10', 'whatsapp',     600),
  (6,  'client_e', date '2026-02-24', 'chatbot',      800),
  (6,  'client_e', date '2026-02-24', 'whatsapp',     600),
  (6,  'client_e', date '2026-02-24', 'email_agent',  500),
  (7,  'client_b', date '2026-04-02', 'whatsapp',     600),
  (7,  'client_b', date '2026-04-02', 'email_agent',  500),
  (8,  'client_f', date '2026-04-15', 'website',     1200),
  (8,  'client_f', date '2026-04-15', 'chatbot',      800),
  (8,  'client_f', date '2026-04-15', 'whatsapp',     600),
  (9,  'client_c', date '2026-04-28', 'care_plan',    150),
  (10, 'client_g', date '2026-05-06', 'chatbot',      800),
  (10, 'client_g', date '2026-05-06', 'whatsapp',     600),
  (10, 'client_g', date '2026-05-06', 'email_agent',  500),
  (10, 'client_g', date '2026-05-06', 'care_plan',    150),
  (11, 'client_d', date '2026-05-19', 'email_agent',  500),
  (12, 'client_h', date '2026-05-27', 'website',     1200),
  (12, 'client_h', date '2026-05-27', 'chatbot',      800);

-- The search form of each piece, with weights. setweight labels every word of a tsvector with A, B, C or D (D is the default and the lowest).
-- The title (company, year and type of the filing) gets A, the text of the piece gets D. The foreign key removes the search form when its piece is removed.
drop table if exists lab.gap_search;
create table lab.gap_search (
  point_id  text primary key references lab.pieces (point_id) on delete cascade,
  fts       tsvector not null
);

insert into lab.gap_search (point_id, fts)
select p.point_id,
       setweight(to_tsvector('english', c.name || ' ' || f.year::text || ' ' || f.type), 'A') || setweight(to_tsvector('english', p.text), 'D')
from lab.pieces p
join lab.filings f on f.id = p.filing_id
join lab.companies c on c.id = f.company_id;

create index lab_gap_search_fts_idx on lab.gap_search using gin (fts);
analyze lab.gap_search;

select (select count(*) from lab.gap_orders) as order_lines,
       (select count(distinct order_id) from lab.gap_orders) as orders,
       (select count(*) from lab.gap_search) as pieces_with_a_search_form;

-- ===== Part 2: fourteen exercises. Each one stands alone.

-- ----- Gap 1: cross-sell. Which services are bought together? (the shop: 12 orders, 25 order lines)

-- 1. Pairs. Join the table to itself on the order, and keep each pair once with a.product < b.product (without it every pair shows twice, and a service pairs with itself).
--    The pair of a and b is the same pair as b and a. A pair that no order holds (website and email_agent) is not in the result.
select a.product as product_a, b.product as product_b, count(*) as orders_with_both
from lab.gap_orders a
join lab.gap_orders b on b.order_id = a.order_id and a.product < b.product
group by a.product, b.product
order by orders_with_both desc, product_a, product_b;

-- 2. Is a pair frequent only because both services are popular? Three numbers for each pair.
--    confidence a to b: of the orders with a, how many also have b (a ratio from 0 to 1).
--    lift: how many times more often the two are bought together than by chance. Above 1 means together more than chance, below 1 means less.
--    The most frequent pair (website and chatbot) is not the one with the highest lift (email_agent and whatsapp).
with all_orders as (
  select count(distinct order_id) as n from lab.gap_orders
),
singles as (
  select product, count(*) as n from lab.gap_orders group by product
),
pairs as (
  select a.product as product_a, b.product as product_b, count(*) as n
  from lab.gap_orders a
  join lab.gap_orders b on b.order_id = a.order_id and a.product < b.product
  group by a.product, b.product
)
select p.product_a, p.product_b, p.n as orders_with_both,
       round(p.n::numeric / sa.n, 3) as confidence_a_to_b,
       round(p.n::numeric / sb.n, 3) as confidence_b_to_a,
       round(p.n::numeric * t.n / (sa.n * sb.n), 3) as lift
from pairs p
join singles sa on sa.product = p.product_a
join singles sb on sb.product = p.product_b
cross join all_orders t
order by lift desc, product_a, product_b;

-- 3. Clients who bought a website also bought: the other services, with the share of the website orders that hold them.
select b.product as also_bought, count(*) as orders,
       round(count(*)::numeric / (select count(*) from lab.gap_orders where product = 'website'), 3) as share_of_website_orders
from lab.gap_orders a
join lab.gap_orders b on b.order_id = a.order_id and b.product <> a.product
where a.product = 'website'
group by b.product
order by orders desc, also_bought;

-- 4. Who is the next sale? Clients who have a website but never bought the chatbot (over all their orders, not only the same order).
--    NOT EXISTS is the safe way to say "never". The same with a left join is: left join ... where the right side is null.
select distinct w.client
from lab.gap_orders w
where w.product = 'website'
  and not exists (select 1 from lab.gap_orders c where c.client = w.client and c.product = 'chatbot')
order by w.client;

-- 5. The same idea on your own bot: which two filings are cited together in one answer? This reads the real request log (read only), so the result depends on
--    your log and may be empty. A citation looks like {"doc": "3M_2018_10K", "page": 60}. The group by makes each filing count once for each answer.
with cited as (
  select r.id, c.item ->> 'doc' as doc
  from requests r
  cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
  where c.item ->> 'doc' is not null
  group by r.id, c.item ->> 'doc'
)
select a.doc as doc_a, b.doc as doc_b, count(*) as answers_with_both
from cited a
join cited b on b.id = a.id and a.doc < b.doc
group by a.doc, b.doc
order by answers_with_both desc, doc_a, doc_b
limit 10;

-- ----- Gap 2: month on month growth. (the shop again: revenue is the sum of the amounts)

-- 6. Revenue and number of orders for each month. date_trunc cuts a date down to the first day of its month. March is missing: no order, no group.
select date_trunc('month', ordered_on::timestamp)::date as month,
       sum(amount) as revenue,
       count(distinct order_id) as orders
from lab.gap_orders
group by 1
order by 1;

-- 7. Growth with lag(). lag(revenue) is the revenue of the record before in the order given by the window. Growth = (this - before) / before.
--    THE TRAP: April sits right after February in this result, so lag compares April with February and the answer looks fine. It is wrong: the month before April is March.
--    nullif(x, 0) turns a zero into null, so a division by zero gives null and not an error.
with monthly as (
  select date_trunc('month', ordered_on::timestamp)::date as month, sum(amount) as revenue
  from lab.gap_orders
  group by 1
)
select month, revenue,
       lag(revenue) over w as month_before,
       round((revenue - lag(revenue) over w) / nullif(lag(revenue) over w, 0), 3) as growth
from monthly
window w as (order by month)
order by month;

-- 8. The trap fixed: make every month first, with generate_series, then join the revenue to it. A month without orders gets revenue 0 (coalesce).
--    Now April is compared with March (zero, so its growth is null) and March with February (down by the whole revenue: minus 1).
--    The running total comes from sum() over (order by month): every record adds itself to the ones before.
with months as (
  select generate_series(date_trunc('month', min(ordered_on)::timestamp), date_trunc('month', max(ordered_on)::timestamp), interval '1 month')::date as month
  from lab.gap_orders
),
monthly as (
  select date_trunc('month', ordered_on::timestamp)::date as month, sum(amount) as revenue
  from lab.gap_orders
  group by 1
),
filled as (
  select m.month, coalesce(r.revenue, 0) as revenue
  from months m
  left join monthly r on r.month = m.month
)
select month, revenue,
       lag(revenue) over w as month_before,
       round((revenue - lag(revenue) over w) / nullif(lag(revenue) over w, 0), 3) as growth,
       sum(revenue) over w as running_total
from filled
window w as (order by month)
order by month;

-- 9. Growth of each service, last month against the month before. A grid of every month and every service is made first (cross join), so a service that sold nothing
--    in a month shows 0. lag works inside each service because of partition by. The filter on the last month must come AFTER the window: where runs before
--    window functions, so a where on the month inside the same select would leave lag with nothing to look at. That is why the growth is made in a step of its own.
with months as (
  select generate_series(date_trunc('month', min(ordered_on)::timestamp), date_trunc('month', max(ordered_on)::timestamp), interval '1 month')::date as month
  from lab.gap_orders
),
products as (
  select distinct product from lab.gap_orders
),
monthly as (
  select date_trunc('month', ordered_on::timestamp)::date as month, product, sum(amount) as revenue
  from lab.gap_orders
  group by 1, 2
),
grid as (
  select m.month, p.product, coalesce(r.revenue, 0) as revenue
  from months m
  cross join products p
  left join monthly r on r.month = m.month and r.product = p.product
),
growth as (
  select month, product, revenue,
         lag(revenue) over (partition by product order by month) as month_before,
         round((revenue - lag(revenue) over (partition by product order by month)) / nullif(lag(revenue) over (partition by product order by month), 0), 2) as growth
  from grid
)
select product, month, revenue, month_before, growth
from growth
where month = (select max(month) from months)
order by product;

-- ----- Gap 3: weighted text search. A word in the title should count more than the same word in the text. (your own pieces)

-- 10. What setweight does. Every word keeps its place and gets a letter: the title words get A, the text words get D (no letter is printed for D).
select setweight(to_tsvector('english', 'Apple 2020 10K'), 'A') || setweight(to_tsvector('english', 'Services net sales increased'), 'D') as weighted_vector;

-- 11. A company name finds pieces whose text never says the name. The first number searches the text only. The second searches the weighted form of lab.gap_search,
--     where the title is part of the search form. On the real filings the second number is far larger: every piece of an Apple filing carries Apple in its title.
select (select count(*) from lab.pieces where to_tsvector('english', text) @@ websearch_to_tsquery('english', 'apple')) as text_only,
       (select count(*) from lab.gap_search where fts @@ websearch_to_tsquery('english', 'apple')) as with_the_title;

-- 12. The weights decide the order. Two made-up notes: note 1 has the words in its title and says little, note 2 has them only in its text and says them more often.
--     ts_rank_cd takes the weights as an array in the order D, C, B, A. {0.1, 0.2, 0.4, 1.0} is the default: A counts ten times more than D.
--     With flat weights {1.0, 1.0, 1.0, 1.0} the title counts no more than the text, and the note that says it more often can win.
with notes (id, title, body) as (
  values (1, 'Dividend policy', 'A short summary of the annual meeting.'),
         (2, 'Annual meeting', 'The board discussed the dividend policy, then the dividend date, then the dividend amount.')
),
vectors as (
  select id, title, setweight(to_tsvector('english', title), 'A') || setweight(to_tsvector('english', body), 'D') as fts
  from notes
)
select v.id, v.title,
       round(ts_rank_cd('{0.1, 0.2, 0.4, 1.0}'::float4[], v.fts, q.query)::numeric, 4) as weighted_rank,
       round(ts_rank_cd('{1.0, 1.0, 1.0, 1.0}'::float4[], v.fts, q.query)::numeric, 4) as flat_rank
from vectors v
cross join (select websearch_to_tsquery('english', 'dividend policy') as query) q
where v.fts @@ q.query
order by weighted_rank desc, v.id;

-- 13. Your own pieces: the best five for a company name and a topic. The title weight lifts the pieces of that company.
select f.doc, p.page,
       round(ts_rank_cd('{0.1, 0.2, 0.4, 1.0}'::float4[], g.fts, q.query)::numeric, 4) as score
from lab.gap_search g
join lab.pieces p on p.point_id = g.point_id
join lab.filings f on f.id = p.filing_id
cross join (select websearch_to_tsquery('english', 'apple sales') as query) q
where g.fts @@ q.query
order by score desc, f.doc, p.page
limit 5;

-- 14. The plan. On 11,164 pieces look for Bitmap Index Scan on lab_gap_search_fts_idx. On a tiny table Postgres may still read everything.
explain
select count(*) from lab.gap_search where fts @@ websearch_to_tsquery('english', 'apple sales');
'''},
    {"path": 'docs/database.md',
     "text": r'''# The database labs (turn 12)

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
'''},
    {"path": 'tests/pg_helper.py',
     "text": r'''"""Turn 12: shared helpers for the database tests of this turn (alembic, transactions, slow queries, bulk load, async, the SQL gaps).

The older tests keep their own copies in test_sql_lab.py and are not touched. What is different here:
  1. A test is skipped, not failed, when the Postgres is switched off: the server is asked once, with a 3 second limit, when the test files are read.
  2. A test runs only against a Postgres on this computer (TEST_DATABASE_URL, host localhost or 127.0.0.1): the tests make and drop schemas of their own.
  3. A scratch schema always starts with pytest_ (the labs refuse every other name) and ends with the number of the running process, and it is dropped at the end.
"""
import contextlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import engine as dbe  # noqa: E402

URL = os.getenv("TEST_DATABASE_URL", "")
CONNECT_SECONDS = 3

PIECES = [  # point_id, doc, company, year, type, page, piece, text, access: the same small stand-in for filing_chunks that test_sql_lab.py uses
    ("p1", "3M_2018_10K", "3M", 2018, "10K", 59, 0, "Capital expenditures were 1,577 million in 2018 and the company expects capital expenditures to be higher next year.", "public"),
    ("p2", "3M_2018_10K", "3M", 2018, "10K", 60, 0, "Capital expenditures, also called purchases of property, plant and equipment, totaled 1,577 million. Capital expenditures matter.", "public"),
    ("p3", "3M_2018_10K", "3M", 2018, "10K", 60, 1, "Net income attributable to 3M was 5,349 million in 2018.", "public"),
    ("p4", "3M_2018_10K", "3M", 2018, "10K", 61, 0, "The board declared a dividend of 1.44 per share every quarter.", "public"),
    ("p5", "3M_2019_10K", "3M", 2019, "10K", 40, 0, "Net income was 4,570 million in 2019. Capital expenditures of 1,750 million were spent on new plants.", "public"),
    ("p6", "3M_2019_10K", "3M", 2019, "10K", 41, 0, "Restructuring charges reduced net operating income.", "public"),
    ("p7", "Apple_2020_10K", "Apple", 2020, "10K", 22, 0, "Net sales were 274,515 million. Capital expenditure for property and equipment was 7,309 million.", "public"),
    ("p8", "Apple_2020_10K", "Apple", 2020, "10K", 23, 0, "Services net sales increased.", "public"),
    ("p9", "HR_2020_policy", "Acme Internal", 2020, "policy", 1, 0, "Salary bands are confidential. Capital expenditures are not discussed here.", "hr"),
]


def local_address():
    """TEST_DATABASE_URL as a plain psycopg2 address, or an empty text when it is not set or does not point at this computer."""
    if not URL:
        return ""
    try:
        from sqlalchemy.engine import make_url

        address = dbe.normalize_url(URL)
        if (make_url(address).host or "") not in dbe.LOCAL_HOSTS:
            return ""
        return address.replace("postgresql+psycopg2://", "postgresql://", 1)
    except Exception:  # noqa: BLE001 - a broken address means: no database tests
        return ""


def server_answers(address):
    try:
        import psycopg2

        psycopg2.connect(address, connect_timeout=CONNECT_SECONDS).close()
        return True
    except Exception:  # noqa: BLE001 - any reason (server off, wrong login, no driver) means: skip
        return False


def reason_to_skip():
    """An empty text when the database tests can run, else the reason why they are skipped."""
    if not URL:
        return "set TEST_DATABASE_URL to a Postgres on this computer to run these tests"
    address = local_address()
    if not address:
        return "TEST_DATABASE_URL must point at a Postgres on this computer (localhost or 127.0.0.1)"
    if not server_answers(address):
        return "the Postgres at TEST_DATABASE_URL is not answering: start it and run the tests again"
    return ""


SKIP = reason_to_skip()
needs_postgres = pytest.mark.skipif(bool(SKIP), reason=SKIP or "needs a Postgres")


def scratch_name(prefix):
    """A schema name that the labs accept (pytest_ and then letters, digits and underscores, at most 40 of them)."""
    return ("pytest_" + prefix + "_" + str(os.getpid()))[:47]


def sync_engine(read_only=False):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    return dbe.make_engine(URL, read_only=read_only)


@contextlib.contextmanager
def schema_to_drop(prefix):
    """The name of a scratch schema. Whatever the test does, the schema (and everything in it) is dropped at the end."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    name = scratch_name(prefix)
    engine = dbe.make_engine(URL, read_only=False)
    try:
        yield name
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql("drop schema if exists " + name + " cascade")
        engine.dispose()


@contextlib.contextmanager
def filings_transaction(with_log=False):
    """An open transaction in which the schema pytest_lab comes first on the search path and holds a stand-in filing_chunks (and, with with_log, the real tables of db/schema.sql).
    Everything is rolled back at the end, the labs of schema lab included."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy import text

    engine = dbe.make_engine(URL, read_only=False)
    connection = engine.connect()
    transaction = connection.begin()
    try:
        connection.exec_driver_sql("create schema pytest_lab")
        connection.exec_driver_sql("set local search_path = pytest_lab, public")
        connection.exec_driver_sql(
            "create table filing_chunks (point_id text primary key, doc text not null default '', company text not null default '', year integer not null default 0, "
            "period text not null default '', type text not null default '', page integer not null default 0, piece integer not null default 0, "
            "text text not null default '', source text not null default '', access text not null default '', embedding text, copied_at timestamptz not null default now())")
        for point_id, doc, company, year, kind, page, piece, body, access in PIECES:
            connection.execute(
                text("insert into filing_chunks (point_id, doc, company, year, period, type, page, piece, text, access) "
                     "values (:point_id, :doc, :company, :year, 'FY', :type, :page, :piece, :text, :access)"),
                dict(point_id=point_id, doc=doc, company=company, year=year, type=kind, page=page, piece=piece, text=body, access=access))
        if with_log:
            connection.exec_driver_sql((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
        yield connection
    finally:
        transaction.rollback()
        connection.close()
        engine.dispose()


def fetch(connection, sql, **params):
    """All records of a query as dictionaries."""
    from sqlalchemy import text

    return [dict(item) for item in connection.execute(text(sql), params).mappings().all()]
'''},
    {"path": 'tests/test_alembic_lab.py',
     "text": r'''"""Tests for turn 12: Alembic (alembic.ini, the folder db\\migrations and  python -m db.alembic_lab ).

    python -m pytest -q tests\\test_alembic_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
Every database test works in a schema of its own that starts with pytest_ and drops it at the end.
"""
import argparse
import ast
import io
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402

ROOT = pgh.ROOT
MIGRATIONS = ROOT / "db" / "migrations"
CHAIN = ("0001_create_notes", "0002_add_kind_and_index", "0003_backfill_and_check")


def alembic_config(schema, tmp_script=None, asked_on_the_command_line=None):
    """An Alembic Config as the command line would make it. asked_on_the_command_line is what -x schema=... would give."""
    from alembic.config import Config

    settings = Config(str(ROOT / "alembic.ini"))
    settings.set_main_option("script_location", str(tmp_script or MIGRATIONS).replace(chr(37), chr(37) * 2))
    settings.attributes["quiet"] = True
    if asked_on_the_command_line is not None:
        settings.cmd_opts = argparse.Namespace(x=["schema=" + asked_on_the_command_line])
    else:
        settings.attributes["schema"] = schema
    return settings


# ---------- 1. no database: the files ----------

def test_the_ini_file_holds_no_address_and_names_the_folder_of_the_revisions():
    text = (ROOT / "alembic.ini").read_text(encoding="utf-8")
    assert "script_location = db/migrations" in text
    assert "sqlalchemy.url" not in text and "://" not in text and "password" not in text.lower()
    assert "[loggers]" not in text, "the logging of the command is set in env.py, and the lab switches it off"


def test_the_revisions_make_one_chain_from_nothing_and_each_one_can_be_undone():
    names = sorted(path.stem for path in (MIGRATIONS / "versions").glob("0*.py"))
    assert tuple(names) == CHAIN
    before = None
    for name in names:
        tree = ast.parse((MIGRATIONS / "versions" / (name + ".py")).read_text(encoding="utf-8"))
        constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)}
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert constants["revision"] == name and constants["down_revision"] == before, name
        assert {"upgrade", "downgrade"} <= functions, name
        before = name


def test_alembic_reads_the_same_chain_and_it_has_one_head():
    pytest.importorskip("alembic")
    from alembic.script import ScriptDirectory

    from db import alembic_lab

    script = ScriptDirectory.from_config(alembic_config("lab"))
    assert script.get_heads() == [CHAIN[-1]] and script.get_bases() == [CHAIN[0]]
    listed = alembic_lab.revisions("lab")
    assert [item[0] for item in listed] == list(CHAIN) and [item[1] for item in listed] == [None, CHAIN[0], CHAIN[1]]
    assert all(item[2] for item in listed), "every revision has a sentence that says what it does"


def test_sql_only_mode_writes_the_sql_and_needs_no_database(monkeypatch):
    pytest.importorskip("alembic")
    from alembic import command

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    settings = alembic_config("lab")
    settings.output_buffer = io.StringIO()
    command.upgrade(settings, "base:head", sql=True)
    text = settings.output_buffer.getvalue()
    assert "CREATE TABLE lab.al_notes" in text and "lab.alembic_version" in text and "INSERT INTO lab.alembic_version" in text
    assert "public." not in text and "requests" not in text and "filing_chunks" not in text and "eval_runs" not in text


def test_the_environment_refuses_every_schema_except_lab_and_the_test_schemas():
    pytest.importorskip("alembic")
    from alembic import command
    from alembic.util import CommandError

    for wrong in ("public", "practice", "lab; drop schema lab", "Lab", "pytest_"):
        settings = alembic_config("lab", asked_on_the_command_line=wrong)
        settings.output_buffer = io.StringIO()
        with pytest.raises(CommandError, match="only lab, or a schema that starts with pytest_"):
            command.upgrade(settings, "base:head", sql=True)
        assert settings.output_buffer.getvalue() == "", "nothing was written before the schema was refused"
    settings = alembic_config("lab", asked_on_the_command_line="pytest_try_1")
    settings.output_buffer = io.StringIO()
    command.upgrade(settings, "base:head", sql=True)
    text = settings.output_buffer.getvalue()
    assert "CREATE TABLE pytest_try_1.al_notes" in text and "lab.al_notes" not in text


def test_a_missing_address_and_a_dead_address_are_plain_sentences_and_never_show_the_host_or_the_user(monkeypatch):
    pytest.importorskip("alembic")
    pytest.importorskip("psycopg2")
    from alembic import command
    from alembic.util import CommandError

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    with pytest.raises(CommandError, match="DATABASE_URL is not set"):
        command.upgrade(alembic_config("lab"), "head")
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://secret_user:secret_word@localhost:1/nothing_here", raising=False)  # port 1: nothing listens there
    with pytest.raises(CommandError) as problem:
        command.upgrade(alembic_config("lab"), "head")
    message = str(problem.value)
    assert "secret_user" not in message and "secret_word" not in message and "nothing_here" not in message and "localhost" not in message
    assert "could not be reached" in message


def test_the_lab_without_the_library_says_how_to_install_it_and_without_an_address_says_so(monkeypatch, capsys):
    from db import alembic_lab

    monkeypatch.setitem(sys.modules, "alembic", None)  # an import of alembic now fails, as on a computer that does not have it
    assert alembic_lab.main([]) == 1
    assert "pip install alembic" in capsys.readouterr().out
    monkeypatch.undo()
    pytest.importorskip("alembic")
    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert alembic_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


def test_the_lab_keeps_to_the_schema_lab_and_the_test_schemas():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import alembic_lab

    assert alembic_lab.check_schema("lab") == "lab" and alembic_lab.check_schema("pytest_al_1") == "pytest_al_1"
    for wrong in ("public", "practice", "information_schema", "", None, "Lab"):
        with pytest.raises(ValueError):
            alembic_lab.check_schema(wrong)
    assert len(alembic_lab.STEPS) == 8
    names = [table.name for table in alembic_lab.model_metadata("lab").tables.values()]
    assert names == ["al_notes"], "the model knows one table: the others of the schema are not its business"


# ---------- 2. a real Postgres on this computer ----------

def tables_of(engine, schema):
    from sqlalchemy import text

    with engine.connect() as connection:
        return [item[0] for item in connection.execute(text("select table_name from information_schema.tables where table_schema = :schema order by 1"), {"schema": schema})]


def exists(engine, name):
    from sqlalchemy import text

    with engine.connect() as connection:
        return connection.execute(text("select to_regclass(:name)"), {"name": name}).scalar() is not None


@needs_postgres
def test_the_eight_steps_run_twice_give_the_same_facts_and_keep_to_their_schema():
    pytest.importorskip("alembic")
    from db import alembic_lab

    engine = pgh.sync_engine()
    with pgh.schema_to_drop("al") as schema:
        before = (exists(engine, "public.alembic_version"), exists(engine, "public.al_notes"))
        messages = []
        first = alembic_lab.run(engine, schema=schema, say=messages.append)
        second = alembic_lab.run(engine, schema=schema, say=lambda line: None)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
        assert first == second
        assert first["step_1_history"] == {"revisions": list(CHAIN), "chain": [None, CHAIN[0], CHAIN[1]]}
        assert first["step_2_first_revision"] == {"columns": ["id", "point_id", "note", "created_at"], "current": CHAIN[0]}
        head = first["step_3_upgrade_to_head"]
        assert head["current"] == CHAIN[-1] and head["columns"] == ["id", "point_id", "note", "created_at", "kind"] and head["indexes"] == ["al_notes_kind_idx"]
        assert head["rules"] == ["al_notes_kind_values", "al_notes_note_length"]
        assert head["kinds"] == {"right page for the capex question": "good_page", "wrong page: this is the notes section": "wrong_page", "page looked fine to me": "other"}
        assert first["step_4_check_for_drift"] == {"agree": [], "drift": ["remove_column scratch"], "after": []}
        down = first["step_5_downgrade_one"]
        assert down["current"] == CHAIN[1] and down["rules"] == ["al_notes_note_length"] and down["kinds"] == head["kinds"], "the rule goes, the data stays"
        assert first["step_6_round_trip"] == {"table_gone": True, "notes": 0, "current_at_base": None, "current": CHAIN[-1]}
        assert first["step_7_sql_only"]["has_create"] and first["step_7_sql_only"]["writes_version"] and first["step_7_sql_only"]["statements"] > 5
        assert first["step_8_stamp"] == {"unknown": None, "refused": "DuplicateTable", "current": CHAIN[-1], "table_kept": True}
        assert tables_of(engine, schema) == ["al_notes", "alembic_version"]
        assert (exists(engine, "public.alembic_version"), exists(engine, "public.al_notes")) == before, "nothing was made outside the test schema"
        alembic_lab.clean(engine, schema)
        assert tables_of(engine, schema) == []
    engine.dispose()


@needs_postgres
def test_the_command_line_way_upgrades_and_downgrades_one_schema_and_commits(monkeypatch):
    pytest.importorskip("alembic")
    from alembic import command

    from db import alembic_lab

    monkeypatch.setattr(config, "DATABASE_URL", pgh.URL, raising=False)
    engine = pgh.sync_engine()
    with pgh.schema_to_drop("alcli") as schema:
        settings = alembic_config(schema, asked_on_the_command_line=schema)
        command.upgrade(settings, "head")
        assert alembic_lab.current(engine, schema) == CHAIN[-1], "env.py made the schema, ran the revisions and committed"
        assert tables_of(engine, schema) == ["al_notes", "alembic_version"]
        command.downgrade(settings, "base")
        assert alembic_lab.current(engine, schema) is None and tables_of(engine, schema) == ["alembic_version"]
    engine.dispose()


@needs_postgres
def test_a_revision_that_fails_leaves_nothing_behind_because_postgres_can_undo_a_change_of_shape(monkeypatch, tmp_path):
    pytest.importorskip("alembic")
    from alembic import command
    from sqlalchemy.exc import DBAPIError

    from db import alembic_lab

    folder = tmp_path / "migrations"
    shutil.copytree(MIGRATIONS, folder, ignore=shutil.ignore_patterns("__pycache__"))
    (folder / "versions" / "0004_breaks_on_purpose.py").write_text(
        '"""makes a table and then divides by zero"""\n'
        "import sqlalchemy as sa\nfrom alembic import op\n\n"
        'revision = "0004_breaks_on_purpose"\ndown_revision = "' + CHAIN[-1] + '"\nbranch_labels = None\ndepends_on = None\n\n\n'
        "def upgrade():\n"
        '    op.create_table("al_broken", sa.Column("id", sa.Integer, primary_key=True), schema=op.get_context().version_table_schema)\n'
        '    op.execute("select 1 / 0")\n\n\n'
        "def downgrade():\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "DATABASE_URL", pgh.URL, raising=False)
    engine = pgh.sync_engine()
    with pgh.schema_to_drop("alfail") as schema:
        good = alembic_config(schema, asked_on_the_command_line=schema)
        command.upgrade(good, CHAIN[-1])
        broken = alembic_config(schema, tmp_script=folder, asked_on_the_command_line=schema)
        with pytest.raises(DBAPIError):
            command.upgrade(broken, "head")
        assert alembic_lab.current(engine, schema) == CHAIN[-1], "the database is still at the last good revision"
        assert "al_broken" not in tables_of(engine, schema), "the table that the broken revision made was undone with it"
    engine.dispose()
'''},
    {"path": 'tests/test_transactions_lab.py',
     "text": r'''"""Tests for turn 12: transactions and locks (python -m db.transactions_lab).

    python -m pytest -q tests\\test_transactions_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
It runs the eight steps (about 3 seconds): a lost update, a lock that makes the second one wait, a deadlock, a write skew and the two time limits.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402


# ---------- 1. no database ----------

def test_the_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_connects():
    pytest.importorskip("psycopg2")
    from db import transactions_lab

    def must_not_connect():
        raise AssertionError("a connection was opened for a schema that is refused")

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            transactions_lab.run(must_not_connect, schema=wrong, say=lambda line: None)
        with pytest.raises(ValueError):
            transactions_lab.clean(must_not_connect, schema=wrong)
    assert len(transactions_lab.STEPS) == 8 and transactions_lab.TABLES == ("tx_accounts", "tx_jobs", "tx_duty")


def test_every_statement_is_a_fixed_text_that_names_the_schema_and_only_its_own_tables():
    pytest.importorskip("psycopg2")
    from db import transactions_lab

    templates = {name: value for name, value in vars(transactions_lab).items() if name.isupper() and isinstance(value, str) and "{schema}" in value}
    assert len(templates) >= 20
    for name, text in templates.items():
        lowered = text.lower()
        for target in re.findall(r"(?:insert into|(?<!for )update|delete from|drop table(?: if exists)?|create(?: unlogged)? table|truncate|from|join)\s+(\S+)", lowered):
            assert target.startswith("{schema}.") or target in ("generate_series(1,", "pg_sleep(2)"), name + ": " + target
        assert "public." not in lowered and "requests" not in lowered and "filing_chunks" not in lowered and "eval_runs" not in lowered, name


def test_a_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("psycopg2")
    from db import transactions_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert transactions_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_eight_steps_show_each_lesson_run_twice_and_leave_the_schema_clean():
    pytest.importorskip("psycopg2")
    import psycopg2

    from db import transactions_lab

    address = pgh.local_address()

    def connect():
        return psycopg2.connect(address)

    with pgh.schema_to_drop("tx") as schema:
        messages = []
        first = transactions_lab.run(connect, schema=schema, say=messages.append)
        second = transactions_lab.run(connect, schema=schema, say=lambda line: None)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]

        one = first["step_1_all_or_nothing"]
        assert one["kept"] == (7500, 7500) and one["inside"] == 7000 and one["after"] == (7500, 7500), "the rolled back transfer was given back"
        assert one["total_before"] == one["total_after"] == 15000, "money was neither made nor lost"

        levels = first["step_2_isolation_levels"]
        assert levels["READ COMMITTED"] == (10000, 10100, 10100), "it sees the new balance at the next statement"
        assert levels["REPEATABLE READ"] == (10000, 10000, 10100), "the same snapshot until the transaction ends"

        lost = first["step_3_lost_update"]
        assert lost == {"seen": 10000, "final": 10100, "lost": 100}, "two additions of 100, and one of them was lost"

        locked = first["step_4_for_update"]
        assert locked["seen_first"] == 10000 and locked["seen_second"] == 10100 and locked["final"] == 10200, "FOR UPDATE made the second one wait and read the new balance"
        assert 0.1 < locked["waited"] < transactions_lab.WAIT_SECONDS

        skip = first["step_5_nowait_and_skip_locked"]
        assert skip == {"refused": "LockNotAvailable", "one": [1, 2], "two": [3, 4], "left": 0}, "SKIP LOCKED gave each worker different jobs"

        cross = first["step_6_deadlock"]
        assert cross["crossed"] == ["deadlock", "done"], "Postgres stopped exactly one of the two and let the other finish"
        assert cross["ordered"] == ["done", "done"], "the same locks in the same order never deadlock"
        assert 0 < cross["seconds"] < transactions_lab.WAIT_SECONDS

        skew = first["step_7_write_skew"]
        assert skew["REPEATABLE READ"] == {"on_duty": 0, "stopped": False, "tries": 1}, "nobody is on duty: both went off duty on the same old snapshot"
        assert skew["SERIALIZABLE"] == {"on_duty": 1, "stopped": True, "tries": 2}, "SERIALIZABLE stopped one of them, and the retry saw the truth"

        guards = first["step_8_guards"]
        assert guards["statement_timeout"] == "QueryCanceled" and 0.1 < guards["statement_seconds"] < 1.5, "a slow statement is cut after 150 milliseconds"
        assert guards["lock_timeout"] == "LockNotAvailable" and 0.1 < guards["lock_seconds"] < 1.5, "a lock that is waited for too long is given up"
        assert guards["lock_one"] is True and guards["lock_two_while_held"] is False and guards["lock_two_after_commit"] is True, "an advisory lock is held until commit"

        for key in ("step_1_all_or_nothing", "step_2_isolation_levels", "step_3_lost_update", "step_5_nowait_and_skip_locked", "step_7_write_skew"):
            assert first[key] == second[key], key + " gave other facts the second time"

        connection = connect()
        try:
            cursor = connection.cursor()
            cursor.execute("select table_name from information_schema.tables where table_schema = %s order by 1", (schema,))
            assert [item[0] for item in cursor.fetchall()] == ["tx_accounts", "tx_duty", "tx_jobs"]
        finally:
            connection.close()
        transactions_lab.clean(connect, schema=schema)
        connection = connect()
        try:
            cursor = connection.cursor()
            cursor.execute("select count(*) from information_schema.tables where table_schema = %s", (schema,))
            assert cursor.fetchone()[0] == 0
        finally:
            connection.close()
'''},
    {"path": 'tests/test_slow_query_lab.py',
     "text": r'''"""Tests for turn 12: hunting a slow query (python -m db.slow_query_lab).

    python -m pytest -q tests\\test_slow_query_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
It makes 100,000 events in a scratch schema (about 2 seconds) and reads the plans that Postgres gives. Only facts that cannot change from one run to the next are asserted:
the kind of scan, what was thrown away, how many pages were read. A time in milliseconds is printed by the lab but never asserted, because a busy computer would make the test fail for nothing.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402


# ---------- 1. no database ----------

def test_the_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_uses_the_engine():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import slow_query_lab

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            slow_query_lab.run(None, schema=wrong, say=lambda line: None)
        with pytest.raises(ValueError):
            slow_query_lab.clean(None, schema=wrong)
    assert len(slow_query_lab.STEPS) == 8 and slow_query_lab.DOCS * 500 == slow_query_lab.EVENTS


def test_explain_and_analyze_are_statements_that_compile_to_the_postgres_text():
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql

    from db import slow_query_lab

    explained = str(slow_query_lab.Explain(select(slow_query_lab.Doc.id)).compile(dialect=postgresql.dialect()))
    assert explained.startswith("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT") and "lab.sq_docs" in explained
    assert str(slow_query_lab.Analyze(slow_query_lab.Doc.__table__).compile(dialect=postgresql.dialect())) == "ANALYZE lab.sq_docs"


def test_the_plan_helpers_walk_every_node_and_tell_an_index_from_a_full_read():
    pytest.importorskip("sqlalchemy")
    from db import slow_query_lab

    plan = {"Node Type": "Aggregate", "Plans": [{"Node Type": "Bitmap Heap Scan", "Plans": [{"Node Type": "Bitmap Index Scan"}]}, {"Node Type": "Seq Scan"}]}
    assert [node["Node Type"] for node in slow_query_lab.walk(plan)] == ["Aggregate", "Bitmap Heap Scan", "Bitmap Index Scan", "Seq Scan"]
    assert slow_query_lab.uses_index({"types": ["Aggregate", "Bitmap Heap Scan", "Bitmap Index Scan"]})
    assert slow_query_lab.uses_index({"types": ["Aggregate", "Index Only Scan"]})
    assert not slow_query_lab.uses_index({"types": ["Aggregate", "Seq Scan"]})


def test_a_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from db import slow_query_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert slow_query_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_eight_steps_show_what_an_index_a_cast_and_old_statistics_do_to_a_plan():
    pytest.importorskip("psycopg2")
    from db import slow_query_lab

    engine = pgh.sync_engine()
    with pgh.schema_to_drop("sq") as schema:
        messages = []
        found = slow_query_lab.run(engine, schema=schema, say=messages.append)
        assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
        assert found["step_1_build"] == {"docs": 200, "events": 100000}

        bare = found["step_2_without_an_index"]
        assert bare["scan"] == "Seq Scan" and bare["found"] == 500, "one filing has 500 events"
        assert bare["thrown_away"] == 100000 - 500, "without an index every other event was read and thrown away"
        assert bare["pages"] > 500

        indexed = found["step_3_with_an_index"]
        assert indexed["found"] == 500 and "Seq Scan" not in indexed["types"] and slow_query_lab.uses_index(indexed), "the index was used"
        assert indexed["thrown_away"] < 1000 and indexed["pages"] < bare["pages"], "far fewer pages were read and far fewer events thrown away"

        cast = found["step_4_a_function_defeats_the_index"]
        assert cast["cast"]["found"] == cast["range"]["found"] > 0, "both ways ask the same question"
        assert cast["cast"]["scan"] == "Seq Scan" and cast["cast"]["thrown_away"] > 90000, "a function on the column hid the index"
        assert cast["range"]["scan"] != "Seq Scan" and cast["range"]["thrown_away"] < 1000 and cast["range"]["pages"] < cast["cast"]["pages"], "a range on the bare column found it"

        stats = found["step_5_statistics"]
        assert stats["actual"] == 100 and stats["stale"] <= 5, "before ANALYZE the planner expected almost none"
        assert 30 <= stats["fresh"] <= 300, "after ANALYZE it expected about the right number (the sample is random, so only the size is asserted)"

        unused = found["step_6_unused_indexes"]
        assert unused["unused"] == ["sq_events_note_idx"], "the index that was never used and enforces no rule"
        assert unused["scans"]["sq_events_note_idx"] == 0 and unused["scans"]["sq_events_doc_idx"] >= 1 and unused["scans"]["sq_events_asked_idx"] >= 1
        assert "sq_events_pkey" in unused["scans"] and "sq_events_pkey" not in unused["unused"], "a primary key enforces a rule, so it is never called unused"

        statements = found["step_7_pg_stat_statements"]
        assert isinstance(statements["available"], bool) and statements["available"] == bool(statements["top"])

        plus_one = found["step_8_n_plus_one"]
        assert (plus_one["lazy"], plus_one["selectin"], plus_one["grouped"]) == (11, 2, 1), "11 statements, then 2, then 1, for the same totals"
        assert plus_one["totals"][0] == plus_one["totals"][1] == plus_one["totals"][2] > 0

        from sqlalchemy import text

        with engine.connect() as connection:
            names = [item[0] for item in connection.execute(text("select table_name from information_schema.tables where table_schema = :schema order by 1"), {"schema": schema})]
        assert names == ["sq_docs", "sq_events"]
        slow_query_lab.clean(engine, schema=schema)
        with engine.connect() as connection:
            assert connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema}).scalar() == 0
    engine.dispose()
'''},
    {"path": 'tests/test_bulk_load_lab.py',
     "text": r'''"""Tests for turn 12: loading a lot of data fast (python -m db.bulk_load_lab).

    python -m pytest -q tests\\test_bulk_load_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
It loads 20,000 made-up pieces in five ways (about 1 second). Only what cannot change from one run to the next is asserted: that the same bytes arrived, how many arrived and which
records an upsert touched. Times are printed by the lab and compared only where the gap is large and certain (a hundred single statements against twenty batches).
"""
import csv
import hashlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402


# ---------- 1. no database ----------

def test_the_made_up_records_hold_every_character_that_breaks_a_copy_written_by_hand():
    from db import bulk_load_lab

    records = bulk_load_lab.make_records(8)
    assert [item[0] for item in records] == list(range(1, 9)) and len({item[1] for item in bulk_load_lab.make_records(40)}) == 4
    for number, doc, page, body in records:
        assert doc in bulk_load_lab.DOCS and 1 <= page <= 300
        for wanted in (",", '"', "\t", "\\", "\n"):
            assert wanted in body, repr(wanted) + " is missing from record " + str(number)
    assert bulk_load_lab.make_records(3, start=50)[0][0] == 50 and bulk_load_lab.make_records(1, changed=True)[0][3].endswith("(changed)")
    assert len(bulk_load_lab.make_records(bulk_load_lab.BULK_COUNT)) == 20000 and bulk_load_lab.SLOW_COUNT == 100


def test_the_text_for_a_copy_reads_back_as_the_same_records_and_the_checksum_is_the_md5_of_the_database():
    from db import bulk_load_lab

    records = bulk_load_lab.make_records(25)
    back = [(int(number), doc, int(page), body) for number, doc, page, body in csv.reader(io.StringIO(bulk_load_lab.csv_text(records).read(), newline=""))]
    assert back == records, "comma, quotes, tab, backslash and the line break all survive the CSV text"
    assert bulk_load_lab.expected_checksum([(1, "a", 2, "b")]) == hashlib.md5(b"1|a|2|b").hexdigest()
    assert bulk_load_lab.expected_checksum([(2, "x", 1, "y"), (1, "a", 2, "b")]) == hashlib.md5(b"1|a|2|b\n2|x|1|y").hexdigest(), "the records are put in the order of their id, like the database does"


def test_the_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_uses_the_connection():
    pytest.importorskip("psycopg2")
    from db import bulk_load_lab

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            bulk_load_lab.run(None, schema=wrong, say=lambda line: None)
        with pytest.raises(ValueError):
            bulk_load_lab.clean(None, schema=wrong)
    assert len(bulk_load_lab.STEPS) == 7 and bulk_load_lab.TABLES == ("bulk_pages", "bulk_stage", "bulk_indexed")


def test_every_statement_is_a_fixed_text_that_names_the_schema_of_the_lab():
    pytest.importorskip("psycopg2")
    from psycopg2 import sql

    from db import bulk_load_lab, psycopg2_lab

    templates = {name: value for name, value in vars(bulk_load_lab).items() if name.isupper() and isinstance(value, str) and "{schema}" in value}
    assert len(templates) >= 14
    for name, text in templates.items():
        assert "public." not in text and "requests" not in text and "filing_chunks" not in text and "eval_runs" not in text, name
        made = psycopg2_lab.fill(text, "pytest_x_1", name="bulk_pages")
        assert isinstance(made, sql.Composed), name


def test_a_lab_without_a_database_address_says_so_and_stops(monkeypatch, capsys):
    pytest.importorskip("psycopg2")
    from db import bulk_load_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert bulk_load_lab.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().out


def test_the_sentence_about_speed_follows_the_measurement_and_never_claims_more_than_it_shows():
    from db import bulk_load_lab

    compared = bulk_load_lab.compared
    assert compared(1.0, 100, 0.1, 1000) == "100 times faster than"  # 10 seconds for 1,000 records against 0.1
    assert compared(0.2, 100, 1.0, 1000) == "2.0 times faster than"
    assert compared(1.0, 100, 1.0, 100) == "about as fast as" and compared(1.0, 100, 1.2, 100) == "about as fast as" and compared(1.2, 100, 1.0, 100) == "about as fast as"
    assert compared(0.5, 100, 1.0, 100) == "2.0 times slower than" and compared(0.1, 100, 10.0, 100) == "100 times slower than"
    assert compared(1.0, 100, 0.0, 100).endswith("times faster than")  # a time of zero is not a division by zero


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_seven_steps_load_the_same_bytes_every_way_and_the_upsert_changes_only_what_changed():
    pytest.importorskip("psycopg2")
    import psycopg2

    from db import bulk_load_lab

    address = pgh.local_address()
    with pgh.schema_to_drop("bulk") as schema:
        connection = psycopg2.connect(address)
        try:
            messages = []
            found = bulk_load_lab.run(connection, schema=schema, say=messages.append)
            assert len(messages) == 7 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 8)]

            for key, count in (("step_1_one_by_one", 100), ("step_2_executemany", 100), ("step_3_execute_values", 20000), ("step_4_copy_from_memory", 20000), ("step_5_copy_with_a_file", 20000)):
                assert found[key]["records"] == count and found[key]["same"] is True, key + ": the checksum of the database is not the checksum of what was sent"
            assert found["step_5_copy_with_a_file"]["exported"] == 20000 and found["step_5_copy_with_a_file"]["same_back"] is True, "COPY TO gave back what went in"

            slow, batches = found["step_1_one_by_one"], found["step_3_execute_values"]
            assert batches["seconds"] / batches["records"] < slow["seconds"] / slow["records"], "a batch of 1,000 is faster for each record than one statement for each record"

            indexed = found["step_6_indexes_after_the_load"]
            assert indexed["records"] == 20000 and indexed["same"] is True and set(indexed["timings"]) == {"indexes first", "indexes after"}

            upsert = found["step_7_staging_and_upsert"]
            assert upsert == {"before": 20000, "first_touched": 200, "inserted": 100, "second_touched": 0, "total": 20100}, "100 new and 100 changed were touched, the rest was left alone, and a second run touched none"

            cursor = connection.cursor()
            cursor.execute("select table_name from information_schema.tables where table_schema = %s order by 1", (schema,))
            assert [item[0] for item in cursor.fetchall()] == ["bulk_indexed", "bulk_pages", "bulk_stage"]
            cursor.execute("select relpersistence from pg_class where oid = to_regclass(%s)", (schema + ".bulk_stage",))
            assert cursor.fetchone()[0] == "u", "the staging table is unlogged: it skips the write ahead log, so loading into it is faster"
            connection.rollback()

            bulk_load_lab.clean(connection, schema=schema)
            cursor.execute("select count(*) from information_schema.tables where table_schema = %s", (schema,))
            assert cursor.fetchone()[0] == 0
        finally:
            connection.close()


@needs_postgres
def test_a_copy_with_one_bad_record_loads_nothing_at_all():
    pytest.importorskip("psycopg2")
    import psycopg2
    from psycopg2 import errors

    from db import bulk_load_lab
    from db.psycopg2_lab import fill

    address = pgh.local_address()
    with pgh.schema_to_drop("bulkbad") as schema:
        connection = psycopg2.connect(address)
        try:
            bulk_load_lab.prepare(connection, schema)
            cursor = connection.cursor()
            records = bulk_load_lab.make_records(500) + bulk_load_lab.make_records(1, start=250)  # id 250 comes twice: the last record breaks the primary key
            with pytest.raises(errors.UniqueViolation):
                cursor.copy_expert(fill(bulk_load_lab.COPY_IN, schema), bulk_load_lab.csv_text(records))
            connection.rollback()
            cursor.execute(fill(bulk_load_lab.COUNT_PAGES, schema))
            assert cursor.fetchone()[0] == 0, "the 499 good records were not kept: a COPY is one statement, and a statement is all or nothing"
            connection.rollback()
        finally:
            connection.close()
'''},
    {"path": 'tests/test_async_lab.py',
     "text": r'''"""Tests for turn 12: the async side of the database layer (db\\async_engine.py and python -m db.async_lab).

    python -m pytest -q tests\\test_async_lab.py

The first group needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
Both need asyncpg and greenlet (pip install asyncpg greenlet) and are skipped, not failed, where they are not installed. No plugin for async tests is used: every test runs its own event loop with asyncio.run.
"""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402

SUPABASE = "postgresql://postgres.abcdefgh:topsecretword@aws-0-eu-central-1.pooler.supabase.com:6543/postgres?sslmode=require&connect_timeout=5&application_name=old"


def need_async_libraries():
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("asyncpg")
    pytest.importorskip("greenlet")


# ---------- 1. no database ----------

def test_the_address_is_made_for_asyncpg_and_the_psycopg2_words_are_taken_out():
    need_async_libraries()
    from sqlalchemy.engine import make_url

    from db import async_engine, engine as dbengine

    for text in (SUPABASE, SUPABASE.replace("postgresql://", "postgres://", 1), SUPABASE.replace("postgresql://", "postgresql+psycopg2://", 1)):
        parsed = async_engine.async_url(text)
        assert parsed.drivername == "postgresql+asyncpg" and parsed.host.endswith("supabase.com") and parsed.port == 6543 and parsed.password == "topsecretword"
        assert dict(parsed.query) == {}, "sslmode, connect_timeout and application_name are not words of asyncpg: they are given another way"
        assert "topsecretword" not in str(parsed) and "topsecretword" not in repr(parsed), "the password is hidden whenever the address is printed"
    assert make_url("postgresql+asyncpg://u@h/d").drivername == async_engine.DRIVER
    with pytest.raises(dbengine.DatabaseError, match="Postgres only"):
        async_engine.async_url("sqlite:///x.db")


def test_what_asyncpg_gets_besides_the_address_depends_on_where_the_database_is():
    need_async_libraries()
    from db import async_engine, engine as dbengine

    remote = async_engine.connect_arguments(SUPABASE)
    assert remote["ssl"] == "require" and remote["statement_cache_size"] == 0 and remote["prepared_statement_cache_size"] == 0, "a pooler in transaction mode cannot keep prepared statements"
    assert remote["timeout"] == dbengine.CONNECT_SECONDS and remote["server_settings"] == {"application_name": async_engine.APPLICATION_NAME}
    local = async_engine.connect_arguments("postgresql://postgres@localhost:5432/postgres")
    assert local["ssl"] == "disable" and "statement_cache_size" not in local
    assert async_engine.connect_arguments("postgresql://u:p@db.example.com/postgres?sslmode=verify-full")["ssl"] == "verify-full", "an address that asks for sslmode itself is obeyed"


def test_an_async_engine_needs_an_address_is_read_only_by_default_and_connects_to_nothing_when_made(monkeypatch):
    need_async_libraries()
    from sqlalchemy.ext.asyncio import AsyncEngine

    from db import async_engine, engine as dbengine

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    with pytest.raises(dbengine.DatabaseError, match="DATABASE_URL is not set"):
        async_engine.make_async_engine()
    reading = async_engine.make_async_engine(SUPABASE)  # made, not used: no connection is opened
    writing = async_engine.make_async_engine(SUPABASE, read_only=False, pool_size=7)
    assert isinstance(reading, AsyncEngine) and reading.get_execution_options().get("postgresql_readonly") is True
    assert "postgresql_readonly" not in writing.get_execution_options() and writing.pool.size() == 7
    assert reading.url.drivername == "postgresql+asyncpg" and "topsecretword" not in str(reading.url)


def test_an_async_error_is_one_plain_phrase_and_never_the_host_or_the_user():
    need_async_libraries()
    from db import async_engine

    assert async_engine.describe_error(ConnectionRefusedError("Multiple exceptions: [Errno 111] Connect call failed ('10.1.2.3', 5432)")) == "the database could not be reached"
    assert async_engine.describe_error(OSError("connect call failed ('10.1.2.3', 5432) for user topsecret")) == "the database could not be reached"
    assert async_engine.describe_error(TimeoutError()) == "the database did not answer in time"
    assert "ValueError" in async_engine.describe_error(ValueError("host db.private.example user secret"))
    assert "secret" not in async_engine.describe_error(ValueError("host db.private.example user secret"))


def test_check_says_what_is_wrong_and_never_raises_and_never_shows_the_address(monkeypatch):
    need_async_libraries()
    from db import async_engine

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    ok, message = asyncio.run(async_engine.check())
    assert ok is False and "DATABASE_URL is not set" in message
    ok, message = asyncio.run(async_engine.check("postgresql://secret_user:secret_word@localhost:1/secret_db"))  # nothing listens on port 1
    assert ok is False and message == "the database could not be reached"
    for hidden in ("secret_user", "secret_word", "secret_db", "localhost"):
        assert hidden not in message


def test_the_async_lab_refuses_every_schema_except_lab_and_the_test_schemas_before_it_uses_the_engine():
    need_async_libraries()
    from db import async_lab

    for wrong in ("public", "practice", "pg_catalog", "lab; drop schema lab", "", None, "Lab"):
        with pytest.raises(ValueError):
            asyncio.run(async_lab.run(None, schema=wrong, say=lambda line: None))
        with pytest.raises(ValueError):
            asyncio.run(async_lab.clean(None, schema=wrong))
    assert len(async_lab.STEPS) == 8


def test_without_the_libraries_both_commands_say_how_to_install_them(monkeypatch, capsys):
    pytest.importorskip("sqlalchemy")
    from db import async_engine, async_lab

    monkeypatch.setitem(sys.modules, "asyncpg", None)  # an import of asyncpg now fails, as on a computer that does not have it
    assert async_lab.main([]) == 1 and "pip install asyncpg greenlet" in capsys.readouterr().out
    assert async_engine.main([]) == 1 and "pip install asyncpg greenlet" in capsys.readouterr().out


def test_without_an_address_both_commands_say_so_and_stop(monkeypatch, capsys):
    need_async_libraries()
    from db import async_engine, async_lab

    monkeypatch.setattr(config, "DATABASE_URL", "", raising=False)
    assert async_lab.main([]) == 2 and "DATABASE_URL is not set" in capsys.readouterr().out
    assert async_engine.main([]) == 2 and "DATABASE_URL is not set" in capsys.readouterr().out


# ---------- 2. a real Postgres on this computer ----------

@needs_postgres
def test_the_eight_steps_show_the_point_of_async_and_its_traps_and_leave_the_schema_clean():
    need_async_libraries()
    from sqlalchemy import text

    from db import async_engine, async_lab

    async def scenario(schema):
        engine = async_engine.make_async_engine(pgh.URL, read_only=False, pool_size=10)  # made inside the loop that uses it: an async engine belongs to one event loop
        try:
            messages = []
            found = await async_lab.run(engine, schema=schema, say=messages.append)
            async with engine.connect() as connection:
                names = [item[0] for item in await connection.execute(text("select table_name from information_schema.tables where table_schema = :schema order by 1"), {"schema": schema})]
            await async_lab.clean(engine, schema=schema)
            async with engine.connect() as connection:
                left = (await connection.execute(text("select count(*) from information_schema.tables where table_schema = :schema"), {"schema": schema})).scalar()
            return messages, found, names, left
        finally:
            await engine.dispose()

    with pgh.schema_to_drop("as") as schema:
        messages, found, names, left = asyncio.run(scenario(schema))
    assert len(messages) == 8 and [item[:2] for item in messages] == [f"{number}." for number in range(1, 9)]
    assert found["step_1_connect"]["driver"] == "asyncpg" and found["step_1_connect"]["version"][:1].isdigit()
    assert found["step_2_make_the_table"]["columns"] == ["id", "point_id", "note", "kind", "created_at"]
    assert found["step_3_async_session"] == {"ids": [1, 2, 3], "back": 3}
    timing = found["step_4_together"]
    assert timing["queries"] == 20 and timing["together"] < timing["sequential"] / 2, "twenty waits of 0.05 seconds: a second one after the other, a fraction of it with gather"
    assert found["step_5_the_trap"] == {"error": "MissingGreenlet", "fixed": "read me after the commit"}
    assert found["step_6_streaming"] == {"total": 20000, "chunks": 20}
    cut = found["step_7_timeouts"]
    assert cut["client"] == "TimeoutError" and 0.2 < cut["client_seconds"] < 1.5, "the program gave up after 0.3 seconds"
    assert cut["server"] == "QueryCanceledError" and 0.2 < cut["server_seconds"] < 1.5, "the database gave up after 0.3 seconds"
    assert cut["alive"] == 3, "the pool still worked after both"
    last = found["step_8_run_sync_and_dispose"]
    assert last["columns"] == found["step_2_make_the_table"]["columns"] and last["idle_before"] >= 1 and last["idle_after"] == 0
    assert names == ["as_notes"] and left == 0


@needs_postgres
def test_the_default_async_engine_cannot_write_and_check_reports_the_server_without_the_address():
    need_async_libraries()
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    from db import async_engine

    async def scenario():
        engine = async_engine.make_async_engine(pgh.URL)  # read_only is the default
        try:
            async with engine.connect() as connection:
                assert (await connection.execute(text("select 1"))).scalar() == 1
                with pytest.raises(DBAPIError):
                    await connection.execute(text("create temp table pytest_cannot_write_here (a integer)"))
            return await async_engine.check(pgh.URL)
        finally:
            await engine.dispose()

    ok, message = asyncio.run(scenario())
    assert ok is True and message.startswith("connected (postgresql with asyncpg") and "localhost" not in message
'''},
    {"path": 'tests/test_sql_gaps.py',
     "text": '"""Tests for turn 12: the SQL top-up (db\\\\gaps_lab.sql): cross-sell, month on month growth and weighted text search.\n\n    python -m pytest -q tests\\\\test_sql_gaps.py\n\nThe first group reads the file and needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.\nEvery answer of the exercises is worked out again here in Python from the made-up orders, and compared with what Postgres says. The tests run inside a transaction\nthat is rolled back at the end, so nothing is left in the database.\n"""\nimport itertools\nimport re\nimport sys\nfrom collections import Counter, defaultdict\nfrom datetime import date\nfrom decimal import Decimal\nfrom pathlib import Path\n\nimport pytest\n\nsys.path.insert(0, str(Path(__file__).resolve().parent))\n\nimport pg_helper as pgh  # noqa: E402\nfrom pg_helper import needs_postgres  # noqa: E402\n\nLAB = pgh.ROOT / "db"\nNAME = "gaps_lab.sql"\nREAL_TABLES = ("requests", "eval_runs", "filing_chunks")\nWRITES = (\n    r"insert\\s+into\\s+(\\S+)", r"delete\\s+from\\s+(\\S+)", r"(?<![\\w.])update\\s+(?!set\\b)(\\S+)", r"truncate(?:\\s+table)?\\s+(\\S+)",\n    r"drop\\s+(?:table|view|materialized\\s+view|function|index|schema|type)(?:\\s+if\\s+exists)?\\s+(\\S+)",\n    r"alter\\s+table(?:\\s+if\\s+exists)?(?:\\s+only)?\\s+(\\S+)",\n    r"create\\s+(?:or\\s+replace\\s+)?(?:unlogged\\s+)?(?:table|view|materialized\\s+view|function)(?:\\s+if\\s+not\\s+exists)?\\s+(\\S+)",\n    r"create\\s+(?:unique\\s+)?index(?:\\s+concurrently)?(?:\\s+if\\s+not\\s+exists)?\\s+\\S+\\s+on\\s+(?:only\\s+)?(\\S+)",\n    r"refresh\\s+materialized\\s+view(?:\\s+concurrently)?\\s+(\\S+)", r"create\\s+schema(?:\\s+if\\s+not\\s+exists)?\\s+(\\S+)",\n)\n\nORDERS = [  # order_id, client, ordered_on, product, amount: the made-up shop of the file, written out again on purpose\n    (1, "client_a", date(2026, 1, 5), "website", 1200), (1, "client_a", date(2026, 1, 5), "chatbot", 800),\n    (2, "client_b", date(2026, 1, 12), "chatbot", 800),\n    (3, "client_c", date(2026, 1, 20), "website", 1200), (3, "client_c", date(2026, 1, 20), "chatbot", 800), (3, "client_c", date(2026, 1, 20), "care_plan", 150),\n    (4, "client_a", date(2026, 2, 3), "whatsapp", 600),\n    (5, "client_d", date(2026, 2, 10), "website", 1200), (5, "client_d", date(2026, 2, 10), "whatsapp", 600),\n    (6, "client_e", date(2026, 2, 24), "chatbot", 800), (6, "client_e", date(2026, 2, 24), "whatsapp", 600), (6, "client_e", date(2026, 2, 24), "email_agent", 500),\n    (7, "client_b", date(2026, 4, 2), "whatsapp", 600), (7, "client_b", date(2026, 4, 2), "email_agent", 500),\n    (8, "client_f", date(2026, 4, 15), "website", 1200), (8, "client_f", date(2026, 4, 15), "chatbot", 800), (8, "client_f", date(2026, 4, 15), "whatsapp", 600),\n    (9, "client_c", date(2026, 4, 28), "care_plan", 150),\n    (10, "client_g", date(2026, 5, 6), "chatbot", 800), (10, "client_g", date(2026, 5, 6), "whatsapp", 600), (10, "client_g", date(2026, 5, 6), "email_agent", 500), (10, "client_g", date(2026, 5, 6), "care_plan", 150),\n    (11, "client_d", date(2026, 5, 19), "email_agent", 500),\n    (12, "client_h", date(2026, 5, 27), "website", 1200), (12, "client_h", date(2026, 5, 27), "chatbot", 800),\n]\n\n\ndef text_of():\n    return (LAB / NAME).read_text(encoding="utf-8")\n\n\ndef code_of():\n    return "\\n".join(line.split("--", 1)[0] for line in text_of().splitlines())\n\n\ndef write_targets():\n    found = []\n    code = code_of().lower()\n    for pattern in WRITES:\n        for match in re.finditer(pattern, code):\n            found.append(re.split(r"[\\s;(,]", match.group(1))[0])\n    return found\n\n\ndef exercises():\n    """{number: the SQL of the exercise}, read from the file: the comment lines are dropped, and the statement ends at its semicolon."""\n    part_two = text_of().split("-- ===== Part 2")[1]\n    pieces = re.split(r"\\n-- (\\d+)\\. ", "\\n" + part_two)\n    found = {}\n    for number, chunk in zip(pieces[1::2], pieces[2::2]):\n        code = "\\n".join(line.split("--", 1)[0] for line in chunk.splitlines()[1:])\n        found[int(number)] = code.split(";")[0].strip()\n    return found\n\n\n# ---------- 1. no database: the file ----------\n\ndef test_the_head_of_the_file_says_what_it_is_that_it_is_safe_to_run_twice_and_what_it_needs_first():\n    head = text_of().split("\\n\\n", 1)[0]\n    assert head.startswith("-- Turn 12, SQL top-up:") and "Safe to run twice" in head and "filings_lab.sql" in head and "Needs" in head\n\n\ndef test_the_file_is_plain_ascii_with_no_percent_sign_and_no_triple_quote_and_no_short_word_for_a_line_of_a_table():\n    text = text_of()\n    assert chr(37) not in text, "the database driver reads a percent sign as a marker"\n    assert all(ord(character) < 128 for character in text) and "\'\'\'" not in text\n    assert not re.search(r"\\brows?\\b", text, re.IGNORECASE)\n\n\ndef test_every_statement_that_writes_or_drops_something_names_the_schema_lab_and_the_real_tables_are_never_changed():\n    targets = write_targets()\n    assert len(targets) >= 6\n    for target in targets:\n        assert target == "lab" or target.startswith("lab."), target\n        assert not target.startswith(REAL_TABLES), target\n    code = code_of().lower()\n    assert not re.search(r"\\b(grant|revoke|vacuum|copy|alter\\s+system|(create|alter|drop)\\s+role)\\b", code)\n\n\ndef test_the_file_holds_the_lessons_it_promises_in_fourteen_exercises():\n    text = text_of().lower()\n    for word in ("a.product < b.product", "lift", "not exists", "date_trunc", "lag(revenue) over", "nullif", "generate_series", "coalesce", "cross join", "partition by",\n                 "sum(revenue) over", "setweight", "ts_rank_cd", "using gin", "jsonb_array_elements", "on delete cascade", "websearch_to_tsquery", "window w as"):\n        assert word in text, word\n    assert sorted(exercises()) == list(range(1, 15))\n    assert all(sql.lower().startswith(("select", "with", "explain")) for sql in exercises().values()), "an exercise only reads"\n\n\n# ---------- 2. a real Postgres on this computer ----------\n\n@pytest.fixture\ndef pg():\n    with pgh.filings_transaction(with_log=True) as connection:\n        connection.exec_driver_sql((LAB / "filings_lab.sql").read_text(encoding="utf-8"))\n        connection.exec_driver_sql(text_of())\n        yield connection\n\n\ndef run(connection, number):\n    from sqlalchemy import text\n\n    return [tuple(item) for item in connection.execute(text(exercises()[number])).all()]\n\n\n@needs_postgres\ndef test_the_file_needs_the_first_lab_and_says_so_in_one_plain_sentence():\n    with pgh.filings_transaction() as connection:\n        with pytest.raises(Exception, match="Run db/filings_lab.sql first"):\n            connection.exec_driver_sql(text_of())\n\n\n@needs_postgres\ndef test_it_is_safe_to_run_twice_and_the_two_tables_are_what_the_file_says(pg):\n    pg.exec_driver_sql(text_of())  # the second time\n    made = pgh.fetch(pg, "select order_id, client, ordered_on, product, amount from lab.gap_orders order by order_id, product")\n    assert [(item["order_id"], item["client"], item["ordered_on"], item["product"], item["amount"]) for item in made] == sorted(ORDERS, key=lambda item: (item[0], item[3]))\n    assert pgh.fetch(pg, "select count(*) as n from lab.gap_search")[0]["n"] == 9, "one search form for each piece"\n    index = pgh.fetch(pg, "select indexdef from pg_indexes where schemaname = \'lab\' and indexname = \'lab_gap_search_fts_idx\'")\n    assert len(index) == 1 and "gin" in index[0]["indexdef"].lower()\n    pg.exec_driver_sql("delete from lab.pieces where point_id = \'p1\'")\n    assert pgh.fetch(pg, "select count(*) as n from lab.gap_search")[0]["n"] == 8, "on delete cascade: a piece takes its search form with it"\n    assert pgh.fetch(pg, "select count(*) as n from information_schema.tables where table_schema = \'lab\' and left(table_name, 4) = \'gap_\'")[0]["n"] == 2\n\n\n@needs_postgres\ndef test_gap_1_the_pairs_the_confidence_and_the_lift_are_what_python_counts_from_the_same_orders(pg):\n    baskets = defaultdict(set)\n    for order_id, _, _, product, _ in ORDERS:\n        baskets[order_id].add(product)\n    total = len(baskets)\n    singles = Counter(product for basket in baskets.values() for product in basket)\n    pairs = Counter(pair for basket in baskets.values() for pair in itertools.combinations(sorted(basket), 2))\n\n    first = run(pg, 1)\n    assert sorted((a, b, n) for a, b, n in first) == sorted((a, b, n) for (a, b), n in pairs.items()) and len(first) == 9 and sum(item[2] for item in first) == 19\n    assert [item[2] for item in first] == sorted((item[2] for item in first), reverse=True) and set(first[0]) == {"chatbot", "website", 4}, "website and chatbot are bought together most often"\n\n    second = run(pg, 2)\n    for a, b, together, a_to_b, b_to_a, lift in second:\n        assert together == pairs[(a, b)]\n        assert a_to_b == round(Decimal(together) / singles[a], 3) and b_to_a == round(Decimal(together) / singles[b], 3)\n        assert lift == round(Decimal(together) * total / (singles[a] * singles[b]), 3)\n    assert [item[5] for item in second] == sorted((item[5] for item in second), reverse=True)\n    assert (second[0][0], second[0][1], second[0][5]) == ("email_agent", "whatsapp", Decimal("1.500")), "the highest lift is not the most frequent pair"\n    assert second[1][:2] == ("chatbot", "website") and second[1][5] == Decimal("1.371")\n\n    also = run(pg, 3)\n    assert also == [("chatbot", 4, Decimal("0.800")), ("whatsapp", 2, Decimal("0.400")), ("care_plan", 1, Decimal("0.200"))], "of the 5 website orders: 4 also hold the chatbot"\n\n    assert run(pg, 4) == [("client_d",)], "client_d has a website and never bought the chatbot"\n    never = {client for _, client, _, product, _ in ORDERS if product == "website"} - {client for _, client, _, product, _ in ORDERS if product == "chatbot"}\n    assert never == {"client_d"}\n\n\n@needs_postgres\ndef test_gap_1_on_the_real_log_each_filing_counts_once_for_each_answer(pg):\n    from sqlalchemy import text\n\n    def cite(*docs):\n        import json\n\n        return json.dumps([{"doc": doc, "page": page} for page, doc in enumerate(docs, start=1)])\n\n    answers = [\n        cite("3M_2018_10K", "3M_2019_10K"),\n        cite("3M_2018_10K", "3M_2019_10K", "Apple_2020_10K"),\n        cite("Apple_2020_10K"),\n        cite("3M_2018_10K", "3M_2018_10K", "Apple_2020_10K"),  # the same filing twice: it counts once\n        "[]",\n    ]\n    for citations in answers:\n        pg.execute(text("insert into requests (role, mode, found, citations) values (\'guest\', \'plain\', true, cast(:citations as jsonb))"), {"citations": citations})\n    pg.exec_driver_sql("insert into requests (role, mode, found, citations) values (\'guest\', \'plain\', false, \'{}\'::jsonb)")  # a citations value that is not a list\n    assert run(pg, 5) == [("3M_2018_10K", "3M_2019_10K", 2), ("3M_2018_10K", "Apple_2020_10K", 2), ("3M_2019_10K", "Apple_2020_10K", 1)]\n\n\n@needs_postgres\ndef test_gap_2_the_growth_is_right_and_the_empty_month_is_the_trap(pg):\n    revenue = defaultdict(Decimal)\n    orders = defaultdict(set)\n    for order_id, _, ordered_on, _, amount in ORDERS:\n        revenue[ordered_on.replace(day=1)] += amount\n        orders[ordered_on.replace(day=1)].add(order_id)\n    months = sorted(revenue)\n    assert months == [date(2026, 1, 1), date(2026, 2, 1), date(2026, 4, 1), date(2026, 5, 1)], "March has no order"\n\n    assert run(pg, 6) == [(month, revenue[month], len(orders[month])) for month in months]\n\n    trap = run(pg, 7)\n    expected = []\n    for index, month in enumerate(months):\n        before = revenue[months[index - 1]] if index else None\n        expected.append((month, revenue[month], before, round((revenue[month] - before) / before, 3) if before else None))\n    assert trap == expected\n    assert trap[2] == (date(2026, 4, 1), Decimal("3850.00"), Decimal("4300.00"), Decimal("-0.105")), "April was compared with February: the month before April is March"\n\n    filled = run(pg, 8)\n    assert [item[0] for item in filled] == [date(2026, month, 1) for month in range(1, 6)], "every month is there now"\n    assert [item[1] for item in filled] == [Decimal("4950.00"), Decimal("4300.00"), Decimal("0"), Decimal("3850.00"), Decimal("4550.00")]\n    assert [item[3] for item in filled] == [None, Decimal("-0.131"), Decimal("-1.000"), None, Decimal("0.182")], "March is down by the whole revenue, April has nothing to be compared with"\n    assert [item[4] for item in filled] == [Decimal("4950.00"), Decimal("9250.00"), Decimal("9250.00"), Decimal("13100.00"), Decimal("17650.00")], "the running total"\n\n\n@needs_postgres\ndef test_gap_2_each_service_is_compared_with_its_own_month_before(pg):\n    by_product = defaultdict(lambda: defaultdict(Decimal))\n    for _, _, ordered_on, product, amount in ORDERS:\n        by_product[product][ordered_on.month] += amount\n    result = run(pg, 9)\n    assert [item[0] for item in result] == ["care_plan", "chatbot", "email_agent", "website", "whatsapp"] and {item[1] for item in result} == {date(2026, 5, 1)}\n    for product, month, revenue, before, growth in result:\n        assert revenue == by_product[product][5] and before == by_product[product][4], product\n        assert growth == (round((revenue - before) / before, 2) if before else None), product\n    assert {item[0]: item[4] for item in result} == {"care_plan": Decimal("0.00"), "chatbot": Decimal("1.00"), "email_agent": Decimal("1.00"), "website": Decimal("0.00"), "whatsapp": Decimal("-0.50")}\n\n\n@needs_postgres\ndef test_gap_3_the_title_is_part_of_the_search_form_and_the_weights_decide_the_order(pg):\n    assert run(pg, 10) == [("\'10k\':3A \'2020\':2A \'appl\':1A \'increas\':7 \'net\':5 \'sale\':6 \'servic\':4",)]\n    assert run(pg, 11) == [(0, 2)], "no piece of Apple says Apple in its text, and the two pieces of the Apple filing are found through the title"\n\n    notes = run(pg, 12)\n    assert [item[0] for item in notes] == [1, 2] and notes[0][2] > notes[1][2], "with the usual weights the note that has the words in its title comes first"\n    assert notes[1][3] > notes[0][3], "with flat weights the note that says them more often wins: the weights made the difference"\n\n    best = run(pg, 13)\n    assert {(doc, page) for doc, page, _ in best} == {("Apple_2020_10K", 22), ("Apple_2020_10K", 23)}\n    assert [item[2] for item in best] == sorted((item[2] for item in best), reverse=True) and all(item[2] > 0 for item in best)\n\n    plan = "\\n".join(item[0] for item in run(pg, 14))\n    assert "gap_search" in plan and "Aggregate" in plan\n\n\n@needs_postgres\ndef test_the_exercises_change_nothing(pg):\n    before = pgh.fetch(pg, "select (select count(*) from lab.gap_orders) as orders, (select count(*) from lab.gap_search) as searches, (select count(*) from lab.pieces) as pieces")\n    for number in range(1, 15):\n        run(pg, number)\n    assert pgh.fetch(pg, "select (select count(*) from lab.gap_orders) as orders, (select count(*) from lab.gap_search) as searches, (select count(*) from lab.pieces) as pieces") == before\n'},
    {"path": 'tests/test_ragas_more.py',
     "text": r'''"""Tests for turn 12, the RAGAS part: three more marks (answer relevancy, context precision, context recall) next to the four of turn 6, and the flags --no-extra and --fill.

A fake Groq model and a fake embedding model stand under the real RAGAS code, so every number can be checked by hand. No key, no network, nothing is downloaded.
The tests that run the real RAGAS code are skipped when RAGAS is not installed (it is in requirements-evals.txt, not in requirements.txt). Run from the project folder:
    python -m pytest -q tests\\test_ragas_more.py
"""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

import config  # noqa: E402
from evals import frameworks as fw  # noqa: E402
from evals import groq_chat as gc  # noqa: E402
from evals import judge as judges  # noqa: E402
from test_frameworks import FakeGroq, answer, make_cases, make_chat, perfect_groq, reply, run_item, write_run  # noqa: E402

needs_ragas = pytest.mark.skipif(importlib.util.find_spec("ragas") is None, reason="RAGAS is not installed (requirements-evals.txt)")

QUESTION = "What was capex?"
GENERATED = "How much did 3M spend on capital expenditures?"
ANSWER = "Capex was 1,577 million dollars."
REFERENCE = "$1,577 million"
CONTEXTS = [  # the word USEFUL is what the fake judge looks for: pieces 1 and 3 of 5 are useful
    "[3M page 60] USEFUL Capex was 1,577 million dollars.",
    "[3M page 12] A note about leases.",
    "[3M page 61] USEFUL The cash flow table.",
    "[3M page 7] The list of directors.",
    "[3M page 3] The table of contents.",
]
VECTORS = {QUESTION: [1.0, 0.0], GENERATED: [1.0, 1.0]}  # 45 degrees apart: the cosine is 0.7071
OLD = {"deepeval_faithfulness": 1.0, "ragas_faithfulness": 1.0, "deepeval_correct": 0.8, "ragas_factual": 0.9}
EXTRA = {"ragas_relevancy": 0.7, "ragas_precision": 0.8, "ragas_recall": 0.6}


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")


def fake_embed(texts):
    """Stands in for the embedding model of the search: the question and the question made from the answer."""
    return [VECTORS[text] for text in texts]


class ExtraGroq:
    """A Groq that answers the three new RAGAS prompts as a careful judge would, and every other prompt as a perfect Groq does (an example of its schema)."""

    def __init__(self, noncommittal=0, attributed=(1, 1, 0)):
        self.noncommittal, self.attributed, self.titles = noncommittal, attributed, []

    def __call__(self, url, headers, body, service):
        user = body["messages"][1]["content"]
        title = json.loads(user.split("JSON schema:\n", 1)[1].split("\n")[0]).get("title") if "JSON schema:\n" in user else None
        self.titles.append(title)
        if title == "AnswerRelevanceOutput":
            return reply(json.dumps({"question": GENERATED, "noncommittal": self.noncommittal}))
        if title == "ContextPrecisionOutput":
            return reply(json.dumps({"reason": "checked", "verdict": 1 if "USEFUL" in user else 0}))
        if title == "ContextRecallOutput":
            return reply(json.dumps({"classifications": [{"statement": f"statement {number}", "reason": "checked", "attributed": flag} for number, flag in enumerate(self.attributed)]}))
        return perfect_groq(url, headers, body, service)


# ---------- the real RAGAS code, a fake Groq and a fake embedder under it ----------

@needs_ragas
def test_the_three_more_marks_are_the_numbers_a_hand_calculation_gives():
    post = ExtraGroq()
    chat = make_chat(post)
    scores, reasons = fw.ragas_extra_marks(chat, QUESTION, ANSWER, REFERENCE, CONTEXTS, embed_fn=fake_embed)
    assert reasons == {} and sorted(scores) == sorted(fw.EXTRA_NAMES)
    assert scores["ragas_relevancy"] == pytest.approx(0.70710678, abs=1e-6)  # the cosine of 45 degrees, the same for each of the three questions
    assert scores["ragas_precision"] == pytest.approx((1 / 1 + 2 / 3) / 2)  # useful pieces at places 1 and 3: the precision at each of them, averaged
    assert scores["ragas_recall"] == pytest.approx(2 / 3)  # 2 of the 3 statements of the reference are found in the pieces
    assert post.titles.count("AnswerRelevanceOutput") == 1 and post.titles.count("ContextPrecisionOutput") == 5 and post.titles.count("ContextRecallOutput") == 1
    assert chat.calls == fw.EXTRA_CALLS and chat.cached == 2  # the size the plan quotes: relevancy asks the same thing three times, two answers come from the cache


@needs_ragas
def test_an_answer_that_dodges_the_question_scores_zero_for_relevancy_and_nothing_else_changes():
    chat = make_chat(ExtraGroq(noncommittal=1))
    scores, reasons = fw.ragas_extra_marks(chat, QUESTION, "I cannot say.", REFERENCE, CONTEXTS, embed_fn=fake_embed)
    assert reasons == {} and scores["ragas_relevancy"] == 0.0
    assert scores["ragas_precision"] == pytest.approx((1 / 1 + 2 / 3) / 2) and scores["ragas_recall"] == pytest.approx(2 / 3)


@needs_ragas
def test_when_the_embedding_model_is_not_on_this_computer_only_the_relevancy_mark_fails_and_nothing_is_downloaded(monkeypatch):
    from ingest import embed

    monkeypatch.setattr(embed, "model_on_disk", lambda name=None: False)
    monkeypatch.setattr(embed, "embed_texts", lambda texts, model=None: pytest.fail("the model must not be used"))
    scores, reasons = fw.ragas_extra_marks(make_chat(ExtraGroq()), QUESTION, ANSWER, REFERENCE, CONTEXTS)
    assert sorted(scores) == ["ragas_precision", "ragas_recall"]
    assert reasons["ragas_relevancy"].startswith("FrameworkError") and "not on this computer" in reasons["ragas_relevancy"] and config.EMBED_MODEL in reasons["ragas_relevancy"]


@needs_ragas
def test_the_embedding_class_gives_plain_numbers_and_embeds_a_list_in_one_call():
    seen = []

    def spy(texts):
        seen.append(list(texts))
        return [[1, 0] for _ in texts]

    model = fw.ragas_embeddings(spy)
    one = model.embed_text("a")
    assert one == [1.0, 0.0] and all(isinstance(value, float) for value in one)
    assert model.embed_texts(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]] and seen[-1] == ["a", "b"]
    assert asyncio.run(model.aembed_texts(["c", "d", "e"])) == [[1.0, 0.0]] * 3 and seen[-1] == ["c", "d", "e"]
    assert asyncio.run(model.aembed_text("f")) == [1.0, 0.0] and seen[-1] == ["f"]


@needs_ragas
def test_a_mark_that_cannot_be_made_does_not_lose_the_others():
    scores, reasons = fw.ragas_extra_marks(make_chat(ExtraGroq()), QUESTION, ANSWER, REFERENCE, [], embed_fn=fake_embed)  # no piece was found
    assert sorted(scores) == ["ragas_relevancy"]
    assert reasons["ragas_precision"].startswith("ValueError") and reasons["ragas_recall"].startswith("ValueError")
    only = make_chat(ExtraGroq())
    scores, reasons = fw.ragas_extra_marks(only, QUESTION, ANSWER, REFERENCE, CONTEXTS, wanted=("ragas_recall",), embed_fn=fake_embed)
    assert list(scores) == ["ragas_recall"] and reasons == {} and only.calls == 1


@needs_ragas
def test_a_groq_limit_during_the_three_marks_stops_the_run_and_is_not_hidden_as_a_failed_mark():
    busy = judges.JudgeError("Groq answered 429: too many calls.")
    with pytest.raises(gc.GroqLimit):
        fw.ragas_extra_marks(make_chat(FakeGroq(busy)), QUESTION, ANSWER, REFERENCE, CONTEXTS, embed_fn=fake_embed)


@needs_ragas
def test_the_old_call_gives_the_old_marks_alone_and_extra_adds_the_three():
    chat = make_chat(ExtraGroq())
    args = (chat, QUESTION, ANSWER, REFERENCE, CONTEXTS)
    old, why = fw.mark_with_libraries(*args, libraries=("ragas",))
    assert sorted(old) == ["ragas_factual", "ragas_faithfulness"] and why == {}
    new, why = fw.mark_with_libraries(*args, libraries=("ragas",), extra=True, embed_fn=fake_embed)
    assert sorted(new) == sorted(["ragas_factual", "ragas_faithfulness", *fw.EXTRA_NAMES]) and why == {}
    assert new["ragas_factual"] == old["ragas_factual"] and new["ragas_faithfulness"] == old["ragas_faithfulness"]  # the first two come from the cache


# ---------- the flags and the table, without the library ----------

def saved_file(by_number):
    path = Path(config.RESULTS_DIR) / "frameworks" / "base_test.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = {f"financebench_id_{number:05d}": marks for number, marks in by_number.items()}
    path.write_text(json.dumps({"run": "base_test.json", "model": "m", "scores": scores, "errors": {}}), encoding="utf-8")
    return path


def saved_scores():
    return json.loads((Path(config.RESULTS_DIR) / "frameworks" / "base_test.json").read_text(encoding="utf-8"))["scores"]


def quiet_chat():
    return gc.GroqChat("m", post_fn=FakeGroq("x"), sleep=lambda seconds: None, pause=0, cache=judges.JsonlCache(Path(config.DATA_DIR) / "c.jsonl"))


@pytest.fixture
def six_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(fw, "load_cases", lambda: make_cases())
    return write_run(tmp_path, [run_item(number, answer()) for number in range(1, 7)])


def test_the_plan_names_the_three_more_marks_the_size_and_the_questions_that_lack_them(six_questions, monkeypatch, capsys):
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": True, "ragas": True})
    saved_file({1: OLD, 2: {**OLD, **EXTRA}})
    assert fw.main([str(six_questions)], chat=pytest.fail) == 0
    out = capsys.readouterr().out
    assert "Three more RAGAS marks are on" in out and config.EMBED_MODEL in out and "Leave them out with --no-extra" in out
    assert "About 18 calls and 16 thousand tokens a question" in out and "Questions marked earlier that lack them: 1." in out and "--fill" in out and "%" not in out
    assert "This run would mark 4 more: 00003, 00004, 00005, 00006" in out
    assert fw.main([str(six_questions), "--fill"], chat=pytest.fail) == 0
    assert "This run would mark 5 more: 00001, 00003, 00004, 00005, 00006" in capsys.readouterr().out
    assert fw.main([str(six_questions), "--no-extra"], chat=pytest.fail) == 0
    plain = capsys.readouterr().out
    assert "Three more RAGAS marks" not in plain and "About 11 calls and 10 thousand tokens a question" in plain
    assert fw.main([str(six_questions), "--only", "deepeval"], chat=pytest.fail) == 0
    assert "Three more RAGAS marks" not in capsys.readouterr().out  # they are RAGAS marks


def test_fill_gives_the_questions_marked_before_turn_12_the_three_marks_and_keeps_their_first_four(six_questions, capsys):
    saved_file({1: OLD, 2: {**OLD, **EXTRA}})
    made = []

    def the_new_marks_only(chat, question, reply_text, reference, contexts):
        made.append(question)
        return dict(EXTRA), {}

    assert fw.main([str(six_questions), "--run", "--fill", "--limit", "1"], chat=quiet_chat(), mark_fn=the_new_marks_only) == 0
    out = capsys.readouterr().out
    assert made == ["question 1?"]
    assert "[1/1] 00001 RG answer relevancy 0.70 | RG context precision 0.80 | RG context recall 0.60 | judge: supported yes, correct yes" in out
    assert saved_scores()["financebench_id_00001"] == {**OLD, **EXTRA}  # the first four marks are still there
    assert "The three more RAGAS marks, the mean over the questions that have them: RAGAS answer relevancy 0.70 (2 questions)" in out and "%" not in out


def test_without_fill_a_question_marked_before_turn_12_is_left_alone(six_questions):
    saved_file({1: OLD})
    made = []

    def record(chat, question, reply_text, reference, contexts):
        made.append(question)
        return {**OLD, **EXTRA}, {}

    assert fw.main([str(six_questions), "--run", "--limit", "1"], chat=quiet_chat(), mark_fn=record) == 0
    assert made == ["question 2?"] and saved_scores()["financebench_id_00001"] == OLD


def test_the_flags_decide_whether_the_real_marking_asks_for_the_three_marks(six_questions, monkeypatch):
    monkeypatch.setattr(fw, "installed", lambda: {"deepeval": True, "ragas": True})
    asked = []

    def spy(chat, question, reply_text, reference, contexts, libraries=fw.LIBRARIES, extra=False, embed_fn=None):
        asked.append((libraries, extra))
        return {}, {}

    monkeypatch.setattr(fw, "mark_with_libraries", spy)
    for flags in ([], ["--no-extra"], ["--only", "ragas"], ["--only", "deepeval"]):
        assert fw.main([str(six_questions), "--run", "--limit", "1", *flags], chat=quiet_chat()) == 0
    assert asked == [(("deepeval", "ragas"), True), (("deepeval", "ragas"), False), (("ragas",), True), (("deepeval",), False)]


def test_the_three_more_marks_are_shown_and_averaged_but_never_set_against_the_judge():
    saved = {"scores": {"financebench_id_00001": {**OLD, **EXTRA}, "financebench_id_00002": {**OLD, "ragas_relevancy": 0.5}}, "errors": {}}
    run = {"cases": [run_item(1, answer()), run_item(2, answer())]}
    labels = [label for label, _ in fw.judge_pairs(run, saved)]
    assert len(labels) == 4 and not any(word in label for label in labels for word in ("relevancy", "precision", "recall"))
    text = fw.extra_summary(saved)
    assert "RAGAS answer relevancy 0.60 (2 questions)" in text and "RAGAS context precision 0.80 (1 question)" in text and "RAGAS context recall 0.60 (1 question)" in text and "%" not in text
    assert fw.extra_summary({"scores": {"a": OLD}, "errors": {}}) == ""
    assert fw.missing_extra(OLD) and fw.missing_extra({**OLD, "ragas_relevancy": 1.0}) and not fw.missing_extra({**OLD, **EXTRA})


def test_the_names_of_the_three_more_marks_do_not_clash_with_the_four_of_turn_6():
    old_names = {name for name, *_ in fw.METRICS}
    assert len(old_names) == 4 and set(fw.EXTRA_NAMES).isdisjoint(old_names) and all(name.startswith("ragas_") for name in fw.EXTRA_NAMES)
    assert [label for _, label in fw.EXTRA_MARKS] == ["RAGAS answer relevancy", "RAGAS context precision", "RAGAS context recall"]
    assert fw.CALLS_PER_QUESTION == 11 and fw.TOKENS_PER_QUESTION == 10000  # the size of the four old marks did not change
'''},
    {"path": 'tests/test_turn12_docs.py',
     "text": r'''"""Turn 12: the README, the docs, the requirements, the CI file and the SQL report page all say the same as the files. No database, no library from requirements-evals.txt.

    python -m pytest -q tests\\test_turn12_docs.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PYTHON_LABS = ("alembic_lab", "transactions_lab", "slow_query_lab", "bulk_load_lab", "async_lab")
NEW_TESTS = ("test_alembic_lab", "test_transactions_lab", "test_slow_query_lab", "test_bulk_load_lab", "test_async_lab", "test_sql_gaps")
LIBRARIES = ("alembic", "asyncpg", "greenlet")
SERVER_LINES = ('scan["Plan ', 'scan["Actual ', " Removed by Filter")  # the three lines of the slow query lab that read a number out of a plan by the name Postgres itself gives it: the only place the short word for a line stays


def text_of(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


def test_the_readme_names_every_lab_and_the_three_libraries():
    readme = text_of("README.md")
    assert "## Databases in depth" in readme
    for name in PYTHON_LABS:
        assert f"python -m db.{name}" in readme, name
    for name in ("gaps_lab.sql", "async_engine", "docs\\database.md", "alembic.ini", "db\\migrations", "answer relevancy", "context precision", "context recall"):
        assert name in readme, name
    assert all(name in readme for name in LIBRARIES)


def test_the_readme_keeps_to_the_house_rules():
    section = text_of("README.md").split("## Databases in depth", 1)[1].split("\n## ", 1)[0]
    assert "%" not in section and "\u2014" not in section and not re.search(r"\brows?\b", section, re.IGNORECASE)
    assert section.isascii()


def test_the_database_doc_names_every_lab_every_flag_and_every_command_it_shows():
    doc = text_of("docs", "database.md")
    for name in PYTHON_LABS:
        assert f"python -m db.{name}" in doc, name
    for command in ("alembic upgrade head", "alembic current", "alembic history", "alembic check", "alembic downgrade -1", "alembic upgrade base:head --sql", "alembic revision -m"):
        assert command in doc, command
    for name in ("--clean", "--no-extra", "--fill", "TEST_DATABASE_URL", "gaps_lab.sql", "pg_helper", "MissingGreenlet", "expire_on_commit"):
        assert name in doc, name
    assert "%" not in doc and "\u2014" not in doc and doc.isascii() and not re.search(r"\brows?\b", doc, re.IGNORECASE)


def test_the_alembic_ini_lists_the_commands_the_docs_show_and_holds_no_address():
    commands = [line.split("#", 1)[1].strip().split("   ")[0].strip() for line in text_of("alembic.ini").splitlines() if line.startswith("#     alembic ")]
    assert commands == ["alembic upgrade head", "alembic current", "alembic history", "alembic check", "alembic downgrade -1", "alembic upgrade base:head --sql"]
    assert "script_location = db/migrations" in text_of("alembic.ini") and "sqlalchemy.url" not in text_of("alembic.ini")  # the address never sits in a file


def test_the_requirements_name_the_three_libraries_and_the_ci_file_too():
    for file in ("requirements.txt", "requirements-ci.txt"):
        names = {re.split(r"[<>=!~\[; ]", line.strip(), maxsplit=1)[0].lower() for line in text_of(file).splitlines() if line.strip() and not line.startswith("#")}
        assert set(LIBRARIES) <= names, file


def test_the_ci_database_job_runs_every_new_database_test():
    job = text_of(".github", "workflows", "checks.yml")
    for name in NEW_TESTS:
        assert f"tests/{name}.py" in job, name
    for name in NEW_TESTS + ("pg_helper", "test_ragas_more", "test_turn12_docs"):
        assert (ROOT / "tests" / f"{name}.py").is_file(), name


def test_the_sql_report_page_lists_the_labs_of_turn_12():
    page = text_of("app", "sql_report_page.py")
    for name in ("gaps_lab.sql", *(f"{lab}.py" for lab in PYTHON_LABS)):
        assert name in page, name
    for name in ("gaps_lab.sql", *(f"{lab}.py" for lab in PYTHON_LABS)):
        assert (ROOT / "db" / name).is_file(), name


def test_the_chain_of_revisions_is_the_one_the_docs_describe_and_the_labs_use_plain_words():
    revisions = sorted(path.name for path in (ROOT / "db" / "migrations" / "versions").glob("0*.py"))
    assert revisions == ["0001_create_notes.py", "0002_add_kind_and_index.py", "0003_backfill_and_check.py"]
    for name in PYTHON_LABS + ("async_engine",):
        source = text_of("db", f"{name}.py")
        source = "\n".join(line for line in source.splitlines() if not any(mark in line for mark in SERVER_LINES))
        assert "\u2014" not in source and not re.search(r"\brows?\b", source, re.IGNORECASE), name
'''},
]

NEXT = ['pip install alembic asyncpg greenlet     (the only download of this turn; the same three lines are now in requirements.txt)',
 "To run the database tests too: start your Postgres, then  $env:TEST_DATABASE_URL = 'postgresql+psycopg2://postgres@localhost:55432/postgres'  and "
 'run  python -m pytest -q . Without that line the database tests are skipped.',
 'On Supabase (Project Settings, Database, Connection string, put it in .env as DATABASE_URL):  python -m db.alembic_lab   python -m '
 'db.transactions_lab   python -m db.slow_query_lab   python -m db.bulk_load_lab   python -m db.async_lab   Each one builds only tables in the '
 'schema lab and has a --clean flag.',
 'Supabase, left sidebar, SQL Editor, New query: paste the whole of db\\gaps_lab.sql and press Run once (part 1). Then highlight one exercise at a '
 'time and press Run. It needs db\\filings_lab.sql run once before it, as in turn 5.',
 'python -m evals.frameworks results\\runs\\base_test.json     prints the plan with the three more RAGAS marks and makes no call. Add --run to mark, '
 '--fill to give the earlier questions the three marks, --no-extra to leave them out. All free (a Groq model marks them).',
 'alembic upgrade base:head --sql     prints the SQL of the three revisions and needs no database.',
 'Not run by me: your Supabase, your Windows Postgres and your Groq key. I ran every lab and every test on a Postgres 16 of my own, and the RAGAS '
 'marks with a fake Groq model and a fake embedding model.',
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
