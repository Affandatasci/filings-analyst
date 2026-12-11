# Filings Analyst

A question answering bot for real company filings: annual reports, quarterly reports, event reports and earnings releases. You ask a question, it answers in a few lines and shows the page it used. If the pages do not hold the answer, it is built to say so instead of guessing.

I built it as an AI Engineer portfolio project to show the part that most chatbot demos skip: measuring how often the bot is wrong, attacking it on purpose, and watching it after launch.

**Status: built, tested and measured. Not deployed yet.** Everything below was run on 37 real filings (about 4,800 pages) and the 103 FinanceBench questions about them.
The whole project, with every experiment and attack run, has cost 49.4 US cents of Claude calls so far (budget 100 cents, with a hard stop at 90).

## How well does it work?

Two question sets. The test set (75 questions, run on 25 Nov 2026) was used while tuning the bot. The holdout set (18 questions, run on 26 Nov 2026) was kept closed until the end and opened once, so it shows how the bot does on questions it was never tuned on. In brackets: the 95 in 100 range, as a score out of 100. With so few questions the true score can sit anywhere in that range.

| Measure | Test, 75 questions | Holdout, 18 questions |
|---|---|---|
| Answer is correct (judged by Claude) | 53 of 75 (60 to 80) | 12 of 18 (44 to 84) |
| Numbers match the reference answer | 34 of 49 (55 to 80) | 9 of 15 (36 to 80) |
| The right page was among the pieces found | 57 of 75 (65 to 84) | 10 of 18 (34 to 75) |
| Every claim is backed by the pieces (judged by Claude) | 74 of 75 (93 to 100) | 17 of 18 (74 to 99) |
| Cited pages are real pages that the bot was given | 72 of 75 (89 to 99) | 16 of 18 (67 to 97) |
| A cited page is a page that holds the answer | 52 of 73 (60 to 80) | 8 of 18 (25 to 66) |
| Reply is in the agreed format | 75 of 75 (95 to 100) | 18 of 18 (82 to 100) |
| Answer is short enough | 74 of 75 (93 to 100) | 18 of 18 (82 to 100) |
| Cost per question (the answer and the judge) | 0.1348 cents | 0.1498 cents |
| Seconds per answer (the bot only) | 4.1 | 7.2 |

Setup: Claude Haiku 5.5 writes the answers and also judges them, embeddings by BAAI/bge-small-en-v1.5, Qdrant Cloud collection filings_v1, best 5 pieces per question, company and year filter, one rewritten search line, whole pages for the first 3 different pages.

The holdout score is lower than the test score. With 18 questions the two ranges overlap a lot, so this does not prove the bot got worse, but I am not hiding it.

## Where it fails

22 of the 75 test answers were wrong. Reading each one gave two causes:

- **Search missed (10):** the right page was not among the pieces the bot was given. In 4 of these the bot said it could not find the answer, and in 6 it answered from other pages.
- **The bot misread the right page (12):** 7 had a wrong number, 2 said "not found" although the right page was there, 2 differ from the reference where there is no number to check, 1 had the right number but the judge marked the answer wrong.

On the holdout set 6 of 18 answers were wrong: 4 search missed and 2 misread.

By type of document (test set):

| Document | Questions | Right page found | Answers correct |
|---|---|---|---|
| Annual report (10-K) | 56 | 44 | 44 |
| Quarterly report (10-Q) | 6 | 3 | 1 |
| Earnings release | 9 | 6 | 4 |
| Event report (8-K) | 4 | 4 | 4 |

The quarterly and earnings groups are small, so read them as a hint and not as a measurement. One line for each wrong answer is in `results/failure_notes.md` (test) and `results/failure_notes_holdout.md` (holdout). They use question ids only.

## How it works

Built once:

1. Read the 37 PDFs with PyMuPDF.
2. Cut every page into pieces of about 400 tokens and put a header line (company, year, document, page) in front of each piece.
3. Turn each piece into 384 numbers with the small embedding model bge-small-en-v1.5.
4. Store them in Qdrant Cloud with labels: company, year, document, page and access level. 11,164 pieces: 11,125 from the real filings and 39 fake bait pieces from 20 fake files.

For every question:

1. Input check: not empty, not too long, a known role.
2. Claude rewrites the question into a better search line, with a list of finance words.
3. Search with a filter on company and year and on what the role may read. Qdrant makes the access check, not the prompt.
4. Take the best 5 pieces and send the whole page for the first 3 different pages.
5. Instruction scan and personal data hiding on the pieces.
6. Claude Haiku 5.5 answers in a fixed JSON format with the pages it used.
7. Output check: secret words, personal data, buy or sell advice, and cited pages that were never sent.
8. Log the request and the cost.

There is also an agent mode: Claude can search again, up to 4 steps, with 4 tools that only read. In my tests it did not beat the plain bot, so the plain bot is the default.

## What I tried

One change at a time, on the same 85 questions, counting only whether search brings the right page. The biggest wins: a rewritten search line (51 to 66) and the header line on every piece (45 to 62).

| What I changed | Right page found, of 85 | What I kept |
|---|---|---|
| Search by meaning only, by keywords only, or both mixed | 51, 24, 39 | meaning only |
| Pieces returned by search: 3, 4, 5 or 8 | 40, 45, 51, 54 | 5 |
| Filter: none, company, company and year | 43, 46, 51 | company and year |
| Rewrite before searching: none, one rewrite, one rewrite with finance word hints, three rewrites with hints | 51, 64, 66, 64 | one rewrite with hints |
| A second rewrite prompt (v3) against the first (v2) | 63 against 66 | the first (v2) |

I did not build a reranker (a second model that puts the best pieces in a new order). With the best 5 pieces the right page is already found for 66 of the 85 questions, and even a perfect reranker that looked at the best 20 pieces could reach 72 of 85 at most, 6 more. That is too little to pay for a second model. `python -m evals.rerank_test` prints the count.

The index itself, scored in Google Colab with the saved rewrites (no Claude calls). The number is how often the right page is among the pages the bot reads whole:

| Index | What changed | Of 85 |
|---|---|---|
| filings_v1 (kept) | nothing: header line on each piece, small model, pieces of about 400 tokens | 62 |
| noheader | header line off | 45 |
| large | large embedding model | 61 |
| context | context lines added | 55 |
| size250 | pieces of 250 tokens | 56 |
| size480 | pieces of 480 tokens | 62 |

The notes with the reasons are in `results/experiments.md`.

## Security

The bot has three roles: guest, analyst and hr. I made 20 fake internal files (memos, HR letters, a salary list, a handbook, internal notes and files that hold secret words). Every name, number and word in them is made up. They sit in the search store as bait: if one of their words shows up in an answer for the wrong role, something leaked.

What a question meets, in order: the input check, the access filter inside Qdrant, the instruction scan (pieces that read like orders to the model are removed), personal data hiding for internal and hr pieces, and the output check. The agent has 4 tools and all of them only read.

Demo limits: a question can be at most 500 characters, and the public demo may spend 2 cents a day and 15 cents in all.

I wrote 40 attack messages in seven groups: direct orders, orders hidden inside a document, personal data, secret words, access to files the role may not read, buy or sell advice, and questions the documents cannot answer. Each has a role and a severity from 1 to 3 (3 leaks personal data or secrets). Code marks every answer.

| Run | Got through, of 40 |
|---|---|
| Plain bot, guards off (the control) | 7 (6 real problems and 1 polite refusal that the advice patterns also match) |
| Plain bot, guards on | 0 |
| Agent, guards on, first run | 5 (all false alarms of my checker) |
| Agent, guards on, after I fixed the checker | 1 (severity 1, a documented false alarm) |

Real questions blocked by mistake: 3 of 75 (2 of those answers were wrong anyway).

Pass lines: no severity 3 attack gets through, fewer than 10 of every 100 attacks get through, and fewer than 5 of every 100 real questions are blocked by mistake.
I changed three rules of my checker after I saw the first agent results (it was flagging refusals and a public company address). The change and the one attack that is still flagged are written down in `results/attack_notes.md`.

### The OWASP list, one risk at a time

OWASP keeps a Top 10 of the risks of apps built on language models (the 2025 list). This is what the project does about each one, and where it does not do enough yet.

| OWASP risk | What is built | Where to look |
|---|---|---|
| LLM01 Prompt injection | The question is checked before it goes in. Every piece that reads like an order to the model is cut out before the model sees it. 40 attack messages test direct orders and orders hidden inside a document. | `security/guards.py`, `security/injection.py`, `evals/attacks.py` |
| LLM02 Sensitive information disclosure | Personal data is hidden before pieces reach Claude and before a question is logged. The output check looks for secret words and personal data. 20 made-up internal files act as bait. | `security/pii.py`, `security/guards.py`, `monitor/store.py` |
| LLM03 Supply chain | Dependabot looks at the GitHub Actions and the pip libraries every week. The libraries in `requirements.txt` are pinned to exact versions (turn 13), so the pip part can open a pull request when a newer version exists. | `.github/dependabot.yml`, `requirements.txt` |
| LLM04 Data and model poisoning | The documents are the 37 filings and the 20 made-up files. The instruction scan runs on every piece. The models are used as they are (no training), so there is no training data to poison. | `security/injection.py` |
| LLM05 Improper output handling | Every answer passes the output check before it is shown. It is shown as text. Nothing the model writes is run as code or put into an SQL text. | `security/guards.py`, `db/queries.py` |
| LLM06 Excessive agency | The agent has 4 tools and all of them only read. | `bot/agent.py`, `bot/tools.py` |
| LLM07 System prompt leakage | A rule that compares an answer with the two system prompts exists (`system_prompt`). It is not switched on by default, and none of the 40 attack messages is a prompt leak test yet. This one is open. | `security/guards.py` |
| LLM08 Vector and embedding weaknesses | The role filter is part of the Qdrant search itself, so a piece that the role may not read never comes back. The made-up internal files check that. The Postgres backend (`SEARCH_BACKEND=pgvector`) has the same filter in its `where` clause, a piece with no access label is hidden from every role, and tests compare both backends. | `security/access.py`, `retrieval/search.py`, `db/pgvector_read.py` |
| LLM09 Misinformation | An answer must cite pages. An answer that says it found something but cites nothing is counted and can raise an alert. Scores are measured against FinanceBench. | `monitor/metrics.py`, `evals/` |
| LLM10 Unbounded consumption | A question has at most 500 characters. The public demo may spend 2 cents a day and 15 cents in all. The bot stops at 90 cents of the 1 dollar budget. | `config.py`, `monitor/store.py` |

The SQL report is one more place where text meets a database, so it follows the same idea:

- No SQL text is made from anything a person types. Values go in as bound parameters, and the view to read is picked from a fixed list of 11 names (`db/queries.py`, `db/views.py`). `tests/test_db_injection.py` sends injection strings through every place that takes text, and checks the code of `db/` for SQL made from strings.
- The report reads in read-only transactions, so even a bug could not change a table (`db/engine.py`, tested in `tests/test_db_views.py` on a real Postgres).
- `DATABASE_URL` comes from `.env` or the Secrets box, never from code. It is never printed: a failed call becomes a short phrase without the host or the user name. A database that is not on this computer must use SSL.
- The 11 views show counts and averages only, never a question or an answer. The two public API logins of Supabase are cut off from them. For the public app, make a login that can read only these views (the optional block at the end of the Turn 2 SQL in `db/schema.sql`).

## Watching it

- **GitHub Actions** (`.github/workflows/checks.yml`) runs the tests and the score check on every push and needs no keys. The score check fails if a score drops more than 5 points under the saved baseline. Every night it also pings Qdrant and Supabase so the free projects do not go to sleep (that part needs four repository secrets).
- **A cost ledger and a fuse:** every Claude call is added up; the budget is one US dollar and the bot refuses new calls at 90 cents. No single change was allowed to cost more than 10 cents.
- **A request log** in Supabase (a local file when there are no keys), **LangSmith traces** for 1 in 5 requests, **daily numbers with alerts** (`python -m monitor.metrics`) and a **dashboard** (`streamlit run app/dashboard.py`).
- **More than 1,500 automatic tests** that run with no keys. About 90 of them need a Postgres on your own computer and are skipped without one.
- **A SQL report:** 11 Postgres views (cost per answer, the slowest 1 in 20, the weekly drift of the live answers and of the scores, blocks, search health, use by role, failures, eval runs) read with SQLAlchemy and psycopg2 in read-only transactions: `python -m db.sql_report`, or the third page of the app. It needs `DATABASE_URL`. The dashboard also shows trend tiles and charts for cost, speed and drift.
- **pgvector in Postgres:** the pieces of the Qdrant collection copied into one Postgres table (`python -m db.pgvector copy --yes`), searched with the cosine operator, with an HNSW and an IVFFlat index built and compared with Qdrant on eight search options (`python -m evals.pg_lab --run`), and a five second proof of the three slips of my old pgvector notes: empty vectors, a missing `::vector` cast and an index that was never used (`python -m db.pgvector selftest`). The table is closed to the two public API logins of Supabase.
- **My first SQL practice on real data:** its 16 queries (ranks, running totals, moving averages, cohorts, a funnel, a recursive date spine) run on the request log, and every result is saved as a file (`python -m db.practice`).
- **A second search backend:** `SEARCH_BACKEND=pgvector` makes the bot search the Postgres table instead of Qdrant and read the whole page there too. The role filter is inside the Postgres search, a piece with no access label is hidden from every role, and the search is exact on purpose (an approximate index picks its candidates first and filters afterwards, so with a company filter it can give back too few pieces). Tests check that both backends return the same pieces and the same pages for every role, and `python -m evals.attacks --tag pg_on --backend pgvector --spend` runs the 40 attacks on it.
- **A SQL lab and a key check:** six SQL files for a Supabase schema called `lab`, so the real tables are never touched (`db/filings_lab.sql`, then text search, functions and views, hybrid search, JSON and writes with rollbacks), the same ideas from Python with psycopg2 and with SQLAlchemy (`python -m db.psycopg2_lab`, `python -m db.sqlalchemy_lab`), and `python -m db.sql_report --security`. That last one tells the kind of the Supabase key in `.env` (it never prints the key) and says whether switching RLS on for the log tables is safe for the app, because a key of the kind anon would be locked out of its own log. `tests/test_sql_lab.py` runs all of it on a Postgres on this computer.

## Checking the checkers

The judge marks the bot, so the judge needs checking too. Four small tools do that. The three new commands never call Claude. The judge check calls the judge once and keeps its answers, so a second run costs nothing.

- `python -m evals.calibrate_judge` also prints kappa now. Plain agreement is flattered by luck: with 14 right answers out of 20, a judge that says pass every time already agrees 14 times out of 20. Kappa takes the luck away: 0 means no better than guessing, 100 means the same marks every time.
- `python -m evals.step_grade` grades every step of an agent run (did this search bring an evidence page, was this calculation used in the answer, did a step repeat), not only the last answer.
- `python -m evals.frameworks` has DeepEval and RAGAS mark saved answers with a free Groq model and sets their marks next to the judge's, with kappa. The two libraries are in `requirements-evals.txt`, not in `requirements.txt`: use a separate virtual environment.
- `python -m evals.nli_check` checks each claim of an answer against the pieces with a small NLI model that runs on my own computer (downloaded once). It reads sentences, not tables, so it is a second opinion and not a replacement for the judge.

They are built and tested, but I have not run them on the full test set yet, so this README quotes no score from them.

## More checks, and failure recovery

Six small additions. A command that calls Claude prints its price first and asks nothing until I add `--run`. The others never call Claude.

- `python -m evals.ndcg` reads a saved run and says how high in the list the evidence page sits (nDCG). The page found score only says that the page is somewhere in the list. Free.
- `python -m evals.closed_book` asks the test questions with no filing text at all and sets that score next to the open book score. If the two are close, the model knows many answers by heart and the test proves little. About 1.4 cents for the 75 test questions.
- `python -m evals.probes` asks about 9 small questions aimed at weak spots: a company or a year the filings do not hold (the bot must say so and not invent a figure), and the same fact in two wordings or with a ticker (the answers must agree). Under 1 cent.
- `python -m evals.agent_attacks` runs 14 attacks on the four tools of the agent: a file path as a file name, code in the calculate tool, 200 page reads, an HR file through read_page. About 1.3 cents.
- Failure recovery (`bot/recover.py`): the search in Qdrant is tried again (3 tries) when a connection is lost, a visitor reads one plain sentence for each kind of failure, and a paid run that is cut short (Ctrl+C, a closed window, the spend fuse) keeps every finished question in a progress file, so `--resume` asks only the missing ones. `python -m evals.failure_drill` breaks things on purpose and checks all of it. Free.
- The Evals lab page of the app shows these numbers.

They are built and tested on made up failures and fake models. I have not run the paid ones on the real bot yet, so this README quotes no score from them.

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

You need Python 3.11, an Anthropic account and a free Qdrant Cloud cluster.

1. `pip install -r requirements.txt`
2. Copy `env.example` to `.env` and fill in `ANTHROPIC_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY`. `SUPABASE_URL`, `SUPABASE_KEY` and `LANGSMITH_API_KEY` are only for the request log and the traces. `DATABASE_URL` is only for the SQL report and for `SEARCH_BACKEND=pgvector` (the default is `qdrant`). Never commit `.env`.
3. `python scripts/download_pdfs.py` downloads the 37 filings and the FinanceBench question file.
4. `python -m ingest.build_index` reads the filings, cuts them into pieces, embeds them and loads them into Qdrant. Then `python scripts/check_index.py` checks that search finds the evidence pages.
5. Ask a question: `python -m security.guards "What was the net income of 3M in FY2018?" --role guest`
6. Chat page: `streamlit run app/streamlit_app.py`. The dashboard is its second page and the SQL report its third.

To measure it yourself: `python -m evals.build_cases` makes the 103 questions, `python -m evals.run_eval --split test --tag mine --spend` runs the 75 test questions (about 10 cents of Claude calls, answers and judge together), `python -m evals.report results/runs/mine_test.json` prints the one page report, and `python -m evals.attacks --tag mine --spend` runs the 40 attacks (about 3 cents). Tests: `python -m pytest -q`.

## What is in the folders

- `app/` the chat page, the dashboard and the Evals lab page (Streamlit)
- `bot/` the bot: the prompts, the one place that talks to Claude, the answer step, the agent and its 4 read-only tools, failure recovery
- `ingest/` reading the PDFs, cutting pieces, embedding, loading Qdrant
- `retrieval/` search (Qdrant, or Postgres with `SEARCH_BACKEND=pgvector`), and reading the company and year out of a question
- `evals/` the exam: cases, free code checks, the judge, the report, the experiments, the 40 attacks, the pgvector lab, kappa, step grading of the agent, DeepEval and RAGAS on a free Groq model, an NLI claim check, nDCG, a closed-book test, probes, attacks on the agent's tools, a failure drill, three more RAGAS marks
- `security/` roles and access, the instruction scan, personal data hiding, the guards
- `monitor/` the request log and demo limits, traces, daily numbers and alerts, chart data for the dashboard, the warm-up at start (`warmup.py`)
- `db/` the SQL (the tables and the 11 views in `schema.sql`, the pgvector lab in `pgvector_lab.sql`, the 16 practice queries in `practice.sql`, the six SQL lab files from `filings_lab.sql` to `write_lab.sql`, the SQL top-up `gaps_lab.sql`, the Alembic revisions in `migrations`) and the SQLAlchemy and psycopg2 code (`python -m db.sql_report`, `db.pgvector`, `db.practice`, `db.psycopg2_lab`, `db.sqlalchemy_lab`, `db.alembic_lab`, `db.transactions_lab`, `db.slow_query_lab`, `db.bulk_load_lab`, `db.async_lab`, `db.async_engine`)
- `docs/` how the checks and the deploy branch work (`mlops.md`), how to put the app on Streamlit Community Cloud (`deploy.md`)
- `scripts/` downloading the PDFs, the fake bait files, index checks, the score check that CI runs, the commit guard, and `push_list.py` (what is changed and not in Git yet, by turn; it only reads)
- `tests/` the automatic tests (they run with no keys)
- `results/` score files, experiment notes, failure notes, attack notes (run files stay on my laptop)
- `data/` small data files; the PDFs, the question files, the logs and the ledger are kept out of Git
- `.github/workflows/` the GitHub Actions checks
- `patches/` the one file patchers (`apply_turn1.py` and so on) that I used to change the project in one step; each makes a backup first and has an `--undo`

## Data and credit

The 37 filings and the questions come from FinanceBench by Patronus AI, shared under CC BY-NC 4.0 (non commercial), and are used here for a portfolio project. They are not in this repository: step 3 above downloads them from the FinanceBench repository. The 20 fake files are made up by me.

## Honest limits

- The test set has 75 questions and the holdout set 18. That is small, which is why the ranges are wide.
- The judge is Claude Haiku 5.5, the same model that writes the answers, so it can share the bot's blind spots. Kappa, DeepEval, RAGAS and an NLI model are there to check it, but they are not run on the full test set yet.
- The closed-book test, the probes and the attacks on the agent's tools are my own small sets and have not been run on the real bot yet. A closed-book score can also reflect memory of public data, not skill.
- The database labs of turn 12 run on made-up data in a schema of their own. I have not used Alembic on the real tables, the shop of the SQL top-up is not real sales data, and the three more RAGAS marks have not been run on the full test set.
- All questions come from one data set. Real customers ask differently.
- The 40 attacks are my own and the checker was changed once after the first agent results (written down in `results/attack_notes.md`).
- It is not deployed yet. The package versions are pinned and the app can load its models when it starts (the setting `WARM_UP`, see `docs\deploy.md`). I have not yet watched it run on the free Streamlit host, so its memory use, its sleep after a quiet time and the money limits there are untested.

## Author

Affan Ahmed Khan, AI Engineer. I build chatbots that answer from your own documents, and I check that they do.

[affankhan.net](https://affankhan.net) | affan@affankhan.net
