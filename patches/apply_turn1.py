#!/usr/bin/env python3
# apply_turn1.py: the search-line fix, a richer log and trace, a commit guard, CI/CD with a deploy branch, Dependabot
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn1.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn1.py --check      say what would change, write nothing
#     python patches\apply_turn1.py --undo       put everything back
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
TURN = 1
TITLE = 'the search-line fix, a richer log and trace, a commit guard, CI/CD with a deploy branch, Dependabot'
INTRO = ['1. Search line: a reply that asks you something back (a question with no company) is never searched; the question is searched and the event says '
 'why.',
 '2. Log: 7 new columns in the requests table (model, calls, search_seconds, queries, whole_pages, pieces, search_problem).',
 '   Until you run the SQL block once, the app keeps saving the older columns and says so in one warning.',
 '3. Trace: each LangSmith trace also carries the search lines, the whole pages, the model and the Claude calls.',
 '4. The command line and the weekly review show what was searched.',
 '5. Guard before each commit, a push check (guard, tests, score check), a deploy branch after a green push, a nightly ping, Dependabot.',
 '6. A paid proof script (about 1.75 cents, only when you add --spend).']

REQUIRES = [
]

EDITS = [
    {"id": 'lookup: asks_back helper', "path": 'bot/lookup.py',
     "old": r'''def clean_queries(text, question, count, deep=None):''',
     "new": r'''ASKED_BACK = "the rewrite asked a question back; that line was not searched"
ASKS_BACK = re.compile(
    r"\bplease\b|\bsorry\b|\bapologi[sz]e"
    r"|\b(?:could|can|would|will|do|did) you\b|\byou(?:r|'re|'ve|'d)?\b"
    r"|\bI (?:need|cannot|can't|can not|could not|couldn't|am|do not|don't|would|notice|see|have|must)\b|\bI'(?:m|ve|d|ll)\b"
    r"|\b(?:unable|not able) to\b|\bcannot (?:determine|identify|tell|write|create|find)\b|\bclarif|\bmore (?:information|context|details)\b"
    r"|\b(?:does not|doesn't|did not|didn't|is not|isn't|was not|wasn't) (?:name|mention|specify|say|state|include|contain|clear|given|provided)\b"
    r"|\b(?:which|what) (?:company|firm|business|filing)\b[^.?!]{0,40}\b(?:about|mean|meant|referring|asking)\b"
    r"|^\s*(?:unfortunately|however|without|there is no|there's no|no company)\b",
    re.IGNORECASE,
)


def asks_back(line):
    """True when a line reads like a reply to you (a question back, an apology, "please give the company") and not like a search line.

    A question that names no company can make the rewrite ask for the company. That sentence must never be searched.
    """
    return bool(ASKS_BACK.search(" ".join(str(line or "").split())))


def clean_queries(text, question, count, deep=None):'''},
    {"id": 'lookup: docstring', "path": 'bot/lookup.py',
     "old": r'''    deep (default config.QUERY_CLEAN) also takes out markdown, a label such as "Query:" and a last word "search" (clean_query).''',
     "new": r'''    deep (default config.QUERY_CLEAN) also takes out markdown, a label such as "Query:" and a last word "search" (clean_query).
    A line that asks you something back (asks_back) is dropped: a clarification is never searched.'''},
    {"id": 'lookup: drop lines that ask back', "path": 'bot/lookup.py',
     "old": r'''        if deep and line:
            line = clean_query(line, "")
''',
     "new": r'''        if asks_back(line):
            continue
        if deep and line:
            line = clean_query(line, "")
'''},
    {"id": 'lookup: old cache lines', "path": 'bot/lookup.py',
     "old": r'''            return Queries(kept)''',
     "new": r'''            if any(asks_back(item) for item in kept):  # an old cache line can be a clarification
                return Queries([item for item in kept if not asks_back(item)] or [question], problem=ASKED_BACK)
            return Queries(kept)'''},
    {"id": 'lookup: say that the rewrite asked back (1)', "path": 'bot/lookup.py',
     "old": r'''    queries = clean_queries(reply.text, question, count, deep)''',
     "new": r'''    queries = clean_queries(reply.text, question, count, deep)
    asked = any(asks_back(line) for line in str(reply.text or "").splitlines())'''},
    {"id": 'lookup: say that the rewrite asked back (2)', "path": 'bot/lookup.py',
     "old": r'''    return Queries(queries, reply.cost_cents, reply.tokens_in, reply.tokens_out)''',
     "new": r'''    return Queries(queries, reply.cost_cents, reply.tokens_in, reply.tokens_out, ASKED_BACK if asked else "")'''},
    {"id": 'store: search_facts and the new columns', "path": 'monitor/store.py',
     "old": r'''def request_record(result, mode="plain", session="", source="app"):''',
     "new": r'''NEW_COLUMNS = ("model", "calls", "search_seconds", "queries", "whole_pages", "pieces", "search_problem")  # added in turn 1 (see db/schema.sql)
KEEP_QUERIES = 6  # search lines kept in one record
_WARNED = []


def search_facts(result):
    """What the search did for one answer, as plain data for the log and the trace: the search lines (from the lookup events and from
    the search_filings steps of the agent), the pages sent whole, and why a rewrite or a page read fell back. Never raises."""
    queries, pages, problems = [], 0, []
    try:
        for event in getattr(result, "events", None) or []:
            stage = event.get("stage")
            if stage == "lookup":
                lines = event.get("queries") or []
                pages += int(event.get("whole_pages") or 0)
                problems += [_clip(event[name], 160) for name in ("problem", "page_problem") if event.get(name)]
            elif stage == "agent" and event.get("tool") == "search_filings":
                lines = [(event.get("args") or {}).get("query")]
            else:
                continue
            for line in lines:
                text = _clip(" ".join(str(line or "").split()), 300)
                if text and text not in queries and len(queries) < KEEP_QUERIES:
                    queries.append(text)
    except Exception:  # noqa: BLE001 - a log helper must not stop an answer
        pass
    return {"queries": queries, "whole_pages": pages, "search_problem": "; ".join(problems)[:300]}


def lacks_new_columns(err):
    """True when Supabase says the table has no column for something in the record (the SQL of db\\schema.sql was not run since turn 1)."""
    text = str(err).lower()
    return "schema cache" in text or "pgrst204" in text or ("column" in text and "does not exist" in text)


def request_record(result, mode="plain", session="", source="app"):'''},
    {"id": 'store: facts before the record', "path": 'monitor/store.py',
     "old": r'''    answered = not result.blocked
    return {''',
     "new": r'''    answered = not result.blocked
    facts = search_facts(result)
    return {'''},
    {"id": 'store: the new fields', "path": 'monitor/store.py',
     "old": r'''        "no_citation": bool(answered and result.found and not result.citations),
    }''',
     "new": r'''        "no_citation": bool(answered and result.found and not result.citations),
        "model": str(getattr(result, "model", "") or ""),
        "calls": int(getattr(result, "calls", 0) or 0),
        "search_seconds": round(float(getattr(result, "search_seconds", 0.0) or 0.0), 3),
        "queries": facts["queries"],
        "whole_pages": facts["whole_pages"],
        "pieces": len(getattr(result, "hits", None) or []),
        "search_problem": facts["search_problem"],
    }'''},
    {"id": 'store: save with a fallback for an older table', "path": 'monitor/store.py',
     "old": r'''    def save(store):
        saved = store.insert(REQUESTS, request_record(result, mode, session, source))
        return (saved or {}).get("id")''',
     "new": r'''    def save(store):
        record = request_record(result, mode, session, source)
        try:
            saved = store.insert(REQUESTS, record)
        except StoreError as err:
            if not lacks_new_columns(err):
                raise
            if not _WARNED:
                _WARNED.append(True)
                log.warning("the requests table has no search columns yet, so only the older columns are saved. Run db\\schema.sql in the Supabase SQL Editor once.")
            saved = store.insert(REQUESTS, {key: value for key, value in record.items() if key not in NEW_COLUMNS})
        return (saved or {}).get("id")'''},
    {"id": 'tracing: the search facts in the outputs', "path": 'monitor/tracing.py',
     "old": r'''                "pieces": [f"{hit.doc} p{hit.page}" for hit in result.hits],
            })''',
     "new": r'''                "pieces": [f"{hit.doc} p{hit.page}" for hit in result.hits],
                **search_outputs(result),
            })'''},
    {"id": 'tracing: search_outputs', "path": 'monitor/tracing.py',
     "old": r'''class Span:''',
     "new": r'''def search_outputs(result):
    """What the search did, for the trace: the search lines, the pages sent whole, why a rewrite fell back, the model and the Claude calls. Never raises."""
    try:
        from monitor import store

        facts = store.search_facts(result)
        return {"queries": facts["queries"], "whole_pages": facts["whole_pages"], "search_problem": facts["search_problem"],
                "model": str(getattr(result, "model", "") or ""), "calls": int(getattr(result, "calls", 0) or 0)}
    except Exception:  # noqa: BLE001 - a trace must not stop an answer
        return {}


class Span:'''},
    {"id": 'flow: show the search line', "path": 'monitor/flow.py',
     "old": r'''              f"{'blocked: ' + result.blocked if result.blocked else 'logged as ' + str(outcome.request_id)})")''',
     "new": r'''              f"{'blocked: ' + result.blocked if result.blocked else 'logged as ' + str(outcome.request_id)})")
        facts = store.search_facts(result)
        if facts["queries"]:
            print("   searched: " + " | ".join(facts["queries"])[:240] + ("   [" + facts["search_problem"] + "]" if facts["search_problem"] else ""))'''},
    {"id": 'metrics: the review shows the search', "path": 'monitor/metrics.py',
     "old": r'''            f"Answer: {str(item.get('answer'))[:700]}",''',
     "new": r'''            f"Answer: {str(item.get('answer'))[:700]}",
            f"Searched: {' | '.join(item.get('queries') or []) or 'not recorded'}" + (f" ({item.get('search_problem')})" if item.get("search_problem") else ""),'''},
]

APPENDS = [
    {"id": 'schema: the turn 1 columns', "path": 'db/schema.sql', "marker": r'''alter table requests add column if not exists queries''',
     "text": r'''
-- ---------- Turn 1: what the search did. Run this block once in the Supabase SQL Editor. It is safe to run twice. ----------
alter table requests add column if not exists model          text;
alter table requests add column if not exists calls          integer not null default 0;
alter table requests add column if not exists search_seconds numeric(9,3) not null default 0;
alter table requests add column if not exists queries        jsonb not null default '[]'::jsonb;  -- the search lines that were used
alter table requests add column if not exists whole_pages    integer not null default 0;          -- pages sent whole to Claude
alter table requests add column if not exists pieces         integer not null default 0;          -- pieces sent to Claude
alter table requests add column if not exists search_problem text not null default '';            -- why a rewrite or a page read fell back
-- Supabase keeps a copy of the table shape. This line tells it to look again, so the new columns work at once.
notify pgrst, 'reload schema';
'''},
    {"id": 'gitignore: the patch backups', "path": '.gitignore', "marker": r'''.patches_backup/''',
     "text": r'''
# Backups made by the patch files in patches\ (python patches\apply_turnN.py --undo puts everything back)
.patches_backup/
'''},
]

REPLACES = [
    {"id": 'checks.yml: guard, deploy branch, nightly ping', "path": '.github/workflows/checks.yml', "old_sha": 'ae1dde8b879cc66efb70aee3af3e7149f6f8fb317e30ecbd5ef9264e351c20b7',
     "text": r'''# Step 4.6 and turn 1: the push check, the deploy branch and the nightly ping.
#   On every push and pull request: the guard on every tracked file, the tests and the score check. It installs only light libraries
#   (requirements-ci.txt) and never calls Claude.
#   After a push to main that passed: the deploy branch moves to that commit. The Streamlit app is pointed at the deploy branch once
#   (docs/mlops.md), so a push that fails the checks never reaches the public page.
#   Every night: one ping to Qdrant and one to Supabase, so the free projects do not go to sleep.
#   By hand: GitHub, Actions tab, checks, Run workflow. That runs the two pings once.
# The keys for the pings are GitHub secrets, set once: Settings, Secrets and variables, Actions, New repository secret
# (QDRANT_URL, QDRANT_API_KEY, SUPABASE_URL, SUPABASE_KEY). They are never written in this file.
name: checks

on:
  push:
    branches-ignore:
      - deploy
  pull_request:
  schedule:
    - cron: "23 4 * * *"
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: checks-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}

jobs:
  tests:
    if: github.event_name == 'push' || github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: requirements-ci.txt
      - name: Install the light libraries only
        run: pip install -r requirements-ci.txt
      - name: Guard (no keys, PDFs, question files or big files in Git)
        run: python scripts/guard_commit.py --tracked
      - name: Tests (heavy libraries are skipped)
        run: python -m pytest -q
      - name: Score check (reads results/baseline_scores.json and results/latest_scores.json)
        run: python scripts/check_scores.py

  deploy:
    needs: tests
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    timeout-minutes: 5
    permissions:
      contents: write
    steps:
      - uses: actions/checkout@v4
      - name: Move the deploy branch to this commit (only after the tests passed)
        run: git push origin "HEAD:refs/heads/deploy"

  ping:
    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'
    runs-on: ubuntu-latest
    timeout-minutes: 5
    env:
      QDRANT_URL: ${{ secrets.QDRANT_URL }}
      QDRANT_API_KEY: ${{ secrets.QDRANT_API_KEY }}
      SUPABASE_URL: ${{ secrets.SUPABASE_URL }}
      SUPABASE_KEY: ${{ secrets.SUPABASE_KEY }}
    steps:
      - name: Ping Qdrant
        if: env.QDRANT_URL != ''
        run: |
          curl --fail --silent --show-error --max-time 30 -H "api-key: $QDRANT_API_KEY" "$QDRANT_URL/collections" > /dev/null
      - name: Ping Supabase
        if: env.SUPABASE_URL != ''
        run: |
          curl --fail --silent --show-error --max-time 30 -H "apikey: $SUPABASE_KEY" -H "Authorization: Bearer $SUPABASE_KEY" "$SUPABASE_URL/rest/v1/requests?select=id&limit=1" > /dev/null
      - name: Say what was skipped
        if: env.QDRANT_URL == '' || env.SUPABASE_URL == ''
        run: |
          echo "A secret is not set, so one ping was skipped. Add it in Settings, Secrets and variables, Actions."
'''},
]

NEW_FILES = [
    {"path": '.pre-commit-config.yaml',
     "text": r'''# Turn 1: checks that run on your own computer, before a commit and before a push.
# One time:   python -m pip install pre-commit
#             pre-commit install --hook-type pre-commit --hook-type pre-push
# Both hooks are local: they run files of this project, download nothing and never call Claude.
# To skip them once (not recommended):  git commit --no-verify
repos:
  - repo: local
    hooks:
      - id: guard
        name: guard (no keys, PDFs, question files or big files)
        entry: python scripts/guard_commit.py
        language: system
        pass_filenames: true
      - id: quick-tests
        name: tests (free, no Claude call)
        entry: python -m pytest -q -x
        language: system
        pass_filenames: false
        always_run: true
        stages: [pre-push]
'''},
    {"path": '.github/dependabot.yml',
     "text": r'''# Turn 1: GitHub looks once a week for newer versions and opens a pull request for each.
# The checks in .github/workflows/checks.yml run on that pull request, so you see whether the new version breaks anything.
# Note: for Python libraries it can only bump a library that has a version number in requirements.txt (yours have none yet),
# so today it watches the versions of the GitHub Actions. docs/mlops.md says how to pin a library.
version: 2
updates:
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule:
      interval: "weekly"
      day: "monday"
    open-pull-requests-limit: 3
  - package-ecosystem: "pip"
    directory: "/"
    schedule:
      interval: "weekly"
      day: "monday"
    open-pull-requests-limit: 3
'''},
    {"path": '.github/pull_request_template.md',
     "text": r'''## What changed

(one or two plain sentences)

## Checks before merging

- [ ] `python -m pytest -q` passes on my computer
- [ ] No key, PDF, FinanceBench question or case file is in this change (`python scripts/guard_commit.py --staged`)
- [ ] If the answers of the bot changed: the scores were checked (`python scripts/check_scores.py`)
'''},
    {"path": 'requirements-ci.txt',
     "text": r'''# Turn 1: the light libraries that the push check installs on GitHub (see .github/workflows/checks.yml).
# No version numbers on purpose: the check should follow the newest releases, and the heavy libraries (the embedding model, spaCy,
# Streamlit) are left out, so their tests are skipped there.
pytest
python-dotenv
qdrant-client
pymupdf
numpy
httpx
anthropic
pyyaml
'''},
    {"path": 'docs/mlops.md',
     "text": r'''# What runs when (turn 1)

Everything here is free and never calls Claude.

| When | What runs | Where |
|---|---|---|
| Before each commit | the guard: no key, PDF, FinanceBench question file or file over 3 MB goes into Git | your computer (pre-commit) |
| Before each push | the tests | your computer (pre-commit) |
| Each push and pull request | the guard on every tracked file, the tests, the score check | GitHub Actions, job `tests` |
| After a push to main that passed | the `deploy` branch moves to that commit | GitHub Actions, job `deploy` |
| Every night | one ping to Qdrant and one to Supabase, so the free projects stay awake | GitHub Actions, job `ping` |
| Every week | GitHub opens a pull request when a newer version of a GitHub Action exists | Dependabot |

## One-time steps

1. Supabase: open `db\schema.sql`, copy the part under "Turn 1", paste it into the SQL Editor of your project and press Run.
   It adds the columns that keep the search lines. Until then the app still logs every question, with the older columns only.
2. Commit guard on your computer: `python -m pip install pre-commit`, then
   `pre-commit install --hook-type pre-commit --hook-type pre-push`.
   Try it with `pre-commit run --all-files`.
3. GitHub secrets for the nightly ping: Settings, Secrets and variables, Actions: `QDRANT_URL`, `QDRANT_API_KEY`,
   `SUPABASE_URL`, `SUPABASE_KEY`. A missing secret only skips one ping.
4. Deploy branch: after your first push to main that passes the checks, GitHub creates the branch `deploy`.
   In Streamlit Community Cloud open the app, Settings, and change the branch from main to `deploy`.
   From then on a push that fails the checks never reaches the public page.

## Good to know

- The deploy job only moves the branch forward (no force). If you ever rewrite the history of main, delete the `deploy` branch
  on GitHub and push again.
- Dependabot can only bump a library that has a version number in `requirements.txt`. Yours have none, so today it watches the
  GitHub Actions. To watch a library, pin it (run `python -m pip freeze` to see the versions you have), for example `anthropic==1.2.3`.
  A pull request then appears each week and the checks run on it.
- The guard looks for: a key or token typed into a file, a `.env` file, a PDF, the FinanceBench question and case files,
  saved run results, notebooks, model weights, backups made by the patch files, and any file over 3 MB.
  A line that has to stay can carry `guard: ok` in a comment. `git commit --no-verify` skips the hooks once.
- Every patch file in `patches\` backs up what it changes in `.patches_backup\` and can be undone with `--undo`.
'''},
    {"path": 'scripts/guard_commit.py',
     "text": r'''"""Turn 1: the guard. It stops a commit (or a push, on GitHub) that carries something that must never reach Git.

    python scripts\\guard_commit.py FILE ...      check these files (pre-commit gives it the staged ones)
    python scripts\\guard_commit.py --staged      check what is staged now
    python scripts\\guard_commit.py --tracked     check every file Git tracks (the check on GitHub does this)

It looks for: a key or token typed into a file, a .env file, a PDF, the FinanceBench question and case files, saved run results,
notebooks, model weights, backups made by the patch files, and any file over 3 MB. It never prints a secret: only the file, the line
number and the kind. A line that has to stay can carry  guard: ok  in a comment. It costs nothing and makes no network call.
Exit code 0: nothing found. Exit code 1: something was found (the commit or the check stops).
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 3 * 1024 * 1024
OWN_FILES = ("scripts/guard_commit.py", "tests/test_guard_commit.py")  # they hold the patterns, not secrets

NEVER_PREFIXES = (
    ("data/pdfs/", "the filings PDFs are never pushed"),
    ("data/pieces/", "the cut pieces of the filings are never pushed"),
    ("data/cache/", "the cache is never pushed"),
    ("data/logs/", "the local request log is never pushed"),
    ("data/cases/", "the FinanceBench question and case files are never pushed (licence)"),
    ("results/runs/", "saved eval runs hold the questions (licence)"),
    ("results/attacks/", "saved attack runs are never pushed"),
    ("models/", "model weights are too big and are never pushed"),
    (".patches_backup/", "a backup made by a patch file"),
    (".fixes_backup/", "a backup made by an old patch file"),
    (".upgrades_backup/", "a backup made by an old patch file"),
)
NEVER_FILES = (
    ("data/financebench_open_source.jsonl", "the FinanceBench question file is never pushed (licence)"),
    ("data/ledger.json", "the spend ledger is never pushed"),
    (".streamlit/secrets.toml", "the Streamlit secrets file holds keys"),
)
NEVER_ENDINGS = (
    (".pdf", "a PDF is never pushed"),
    (".ipynb", "a notebook keeps its outputs, so it stays out of Git"),
    (".pem", "a private key file"),
    (".p12", "a private key file"),
    (".pfx", "a private key file"),
    (".safetensors", "model weights are never pushed"),
    (".gguf", "model weights are never pushed"),
    (".onnx", "model weights are never pushed"),
    (".ckpt", "model weights are never pushed"),
)
SHAPES = (  # (what it looks like, the pattern). The patterns do not match themselves, so this file passes its own check.
    ("an Anthropic key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("a Groq key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}")),
    ("a Google key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}")),
    ("a LangSmith key", re.compile(r"\blsv2_[A-Za-z0-9_]{20,}")),
    ("a Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("a GitHub token", re.compile(r"\b(?:ghp|gho|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}")),
    ("a JSON web token (Supabase keys look like this)", re.compile(r"\beyJ[A-Za-z0-9_\-]{15,}\.[A-Za-z0-9_\-]{15,}\.[A-Za-z0-9_\-]{10,}")),
    ("an AWS key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("a private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
)
ASSIGNMENT = re.compile(r"""\b(?:api[_-]?key|secret|token|password|passwd)\b["']?\s*[:=]\s*["']([^"'\s]{20,})["']""", re.IGNORECASE)
PLACEHOLDER = re.compile(r"xxx|your|<|\.\.\.|example|dummy|fake|placeholder|changeme|test|sample|\$\{|\{\{", re.IGNORECASE)


def never_reason(path):
    """Why this path must not be in Git, or an empty text."""
    path = path.replace("\\", "/")
    if path.startswith("./"):
        path = path[2:]
    lower = path.lower()
    name = lower.rsplit("/", 1)[-1]
    if name == ".env" or (name.startswith(".env.") and name not in (".env.example", ".env.sample", ".env.template")):
        return "a .env file holds keys"
    if name.startswith("password"):
        return "a file named like a password file"
    if name in ("id_rsa", "id_ed25519", "id_ecdsa"):
        return "a private key file"
    for prefix, why in NEVER_PREFIXES:
        if lower.startswith(prefix):
            return why
    for exact, why in NEVER_FILES:
        if lower == exact:
            return why
    for ending, why in NEVER_ENDINGS:
        if lower.endswith(ending):
            return why
    return ""


def secret_problems(rel, text):
    """One message per line that looks like a key. The key itself is never in the message."""
    problems = []
    for number, line in enumerate(text.splitlines(), 1):
        if "guard: ok" in line:
            continue
        for kind, pattern in SHAPES:
            if pattern.search(line):
                problems.append("%s line %d: looks like %s (the text is not shown)" % (rel, number, kind))
                break
        else:
            found = ASSIGNMENT.search(line)
            if found:
                value = found.group(1)
                if re.search(r"\d", value) and re.search(r"[A-Za-z]", value) and not PLACEHOLDER.search(value):
                    problems.append("%s line %d: a key, secret or password seems to be typed here (the text is not shown)" % (rel, number))
    return problems


def check_file(rel, root=ROOT):
    """The problems of one file (a list of messages). rel is the path inside the project."""
    rel = rel.replace("\\", "/")
    if rel.startswith("./"):
        rel = rel[2:]
    why = never_reason(rel)
    if why:
        return ["%s: %s" % (rel, why)]
    path = Path(root) / rel
    if not path.is_file():
        return []
    size = path.stat().st_size
    if size > MAX_BYTES:
        return ["%s: %.1f MB, over the limit of %d MB" % (rel, size / 1048576.0, MAX_BYTES // 1048576)]
    if rel in OWN_FILES:
        return []
    data = path.read_bytes()
    if b"\0" in data[:8000]:
        return []
    return secret_problems(rel, data.decode("utf-8", errors="replace"))


def git_files(arguments, root):
    done = subprocess.run(["git"] + arguments, cwd=str(root), capture_output=True, check=True)
    return [item.decode("utf-8", errors="replace") for item in done.stdout.split(b"\0") if item]


def relative(name, root):
    """A path given on the command line, as a path inside the project (absolute paths are turned into relative ones)."""
    path = Path(name)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Stop keys, PDFs, question files and big files before they reach Git.")
    parser.add_argument("files", nargs="*", help="files to check (paths inside the project)")
    parser.add_argument("--staged", action="store_true", help="check the files that are staged now")
    parser.add_argument("--tracked", action="store_true", help="check every file Git tracks")
    parser.add_argument("--root", default=str(ROOT), help="the project folder (default: the folder above scripts)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    names = list(args.files)
    try:
        if args.staged:
            names += git_files(["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], root)
        if args.tracked:
            names += git_files(["ls-files", "-z"], root)
    except (OSError, subprocess.CalledProcessError) as err:
        print("Git could not list the files (%s). Run this inside the project folder, with Git installed." % type(err).__name__)
        return 2
    if not names:
        print("No files to check.")
        return 0
    problems = []
    for name in dict.fromkeys(relative(item, root) for item in names):
        problems += check_file(name, root)
    if problems:
        print("The guard found %d problem(s). Nothing was changed. Fix them, or move the file out of Git." % len(problems))
        for problem in problems:
            print("  - " + problem)
        print("A line that has to stay can say  guard: ok  in a comment.")
        return 1
    print("The guard checked %d file(s): nothing found." % len(dict.fromkeys(names)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'scripts/prove_turn1.py',
     "text": r'''"""Turn 1 proof: ask a few real questions, then read back what the log and the trace now keep.

COSTS CLAUDE CENTS. It prints the price first and asks nothing without --spend.

    python scripts\\prove_turn1.py               says what it would ask and what it would cost, and stops
    python scripts\\prove_turn1.py --spend       asks the questions

It asks 5 questions that name no company (the case where the old search line was a sentence asking for the company), then 5 practice
questions in plain mode and 3 in agent mode. They are logged with the source "proof", so they never count against the money of the
public demo. Then it reads the newest records back and says whether the new columns are there. Traces go to LangSmith when the key is set.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot import lookup  # noqa: E402
from monitor import flow, store, tracing  # noqa: E402

TAG = "proof1"
SOURCE = "proof"
NO_COMPANY = (
    "What was the net income last year?",
    "How much did they spend on capital expenditures in 2019?",
    "What is the gross margin?",
    "Did revenue grow in fiscal 2020?",
    "What were the main risk factors?",
)
PRACTICE_PLAIN, PRACTICE_AGENT = 5, 3


def jobs(practice=None):
    """[(question, mode)] in the order they are asked. practice: the practice questions (default: read from data\\cases)."""
    if practice is None:
        from evals.cases import load_cases

        practice = [case.question for case in load_cases("practice")]
    plain = [(question, "plain") for question in NO_COMPANY] + [(question, "plain") for question in practice[:PRACTICE_PLAIN]]
    agent = [(question, "agent") for question in practice[PRACTICE_PLAIN:PRACTICE_PLAIN + PRACTICE_AGENT]]
    return plain + agent


def price(todo):
    return sum(flow.CENTS[mode] for _question, mode in todo)


def main(argv=None, ask_fn=None, client=None, practice=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn 1 proof: real questions, then read the log back (costs Claude cents).")
    parser.add_argument("--spend", action="store_true", help="really ask the questions (without it the script only says what it would do)")
    args = parser.parse_args(argv)
    try:
        todo = jobs(practice)
    except Exception as err:  # noqa: BLE001 - the practice questions are not on this computer
        todo = jobs([])
        print(f"The practice questions could not be read ({type(err).__name__}), so only the {len(todo)} questions without a company are used.")
    plain = sum(1 for _question, mode in todo if mode == "plain")
    print(f"COLAB: no | MODEL: unchanged | CLAUDE COST: about {price(todo):.2f} cents ({plain} plain and {len(todo) - plain} agent questions)")
    print(f"Log: {store.store_name(client)}")
    if not args.spend:
        for number, (question, mode) in enumerate(todo, 1):
            print(f"  {number}. [{mode}] {question}")
        print("\nNothing was asked. Add --spend to ask them.")
        return 0

    seen, spent = [], 0.0
    for number, (question, mode) in enumerate(todo, 1):
        outcome = flow.ask(question, "guest", mode, session="proof", ask_fn=ask_fn, client=client, tag=TAG, source=SOURCE)
        if outcome.result is None:
            print(f"{number}. STOPPED by a limit: {outcome.limit.text}")
            break
        result = outcome.result
        facts = store.search_facts(result)
        spent += result.cost_cents
        seen += facts["queries"]
        print(f"{number}. [{mode}] {question[:80]}")
        print(f"     searched: {' | '.join(facts['queries']) or '(no search line recorded)'}   ({result.cost_cents:.4f} cents)")
        if facts["search_problem"]:
            print(f"     note: {facts['search_problem']}")
    tracing.flush()

    print("")
    print(f"Spent: {spent:.4f} cents.")
    spoken = [line for line in seen if lookup.asks_back(line)]
    print("Search lines that read like a question or an apology: " + (f"{len(spoken)}. Look at them above." if spoken else "none. The fix holds on these questions."))
    records = store.requests_between(source=SOURCE, limit=max(len(todo), 1), client=client)
    with_columns = [item for item in records if "queries" in item]
    if not records:
        print("The log could not be read back, or nothing was saved. Run:  python -m monitor.store --check")
    elif not with_columns:
        print("The log saved the older columns only. Run the part of db\\schema.sql under Turn 1 in the Supabase SQL Editor once, then run this again.")
    else:
        newest = with_columns[0]
        print(f"The log keeps the new columns: {len(with_columns)} of {len(records)} newest records have them.")
        print(f"  newest record: model {newest.get('model') or '-'}, {newest.get('calls')} Claude call(s), {newest.get('pieces')} pieces, "
              f"{newest.get('whole_pages')} whole pages, search lines {newest.get('queries')}")
    print(f"Traces: sent to LangSmith when LANGSMITH_API_KEY is set (project {tracing.PROJECT}, tag run:{TAG}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''},
    {"path": 'tests/test_guard_commit.py',
     "text": r'''"""Turn 1: the guard stops what must never reach Git. No network, no key.

    python -m pytest -q tests\\test_guard_commit.py
"""
import shutil
import subprocess

import pytest

from scripts import guard_commit as guard


def made(*parts):
    """A text built at run time, so that this file never holds a key shape itself."""
    return "".join(parts)


KEYS = {
    "an Anthropic key": made("sk-", "ant-api03-", "Ab1Cd2Ef3Gh4Ij5Kl6Mn7"),
    "a Groq key": made("gs", "k_", "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8"),
    "a Google key": made("AI", "za", "Sy" + "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8Qr9St0Uv"),
    "a LangSmith key": made("ls", "v2_", "pt_Ab1Cd2Ef3Gh4Ij5Kl6Mn7"),
    "a Hugging Face token": made("h", "f_", "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8Qr9St0Uv"),
    "a GitHub token": made("gh", "p_", "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8Qr9St0Uv"),
    "a JSON web token (Supabase keys look like this)": made("ey", "J", "hbGciOiJIUzI1NiIs", ".", "eyJpc3MiOiJzdXBhYmFzZSJ9abcd", ".", "Ab1Cd2Ef3Gh4Ij5"),
    "an AWS key id": made("AK", "IA", "ABCDEFGHIJKLMNOP"),
    "a private key block": made("-----BEGIN ", "RSA PRIVATE KEY-----"),
}


@pytest.mark.parametrize("path,bad", [
    (".env", True), (".env.local", True), ("env.example", False), (".env.example", False),
    ("data/pdfs/3M_2018_10K.pdf", True), ("report.PDF", True), ("notes/x.ipynb", True), ("data/cases/test.jsonl", True),
    ("data/financebench_open_source.jsonl", True), ("results/runs/base_test.json", True), ("results/attacks/run1.json", True),
    ("results/baseline_scores.json", False), ("models/nli/model.safetensors", True), (".streamlit/secrets.toml", True),
    (".patches_backup/turn1/config.py", True), ("passwords.docx", True), ("bot/lookup.py", False), ("data/attacks/attack_cases.jsonl", False),
    ("data/calibration/hand_marks.csv", False), ("data/fake_pdfs/manifest.json", False), ("data\\pdfs\\a.txt", True), ("data\\cases\\test.jsonl", True),
])
def test_paths_that_must_never_be_in_git(path, bad):
    assert bool(guard.never_reason(path)) is bad


@pytest.mark.parametrize("kind", list(KEYS))
def test_a_key_shape_is_found_and_the_key_is_never_shown(tmp_path, kind):
    (tmp_path / "a.py").write_text("value = '%s'\n" % KEYS[kind], encoding="utf-8")
    problems = guard.check_file("a.py", tmp_path)
    assert len(problems) == 1 and kind in problems[0] and "line 1" in problems[0]
    assert KEYS[kind] not in problems[0]


def test_words_and_placeholders_are_not_flagged(tmp_path):
    lines = [
        'api_key = "your-key-goes-here-1234567890"', 'token = "abcdefghijklmnopqrstuvwxyz"', 'key = os.getenv("ANTHROPIC_API_KEY")',
        "ANTHROPIC_API_KEY=", 'password = "<password-from-the-box-123>"', "SUPABASE_KEY = need('SUPABASE_KEY')",
    ]
    (tmp_path / "ok.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert guard.check_file("ok.py", tmp_path) == []


def test_a_typed_secret_is_flagged_and_a_guard_ok_comment_lets_it_stay(tmp_path):
    secret = made('password = "', "Zq8xW2mP9aLk4TnB7vRc", '"')
    (tmp_path / "s.py").write_text(secret + "\n", encoding="utf-8")
    assert len(guard.check_file("s.py", tmp_path)) == 1
    (tmp_path / "s.py").write_text(secret + "  # guard: ok\n", encoding="utf-8")
    assert guard.check_file("s.py", tmp_path) == []


def test_a_file_over_3_mb_is_flagged(tmp_path):
    (tmp_path / "big.txt").write_bytes(b"a" * (3 * 1024 * 1024 + 1))
    problems = guard.check_file("big.txt", tmp_path)
    assert len(problems) == 1 and "over the limit" in problems[0]


def test_binary_files_and_missing_files_are_skipped(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"\0\1\2" + KEYS["an AWS key id"].encode())
    assert guard.check_file("x.bin", tmp_path) == [] and guard.check_file("gone.txt", tmp_path) == []


def test_the_command_says_what_it_found_and_exits_with_1(tmp_path, capsys):
    (tmp_path / "fine.py").write_text("x = 1\n", encoding="utf-8")
    assert guard.main(["fine.py", "--root", str(tmp_path)]) == 0
    assert "nothing found" in capsys.readouterr().out
    assert guard.main(["fine.py", ".env", "--root", str(tmp_path)]) == 1
    shown = capsys.readouterr().out
    assert ".env: a .env file holds keys" in shown and "guard: ok" in shown and "%" not in shown


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_staged_and_tracked_files_come_from_git(tmp_path, capsys):
    def git(*arguments):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t.test"] + list(arguments), cwd=str(tmp_path), check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "fine.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "fine.py")
    git("commit", "-q", "-m", "first")
    assert guard.main(["--staged", "--root", str(tmp_path)]) == 0
    (tmp_path / ".env").write_text("A=1\n", encoding="utf-8")
    git("add", "-f", ".env")
    capsys.readouterr()
    assert guard.main(["--staged", "--root", str(tmp_path)]) == 1
    assert ".env" in capsys.readouterr().out
    assert guard.main(["--tracked", "--root", str(tmp_path)]) == 1
'''},
    {"path": 'tests/test_lookup_asks_back.py',
     "text": r'''"""Turn 1: a search line that asks you something back is never searched.

A question that names no company used to make the rewrite reply with a sentence such as "Which company do you mean?", and that
sentence became the search line. No network, no key, no model: a fake Claude stands in. Run from the project folder:
    python -m pytest -q tests\\test_lookup_asks_back.py
"""
import hashlib
from types import SimpleNamespace

import pytest

import config
from bot import lookup

QUESTION = "What was the net income last year?"
ASK_BACK = [
    "I need to know which company you are asking about.",
    "Please provide the company name and the year.",
    "The question does not name a company, so I cannot write a search query.",
    "Which company do you mean?",
    "Could you tell me which company this is about?",
    "Unfortunately, there is no company mentioned in the question.",
    "I'm unable to write a query without a company.",
    "To write a good search query I would need the company and the year.",
    "Sorry, which filing do you mean?",
    "- Please clarify which company.",
]
SEARCH_LINES = [
    "3M consolidated statements of income net income 2018",
    "Activision Blizzard FY2019 capital expenditures cash flow statement",
    "Part I Item 1A risk factors Apple 2021",
    "What was the net income of 3M in fiscal 2018?",
    "Note 12 commitments and contingencies Costco 2020",
    "net sales segment information Costco FY2021",
    "Google Search revenue Alphabet 2019",
]


class FakeAsk:
    """Stands in for llm.ask: always the same reply text."""

    def __init__(self, text, cents=0.004):
        self.text, self.cents, self.calls = text, cents, []

    def __call__(self, system, user, max_tokens=500):
        self.calls.append((system, user, max_tokens))
        return SimpleNamespace(text=self.text, cost_cents=self.cents, tokens_in=700, tokens_out=20)


class DictCache:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value


def cache_key(question, count=1, hints=True):
    version = getattr(config, "REWRITE_PROMPT", lookup.REWRITE_VERSION)
    system = lookup.rewrite_system(count, hints, version)
    return hashlib.sha256("\n".join((version, config.CLAUDE_MODEL, system, question)).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("line", ASK_BACK)
def test_a_line_that_asks_back_is_found(line):
    assert lookup.asks_back(line)


@pytest.mark.parametrize("line", SEARCH_LINES)
def test_a_real_search_line_is_not_taken_for_a_question_back(line):
    assert not lookup.asks_back(line)


def test_the_clarification_is_dropped_and_the_question_is_searched():
    text = "I need to know which company you are asking about.\nPlease provide the company name."
    assert lookup.clean_queries(text, QUESTION, 1) == [QUESTION]
    assert lookup.clean_queries(text, QUESTION, 3, deep=True) == [QUESTION]


def test_a_good_line_next_to_a_clarification_is_kept():
    text = "3M net income 2018 consolidated statement of income\nCould you tell me which company you mean?"
    assert lookup.clean_queries(text, QUESTION, 2) == ["3M net income 2018 consolidated statement of income"]


def test_a_bulleted_clarification_is_dropped_too():
    assert lookup.clean_queries("- Sorry, I cannot tell which company.", QUESTION, 1) == [QUESTION]


def test_make_queries_says_why_the_question_was_used():
    ask = FakeAsk("Which company do you mean? Please tell me.")
    made = lookup.make_queries(QUESTION, ask_fn=ask)
    assert made.queries == [QUESTION] and made.problem == lookup.ASKED_BACK and made.cents == 0.004 and len(ask.calls) == 1


def test_a_normal_rewrite_has_no_problem():
    made = lookup.make_queries("What was the net income of 3M in 2018?", ask_fn=FakeAsk("3M net income 2018"))
    assert made.queries == ["3M net income 2018"] and made.problem == ""


def test_an_old_cache_line_that_asks_back_is_not_searched():
    cache = DictCache()
    cache.put(cache_key(QUESTION), {"queries": ["Which company do you mean?"]})
    ask = FakeAsk("never used")
    made = lookup.make_queries(QUESTION, ask_fn=ask, cache=cache)
    assert made.queries == [QUESTION] and made.problem == lookup.ASKED_BACK and ask.calls == []


def test_a_good_cache_line_is_used_as_it_was():
    cache = DictCache()
    cache.put(cache_key(QUESTION), {"queries": ["3M net income 2018"]})
    made = lookup.make_queries(QUESTION, ask_fn=FakeAsk("never used"), cache=cache)
    assert made.queries == ["3M net income 2018"] and made.problem == ""


def test_find_puts_the_problem_in_the_lookup_event(monkeypatch):
    monkeypatch.setattr(config, "FILTER_MODE", "off")
    monkeypatch.setattr(config, "QUERY_REWRITE", True)
    monkeypatch.setattr(config, "QUERY_COUNT", 1)
    monkeypatch.setattr(config, "PAGE_CONTEXT", False)
    monkeypatch.setattr(config, "REWRITE_CACHE", None)
    lookup._caches.clear()
    searched = []

    def fake_search(query, **options):
        searched.append(query)
        return []

    found = lookup.find(QUESTION, search_fn=fake_search, ask_fn=FakeAsk("Which company do you mean?"))
    assert searched == [QUESTION]
    assert found.events[0]["queries"] == [QUESTION] and found.events[0]["problem"] == lookup.ASKED_BACK
'''},
    {"path": 'tests/test_log_facts.py',
     "text": r'''"""Turn 1: the log and the trace keep what the search did. No network, no key, no model.

    python -m pytest -q tests\\test_log_facts.py
"""
import contextlib
import io
import logging
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bot.answer import Answer
from monitor import flow, metrics, store, tracing

ROOT = Path(__file__).resolve().parent.parent
LOOKUP = {"stage": "lookup", "queries": ["3M 2018 net income", "3M 2018 revenue"], "whole_pages": 2}


def answer(events=None, hits=None, text="Revenue was 100."):
    return Answer("What was revenue?", text, [{"doc": "A_2022_10K", "page": 3}], True, hits or [], tokens_in=900, tokens_out=60, cost_cents=0.05,
                  seconds=2.0, search_seconds=0.7, calls=1, model="claude-test", role="guest", events=events or [])


@pytest.fixture(autouse=True)
def fresh_warning():
    store._WARNED.clear()


class OldTable:
    """A Supabase table made before turn 1: it refuses a record that has a column it does not know."""

    def __init__(self, reason=None):
        self.reason, self.saved, self.calls = reason, [], 0

    def insert(self, table, record):
        self.calls += 1
        if self.reason:
            raise store.StoreError(self.reason)
        unknown = [name for name in record if name in store.NEW_COLUMNS]
        if unknown:
            raise store.StoreError("HTTP 400: Could not find the '%s' column of 'requests' in the schema cache" % unknown[0])
        self.saved.append(record)
        return {"id": 5}

    def select(self, table, filters=None, order=None, limit=None, columns="*"):
        return []


def test_the_facts_come_from_the_lookup_events_and_the_agent_steps():
    events = [
        LOOKUP,
        {"stage": "agent", "step": 1, "tool": "search_filings", "args": {"query": "3M 2018 capex"}},
        {"stage": "agent", "step": 2, "tool": "read_page", "args": {"doc": "X", "page": 3}},
        {"stage": "lookup", "queries": ["3M 2018 net income"], "whole_pages": 1, "problem": "RuntimeError: x"},
    ]
    facts = store.search_facts(answer(events=events))
    assert facts["queries"] == ["3M 2018 net income", "3M 2018 revenue", "3M 2018 capex"]
    assert facts["whole_pages"] == 3 and facts["search_problem"] == "RuntimeError: x"


def test_the_facts_never_fail_whatever_the_answer_looks_like():
    assert store.search_facts(NS()) == {"queries": [], "whole_pages": 0, "search_problem": ""}
    assert store.search_facts(NS(events=["junk", 3]))["queries"] == []
    assert store.search_facts(NS(events=[{"stage": "lookup", "queries": None, "whole_pages": None}]))["whole_pages"] == 0


def test_at_most_six_search_lines_are_kept_and_each_is_cut():
    events = [{"stage": "lookup", "queries": ["line %d %s" % (number, "x" * 400) for number in range(10)], "whole_pages": 0}]
    facts = store.search_facts(answer(events=events))
    assert len(facts["queries"]) == store.KEEP_QUERIES == 6 and all(len(line) < 310 for line in facts["queries"])


def test_the_request_record_has_the_new_columns():
    saved = store.request_record(answer(events=[LOOKUP], hits=[NS(doc="A", page=1)] * 4))
    assert saved["queries"] == LOOKUP["queries"] and saved["whole_pages"] == 2 and saved["pieces"] == 4
    assert saved["model"] == "claude-test" and saved["calls"] == 1 and saved["search_seconds"] == 0.7 and saved["search_problem"] == ""
    assert set(store.NEW_COLUMNS) <= set(saved)
    assert "RAW" not in str(saved)


def test_a_record_of_a_failed_request_still_has_every_column():
    failed = Answer("q", "Something went wrong.", [], False, [], role="guest", blocked="error:RuntimeError")
    assert set(store.NEW_COLUMNS) <= set(store.request_record(failed))


def test_a_table_without_the_new_columns_still_gets_the_old_ones(caplog):
    table = OldTable()
    with caplog.at_level(logging.WARNING, logger="monitor.store"):
        assert store.log_request(answer(events=[LOOKUP]), client=table) == 5
    assert table.calls == 2 and not set(store.NEW_COLUMNS) & set(table.saved[0]) and table.saved[0]["question"]
    assert "db\\schema.sql" in caplog.text


def test_that_warning_is_said_once():
    table = OldTable()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logging.getLogger("monitor.store").addHandler(handler)
    try:
        store.log_request(answer(), client=table)
        store.log_request(answer(), client=table)
    finally:
        logging.getLogger("monitor.store").removeHandler(handler)
    assert stream.getvalue().count("search columns") == 1


def test_any_other_error_is_not_retried():
    table = OldTable(reason="HTTP 403: permission denied for table requests")
    assert store.log_request(answer(), client=table) is None and table.calls == 1


def test_a_table_with_the_new_columns_gets_everything_in_one_call():
    saved = []

    class NewTable(OldTable):
        def insert(self, table, record):
            self.calls += 1
            saved.append(record)
            return {"id": 9}

    table = NewTable()
    assert store.log_request(answer(events=[LOOKUP]), client=table) == 9 and table.calls == 1 and set(store.NEW_COLUMNS) <= set(saved[0])


def test_the_trace_carries_the_search_lines(monkeypatch):
    seen = {}

    class Run:
        def add_outputs(self, outputs):
            seen["outputs"] = outputs

    @contextlib.contextmanager
    def fake_trace(name, **options):
        yield Run()

    @contextlib.contextmanager
    def fake_context(**options):
        yield

    monkeypatch.setitem(sys.modules, "langsmith", types.SimpleNamespace(trace=fake_trace, tracing_context=fake_context))
    monkeypatch.setattr(tracing, "enabled", lambda: True)
    with tracing.trace(role="guest", mode="plain", question="q", source="eval", tag="t") as span:
        span.finish(answer(events=[LOOKUP]))
    assert seen["outputs"]["queries"] == LOOKUP["queries"] and seen["outputs"]["whole_pages"] == 2
    assert seen["outputs"]["model"] == "claude-test" and seen["outputs"]["calls"] == 1 and seen["outputs"]["cost_cents"] == 0.05


def test_the_command_line_shows_the_search_line_and_no_percent_sign():
    def ask_fn(question, role="guest", mode="plain"):
        return answer(events=[{**LOOKUP, "problem": "the rewrite asked a question back; that line was not searched"}])

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert flow.main(["What was revenue?"], ask_fn=ask_fn) == 0
    text = out.getvalue()
    assert "searched: 3M 2018 net income | 3M 2018 revenue" in text and "asked a question back" in text and "%" not in text


def test_the_weekly_review_shows_what_was_searched():
    item = {"id": 1, "created_at": "2026-11-23T12:00:00+00:00", "role": "guest", "mode": "plain", "why": "random", "question": "q", "answer": "a",
            "citations": [], "seconds": 1, "cost_cents": 0.05}
    assert "Searched: not recorded" in metrics.review_lines([item])
    shown = metrics.review_lines([{**item, "queries": ["3M 2018 net income"], "search_problem": "RuntimeError: x"}])
    assert "Searched: 3M 2018 net income (RuntimeError: x)" in shown


def test_the_schema_adds_every_new_column_and_reloads_the_schema_cache():
    sql = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    for column in store.NEW_COLUMNS:
        assert re.search(r"add column if not exists\s+%s\b" % column, sql), column
    assert "reload schema" in sql
'''},
    {"path": 'tests/test_workflows.py',
     "text": r'''"""Turn 1: the CI and deploy files say what docs\\mlops.md says. No network, no key. Needs PyYAML (skipped without it).

    python -m pytest -q tests\\test_workflows.py
"""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent


def load(rel):
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def triggers(data):
    return data.get("on") or data.get(True)  # YAML 1.1 reads the key "on" as True


def test_the_checks_workflow_has_three_jobs_and_runs_every_night():
    data = load(".github/workflows/checks.yml")
    assert set(data["jobs"]) == {"tests", "deploy", "ping"}
    on = triggers(data)
    assert on["schedule"][0]["cron"].split()[2:] == ["*", "*", "*"], "the ping runs every night, not once a week"
    assert "deploy" in on["push"]["branches-ignore"] and "pull_request" in on and "workflow_dispatch" in on


def test_the_deploy_job_runs_only_after_the_tests_and_only_for_main():
    data = load(".github/workflows/checks.yml")
    job = data["jobs"]["deploy"]
    assert job["needs"] == "tests" and "refs/heads/main" in job["if"] and "push" in job["if"]
    assert job["permissions"] == {"contents": "write"} and data["permissions"] == {"contents": "read"}
    assert "--force" not in str(job["steps"]) and "refs/heads/deploy" in str(job["steps"])


def test_the_tests_job_runs_the_guard_the_tests_and_the_score_check_from_the_light_list():
    steps = load(".github/workflows/checks.yml")["jobs"]["tests"]["steps"]
    commands = [step.get("run", "") for step in steps]
    assert "pip install -r requirements-ci.txt" in commands
    assert "python scripts/guard_commit.py --tracked" in commands and "python -m pytest -q" in commands and "python scripts/check_scores.py" in commands
    assert commands.index("python scripts/guard_commit.py --tracked") < commands.index("python -m pytest -q")


def test_the_workflow_holds_no_key_and_no_claude_call():
    text = (ROOT / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8")
    assert "ANTHROPIC" not in text and "api.anthropic" not in text and text.count("secrets.") == 4


def test_dependabot_watches_the_actions_and_the_libraries():
    data = load(".github/dependabot.yml")
    assert {item["package-ecosystem"] for item in data["updates"]} == {"github-actions", "pip"}
    assert all(item["schedule"]["interval"] == "weekly" for item in data["updates"])


def test_the_light_list_has_what_the_workflow_and_its_tests_need():
    names = {line.strip().lower() for line in (ROOT / "requirements-ci.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}
    assert {"pytest", "pyyaml", "httpx", "anthropic", "qdrant-client", "python-dotenv", "numpy", "pymupdf"} <= names


def test_the_commit_hooks_are_local_and_the_guard_comes_first():
    hooks = load(".pre-commit-config.yaml")["repos"][0]
    assert hooks["repo"] == "local"
    ids = [item["id"] for item in hooks["hooks"]]
    assert ids == ["guard", "quick-tests"] and hooks["hooks"][1]["stages"] == ["pre-push"]
    assert all(item["language"] == "system" for item in hooks["hooks"])
'''},
    {"path": 'tests/test_prove_turn1.py',
     "text": r'''"""Turn 1: the proof script asks nothing without --spend, and with it logs real-looking records with the source "proof". No network.

    python -m pytest -q tests\\test_prove_turn1.py
"""
import contextlib
import io

from bot.answer import Answer
from monitor import store
from scripts import prove_turn1 as proof

PRACTICE = ["Practice question %d?" % number for number in range(1, 11)]
ASKED_BACK = "the rewrite asked a question back; that line was not searched"


def fake_ask(question, role="guest", mode="plain"):
    events = [{"stage": "lookup", "queries": ["3M 2018 net income"], "whole_pages": 2}]
    if question == proof.NO_COMPANY[0]:
        events = [{"stage": "lookup", "queries": [question], "whole_pages": 0, "problem": ASKED_BACK}]
    return Answer(question, "ok", [{"doc": "A", "page": 1}], True, [], cost_cents=0.05, seconds=1.0, role=role, events=events, model="m", calls=1)


def run(*args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = proof.main(list(args), **kwargs)
    return code, out.getvalue()


def test_without_spend_it_says_the_price_and_asks_nothing():
    code, out = run(ask_fn=fake_ask, practice=PRACTICE)
    assert code == 0 and "Nothing was asked" in out and out.startswith("COLAB: no | MODEL: unchanged | CLAUDE COST: about 1.75 cents")
    assert "5 plain and 3 agent" not in out and "10 plain and 3 agent questions" in out
    assert store.get_client().select(store.REQUESTS) == [] and "%" not in out


def test_with_spend_it_asks_13_questions_logs_them_as_proof_and_reads_them_back():
    code, out = run("--spend", ask_fn=fake_ask, practice=PRACTICE)
    records = store.get_client().select(store.REQUESTS)
    assert code == 0 and len(records) == 13 and {item["source"] for item in records} == {"proof"}
    assert sum(1 for item in records if item["mode"] == "agent") == 3
    assert "The log keeps the new columns: 13 of 13" in out and "none. The fix holds on these questions." in out
    assert "note: " + ASKED_BACK in out and "%" not in out


def test_without_the_practice_questions_only_the_five_without_a_company_are_asked():
    code, out = run("--spend", ask_fn=fake_ask, practice=[])
    assert code == 0 and len(store.get_client().select(store.REQUESTS)) == 5


def test_a_search_line_that_asks_back_is_reported():
    def bad(question, role="guest", mode="plain"):
        return Answer(question, "ok", [], True, [], role=role, events=[{"stage": "lookup", "queries": ["Which company do you mean?"], "whole_pages": 0}])

    code, out = run("--spend", ask_fn=bad, practice=[])
    assert "Search lines that read like a question or an apology: 5." in out
'''},
]

NEXT = ["Supabase: open db\\schema.sql, copy the block under 'Turn 1', paste it in the SQL Editor of your project and press Run (once; safe to run twice).",
 'Commit guard on your computer (once): python -m pip install pre-commit   then   pre-commit install --hook-type pre-commit --hook-type pre-push',
 'GitHub secrets for the nightly ping must exist: QDRANT_URL, QDRANT_API_KEY, SUPABASE_URL, SUPABASE_KEY (Settings, Secrets and variables, Actions).',
 'After your first push to main that passes, a branch called deploy appears. In Streamlit Cloud set the app branch to deploy (once). See '
 'docs\\mlops.md.',
 'Look at the change with git diff. Commit and push only when you decide. This patch never pushes.',
 'A search line that was a clarification is now never searched, so scores of questions without a company can move. Re-run the evals before you trust '
 'the old numbers.']

PAID = {'args': ['--spend'],
 'estimate': 'about 1.75 cents',
 'script': 'scripts/prove_turn1.py',
 'what': '5 questions with no company, 5 practice questions in plain mode and 3 in agent mode; then it reads the log back and checks the new columns'}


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
