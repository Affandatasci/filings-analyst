#!/usr/bin/env python3
# apply_turn13.py: Deploy prep: exact versions in requirements.txt, the spaCy model line and a warm-up call
#
# Put this file in the patches folder inside filings_analyst. Run it from the project folder:
#     python patches\apply_turn13.py              apply the patch (tests run before and after, old files are backed up)
#     python patches\apply_turn13.py --check      say what would change, write nothing
#     python patches\apply_turn13.py --undo       put everything back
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
TURN = 13
TITLE = 'Deploy prep: exact versions in requirements.txt, the spaCy model line and a warm-up call'
INTRO = ['1. requirements.txt: the 16 libraries get an exact version (==), the versions of your venv ai_env_evals, where the tests pass. One more line '
 'installs the small spaCy model (en-core-web-sm 3.8.0) on the host, for the privacy check.',
 '2. monitor\\warmup.py (new) and app\\streamlit_app.py: when the setting WARM_UP is 1 in the Secrets box of the app, the app loads the embedding '
 'model, the privacy check and the Qdrant connection once when it starts, behind a spinner. It is off by default, so your laptop and the tests do '
 'not change.',
 '3. config.py: one line, the setting WARM_UP.',
 '4. docs\\deploy.md (new): the Streamlit settings, the names for the Secrets box (no values) and what to check after the first start. README.md, '
 'docs\\mlops.md and .github\\dependabot.yml say that the versions are pinned now.',
 '5. tests\\test_db_layer.py: one test read the lines of requirements.txt whole, so it would fail on sqlalchemy==2.1.10. It now reads the name '
 'before the ==.',
 '6. tests\\test_deploy_prep.py (new): tests for all of this. This patch makes no Claude call, downloads nothing, installs nothing and never pushes.']

REQUIRES = [
    ('requirements.txt', r'''greenlet''', 'Turn 13 needs turn 12 first: requirements.txt does not list greenlet. Run python patches\\apply_turn12.py first (and the turns before it).'),
    ('app/streamlit_app.py', r'''def main():''', 'Turn 13 needs the chat page of the app: app\\streamlit_app.py is not the file I tested against.'),
    ('config.py', r'''SHOW_QUESTIONS''', 'Turn 13 needs config.py of turn 4 or later: SHOW_QUESTIONS is missing.'),
    ('docs/mlops.md', r'''Dependabot''', 'Turn 13 needs docs\\mlops.md of turn 1: it is missing.'),
]

EDITS = [
    {"id": 'config: the WARM_UP setting', "path": 'config.py',
     "old": r'''SHOW_QUESTIONS = _secret("SHOW_QUESTIONS") == "1"  # the dashboard lists what visitors typed only when this is set (your laptop), never on the public page
''',
     "new": r'''SHOW_QUESTIONS = _secret("SHOW_QUESTIONS") == "1"  # the dashboard lists what visitors typed only when this is set (your laptop), never on the public page
WARM_UP = _secret("WARM_UP") == "1"  # turn 13: the public app loads its models once when it starts (monitor/warmup.py). Set WARM_UP = "1" in the Secrets box. Off on your laptop and in the tests
'''},
    {"id": 'app: warm up once when the setting is on', "path": 'app/streamlit_app.py',
     "old": r'''def main():
    pages = [
''',
     "new": r'''@st.cache_resource(show_spinner=False)
def warm_up_once():
    """Turn 13: the heavy parts load once for the whole server, not once for each visitor (monitor/warmup.py)."""
    from monitor import warmup

    return warmup.warm_up()


def main():
    if config.WARM_UP:  # turn 13: switched on by WARM_UP = "1" in the Secrets box of the public app
        with st.spinner("Starting up: loading the models once. This takes about a minute and only happens after the app has been asleep ..."):
            warm_up_once()
    pages = [
'''},
    {"id": 'test of the db layer: read the names before ==', "path": 'tests/test_db_layer.py',
     "old": r'''        listed = {line.strip().lower() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()}
''',
     "new": r'''        listed = {line.strip().lower().split("==")[0] for line in (ROOT / name).read_text(encoding="utf-8").splitlines()}  # turn 13: requirements.txt has exact versions
'''},
    {"id": 'README: the libraries are pinned', "path": 'README.md',
     "old": r'''The libraries are not pinned to versions yet, so the pip part has little to compare until they are.''',
     "new": r'''The libraries in `requirements.txt` are pinned to exact versions (turn 13), so the pip part can open a pull request when a newer version exists.'''},
    {"id": 'README: honest limit about the deploy', "path": 'README.md',
     "old": r'''- It is not deployed yet. Before it goes live I still need to pin the package versions in `requirements.txt` and add a warm-up call.
''',
     "new": r'''- It is not deployed yet. The package versions are pinned and the app can load its models when it starts (the setting `WARM_UP`, see `docs\deploy.md`). I have not yet watched it run on the free Streamlit host, so its memory use, its sleep after a quiet time and the money limits there are untested.
'''},
    {"id": 'README: the monitor folder', "path": 'README.md',
     "old": r'''- `monitor/` the request log and demo limits, traces, daily numbers and alerts, chart data for the dashboard
''',
     "new": r'''- `monitor/` the request log and demo limits, traces, daily numbers and alerts, chart data for the dashboard, the warm-up at start (`warmup.py`)
'''},
    {"id": 'README: the docs folder', "path": 'README.md',
     "old": r'''- `docs/` how the checks and the deploy branch work (`mlops.md`)
''',
     "new": r'''- `docs/` how the checks and the deploy branch work (`mlops.md`), how to put the app on Streamlit Community Cloud (`deploy.md`)
'''},
    {"id": 'mlops: Dependabot in the table', "path": 'docs/mlops.md',
     "old": r'''| Every week | GitHub opens a pull request when a newer version of a GitHub Action exists | Dependabot |
''',
     "new": r'''| Every week | GitHub opens a pull request when a newer version of a GitHub Action or of a pinned library exists | Dependabot |
'''},
    {"id": 'mlops: pointer to deploy.md', "path": 'docs/mlops.md',
     "old": r'''   From then on a push that fails the checks never reaches the public page.
''',
     "new": r'''   From then on a push that fails the checks never reaches the public page.
5. The settings of the Streamlit app, the names for the Secrets box and what to check after the first start: `docs/deploy.md`.
'''},
    {"id": 'mlops: Dependabot and pinned libraries', "path": 'docs/mlops.md',
     "old": r'''- Dependabot can only bump a library that has a version number in `requirements.txt`. Yours have none, so today it watches the
  GitHub Actions. To watch a library, pin it (run `python -m pip freeze` to see the versions you have), for example `anthropic==1.2.3`.
  A pull request then appears each week and the checks run on it.
''',
     "new": r'''- Dependabot can only bump a library that has a version number in `requirements.txt`. Since turn 13 the libraries there have exact
  versions, so it watches them and the GitHub Actions. To pin a new library, run `python -m pip freeze` to see the version you have
  and write it as, for example, `anthropic==1.2.3`. A pull request then appears each week and the checks run on it.
'''},
    {"id": 'dependabot.yml: the comment', "path": '.github/dependabot.yml',
     "old": r'''# Note: for Python libraries it can only bump a library that has a version number in requirements.txt (yours have none yet),
# so today it watches the versions of the GitHub Actions. docs/mlops.md says how to pin a library.
''',
     "new": r'''# Note: for Python libraries it can only bump a library that has a version number in requirements.txt. Since turn 13 they have one,
# so it watches the libraries and the versions of the GitHub Actions. docs/mlops.md says how to pin a library.
'''},
]

APPENDS = [
]

REPLACES = [
    {"id": 'requirements.txt: exact versions and the spaCy model', "path": 'requirements.txt', "old_sha": '63104bcd64c016608eeb254d317d1dbc60aa026a2480cf45c29532d89eaafa03',
     "text": r'''python-dotenv==1.2.4
anthropic==2.17.0
qdrant-client==1.20.0
pymupdf==2.2
sentence-transformers==6.3.0

pytest==9.2.0
streamlit==1.68.0
presidio-analyzer==2.2.366
spacy==3.8.18

httpx==0.29.0
langsmith==0.16.8

sqlalchemy==2.1.10
psycopg2-binary==2.9.13

# turn 12: Alembic (migrations) and asyncpg with greenlet (async SQLAlchemy)
alembic==1.20.1
asyncpg==0.32.0
greenlet==3.5.6

# turn 13: the exact versions above are the ones of the venv ai_env_evals, where the tests pass. The libraries that these pull in (torch, numpy and so on) are not pinned.
# turn 13: the small English model of spaCy, for the privacy check. Version 3.8.0 is made for spaCy 3.8.
en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
'''},
]

NEW_FILES = [
    {"path": 'monitor/warmup.py',
     "text": r'''"""Turn 13: load the heavy parts once, when the public app starts, so that the first visitor does not wait.

A free Streamlit host starts the app cold. The first question then has to load the embedding model (about 130 MB, downloaded the first
time), the small spaCy model of the privacy check and the connection to Qdrant, and that takes about a minute. warm_up() does those three
things up front. The page calls it once for the whole server (st.cache_resource) behind a spinner.

It runs only when config.WARM_UP is true, that is, when the Secrets box of the app holds  WARM_UP = "1" . So your laptop and the tests never
load a model or download anything because of this file. Nothing here calls Claude and nothing here costs money.
A step that fails is reported and skipped, and warm_up never raises: the app then starts as it did before, only slower at the first question.
Every step prints one line, so the log of the app (Manage app, on Streamlit) shows what happened.
"""
import time

import config


def _embedding_model():
    """Load the embedding model of the search by embedding one short text. The first time on a host this downloads the model."""
    from ingest import embed

    embed.embed_texts(["warm up"])
    return "loaded " + str(config.EMBED_MODEL)


def _privacy_check():
    """Load Presidio and the small spaCy model. When they are missing the pattern layers stay on, so that is a note and not a failure."""
    from security import pii

    ready, why = pii.presidio_status()
    return "ready" if ready else "off, the pattern layers stay on (" + why + ")"


def _qdrant():
    """One read of the list of collections, to open the connection. It writes nothing and asks Claude nothing."""
    if not (getattr(config, "QDRANT_URL", None) and getattr(config, "QDRANT_API_KEY", None)):
        return "skipped, no Qdrant keys"
    from retrieval import search

    search.get_client().get_collections()
    return "connected"


STEPS = (("embedding model", _embedding_model), ("privacy check", _privacy_check), ("Qdrant", _qdrant))


def warm_up(steps=None):
    """Run every step. Returns a list of {"step", "ok", "seconds", "note"}. It never raises."""
    results = []
    for name, step in STEPS if steps is None else steps:
        started = time.time()
        try:
            note, ok = step(), True
        except Exception as err:  # noqa: BLE001 - a failed step must not stop the app from starting
            note, ok = f"{type(err).__name__}: {str(err)[:120]}", False
        seconds = round(time.time() - started, 1)
        print(f"warm-up: {name}: {'ok' if ok else 'FAILED'} in {seconds} s ({note})", flush=True)
        results.append({"step": name, "ok": ok, "seconds": seconds, "note": note})
    return results
'''},
    {"path": 'docs/deploy.md',
     "text": r'''# Putting the app on Streamlit Community Cloud (turn 13)

Free. Nothing here calls Claude. The app is not online until you do the steps in "On Streamlit" by hand, and this file does not change that.

## What the repo gives you

- `requirements.txt` has exact versions, the ones in the venv where the tests pass (`ai_env_evals`). The host installs what the tests ran with, and Dependabot opens a pull request each week when a newer version exists. The libraries that these pull in (torch, numpy and so on) are not pinned. The light list of the checks, `requirements-ci.txt`, has no numbers on purpose.
- One more line in `requirements.txt` installs the small English model of spaCy (`en-core-web-sm`, version 3.8.0, made for spaCy 3.8). Without it the privacy check switches Presidio off and only the pattern layers stay on.
- The setting `WARM_UP` (`monitor/warmup.py`). When the Secrets box holds `WARM_UP = "1"`, the app loads the embedding model, the privacy check and the Qdrant connection once, when it starts, behind a spinner. Without it the first question loads them and takes about a minute. It is off on your laptop and in the tests. Each step prints a line such as `warm-up: Qdrant: ok in 0.4 s (connected)` in the log of the app.
- The branch `deploy`: GitHub moves it to a commit only after the checks of that commit pass (`docs/mlops.md`).

## On Streamlit

Sign in at share.streamlit.io with GitHub and create a new app from a GitHub repository. The names of the buttons can change, so read the screen. The values:

- Repository: `Affandatasci/filings-analyst`
- Branch: `deploy`
- Main file path: `app/streamlit_app.py`
- Python version (Advanced settings): the venv of the tests uses Python 3.13 (see `ai_env_evals\pyvenv.cfg`). Pick the same one if the list offers it. The version cannot be changed after the app exists without deleting the app and making it again.

## The Secrets box (names only, you type the values yourself)

One `NAME = "value"` per line. Never put a value in a file of the project.

- Needed: `ANTHROPIC_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`
- Recommended: `SUPABASE_URL`, `SUPABASE_KEY`. The request log, and with it the money limits of the public demo, are read from Supabase. Without them the log is two files on the host that can be lost when the app restarts, so the limits would start again from zero.
- Optional: `LANGSMITH_API_KEY` (traces)
- Set `WARM_UP = "1"`
- Leave `SHOW_QUESTIONS` out: with it the dashboard would list what visitors typed.

## After the first start

1. Open the log of the app and look for the `warm-up:` lines. A line that says FAILED names the step.
2. Ask one normal question and one attack, and check that the attack is stopped by a safety check.
3. Look at your Claude spend in Anthropic's console. The public demo stops at 2 cents a day and 15 cents in all, and the bot itself stops at 90 cents of the 1 dollar budget. Those limits have not been tried on this host yet.

## Not tested yet

- Memory. A free host has little, and torch with the embedding model is heavy. If the app is killed or the install fails, the first thing to try is a smaller torch (the CPU build).
- Sleep. A free app goes to sleep after a quiet time and wakes up slowly, and a wake-up runs the warm-up again.
- Whether the three money limits hold on a host where the disk is lost at a restart.
'''},
    {"path": 'tests/test_deploy_prep.py',
     "text": r'''"""Turn 13: the deploy prep. Exact versions in requirements.txt, the line for the spaCy model, the warm-up call, and the words in the README and the docs.

No network, no key, no model: the warm-up is tested with small fakes and the page tests use Streamlit's own test runner. Run from the project folder:
    python -m pytest -q tests/test_deploy_prep.py
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from monitor import warmup  # noqa: E402

LIBRARIES = (
    "python-dotenv", "anthropic", "qdrant-client", "pymupdf", "sentence-transformers", "pytest", "streamlit", "presidio-analyzer", "spacy",
    "httpx", "langsmith", "sqlalchemy", "psycopg2-binary", "alembic", "asyncpg", "greenlet",
)
MODEL_URL = "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"


def text_of(*parts):
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def requirement_lines(name="requirements.txt"):
    lines = [line.strip() for line in text_of(name).splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


# ---------- requirements.txt ----------

def test_every_library_has_an_exact_version_and_none_is_missing():
    libraries = [line for line in requirement_lines() if " @ " not in line]
    for line in libraries:
        assert re.fullmatch(r"[A-Za-z0-9._\-]+==[0-9][A-Za-z0-9.+\-]*", line), f"not an exact version: {line}"
    assert {line.split("==")[0].lower() for line in libraries} == set(LIBRARIES)


def test_the_spacy_model_has_one_line_and_its_version_goes_with_spacy():
    model = [line for line in requirement_lines() if " @ " in line]
    assert model == [f"en-core-web-sm @ {MODEL_URL}"]
    spacy = [line for line in requirement_lines() if line.startswith("spacy==")]
    assert len(spacy) == 1 and spacy[0].startswith("spacy==3.8."), "the model 3.8.0 is made for spaCy 3.8"


def test_the_light_list_of_the_checks_stays_without_version_numbers():
    assert not [line for line in requirement_lines("requirements-ci.txt") if "==" in line]


# ---------- the warm-up ----------

def test_the_warm_up_is_a_setting_and_off_in_the_tests():
    assert isinstance(config.WARM_UP, bool)
    assert '_secret("WARM_UP") == "1"' in text_of("config.py")


def test_warm_up_runs_every_step_in_order_and_reports_it():
    results = warmup.warm_up(steps=(("a", lambda: "one"), ("b", lambda: "two")))
    assert [item["step"] for item in results] == ["a", "b"] and all(item["ok"] for item in results)
    assert [item["note"] for item in results] == ["one", "two"] and all(isinstance(item["seconds"], float) for item in results)


def test_a_failing_step_is_reported_and_the_next_steps_still_run(capsys):
    def boom():
        raise RuntimeError("no network")

    results = warmup.warm_up(steps=(("a", boom), ("b", lambda: "fine")))
    assert results[0]["ok"] is False and "RuntimeError: no network" in results[0]["note"]
    assert results[1]["ok"] is True
    assert "warm-up: a: FAILED" in capsys.readouterr().out


def test_the_default_steps_are_the_three_named_ones():
    assert [name for name, _ in warmup.STEPS] == ["embedding model", "privacy check", "Qdrant"]


def test_the_embedding_step_embeds_one_short_text(monkeypatch):
    from ingest import embed

    seen = []
    monkeypatch.setattr(embed, "embed_texts", lambda texts, model=None: seen.append(list(texts)) or [[0.0]])
    assert warmup._embedding_model().startswith("loaded ") and seen == [["warm up"]]


def test_the_privacy_step_says_when_presidio_is_off_and_when_it_is_ready(monkeypatch):
    from security import pii

    monkeypatch.setattr(pii, "presidio_status", lambda: (False, "OSError: model missing"))
    note = warmup._privacy_check()
    assert note.startswith("off, the pattern layers stay on") and "model missing" in note
    monkeypatch.setattr(pii, "presidio_status", lambda: (True, ""))
    assert warmup._privacy_check() == "ready"


def test_the_qdrant_step_is_skipped_without_keys_and_reads_the_collections_with_keys(monkeypatch):
    from retrieval import search

    monkeypatch.setattr(config, "QDRANT_URL", None, raising=False)
    monkeypatch.setattr(search, "get_client", lambda: pytest.fail("no key, so no client"))
    assert warmup._qdrant() == "skipped, no Qdrant keys"
    calls = []
    monkeypatch.setattr(config, "QDRANT_URL", "x", raising=False)
    monkeypatch.setattr(config, "QDRANT_API_KEY", "x", raising=False)
    monkeypatch.setattr(search, "get_client", lambda: NS(get_collections=lambda: calls.append("get_collections") or []))
    assert warmup._qdrant() == "connected" and calls == ["get_collections"]


# ---------- the page ----------

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

CHAT = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture
def page(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"):
        monkeypatch.setattr(config, name, "x")
    streamlit.cache_resource.clear()
    calls = []
    monkeypatch.setattr(warmup, "warm_up", lambda *args, **kwargs: calls.append("warm_up") or [])
    yield calls
    streamlit.cache_resource.clear()


def test_the_page_does_not_warm_up_when_the_setting_is_off(page, monkeypatch):
    monkeypatch.setattr(config, "WARM_UP", False, raising=False)
    at = AppTest.from_file(CHAT, default_timeout=30).run()
    assert not at.exception and at.title[0].value == "Filings Analyst" and page == []


def test_the_page_warms_up_once_for_the_whole_server_when_the_setting_is_on(page, monkeypatch):
    monkeypatch.setattr(config, "WARM_UP", True, raising=False)
    at = AppTest.from_file(CHAT, default_timeout=30).run()
    assert not at.exception and at.title[0].value == "Filings Analyst" and page == ["warm_up"]
    at.run()  # a second visit to the page, and a second visitor, must not load everything again
    other = AppTest.from_file(CHAT, default_timeout=30).run()
    assert not other.exception and page == ["warm_up"]


# ---------- the words ----------

def test_the_readme_says_the_versions_are_pinned_and_is_still_honest_about_the_deploy():
    readme = text_of("README.md")
    assert "are not pinned to versions yet" not in readme and "I still need to pin" not in readme
    assert "WARM_UP" in readme and "deploy.md" in readme and "untested" in readme
    assert "Not deployed yet" in readme


def test_the_deploy_doc_names_the_settings_and_the_secret_names_but_no_value():
    doc = text_of("docs", "deploy.md")
    for name in ("deploy", "app/streamlit_app.py", "Affandatasci/filings-analyst", "WARM_UP", "ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "SUPABASE_URL", "SUPABASE_KEY"):
        assert name in doc, name
    assert not re.search(r"(KEY|URL)\s*=\s*\"[^\"]{12,}\"", doc), "the doc names the settings and never shows a value"


def test_the_new_text_keeps_to_the_house_rules():
    for rel in ("docs/deploy.md", "monitor/warmup.py"):
        text = text_of(*rel.split("/"))
        assert chr(37) not in text and chr(0x2014) not in text and chr(0x2013) not in text, rel  # no percent sign, no long dash, no short dash
        assert not re.search(r"\brows?\b", text, re.IGNORECASE), rel
        assert text.isascii(), rel


def test_the_dependabot_and_mlops_notes_no_longer_say_the_libraries_have_no_version():
    assert "have none" not in text_of("docs", "mlops.md") and "yours have none yet" not in text_of(".github", "dependabot.yml")
'''},
]

NEXT = ['Do not push yet. Paste this whole window into the chat. If it says RESULT: turn 13 applied. No new test failures., I give you the three git lines '
 '(git add, git commit, git push).',
 'The Streamlit settings and the names of the Secrets are in docs\\deploy.md. You type the values yourself, nowhere else.',
 'To put every file back as it was:  python patches\\apply_turn13.py --undo']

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
