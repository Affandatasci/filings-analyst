"""Turn 13: the deploy prep. Exact versions in requirements.txt, the line for the spaCy model, the warm-up call, and the words in the README and the docs.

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
