"""Shared test setup. No test may write to the real data\\logs folder or send a trace to LangSmith."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from monitor import store  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_monitor(tmp_path, monkeypatch):
    """Every test logs into its own empty folder, has tracing switched off and searches Qdrant (never Postgres, whatever .env says)."""
    store.set_client(store.FileClient(tmp_path / "monitor_logs"))
    store.reset_tally()
    monkeypatch.setattr(config, "LANGSMITH_API_KEY", None, raising=False)
    monkeypatch.setattr(config, "SEARCH_BACKEND", "qdrant", raising=False)  # turn 4: a test reaches Postgres only when it asks for the pgvector backend
    yield
    store.set_client(None)
