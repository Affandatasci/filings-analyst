"""Turn 1: the CI and deploy files say what docs\\mlops.md says. No network, no key. Needs PyYAML (skipped without it).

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


def test_the_checks_workflow_has_its_jobs_and_runs_every_night():
    data = load(".github/workflows/checks.yml")
    assert set(data["jobs"]) == {"tests", "deploy", "ping", "pgvector"}  # turn 3 added the pgvector job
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


def test_the_pgvector_job_is_apart_from_the_deploy_and_uses_the_pgvector_image():
    data = load(".github/workflows/checks.yml")
    job = data["jobs"]["pgvector"]
    assert job["services"]["postgres"]["image"].startswith("pgvector/pgvector")
    assert job["continue-on-error"] is True and data["jobs"]["deploy"]["needs"] == "tests"
    assert any("tests/test_pgvector.py" in step.get("run", "") for step in job["steps"])
    assert "TEST_DATABASE_URL" in job["env"]
