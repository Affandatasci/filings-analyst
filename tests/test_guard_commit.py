"""Turn 1: the guard stops what must never reach Git. No network, no key.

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
