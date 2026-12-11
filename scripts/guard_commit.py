"""Turn 1: the guard. It stops a commit (or a push, on GitHub) that carries something that must never reach Git.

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
