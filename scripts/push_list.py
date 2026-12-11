"""Turn 5: the push list. It says what is changed and not yet in Git, sorted by turn, and what the commit guard would stop. It only reads.

    python scripts\\push_list.py              the list
    python scripts\\push_list.py --commands   the same, and the Git commands you could run (they are only printed, never run)

It never runs git add, git commit or git push: those are yours. It refuses to run when the top folder of Git is not this project, so it can
never describe the parent folder VS_Code_RAG by mistake. The checks of the commit guard (scripts\\guard_commit.py) are used as they are.
It costs nothing and makes no network call.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import guard_commit  # noqa: E402

FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
READ_ONLY_GIT = ("rev-parse", "status", "ls-files")  # the only Git commands this file ever runs
KNOWN_ROOT_FILES = ("config.py", "README.md", "env.example", "requirements.txt", "requirements-ci.txt", ".gitignore", ".pre-commit-config.yaml")
LINE_LIMIT = 700  # characters of one printed git add line
MARK = {"ok": "fine", "check": "LOOK", "stop": "STOP"}  # how a verdict is shown


def git(arguments, root=ROOT):
    """The output of one read only Git command. Anything that could change the repository is refused here, before it can run."""
    if not arguments or arguments[0] not in READ_ONLY_GIT:
        raise ValueError("this script only reads: refused git " + " ".join(str(item) for item in arguments[:1]))
    done = subprocess.run(["git"] + list(arguments), cwd=str(root), capture_output=True, check=True)
    return done.stdout.decode("utf-8", errors="replace")


def toplevel(root=ROOT):
    return Path(git(["rev-parse", "--show-toplevel"], root).strip()).resolve()


def changes(root=ROOT):
    """[(code, path)] of what Git sees as changed or new: code is 'new', 'changed' or 'deleted'. Ignored files are not listed by Git."""
    found = []
    items = [item for item in git(["status", "--porcelain=v1", "-z", "-uall"], root).split("\0") if item]
    skip = False
    for item in items:
        if skip:  # the old name that follows a rename or a copy
            skip = False
            continue
        code, path = item[:2], item[3:]
        if "R" in code or "C" in code:
            skip = True
        if code == "??" or "A" in code:
            found.append(("new", path))
        elif "D" in code:
            found.append(("deleted", path))
        else:
            found.append(("changed", path))
    return found


def manifests(root=ROOT):
    """{turn: {'modified': [...], 'created': [...]}} from the backups of the patch files (.patches_backup\\turnN\\manifest.json)."""
    found = {}
    for folder in sorted(Path(root, ".patches_backup").glob("turn*")):
        number = re.fullmatch(r"turn(\d+)", folder.name)
        if not number or not (folder / "manifest.json").is_file():
            continue
        try:
            data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found[int(number.group(1))] = {"modified": list(data.get("modified", [])), "created": list(data.get("created", []))}
    return found


def turn_title(number, root=ROOT):
    try:
        for line in Path(root, "patches", f"apply_turn{number}.py").read_text(encoding="utf-8").splitlines()[:60]:
            found = re.match(r"TITLE = (['\"])(.*)\1\s*$", line)
            if found:
                return found.group(2)
    except OSError:
        pass
    return f"turn {number}"


def verdict(path, code="new", root=ROOT):
    """('stop', why) when the commit guard would stop it, ('check', why) when it is your call, otherwise ('ok', ''). A deleted file is always fine."""
    if code == "deleted":
        return "ok", ""
    problems = guard_commit.check_file(path, root)
    if problems:
        return "stop", problems[0].split(": ", 1)[-1][:150]
    name = path.replace("\\", "/")
    if code == "new" and "/" not in name and name.endswith(".py") and name not in KNOWN_ROOT_FILES and not name.startswith("apply_"):
        return "check", "a new script in the project folder itself; move it into db or scripts, or leave it out"
    return "ok", ""


def cost_note(root=ROOT):
    """A sentence when the cost in the README is not the cost in the ledger any more, otherwise an empty text."""
    try:
        cents = float(json.loads(Path(root, "data", "ledger.json").read_text(encoding="utf-8"))["cents"])
        said = re.search(r"has cost ([0-9]+(?:\.[0-9]+)?) US cents", Path(root, "README.md").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if said and abs(float(said.group(1)) - cents) >= 0.3:
        return f"The README says {said.group(1)} US cents, the ledger says {cents:.1f}. Change the number in the README before you push."
    return ""


def groups(found, made, root=ROOT):
    """[(title, [(code, path)])]: each changed file under the first turn that lists it, then the rest."""
    by_path = {path: code for code, path in found}
    taken, result = set(), []
    for number in sorted(made):
        own_patch = [f"patches/apply_turn{number}.py"]  # the patch file belongs to its turn
        listed = [path for path in made[number]["modified"] + made[number]["created"] + own_patch if path in by_path and path not in taken]
        taken.update(listed)
        if listed:
            result.append((f"Turn {number}: {turn_title(number, root)}", [(by_path[path], path) for path in sorted(listed)]))
    rest = [(code, path) for code, path in found if path not in taken]
    if rest:
        result.append(("Other changes (not made by a patch file)", sorted(rest, key=lambda item: item[1])))
    return result


def add_lines(paths):
    """git add lines with each path in double quotes (PowerShell safe), cut so that no line gets too long."""
    lines, current = [], []
    for path in paths:
        if current and len(" ".join(current)) + len(path) > LINE_LIMIT:
            lines.append("git add " + " ".join(current))
            current = []
        current.append('"' + path + '"')
    if current:
        lines.append("git add " + " ".join(current))
    return lines


def main(argv=None, root=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="What is changed and not in Git yet, by turn, and what the commit guard would stop (reads only).")
    parser.add_argument("--commands", action="store_true", help="also print the Git commands (they are only printed, never run)")
    parser.add_argument("--root", default=str(ROOT), help="the project folder (default: the folder above scripts)")
    args = parser.parse_args(argv)
    root = Path(root or args.root).resolve()
    print(FLAGS)
    try:
        top = toplevel(root)
    except (OSError, subprocess.CalledProcessError):
        print("Git could not be asked here. Is Git installed, and is this folder a Git repository?")
        return 2
    if os.path.normcase(str(top)) != os.path.normcase(str(root)):  # on Windows C: and c: are the same folder
        print("Stop: the top folder of Git is " + str(top) + ", not this project (" + str(root) + "). I will not describe a different repository.")
        return 2
    found = changes(root)
    if not found:
        print("Nothing is changed. There is nothing to push.")
        return 0
    judged = {path: verdict(path, code, root) for code, path in found}
    stop = [path for path, (kind, _) in judged.items() if kind == "stop"]
    look = [path for path, (kind, _) in judged.items() if kind == "check"]
    ready = {path for path, (kind, _) in judged.items() if kind == "ok"}
    made = manifests(root)
    print("Project: " + str(root))
    print(f"{len(found)} changed or new files: {len(ready)} fine, {len(look)} for you to look at, {len(stop)} that the guard would stop.")
    for title, listed in groups(found, made, root):
        print("")
        print(title)
        for code, path in listed:
            kind, why = judged[path]
            print(f"  {code:<8} {MARK[kind]:<6} {path}" + (("   <- " + why) if why else ""))
    note = cost_note(root)
    if note:
        print("")
        print("Number to fix: " + note)
    if stop:
        print("")
        print("Do not add the STOP files. The guard blocks them on purpose (keys, PDFs, question files, saved runs, big files). If one is a mistake, move it out of the folder.")
    if args.commands:
        print("")
        print("Commands you could run, one turn at a time. Nothing below was run. Look at git diff first.")
        print("A file that several turns changed is listed once, under the first of them, and git add takes the whole file.")
        for title, listed in groups(found, made, root):
            paths = [path for code, path in listed if path in ready and code != "deleted"]
            gone = [path for code, path in listed if code == "deleted" and judged[path][0] == "ok"]
            if not paths and not gone:
                continue
            print("")
            print("# " + title)
            for line in add_lines(paths + gone):
                print(line)
            print('git commit -m "' + title.replace('"', "") + '"')
        print("")
        print("Push only when you have decided to: git push. This script never pushes.")
    else:
        print("")
        print("To see the Git commands for each turn: python scripts\\push_list.py --commands (they are printed, never run).")
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
