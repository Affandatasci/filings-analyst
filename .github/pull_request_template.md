## What changed

(one or two plain sentences)

## Checks before merging

- [ ] `python -m pytest -q` passes on my computer
- [ ] No key, PDF, FinanceBench question or case file is in this change (`python scripts/guard_commit.py --staged`)
- [ ] If the answers of the bot changed: the scores were checked (`python scripts/check_scores.py`)
