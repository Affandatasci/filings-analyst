# What runs when (turn 1)

Everything here is free and never calls Claude.

| When | What runs | Where |
|---|---|---|
| Before each commit | the guard: no key, PDF, FinanceBench question file or file over 3 MB goes into Git | your computer (pre-commit) |
| Before each push | the tests | your computer (pre-commit) |
| Each push and pull request | the guard on every tracked file, the tests, the score check | GitHub Actions, job `tests` |
| After a push to main that passed | the `deploy` branch moves to that commit | GitHub Actions, job `deploy` |
| Every night | one ping to Qdrant and one to Supabase, so the free projects stay awake | GitHub Actions, job `ping` |
| Every week | GitHub opens a pull request when a newer version of a GitHub Action or of a pinned library exists | Dependabot |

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
5. The settings of the Streamlit app, the names for the Secrets box and what to check after the first start: `docs/deploy.md`.

## Good to know

- The deploy job only moves the branch forward (no force). If you ever rewrite the history of main, delete the `deploy` branch
  on GitHub and push again.
- Dependabot can only bump a library that has a version number in `requirements.txt`. Since turn 13 the libraries there have exact
  versions, so it watches them and the GitHub Actions. To pin a new library, run `python -m pip freeze` to see the version you have
  and write it as, for example, `anthropic==1.2.3`. A pull request then appears each week and the checks run on it.
- The guard looks for: a key or token typed into a file, a `.env` file, a PDF, the FinanceBench question and case files,
  saved run results, notebooks, model weights, backups made by the patch files, and any file over 3 MB.
  A line that has to stay can carry `guard: ok` in a comment. `git commit --no-verify` skips the hooks once.
- Every patch file in `patches\` backs up what it changes in `.patches_backup\` and can be undone with `--undo`.
