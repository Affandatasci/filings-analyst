# Putting the app on Streamlit Community Cloud (turn 13)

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
