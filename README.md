# ml-training-review

## What it does
Reads the training and evaluation code of a supervised model, without running it, and returns a one-page report of anything that makes the reported results look better than they really are. Each finding comes with a fix and, when the problem sits on one line, that line and a quote the script has checked.

## When to use it
Before you, or anyone else, relies on a model's scores: classification, regression or forecasting, any technique, in a Jupyter notebook or a `.py` file.

## When not to use it
Not for R or other non-Python code, EDA, clustering, reinforcement learning or LLM prompting; it stops and says so. Not as an automatic gate that approves models, because every finding needs a person to confirm it. Not to measure how good a model is: it judges whether the reported numbers can be trusted, not the numbers themselves. Not for serving code that has no training in it.

## How to run it
Install once by cloning this repo into your personal skills folder (for Claude Code use `$HOME/.claude/skills/ml-training-review`; `git pull` in that folder gets updates):
```shell
git clone https://github.com/alexluval-kaleris/ml-training-review "$HOME/.copilot/skills/ml-training-review"
```
Then open a new session in the project folder and ask: `Use the ml-training-review skill on notebooks/train.ipynb`. It runs on its own; a 1,000-line notebook took about 10 minutes.

In the report, `train.ipynb:C4:L38` means the 4th code cell (markdown cells are not counted), line 38. FAIL means at least one HIGH finding. CHECK means the code alone can't settle it: the item is listed under "Needs your check" with a two-minute way to check it. Tick "Accept?" for each finding you agree with.

## What it needs
Copilot CLI or Claude Code, git with read access to this repo, Python 3.8 or newer on the PATH (standard library only, so the project's environment isn't needed) and the code on disk. No data access. It never runs or edits your code, and it writes its files outside your project (the system temp folder by default).

## Known limits
It reads code, not data or cell outputs, so questions about the data stay open until you check them. It follows local imports and `%run` files two levels deep, but not earlier notebooks, saved datasets or installed packages; anything that depends on them is marked CHECK. The automatic scan knows pandas, scikit-learn, XGBoost, LightGBM, CatBoost, Prophet and Optuna; with PyTorch, Keras, Spark or SQL the review rests on the agent's reading alone. When the code shows no IDs, groups or dates, it assumes independent rows and asks you to confirm. So far it has been tested on one real forecasting notebook, on test notebooks with planted mistakes, and by fresh AI sessions, twice each, on a classification script (all 7 planted mistakes found both times) and a clustering notebook (refused as out of scope both times).
