---
name: ml-training-review
description: 'Static methodological review of ML training/validation code (Jupyter notebook or .py) for any supervised model: classification, regression or forecasting, any technique. Covers preprocessing, leakage, split logic, validation, tuning, test-set hygiene, baseline, metrics, overfitting, reproducibility, train/serve consistency, error analysis. Rules for grouped or time-ordered data (lags, horizons, future inputs) apply only when the data is like that. Use when the user says "review this model/notebook", "ML review", "check my training code", "is this validation correct", "ml-training-review". A script does the mechanical part (code dump with citable line numbers, heuristic scan, quote verification); the agent does the judgment. Output: one-page report with verdicts per area and at most 10 findings, each with file:cell:line, verbatim quote and fix. Never executes the code. Not for EDA, unsupervised models or non-Python code.'
argument-hint: '<notebook.ipynb | script.py>'
---

# ML training review

Review whether the ML technique in a notebook/script is methodologically sound, so its reported
results can be trusted. Output must be **fast to verify**: every finding cites a location and a verbatim
quote that the script checks, so the user spot-checks instead of re-deriving.

## Hard rules
- **Scope.** Python code (`.py`, or `.ipynb` with a Python kernel; the script refuses other files and kernels) that trains or evaluates a supervised model. Decide it from the dump (step 2), not from scan flags. For anything else (other languages, EDA, clustering, reinforcement learning, LLM prompting), stop there (after the dump, or when the script refuses the file) and reply in 2–3 sentences: what the code does and why it is out of scope. That reply replaces steps 3–7 and the scan's instructions: no report, no flag review, no verify.
- **Static only.** Never run the notebook, training, data fetches or tests. Never edit the target.
- Read code only through the dump (step 2). Never open raw `.ipynb` JSON: outputs make it huge. Small text files in the project (configs, requirements or lock files) may be read directly.
- If the script can't run, stop and tell the user why. Never review without the dump or skip verify.
- Every finding = one issue, with Evidence (`file.ipynb:C<k>:L<n>` or `file.py:L<n>`), a verbatim Quote and a concrete Fix.
- Report only what changes trust in the results. No style, performance or refactoring remarks.
- If confirming something needs data, a run, or code the dump doesn't include (an earlier notebook, a saved dataset or transformer, an installed package), the verdict is **CHECK**, never PASS, and it goes in "Needs your check" with how to check it.
- Don't pad: if an area is fine, say PASS in one line.

## Script
`scripts/ml_review_checks.py` lives in this skill's folder (`<skill_dir>`, the folder this SKILL.md was loaded from).
It needs Python 3.8+ and the standard library only: any interpreter works, the project's environment is not needed.
Each PowerShell call is a fresh process, so repeat the first three lines in every call:
```powershell
$env:PYTHONIOENCODING = "utf-8"; [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
$py = foreach ($c in ".\.venv\Scripts\python.exe", "py", "python3", "python") { try { & $c -c "import sys; sys.exit(sys.version_info < (3, 8))" 2>$null; if ($LASTEXITCODE -eq 0) { $c; break } } catch {} }
$s = "<skill_dir>\scripts\ml_review_checks.py"
& $py $s scan <target>                       # facts + candidate flags; prints the report path
& $py $s dump <target> --imports             # code + project-local modules it imports, numbered
& $py $s verify <report.md> --target <target>   # checks every Evidence/Quote pair
```
bash/zsh (also Git Bash on Windows): `export PYTHONIOENCODING=utf-8; for c in .venv/bin/python .venv/Scripts/python python3 python py; do "$c" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null && py="$c" && break; done; s="<skill_dir>/scripts/ml_review_checks.py"`, then the same commands.
If `$py` is empty, stop and tell the user to install Python 3.8+. If you don't know `<skill_dir>`, find the script:
`Get-ChildItem "$HOME\.copilot\skills","$HOME\.copilot\installed-plugins","$HOME\.claude","$HOME\.agents",".github",".claude",".agents" -Recurse -Filter ml_review_checks.py -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName`
(bash: `find ~/.copilot/skills ~/.copilot/installed-plugins ~/.claude ~/.agents .github .claude .agents -name ml_review_checks.py 2>/dev/null | head -1`).
Outputs go to `<tmp>/ml-review/<slug>.{scan,code,report}.md`, where `<tmp>` is the system temp folder; nothing is written to the repo.
If you can't read or write there (a permission error, or your own rules forbid it), add `--out <dir>/<name>.scan.md` to `scan` and `--out <dir>/<name>.code.md` to `dump`, where `<dir>` is a folder under your session folder (the script creates it) and `<name>` is the target's file name without extension (e.g. `train`); `scan` then prints `<dir>/<name>.report.md` as the report path.

## Steps
1. **Scan.** Run `scan`. Note the facts and every candidate flag; flags are heuristics, not findings. A "Not parsed" fact lists cells the scan could only partly check: read them closely. A "Not found" fact lists `%run` files that are not in the review: anything that depends on them is CHECK. The scan knows pandas, scikit-learn, XGBoost, LightGBM, CatBoost, Prophet and Optuna idioms; with other libraries (statsmodels, PySpark, Polars, SQL strings, PyTorch, Keras) no flags doesn't mean clean code.
2. **Dump.** Run `dump --imports` (it adds the local modules and `%run` files the target uses) and read the whole `.code.md` (in ranges). If it is long, read the data loading, split, fit, tuning and evaluation code first, then features and preprocessing. Cell headers read `## file.ipynb:C<k> | first line`: cite C<k> and the numbered line. C<k> is the k-th **code** cell counting from 1 (markdown cells are not counted; it is not the `In [n]` execution count), and line numbers restart at 1 in each cell. For a module, cite its file name, or the path on its `# FILE` line if two files share a name.
3. **Setup.** Write ≤ 4 lines: problem type, data and target (what one example is: a row, an image, a document), model(s), split/validation scheme, tuning, metric. Classify the data as **independent**, **grouped** (several examples per customer, patient, machine…), **time-ordered** (forecasting, sequences, or features built from past values such as lags and rolling windows) or **both grouped and time-ordered** (e.g. customer-month, store×day). For time-ordered data add horizon and granularity. If the code can't tell (no ID, group or date columns), assume independent, say so, and add the question to "Needs your check". Apply only the checklist rules that match. Note any markdown claim the code contradicts; if it changes trust, it is a finding.
4. **Checklist.** Give each of the 12 areas below a verdict. Confirm each scan flag (it becomes a finding; one finding per cause) or dismiss it with a one-line reason. A flag only data can settle goes to "Needs your check".
5. **Report.** Write it with the exact format below to the report path printed by `scan` (overwrite if it exists). If you can't write there, use your session/workspace folder, never the project.
6. **Verify.** Run `verify`. For every row that is not OK or SKIP, follow its Note: re-copy the quote verbatim from the dump, or use the location verify found. Never drop a real finding just to pass: if no single line shows it, use Evidence `—` and Quote `—`. Rerun until it reports 0 to fix (at most 3 reruns; then list what still fails in the reply).
7. **Reply** with the report path, the Setup, the Verdicts table, the Findings table and the "Needs your check" list. Nothing else.

## Checklist (12 areas)
Plain rules apply to every model. **Grouped:**, **Time-ordered:** and **Forecasting:** rules apply only to that kind of data (step 3); data that is both grouped and time-ordered gets both. Forecasting means the target is a future value of a series.
1. **Preprocessing**: missing values (what does `fillna(0)` mean here?), duplicates, outliers, types, category encoding, target transform and its inverse. **Time-ordered:** timezones/DST, aggregation, a regular time grid before lags.
2. **Leakage**: every feature uses only information available at prediction time: no target-derived or post-outcome features; scalers, imputers, encoders, feature selection and resampling fitted on training folds only; no duplicate or near-duplicate rows across train and test. **Grouped:** no entity in both train and test when the model must work for new entities. **Time-ordered:** features for t+h use only what is known at the forecast origin T. Look at lags vs horizon (a lag shorter than the horizon leaks unless the backtest feeds back the model's own predictions, as recursive forecasters do), windows that include the current or future rows, `shift(-n)`, `bfill`/interpolate across the origin, and external inputs filled with actuals instead of the estimates/vintages known at T.
3. **Split logic**: the split mirrors how the model will be used. Independent rows: random split, stratified when classes are imbalanced; out-of-time when the model will score future cases. **Grouped:** split by group when the model must work for new entities. **Time-ordered:** split by time, no shuffling, gap ≥ horizon when lags are used. If the data is also grouped, the same entities can be in train and test (at later dates) unless the model must work for new entities.
4. **Validation**: a scheme that matches the split, with several folds, not one lucky split. Independent rows: k-fold or repeated splits (stratified for imbalanced classes). **Grouped:** group k-fold. **Time-ordered:** rolling-origin backtest with several origins covering the seasonality, at the production horizon. One large validation set is acceptable when folds are too costly (deep learning).
5. **Tuning**: on validation folds only (nested CV or a separate validation set); a sensible search space and budget; seeded; the final model re-fit on the same data scope the tuning assumed.
6. **Test-set hygiene**: test touched once, after every choice; no model, feature, threshold or early-stopping selection on it.
7. **Baseline**: the simplest sensible reference (majority class/dummy, mean, a linear model, current production), scored on the same data and metric. **Forecasting:** seasonal naive / persistence, at the same horizon.
8. **Metrics**: fit the business goal and the data: imbalanced classes need more than accuracy (precision/recall, PR-AUC; calibration if probabilities are used); MAPE breaks with zeros; spread across folds; per segment; correct aggregation. **Forecasting:** per horizon.
9. **Overfitting**: train vs validation gap; complexity vs data size (features/parameters vs observations; for deep learning, the learning curves instead); stability across folds.
10. **Reproducibility**: seeds (every library, including deep learning frameworks), pinned versions, data snapshot, relative paths, top-to-bottom execution, warnings/logs not hidden.
11. **Train/serve consistency**: the same feature code and input sources at inference as in training; fitted transformers/encoders saved with the model; missing or unseen inputs handled. **Time-ordered:** future inputs come from the estimates available at serving time, not actuals.
12. **Error analysis**: errors by segment or class (confusion matrix for classifiers), bias, worst cases inspected. **Forecasting:** residuals by horizon and period (hour/day).

Severity: **HIGH** = reported results can't be trusted (leakage, test used for choices, a split that doesn't match the data). **MED** = weak evidence (no baseline, a single split or window, a misleading metric). **LOW** = hygiene. Rate by the effect on these results: a leak this model can't use (e.g. scaling before a tree model) is LOW.
Verdict: **PASS** = no issue; **WARN** = only MED or LOW findings; **FAIL** = at least one HIGH finding; **CHECK** = can't be settled from the code; **N/A** = doesn't apply to this data or model. With both a finding and an open question, FAIL wins, then CHECK if the question could reveal a HIGH, else WARN. Every issue behind a verdict is a finding (Evidence `—` if no line shows it). A finding that hits several areas is filed once, under the area it matters most to; the other areas cite it in their Verdict cell (`FAIL, see #1`).

## Report format (exact)
```markdown
# ML review: <file name>
## Setup
<≤ 4 lines>

## Verdicts
| # | Area | Verdict | Why |
|---|---|---|---|
| 1 | Preprocessing | PASS/WARN/FAIL/CHECK/N/A | <one line> |
... (12 rows)

## Findings
| # | Area | Sev | Finding | Evidence | Quote | Fix | Accept? |
|---|---|---|---|---|---|---|---|
| 1 | Leakage | HIGH | <one issue> | file.ipynb:C4:L38 | `<verbatim code>` | <concrete fix> | ☐ |

## Dismissed scan flags
- #<n> <FLAG>: <one-line reason>

## Needs your check
- <what> → <how to check in < 2 min>
```
- At most 10 findings, sorted HIGH → LOW. If there are more, keep the most severe and list the rest on one line after the table, separated by a blank line: `Not shown: <issue>, …`. Areas with no finding still get a verdict.
- Quote: verbatim, one line, inside backticks (backticks inside the code are fine). Escape `|` as `\|`. For a range (`L10-L14`), join verbatim fragments of those lines with `…`.
- An issue with no single location (e.g. no baseline anywhere) gets Evidence `—` and Quote `—`.
- "Needs your check": max 5 items, most important first.
- Write `- none` under any empty section.
