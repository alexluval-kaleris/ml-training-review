#!/usr/bin/env python3
"""Deterministic helpers for the ml-training-review skill. Stdlib only; never executes the target.

  dump   TARGET [--imports] [--out F]   code without outputs, numbered for citations (+ local modules and %run files it uses)
  scan   TARGET [--out F]               facts + candidate flags (heuristics: the reviewer confirms or dismisses each)
  verify REPORT --target TARGET         checks every Evidence/Quote pair in the report's tables against the code

Citations: notebook.ipynb:C<k>:L<n> (k-th code cell, 1-based) or module.py:L<n>.
Default outputs: <tmp>/ml-review/<slug>.{code,scan}.md; with scan --out F, the report path is F's folder/<name>.report.md
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SKIP_DIRS = {".venv", "venv", "site-packages", ".git", "node_modules", "__pycache__", ".idea", ".tmp", ".ipynb_checkpoints"}
ROOT_MARKERS = (".git", "pyproject.toml", "requirements.txt", "setup.py", ".venv", ".idea")
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
ML_LIBS = {"sklearn", "prophet", "fbprophet", "statsmodels", "pmdarima", "xgboost", "lightgbm", "catboost", "optuna",
           "hyperopt", "torch", "tensorflow", "keras", "sktime", "darts", "neuralprophet", "imblearn", "mlflow"}
OUT_DIR = Path(tempfile.gettempdir()) / "ml-review"
TOL = 2  # verify: allowed drift (lines) around the cited line

AREAS = ["Leakage", "Split logic", "Validation", "Test-set hygiene", "Baseline", "Metrics", "Overfitting",
         "Reproducibility", "Train/serve consistency"]
WHY = {
    "LEAK-FIT-SCOPE": ("Leakage", "Transformer/selector fitted on data not named *train*: if it sees validation/test rows, scores are optimistic."),
    "LEAK-RESAMPLE": ("Leakage", "Resampling must run on training folds only."),
    "LEAK-NEG-SHIFT": ("Leakage", "shift(-n) reads future rows: fine to build the target, leakage if it feeds a feature."),
    "LEAK-CENTERED-WINDOW": ("Leakage", "center=True windows read future rows."),
    "LEAK-BFILL": ("Leakage", "Backward fill copies future values into the past."),
    "LEAK-INTERPOLATE": ("Leakage", "Interpolation reads the next known value: leaks if applied across the forecast origin/split."),
    "LEAK-ROLLING-NO-SHIFT": ("Leakage", "Window includes the current row: if the series is the target or only known after the origin, shift it."),
    "LEAK-GLOBAL-STATS": ("Leakage", "Whole-sample mean/std uses validation/test rows."),
    "LEAK-FUTURE-REGRESSOR": ("Leakage", "Horizon values of each regressor must be what is known at forecast time (estimates/vintages), not actuals."),
    "SPLIT-RANDOM-ON-TIME": ("Split logic", "Random split on time-ordered data trains on the future."),
    "SPLIT-SHUFFLED-CV-ON-TIME": ("Validation", "K-fold/shuffled CV on time-ordered data: use rolling-origin (TimeSeriesSplit/backtest)."),
    "TUNE-ON-TEST": ("Test-set hygiene", "Tuning/selection reads test data: the final score is no longer unbiased."),
    "EARLYSTOP-ON-TEST": ("Test-set hygiene", "Test data passed as the validation set of a fit: early stopping or best-epoch selection on it is tuning on it."),
    "BASELINE-MISSING": ("Baseline", "No naive/dummy/persistence baseline found: can't tell if the model adds value."),
    "METRIC-MAPE": ("Metrics", "MAPE explodes near zero actuals: pair with MAE/RMSE and check for zeros."),
    "METRIC-ACCURACY-ONLY": ("Metrics", "Accuracy alone hides poor minority-class performance."),
    "OVERFIT-NO-TRAIN-SCORE": ("Overfitting", "No metric on training data found: train-vs-validation gap can't be checked."),
    "REPRO-OPTUNA-SEED": ("Reproducibility", "Optuna study without a seeded sampler: tuning can't be reproduced."),
    "REPRO-NO-SEED": ("Reproducibility", "Random component without random_state/seed."),
    "REPRO-EXEC-ORDER": ("Reproducibility", "Cells not run top-to-bottom: saved results may not come from this code."),
    "REPRO-WARNINGS-OFF": ("Reproducibility", "All warnings silenced: convergence/fit problems become invisible."),
    "REPRO-LOGS-OFF": ("Reproducibility", "Fit logs silenced: optimiser failures become invisible unless checked elsewhere."),
    "REPRO-ABS-PATH": ("Reproducibility", "Absolute path: the run depends on one machine."),
    "SERVE-NO-PIPELINE": ("Train/serve consistency", "Preprocessing fitted outside a Pipeline and never saved: inference may transform differently."),
}
ONCE_GLOBALLY = {"METRIC-MAPE", "REPRO-WARNINGS-OFF", "REPRO-LOGS-OFF", "REPRO-ABS-PATH"}

LINE_CHECKS = [
    ("LEAK-NEG-SHIFT", re.compile(r"\.shift\(\s*(?:periods\s*=\s*)?-\s*[\w(]")),
    ("LEAK-CENTERED-WINDOW", re.compile(r"\bcenter\s*=\s*True")),
    ("LEAK-BFILL", re.compile(r"\.(?:bfill|backfill)\(|method\s*=\s*['\"](?:bfill|backfill)['\"]")),
    ("LEAK-INTERPOLATE", re.compile(r"\.interpolate\(")),
    ("LEAK-ROLLING-NO-SHIFT", re.compile(r"^(?!.*\.shift\().*\.(?:rolling|expanding|ewm)\(")),
    ("LEAK-GLOBAL-STATS", re.compile(r"^(?!.*(?:rolling|expanding|ewm|groupby|transform)).*\.mean\([^)]*\)\s*\)\s*/\s*\(?[\w\[\]'\".]+\.std\(")),
    ("METRIC-MAPE", re.compile(r"(?i)mean_absolute_percentage_error|\bmape\b")),
    ("REPRO-WARNINGS-OFF", re.compile(r"(?:filterwarnings|simplefilter)\(\s*(?:action\s*=\s*)?['\"]ignore['\"](?![^)]*(?:category|message|module))")),
    ("REPRO-LOGS-OFF", re.compile(r"getLogger\(\s*['\"](?:cmdstanpy|prophet)['\"]\s*\)\.(?:setLevel\(|disabled\s*=\s*True)")),
    ("REPRO-ABS-PATH", re.compile(r"['\"](?:[A-Za-z]:[\\/]|/home/|/Users/)")),
]
IMPORT_LINE = re.compile(r"^\s*(?:import\s|from\s+[\w.]+\s+import\s)")
TRANSFORMER_RE = re.compile(r"(?:Scaler|Encoder|Imputer|PCA|Normalizer|Select[A-Z]\w*|VarianceThreshold|Vectorizer|"
                            r"PolynomialFeatures|KBinsDiscretizer|PowerTransformer|QuantileTransformer|TruncatedSVD|RFE|RFECV)$")
SPLITS = {"train_test_split", "TimeSeriesSplit", "KFold", "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold",
          "ShuffleSplit", "StratifiedShuffleSplit", "GroupShuffleSplit", "RepeatedKFold", "RepeatedStratifiedKFold",
          "PredefinedSplit", "LeaveOneGroupOut", "cross_validation", "cross_val_score", "cross_validate",
          "cross_val_predict", "temporal_train_test_split", "ExpandingWindowSplitter", "SlidingWindowSplitter"}
RANDOM_CV = {"KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit", "RepeatedKFold", "RepeatedStratifiedKFold"}
CV_FUNCS = {"cross_val_score", "cross_validate", "cross_val_predict", "GridSearchCV", "RandomizedSearchCV",
            "HalvingGridSearchCV", "HalvingRandomSearchCV", "BayesSearchCV", "RFECV"}
SEARCH = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV", "BayesSearchCV"}
SEEDED = {"RandomForestRegressor", "RandomForestClassifier", "ExtraTreesRegressor", "ExtraTreesClassifier",
          "GradientBoostingRegressor", "GradientBoostingClassifier", "HistGradientBoostingRegressor",
          "HistGradientBoostingClassifier", "XGBRegressor", "XGBClassifier", "LGBMRegressor", "LGBMClassifier",
          "CatBoostRegressor", "CatBoostClassifier", "MLPRegressor", "MLPClassifier", "DecisionTreeRegressor",
          "DecisionTreeClassifier", "IsolationForest", "KMeans", "SGDRegressor", "SGDClassifier", "train_test_split",
          "TPESampler", "RandomSampler", "CmaEsSampler"}
SEED_KW = {"random_state", "random_seed", "seed"}
EVAL_KW = ("eval_set", "validation_data", "valid_sets", "eval_dataset")  # XGBoost/CatBoost/LightGBM sklearn API, Keras, LightGBM train(), HF Trainer
METRIC_RE = re.compile(r"(?i)^(?:mean_absolute_error|mean_squared_error|root_mean_squared_error|mean_absolute_percentage_error|"
                       r"median_absolute_error|r2_score|accuracy_score|f1_score|roc_auc_score|log_loss|precision_score|"
                       r"recall_score|average_precision_score|balanced_accuracy_score|mape|smape|wape|mae|rmse|mse|"
                       r"performance_metrics)$")
CLS_METRICS = {"f1_score", "roc_auc_score", "precision_score", "recall_score", "average_precision_score",
               "balanced_accuracy_score", "log_loss"}
TEST_TOKEN = re.compile(r"(?i)(?:^|_)(?:test|tst|holdout)(?:_|$|\d)")
TRAIN_TOKEN = re.compile(r"(?i)train|trn|_tr\b|\btr_|in_sample|insample|fitted")
NOT_TEST = {"train_test_split", "temporal_train_test_split", "test_size"}
TEMPORAL_RE = re.compile(r"Prophet\(|\bprophet\b|ARIMA|SARIMAX|statsmodels\.tsa|TimeSeriesSplit|to_datetime|date_range|"
                         r"datetime64|\[['\"]ds['\"]\]|parse_dates|\.resample\(|\.shift\(|DatetimeIndex|Timestamp\(")
BASELINE_RE = re.compile(r"(?i)naive|baseline|persistence|dummy(?:regressor|classifier)|snaive|last_value|climatolog")
MAGIC_RE = re.compile(r"^\s*[%!]")


# ---------- reading ----------

def read_units(path: Path) -> list[dict]:
    """One unit per notebook cell (code cells numbered 1..k), or one unit for a .py file."""
    if path.suffix.lower() == ".ipynb":
        nb = json.loads(path.read_text(encoding="utf-8-sig"))
        units, k = [], 0
        for c in nb.get("cells", []):
            src = c.get("source", "")
            lines = ("".join(src) if isinstance(src, list) else src).splitlines()
            if c.get("cell_type") == "code":
                k += 1
                units.append({"path": path, "cell": k, "lines": lines, "exec": c.get("execution_count"), "kind": "code"})
            elif c.get("cell_type") == "markdown":
                units.append({"path": path, "cell": None, "lines": lines, "exec": None, "kind": "markdown"})
        return units
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return [{"path": path, "cell": None, "lines": text.splitlines(), "exec": None, "kind": "code"}]


def code_units(units: list[dict]) -> list[dict]:
    return [u for u in units if u["kind"] == "code"]


def loc(u: dict, line: int) -> str:
    return f"{u['path'].name}:C{u['cell']}:L{line}" if u["cell"] else f"{u['path'].name}:L{line}"


def find_root(start: Path) -> Path:
    """Nearest ancestor with a project marker, never the home folder or above."""
    start, home = start.resolve(), Path.home().resolve()
    for d in (start, *start.parents):
        if d == home or d == Path(d.anchor):
            break
        if any((d / m).exists() for m in ROOT_MARKERS):
            return d
    return start


def rel(p: Path, root: Path) -> str:
    try:
        return os.path.relpath(p, root)
    except ValueError:
        return str(p)


def slug(target: Path) -> str:
    return re.sub(r"[^\w.-]+", "_", "_".join(target.resolve().with_suffix("").parts[-3:]))


def write(out: Path, lines: list[str]) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def md(s: str) -> str:
    return s.replace("|", "\\|").replace("`", "'")


# ---------- local imports ----------

IMPORT_RE = re.compile(r"^[ \t]*(?:from[ \t]+([\w.]+)[ \t]+import\b|import[ \t]+([\w.][\w., \t]*))", re.M)
SYSPATH_RE = re.compile(r"sys\.path\.(?:append|insert)\([^)]*?['\"]([^'\"]+)['\"]")
RUN_RE = re.compile(r"^[ \t]*(?:#[ \t]*MAGIC[ \t]+)?%run[ \t]+(?:-\w+[ \t]+)*[\"']?([^\s\"']+)", re.M)  # Jupyter / Databricks


def imports_of(units: list[dict]) -> tuple[list[str], list[str], list[str]]:
    names, extra, runs = [], [], []
    for u in code_units(units):
        src = "\n".join(u["lines"])
        for m in IMPORT_RE.finditer(src):
            if m.group(1):
                names.append(m.group(1))
            else:
                names += [p.split()[0] for p in m.group(2).split(",") if p.split()]
        extra += SYSPATH_RE.findall(src)
        runs += RUN_RE.findall(src)
    keep = [n for n in dict.fromkeys(names) if not n.startswith(".") and n.split(".")[0] not in STDLIB]
    return keep, extra, runs


def resolve_local(target: Path, root: Path, depth: int = 2, missing: list | None = None) -> list[Path]:
    """Project-local modules and %run files used by target (transitively, `depth` levels), never from virtualenvs.
    %run files that can't be found are appended to `missing`."""
    target, root = target.resolve(), root.resolve()
    found: dict[str, Path] = {}
    queue, seen = [target], set()
    for _ in range(depth):
        nxt = []
        for f in queue:
            if f in seen:
                continue
            seen.add(f)
            names, extra, runs = imports_of(read_units(f))
            dirs, d = [f.parent], f.parent
            while d != root and root in d.parents:
                d = d.parent
                dirs.append(d)
            dirs += [Path(e) if Path(e).is_absolute() else f.parent / e for e in extra]
            for n in names:
                if n in found:
                    continue
                parts = n.split(".")
                for dd in dirs:
                    cands = (dd.joinpath(*parts).with_suffix(".py"), dd.joinpath(*parts, "__init__.py"), dd / f"{parts[0]}.py")
                    hit = next((c for c in cands if c.is_file() and not SKIP_DIRS.intersection(c.parts)), None)
                    if hit:
                        found[n] = hit.resolve()
                        nxt.append(found[n])
                        break
            for r in runs:
                p = f.parent / r
                cands = (p, p.with_name(p.name + ".py"), p.with_name(p.name + ".ipynb"))
                hit = next((c for c in cands if c.is_file() and not SKIP_DIRS.intersection(c.parts)), None)
                if hit is None and missing is not None:
                    missing.append(f"%run {r} (in {f.name})")
                if hit and f"%run {hit.resolve()}" not in found:
                    found[f"%run {hit.resolve()}"] = hit.resolve()
                    nxt.append(hit.resolve())
        queue = nxt
    return [p for p in dict.fromkeys(found.values()) if p != target]


# ---------- dump ----------

def cmd_dump(target: Path, with_imports: bool, out: Path | None) -> int:
    target = target.resolve()
    root = find_root(target.parent)
    files = [target, *(resolve_local(target, root) if with_imports else [])]
    buf = [f"# Code dump: {target.name} (outputs omitted)",
           "Cite as `file.ipynb:C<k>:L<n>` (k = code-cell number) or `file.py:L<n>`. Markdown cells shown as `>` context.", ""]
    n_lines = 0
    for f in files:
        buf.append(f"# FILE {rel(f, root)}")
        for u in read_units(f):
            if u["kind"] == "markdown":
                buf += ["> " + l for l in u["lines"]] + [""]
                continue
            head = next((l.strip() for l in u["lines"] if l.strip()), "(empty)")[:90]
            buf.append(f"## {f.name}:C{u['cell']} | {head}" if u["cell"] else f"## {f.name}")
            buf += [f"{i:4d}| {l}" for i, l in enumerate(u["lines"], 1)]
            buf.append("")
            n_lines += len(u["lines"])
    out = write(out or OUT_DIR / f"{slug(target)}.code.md", buf)
    print(f"dump -> {out}  ({n_lines} code lines in {len(files)} file(s), {len(buf)} dump lines)")
    for f in files:
        print(f"  - {rel(f, root)}")
    return 0


# ---------- scan ----------

def call_name(node: ast.Call) -> str:
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def seg(src: str, node) -> str:
    return (ast.get_source_segment(src, node) or "").strip()


def args_src(src: str, node: ast.Call) -> str:
    return " ".join([seg(src, a) for a in node.args] + [seg(src, k.value) for k in node.keywords])


def parse_unit(u: dict):
    src = "\n".join("#" + l if MAGIC_RE.match(l) else l for l in u["lines"])
    try:
        return ast.parse(src), src
    except SyntaxError:
        return None, src


def is_false(n) -> bool:
    return isinstance(n, ast.Constant) and n.value is False


def exec_state(cunits: list[dict]) -> tuple[str, dict | None]:
    """Notebook execution state from execution counts of non-empty code cells; returns (state, offending cell)."""
    cells = [u for u in cunits if any(l.strip() for l in u["lines"])]
    counts = [u["exec"] for u in cells]
    if not cells or all(c is None for c in counts):
        return "never executed / outputs cleared", None
    never = [u for u in cells if u["exec"] is None]
    if never:
        return f"partially executed (never run: {', '.join('C%d' % u['cell'] for u in never)})", never[0]
    bad = next((b for a, b in zip(cells, cells[1:]) if b["exec"] <= a["exec"]), None)
    if bad:
        return f"run out of order (execution counts {counts})", bad
    return "run top-to-bottom", None


def scan_files(files: list[Path]) -> tuple[list[dict], dict]:
    flags: dict[tuple, dict] = {}
    facts = {"libs": set(), "splits": [], "tuning": [], "metrics": {}, "seeds": 0, "temporal": [], "regressors": 0,
             "intervals_off": [], "exec": [], "fits": [], "pipeline": False, "saved": False, "baseline": False,
             "accuracy": None, "cls_metrics": False, "metric_calls": [], "train_metric": False, "unparsed": []}
    deferred = []  # (check, unit, line) emitted only for time-ordered data
    seeded_vars: set[str] = set()

    def add(check, u, line, code):
        key = (check,) if check in ONCE_GLOBALLY else (check, str(u["path"]), u["cell"])
        if key in flags:
            flags[key]["n"] += 1
        else:
            flags[key] = {"check": check, "loc": loc(u, line), "code": code.strip()[:140], "n": 1}

    parsed_files, objectives = [], set()
    for f in files:
        units = read_units(f)
        parsed = {id(u): parse_unit(u) for u in code_units(units)}
        parsed_files.append((f, units, parsed))
        for tree, _ in parsed.values():
            for n in ast.walk(tree) if tree else ():
                if isinstance(n, ast.Call) and call_name(n) == "optimize" and n.args and isinstance(n.args[0], ast.Name):
                    objectives.add(n.args[0].id)

    for f, units, parsed in parsed_files:
        cunits = code_units(units)
        tvars, svars = set(), set()
        if f.suffix.lower() == ".ipynb":
            facts["exec"].append((f, cunits))
        for u in units:
            if u["kind"] != "code":
                continue
            text = "\n".join(u["lines"])
            facts["baseline"] |= bool(BASELINE_RE.search(text))
            facts["temporal"] += [m.group(0) for m in TEMPORAL_RE.finditer(text)]
            for i, line in enumerate(u["lines"], 1):
                if line.lstrip().startswith("#") or IMPORT_LINE.match(line):
                    continue
                for check, rx in LINE_CHECKS:
                    if rx.search(line):
                        add(check, u, i, line)
                facts["seeds"] += bool(re.search(r"random_state\s*=|seed\s*=|np\.random\.seed\(|set_seed\(|manual_seed\(", line))
                facts["pipeline"] |= bool(re.search(r"Pipeline\(|make_pipeline\(|ColumnTransformer\(", line))
                facts["saved"] |= bool(re.search(r"joblib\.dump\(|pickle\.dump\(|\.save_model\(|model_to_json\(|log_model\(", line))
            tree, src = parsed[id(u)]
            if tree is None:
                facts["unparsed"].append(f"{u['path'].name}:C{u['cell']}" if u["cell"] else u["path"].name)
                continue
            for node in sorted(ast.walk(tree), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
                line = getattr(node, "lineno", 1)
                ltxt = u["lines"][line - 1] if 0 < line <= len(u["lines"]) else ""
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    facts["libs"].update(m.split(".")[0] for m in mods if m.split(".")[0] in ML_LIBS)
                elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    name = call_name(node.value)
                    targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
                    if TRANSFORMER_RE.search(name):
                        tvars |= targets
                    if name in SEARCH:
                        svars |= targets
                    if any(k.arg in SEED_KW for k in node.value.keywords):
                        seeded_vars |= targets
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                        node.name in objectives or re.search(r"(?i)objective", node.name)):
                    for sub in sorted(ast.walk(node), key=lambda n: getattr(n, "lineno", 0)):
                        ident = (sub.id if isinstance(sub, ast.Name) else sub.attr if isinstance(sub, ast.Attribute)
                                 else sub.value if isinstance(sub, ast.Constant) and isinstance(sub.value, str) else "")
                        if ident and ident not in NOT_TEST and TEST_TOKEN.search(ident):
                            add("TUNE-ON-TEST", u, sub.lineno, u["lines"][sub.lineno - 1])
                            break
                elif isinstance(node, ast.Call):
                    name, kws = call_name(node), {k.arg: k.value for k in node.keywords if k.arg}
                    starstar = any(k.arg is None for k in node.keywords)
                    here = loc(u, line)
                    if name in SPLITS:
                        facts["splits"].append(f"{name} @ {here}")
                    if name in {"create_study", "optimize"} | SEARCH:
                        extra = f"(n_trials={seg(src, kws['n_trials'])})" if "n_trials" in kws else ""
                        facts["tuning"].append(f"{name}{extra} @ {here}")
                    if METRIC_RE.match(name):
                        facts["metrics"].setdefault(name, here)
                        facts["metric_calls"].append((u, line, ltxt))
                        facts["train_metric"] |= bool(TRAIN_TOKEN.search(args_src(src, node)))
                    if name == "accuracy_score" and not facts["accuracy"]:
                        facts["accuracy"] = (u, line, ltxt)
                    facts["cls_metrics"] |= name in CLS_METRICS
                    if name == "add_regressor":
                        facts["regressors"] += 1
                        add("LEAK-FUTURE-REGRESSOR", u, line, ltxt)
                    if name == "Prophet" and isinstance(kws.get("uncertainty_samples"), ast.Constant) \
                            and not kws["uncertainty_samples"].value:
                        facts["intervals_off"].append(here)
                    no_shuffle = name == "train_test_split" and is_false(kws.get("shuffle"))
                    if name == "train_test_split" and not no_shuffle:
                        deferred.append(("SPLIT-RANDOM-ON-TIME", u, line, ltxt))
                    if name in RANDOM_CV or (name in CV_FUNCS and (
                            "cv" not in kws or (isinstance(kws["cv"], ast.Constant) and isinstance(kws["cv"].value, int)))):
                        deferred.append(("SPLIT-SHUFFLED-CV-ON-TIME", u, line, ltxt))
                    if name in SEEDED and not (set(kws) & SEED_KW) and not starstar and not no_shuffle:
                        add("REPRO-NO-SEED", u, line, ltxt)
                    if name == "create_study":
                        s = kws.get("sampler")
                        if s is None or not ("seed" in seg(src, s) or (isinstance(s, ast.Name) and s.id in seeded_vars)):
                            add("REPRO-OPTUNA-SEED", u, line, ltxt)
                    if name in {"fit", "fit_transform"} and isinstance(node.func, ast.Attribute):
                        recv = node.func.value
                        is_t = (isinstance(recv, ast.Name) and recv.id in tvars) or (
                            isinstance(recv, ast.Call) and TRANSFORMER_RE.search(call_name(recv)))
                        if is_t:
                            facts["fits"].append((u, line, ltxt))
                            if not TRAIN_TOKEN.search(args_src(src, node)):
                                add("LEAK-FIT-SCOPE", u, line, ltxt)
                        if isinstance(recv, ast.Name) and recv.id in svars and re.search(r"(?i)test|holdout", args_src(src, node)):
                            add("TUNE-ON-TEST", u, line, ltxt)
                    if name == "fit_resample" and not TRAIN_TOKEN.search(args_src(src, node)):
                        add("LEAK-RESAMPLE", u, line, ltxt)
                    eval_kw = next((k for k in EVAL_KW if k in kws), None)
                    if eval_kw and re.search(r"(?i)test|holdout", seg(src, kws[eval_kw])):
                        add("EARLYSTOP-ON-TEST", u, line, ltxt)

    if facts["temporal"]:
        for check, u, line, ltxt in deferred:
            add(check, u, line, ltxt)
    for f, cunits in facts["exec"]:
        state, bad = exec_state(cunits)
        if bad:
            add("REPRO-EXEC-ORDER", bad, 1, state)
    if not facts["baseline"]:
        flags[("BASELINE-MISSING",)] = {"check": "BASELINE-MISSING", "loc": "-", "n": 1,
                                        "code": "searched: naive|baseline|persistence|dummy|snaive|last_value"}
    if facts["accuracy"] and not facts["cls_metrics"]:
        add("METRIC-ACCURACY-ONLY", *facts["accuracy"])
    if facts["metric_calls"] and not facts["train_metric"]:
        add("OVERFIT-NO-TRAIN-SCORE", *facts["metric_calls"][0])
    if facts["fits"] and not facts["pipeline"] and not facts["saved"]:
        add("SERVE-NO-PIPELINE", *facts["fits"][0])
    order = {a: i for i, a in enumerate(AREAS)}
    out = sorted(flags.values(), key=lambda x: (order[WHY[x["check"]][0]], x["check"]))
    return out, facts


def cmd_scan(target: Path, out: Path | None) -> int:
    target = target.resolve()
    root = find_root(target.parent)
    missing: list[str] = []
    files = [target, *resolve_local(target, root, missing=missing)]
    flags, facts = scan_files(files)
    report = OUT_DIR / f"{slug(target)}.report.md"
    if out:
        stem = re.sub(r"(\.(scan|code|report))?(\.md)?$", "", out.name, count=1, flags=re.I)
        report = out.resolve().with_name(f"{stem}.report.md")

    def lst(items, k=8):
        items = list(dict.fromkeys(items))
        return ("; ".join(items[:k]) + (f"; ... (+{len(items) - k})" if len(items) > k else "")) if items else "none found"

    exec_facts = [f"{f.name}: {exec_state(cunits)[0]}" for f, cunits in facts["exec"]]
    temporal = list(dict.fromkeys(facts["temporal"]))
    lines = [
        f"# ML review scan: {rel(target, root)}",
        "Static heuristics. Every flag is a candidate: confirm it (finding) or dismiss it (one-line reason).",
        f"Report path: {report}",
        "",
        "## Facts",
        f"- Files scanned: {', '.join(rel(f, root) for f in files)}",
        *([f"- Not found, so not reviewed (code outside the review): {lst(missing)}"] if missing else []),
        *([f"- Not parsed, so only line checks ran there (read them yourself): {lst(facts['unparsed'])}"]
          if facts["unparsed"] else []),
        f"- Time-ordered data: {'yes (' + ', '.join(temporal[:6]) + ')' if temporal else 'no signals found'}",
        f"- ML libraries: {', '.join(sorted(facts['libs'])) or 'none found'}",
        f"- Notebook execution: {lst(exec_facts) if exec_facts else 'n/a (.py)'}",
        f"- Split / validation constructs: {lst(facts['splits'])}",
        f"- Tuning constructs: {lst(facts['tuning'])}",
        f"- Metrics: {lst([f'{k} @ {v}' for k, v in facts['metrics'].items()])}",
        f"- Seeds set: {facts['seeds']} place(s)",
        f"- Prophet regressors: {facts['regressors']} add_regressor call site(s); prediction intervals off: {lst(facts['intervals_off'])}",
        f"- Baseline keywords: {'found' if facts['baseline'] else 'not found'}",
        "",
        f"## Candidate flags ({len(flags)})",
        "| # | Flag | Area | Location | Code | Why it matters |",
        "|---|---|---|---|---|---|",
    ]
    for i, fl in enumerate(flags, 1):
        area, why = WHY[fl["check"]]
        more = f" (+{fl['n'] - 1} more)" if fl["n"] > 1 else ""
        lines.append(f"| {i} | {fl['check']} | {area} | `{fl['loc']}`{more} | `{md(fl['code'])}` | {why} |")
    out = write(out or OUT_DIR / f"{slug(target)}.scan.md", lines)
    print("\n".join(lines))
    print(f"\nscan -> {out}")
    return 0


# ---------- verify ----------

SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")
LOC_RE = re.compile(r"(?P<file>[^\s`|:()\[\],;]+\.(?:ipynb|py)):(?:C(?P<cell>\d+):)?L(?P<l1>\d+)(?:\s*[-\u2013]\s*L?(?P<l2>\d+))?")


def split_row(line: str) -> list[str]:
    parts = re.split(r"(?<!\\)\|", line.strip())
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [p.strip().replace("\\|", "|") for p in parts]


def tables(lines: list[str]):
    i = 0
    while i < len(lines) - 1:
        if lines[i].lstrip().startswith("|") and SEP_RE.match(lines[i + 1]):
            header = [h.lower() for h in split_row(lines[i])]
            j, rows = i + 2, []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(split_row(lines[j]))
                j += 1
            yield header, rows
            i = j
        else:
            i += 1


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def quote_parts(cell: str) -> list[str]:
    m = re.search(r"`(.+)`", cell)
    q = m.group(1) if m else cell
    return [norm(p) for p in re.split(r"\u2026|\s\.\.\.\s", q) if norm(p)]  # range joiner: "…" or " ... "


def found_in(parts: list[str], text: str) -> bool:
    t, pos = norm(text), 0
    for p in parts:
        k = t.find(p, pos)
        if k < 0:
            return False
        pos = k + len(p)
    return True


def cmd_verify(report: Path, target: Path) -> int:
    target = target.resolve()
    root = find_root(target.parent)
    known = {p.name: p for p in [target, *resolve_local(target, root)]}
    index: dict[str, list[Path]] | None = None

    def resolve(name: str) -> Path | None:
        nonlocal index
        p, tail = Path(name), name.replace("\\", "/")
        if p.name in known and str(known[p.name]).replace("\\", "/").endswith(tail):
            return known[p.name]
        for c in (root / p, target.parent / p):
            if c.is_file():
                return c.resolve()
        if index is None:
            index = {}
            for dp, dns, fns in os.walk(root):
                dns[:] = [d for d in dns if d not in SKIP_DIRS]
                for fn in fns:
                    if fn.endswith((".py", ".ipynb")):
                        index.setdefault(fn, []).append(Path(dp) / fn)
        hits = [h for h in index.get(p.name, []) if str(h).replace("\\", "/").endswith(tail)]
        return hits[0] if len(hits) == 1 else None

    cache: dict[Path, list[dict]] = {}
    results = []
    for header, rows in tables(report.read_text(encoding="utf-8").splitlines()):
        ev = next((i for i, h in enumerate(header) if "evidence" in h), None)
        qu = next((i for i, h in enumerate(header) if "quote" in h), None)
        if ev is None or qu is None:
            continue
        for r in rows:
            rid = r[0] if r else "?"
            if len(r) <= max(ev, qu):
                results.append((rid, "?", "BAD-ROW", "wrong number of columns (unescaped | in a quote?)"))
                continue
            m = LOC_RE.search(r[ev])
            if not m:
                results.append((rid, r[ev] or "-", "SKIP", "no location"))
                continue
            parts = quote_parts(r[qu])
            if not parts:
                results.append((rid, m.group(0), "NO-QUOTE", ""))
                continue
            f = resolve(m.group("file"))
            if f is None:
                results.append((rid, m.group(0), "NO-FILE", "file not found or ambiguous: cite a relative path"))
                continue
            units = cache.setdefault(f, code_units(read_units(f)))
            cell = int(m.group("cell")) if m.group("cell") else None
            if f.suffix.lower() == ".ipynb":
                if cell is None or not 1 <= cell <= len(units):
                    results.append((rid, m.group(0), "BAD-LOC", f"code cell missing or out of range (1..{len(units)})"))
                    continue
                u = units[cell - 1]
            else:
                u = units[0]
            l1 = int(m.group("l1"))
            l2 = int(m.group("l2") or l1)
            if found_in(parts, " ".join(u["lines"][max(l1 - 1 - TOL, 0): l2 + TOL])):
                results.append((rid, m.group(0), "OK", ""))
                continue
            where = next((loc(v, i) for v in units for i, l in enumerate(v["lines"], 1) if found_in(parts, l)), None) \
                or next((loc(v, i) for v in units for i in range(1, len(v["lines"]) + 1)
                         if found_in(parts, " ".join(v["lines"][i - 1:i + 2]))), None)
            results.append((rid, m.group(0), "MISMATCH", f"quote found at {where}" if where else "quote not in file"))

    print("| # | Evidence | Status | Note |")
    print("|---|---|---|---|")
    for rid, ev_, st, note in results:
        print(f"| {rid} | {ev_} | {st} | {note} |")
    bad = [r for r in results if r[2] not in ("OK", "SKIP")]
    ok = sum(r[2] == "OK" for r in results)
    skip = sum(r[2] == "SKIP" for r in results)
    print(f"\n{ok} OK, {skip} without location, {len(bad)} to fix")
    if not results:
        print("No table with 'Evidence' and 'Quote' columns found.")
        return 1
    return 1 if bad else 0


# ---------- cli ----------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump", help="code without outputs, numbered for citations")
    p.add_argument("target")
    p.add_argument("--imports", action="store_true", help="also dump project-local modules and %%run files the target uses")
    p.add_argument("--out")
    p = sub.add_parser("scan", help="facts + candidate flags")
    p.add_argument("target")
    p.add_argument("--out")
    p = sub.add_parser("verify", help="check every Evidence/Quote pair of a report")
    p.add_argument("report")
    p.add_argument("--target", required=True, help="the reviewed notebook/script (to resolve file names)")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        return cmd_verify(Path(a.report), Path(a.target))
    target = Path(a.target)
    if not target.is_file():
        ap.error(f"not a file: {target}")
    if target.suffix.lower() not in (".py", ".ipynb"):
        ap.error(f"only Python code (.py or .ipynb) is supported, got: {target.name}")
    if target.suffix.lower() == ".ipynb":
        meta = json.loads(target.read_text(encoding="utf-8-sig")).get("metadata", {})
        lang = str(meta.get("kernelspec", {}).get("language") or meta.get("language_info", {}).get("name") or "python")
        if lang.lower() != "python":
            ap.error(f"notebook kernel language is {lang}: only Python notebooks are supported")
    out = Path(a.out) if a.out else None
    return cmd_dump(target, a.imports, out) if a.cmd == "dump" else cmd_scan(target, out)


if __name__ == "__main__":
    sys.exit(main())
