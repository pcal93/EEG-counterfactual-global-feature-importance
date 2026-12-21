"""
Feature removal tests on the results of a completed experiment.

For every fold the script rebuilds the split and the model exactly as in
run_experiment.py, reads the importance of every method from the fi_*.xlsx
workbook and removes the features in the order given by the method. A ranking
faithful to the model puts first the features that the model actually uses, so
removing them first must degrade the prediction faster than a random order.

Two variants are available.

1. Deletion / insertion with a mean baseline (no retraining). Deletion starts
   from the test data and replaces the top k features with their training
   mean; insertion starts from the vector of means and restores the true values
   of the top k features. The main measure is the mean probability that the
   model assigns to the class it predicted on the original test data, and the
   secondary one is the balanced accuracy. Lower deletion areas and higher
   insertion areas are better.

2. ROAR, RemOve And Retrain (Hooker et al., 2019), used in the paper
   (``--roar`` or ``--roar-only``). The top k features are replaced by their
   training mean in both training and test data and the model is retrained with
   the same hyperparameters; the balanced accuracy on the test data is
   recorded. A lower area under the curve indicates a more faithful ranking.

Ties: when a method gives the same value to several features their order is
undefined, so the curves are averaged over ``--n-ties`` orders with ties broken
at random. Non-finite values: +inf first, NaN last.

References in every fold:
  Random  mean of ``--n-random`` random orders
  GT      expected order, for the synthetic dataset. It is a reference, not an
          upper bound: a model can use a redundant feature instead of an
          informative one.

Usage
    python scripts/removal_curves.py --roar-only \\
        --xlsx results/default_SYNTH_COI/DecisionTree/fi_default_SYNTH_COI_DecisionTree.xlsx

Output, in the folder removal/ next to the workbook:
    removal_<config>_<dataset>_<model>.xlsx
        Curves, AUC, Summary, Tests            deletion/insertion
        ROAR Curves, ROAR AUC, ROAR Summary,   with --roar
        ROAR Tests
        Model Check   rebuilt accuracy vs Model Performance
        Config
    removal_<config>_<dataset>_<model>.png   mean curves
    roar_<config>_<dataset>_<model>.png      with --roar
"""

import _path  # noqa: F401

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, accuracy_score

from DataLoaderGrouped import DataLoaderGrouped
from cv_grouped import iter_grouped_splits
from models import build_model

warnings.filterwarnings("ignore")

# with a single seed the runner writes "Fold k Method", without "Run r"
COL_RE = re.compile(r"^(?:Run (\d+) )?Fold (\d+) (.+)$")
DEFAULT_EXCLUDE_RE = re.compile(r"^SHAP_bg\d+$")   # sensitivity sweep of SHAP

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ----------------------------------------------------------------------------
# reading the results
# ----------------------------------------------------------------------------

def read_run_config(path):
    # keep_default_na=False: otherwise pandas reads the JSON "null" as NaN
    rc = pd.read_excel(path, sheet_name="Run Config", keep_default_na=False)
    return {r["key"]: json.loads(r["value"]) if r["value"] != "" else None
            for _, r in rc.iterrows()}


def read_importances(path):
    """dict (run, fold, method) -> pd.Series indexed by feature."""
    raw = pd.read_excel(path, sheet_name="Feature Importance", index_col=0)
    raw.index = raw.index.astype(str)
    out = {}
    for col in raw.columns:
        m = COL_RE.match(str(col).strip())
        if m:
            run = int(m.group(1)) if m.group(1) else 1
            out[(run, int(m.group(2)), m.group(3).strip())] = raw[col]
    return out


def infer_config(path, rc):
    if rc.get("model_config") in ("tuned", "default"):
        return rc["model_config"]
    m = re.match(r"^fi_(tuned|default)_", os.path.basename(path))
    return m.group(1) if m else "tuned"


def make_runner(config):
    """Kept for compatibility: the 'runner' is just the hyperparameter config."""
    return config


def fit_model(runner, dataset, model_name, feature_names, cat, X, y):
    model, _ = build_model(model_name, X, y, dataset_name=dataset, config=runner)
    return model


# ----------------------------------------------------------------------------
# orders
# ----------------------------------------------------------------------------

def order_from_importance(v, rng):
    """Decreasing order; ties broken at random, +inf first, NaN last."""
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = -np.inf
    return np.lexsort((rng.random(len(v)), -v))


def n_distinct(v):
    v = np.asarray(v, float)
    v = np.where(np.isnan(v), -np.inf, v)
    return len(np.unique(v))


def seed_for(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------
# deletion / insertion
# ----------------------------------------------------------------------------

def removal_curves(model, X_test, mu, order, pred_idx, y_test, columns):
    """
    Deletion and insertion curves for one order. All steps k = 0..F are
    evaluated with a single call to predict_proba per variant.

    Returns dict variant -> (prob[F+1], bacc[F+1]).
    """
    n, F = X_test.shape
    out = {}
    for variant in ("deletion", "insertion"):
        blocks = np.empty((F + 1, n, F))
        cur = X_test.copy() if variant == "deletion" else np.tile(mu, (n, 1))
        blocks[0] = cur
        for k in range(1, F + 1):
            j = order[k - 1]
            cur[:, j] = mu[j] if variant == "deletion" else X_test[:, j]
            blocks[k] = cur
        flat = pd.DataFrame(blocks.reshape(-1, F), columns=columns)
        P = model.predict_proba(flat).reshape(F + 1, n, -1)
        prob = P[:, np.arange(n), pred_idx].mean(axis=1)
        yhat = model.classes_[P.argmax(axis=2)]
        bacc = np.array([balanced_accuracy_score(y_test, yhat[k])
                         for k in range(F + 1)])
        out[variant] = (prob, bacc)
    return out


def auc(curve):
    F = len(curve) - 1
    return float(_trapz(curve, np.linspace(0, 1, F + 1)))


# ----------------------------------------------------------------------------
# ROAR
# ----------------------------------------------------------------------------

class RoarCache:
    """Retrain once per (fold, set of removed features)."""

    def __init__(self, runner, dataset, model_name, feature_names, cat,
                 X_train, y_train, X_test, y_test, mu):
        self.args = (runner, dataset, model_name, feature_names, cat)
        self.Xtr, self.ytr = X_train, y_train
        self.Xte, self.yte = X_test, y_test
        self.mu = mu
        self.cache = {}
        self.n_fit = 0

    def score(self, removed):
        key = frozenset(int(j) for j in removed)
        if key not in self.cache:
            Xtr, Xte = self.Xtr.copy(), self.Xte.copy()
            cols = [self.Xtr.columns[j] for j in key]
            for c, j in zip(cols, key):
                Xtr[c] = self.mu[j]
                Xte[c] = self.mu[j]
            m = fit_model(*self.args, Xtr, self.ytr)
            yhat = m.predict(Xte)
            self.cache[key] = (balanced_accuracy_score(self.yte, yhat),
                               accuracy_score(self.yte, yhat))
            self.n_fit += 1
        return self.cache[key]


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------

def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    q = p[ok][idx]
    m = len(q)
    adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * q))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def paired_tests(auc_df, value_col, reference, better):
    """
    Paired Wilcoxon signed-rank test over the folds, with Holm correction.
    better = 'lower' (deletion, ROAR) or 'higher' (insertion).
    Two families: reference vs every other method, every method vs Random.
    """
    piv = auc_df.pivot_table(index=["run", "fold"], columns="method",
                             values=value_col)
    rows = []

    def one(a, b, family):
        if a not in piv or b not in piv:
            return
        d = (piv[a] - piv[b]).dropna()
        if len(d) < 6:
            p, w = np.nan, np.nan
        elif np.allclose(d, 0):
            p, w = 1.0, 0.0
        else:
            w, p = wilcoxon(d, zero_method="wilcox")
        sign = 1 if better == "higher" else -1
        rows.append({"family": family, "metric": value_col, "A": a, "B": b,
                     "n_folds": len(d), "median_A_minus_B": float(np.median(d)),
                     "A_better_in": int(((sign * d) > 0).sum()),
                     "W": w, "p": p})

    others = [m for m in piv.columns if m not in (reference, "Random", "GT")]
    if reference in piv:
        for m in others:
            one(reference, m, f"{reference} vs method")
    for m in others + ([reference] if reference in piv else []) + \
            (["GT"] if "GT" in piv else []):
        one(m, "Random", "method vs Random")

    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = np.nan
    for fam, idx in t.groupby("family").groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].values)
    return t


def summarise(auc_df, cols):
    g = auc_df.groupby("method")[cols]
    s = g.agg(["mean", "std", "median"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


# ----------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------

COLORS = {          # fixed colour per method
    "CoMSI": "#257de0",
    "BoCSoR": "#4d4d4d",
    "BoCSoRr*": "#ee7fac",
    "SHAP": "#f47230",
    "SAGE": "#f2a600",
    "DiCE": "#6a4ce2",
}


# Names used in the figures of the paper. The ground truth order stays in the
# workbooks but is not drawn.
PAPER_LABELS = {
    "CoMSI": "Our Approach",
    "BoCSoR": "BoCSoR",
    "BoCSoRr*": "BoCSoRr*",
    "SHAP": "SHAP",
    "SAGE": "SAGE",
    "DiCE": "DiCE",
    "Random": "Random",
}
PAPER_ORDER = list(PAPER_LABELS.values())
PAPER_COLORS = {"Our Approach": "#257de0", "BoCSoR": "#4d4d4d", "BoCSoRr*": "#ee7fac",
                "SHAP": "#f47230", "SAGE": "#f2a600", "DiCE": "#6a4ce2"}


def paper_label(method):
    if method in PAPER_LABELS:
        return PAPER_LABELS[method]
    return None


def paper_style(label):
    if label == "Random":
        return dict(color="#6b6b6b", lw=1.6, ls="--", zorder=1)
    return dict(color=PAPER_COLORS.get(label, "#b5b5b5"),
                lw=2.6 if label == "Our Approach" else 1.6, ls="-",
                zorder=3 if label == "Our Approach" else 2)


def _paper_groups(df):
    """(paper label, rows) in the order of the paper, only the methods shown."""
    out = []
    for method, d in df.groupby("method"):
        lab = paper_label(method)
        if lab is not None:
            out.append((lab, d))
    return sorted(out, key=lambda t: PAPER_ORDER.index(t[0]))


def style_for(method):
    for key, c in COLORS.items():
        if method.startswith(key):
            lw = 2.4 if key == "CoMSI" else 1.6
            return dict(color=c, lw=lw, ls="-", zorder=3 if key == "CoMSI" else 2)
    if method == "Random":
        return dict(color="#6b6b6b", lw=1.6, ls="--", zorder=1)
    if method == "GT":
        return dict(color="#111111", lw=1.6, ls=":", zorder=1)
    return dict(color="#b5b5b5", lw=1.0, ls="-", zorder=0)


def plot_removal(curves, title, path, metric="prob"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ylabel = {"prob": "mean prob. of originally predicted class",
              "bacc": "balanced accuracy"}[metric]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    mean = (curves.groupby(["variant", "method", "k"])[metric].mean()
            .reset_index())
    F = curves["k"].max()
    for ax, variant in zip(axes, ("deletion", "insertion")):
        sub = mean[mean["variant"] == variant]
        for label, d in _paper_groups(sub):
            ax.plot(d["k"] / F, d[metric], label=label, **paper_style(label))
        ax.set_title(f"{variant.capitalize()}  "
                     f"({'lower' if variant == 'deletion' else 'higher'} is better)",
                     fontsize=10)
        ax.set_xlabel("fraction of features " +
                      ("removed" if variant == "deletion" else "inserted"))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roar(rc, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean = rc.groupby(["method", "k"])["bacc"].mean().reset_index()
    F = rc["F"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, d in _paper_groups(mean):
        ax.plot(d["k"] / F, d["bacc"], marker="o", ms=3, label=label,
                **paper_style(label))
    ax.set_xlabel("fraction of features removed and model retrained")
    ax.set_ylabel("test balanced accuracy")
    ax.set_title("ROAR (lower is better)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
              fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xlsx", required=True, help="fi_*.xlsx workbook of one classifier")
    p.add_argument("--base-path", default=_path.ROOT,
                   help="folder that contains data/")
    p.add_argument("--config", choices=["tuned", "default"], default=None,
                   help="normally inferred from the workbook")
    p.add_argument("--methods", nargs="+", default=None,
                   help="methods to evaluate (default all except SHAP_bg*)")
    p.add_argument("--exclude", nargs="+", default=[],
                   help="methods to exclude, for example DiCE")
    p.add_argument("--reference", default=None,
                   help="reference method of the tests (default CoMSI)")
    p.add_argument("--n-random", type=int, default=50,
                   help="random orders of the Random baseline")
    p.add_argument("--n-ties", type=int, default=10,
                   help="draws used to break ties")
    p.add_argument("--max-test", type=int, default=None,
                   help="subsample of the test data per fold (default all)")
    p.add_argument("--folds-limit", type=int, default=None,
                   help="use only the first N folds (quick tests)")
    p.add_argument("--roar", action="store_true")
    p.add_argument("--roar-only", action="store_true",
                   help="ROAR only, without deletion/insertion")
    p.add_argument("--roar-k", type=int, nargs="+", default=None,
                   help="numbers of removed features (default 9 steps between 0 and F)")
    p.add_argument("--roar-random", type=int, default=5,
                   help="random orders of the Random baseline in ROAR")
    p.add_argument("--roar-folds", type=int, default=None,
                   help="ROAR on the first N folds only (default all)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--tol", type=float, default=1e-6,
                   help="tolerance of the accuracy check")
    return p.parse_args()


DEFAULTS = dict(base_path=_path.ROOT, config=None, methods=None, exclude=(),
                reference=None, n_random=50, n_ties=10, max_test=None,
                folds_limit=None, roar=False, roar_k=None, roar_random=5,
                roar_folds=None, out_dir=None, tol=1e-6, deletion=True)


def run_removal(xlsx, **kwargs):
    """
    Interface for notebooks: same parameters as the command line, with dashes
    replaced by underscores. Returns a dict of DataFrames (summary, tests, auc,
    curves, roar_summary, roar_tests, roar_auc, roar_curves, check) and the
    paths of the files written.
    """
    from types import SimpleNamespace
    unknown = set(kwargs) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown parameters: {sorted(unknown)}")
    args = SimpleNamespace(xlsx=xlsx, **{**DEFAULTS, **kwargs})
    args.exclude = list(args.exclude or [])
    return _run(args)


def main():
    a = parse_args()
    a.deletion = not a.roar_only
    if a.roar_only:
        a.roar = True
    _run(a)


def _run(args):
    if not getattr(args, "deletion", True):
        args.roar = True             # without deletion only ROAR remains
    xlsx = os.path.abspath(args.xlsx)
    rc = read_run_config(xlsx)
    if rc.get("randomise"):
        raise ValueError("The workbook comes from a randomised run: the removal "
                         "tests must be run on the original run.")

    config = args.config or infer_config(xlsx, rc)
    dataset = rc["datasets"][0]
    model_name = rc["model"]
    n_splits, seeds = int(rc["n_splits"]), tuple(rc["seeds"])

    out_dir = args.out_dir or os.path.join(os.path.dirname(xlsx), "removal")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{config}_{dataset}_{model_name}"

    DataLoaderGrouped.set_path(args.base_path)
    (features, labels, groups, _num, cat, _cols) = DataLoaderGrouped.load(dataset)
    feature_names = list(features.columns)
    F = len(feature_names)

    imps = read_importances(xlsx)
    all_methods = sorted({m for (_, _, m) in imps})
    if args.methods:
        methods = [m for m in args.methods if m in all_methods]
        missing = set(args.methods) - set(methods)
        if missing:
            print(f"WARNING: methods not found in the workbook: {sorted(missing)}")
    else:
        methods = [m for m in all_methods if not DEFAULT_EXCLUDE_RE.match(m)]
    methods = [m for m in methods if m not in args.exclude]
    reference = args.reference or next(
        (m for m in methods if m.startswith("CoMSI")), methods[0])

    gt = None
    try:
        from ground_truth_eval import EXPECTED, expected_vector
        if dataset in EXPECTED:
            gt = expected_vector(feature_names, dataset)
    except Exception as e:                                      # noqa: BLE001
        print(f"expected order not available: {e}")

    perf = pd.read_excel(xlsx, sheet_name="Model Performance")
    runner = make_runner(config)

    print(f"{os.path.basename(xlsx)}")
    print(f"  dataset {dataset}  model {model_name}  config {config}")
    print(f"  methods  {methods}")
    print(f"  reference in the tests: {reference}"
          f"{'   expected order: yes' if gt is not None else ''}")

    curve_rows, auc_rows, check_rows = [], [], []
    roar_rows, roar_auc_rows = [], []
    skipped = {}
    t_start = time.time()
    n_done = 0

    for run_id, fold_num, tr, te, info in iter_grouped_splits(
            features, labels, groups, n_splits=n_splits, seeds=seeds,
            stratified=True, verbose=False):
        if args.folds_limit and n_done >= args.folds_limit:
            break
        if (not args.deletion and args.roar_folds is not None
                and n_done >= args.roar_folds):
            break
        n_done += 1
        run = run_id + 1
        X_train, X_test = features.iloc[tr], features.iloc[te]
        y_train, y_test = labels[tr], labels[te]
        model = fit_model(runner, dataset, model_name, feature_names, cat,
                          X_train, y_train)

        # the rebuilt model must be the one of the experiment
        bacc0 = balanced_accuracy_score(y_test, model.predict(X_test))
        ref = perf[(perf["run"] == run) & (perf["fold"] == fold_num)]
        ref_b = float(ref["balanced_accuracy_test"].iloc[0]) if len(ref) else np.nan
        ok = bool(np.isfinite(ref_b) and abs(bacc0 - ref_b) <= args.tol)
        check_rows.append({"run": run, "fold": fold_num, "bacc_rebuilt": bacc0,
                           "bacc_experiment": ref_b, "match": ok})
        if not ok:
            print(f"  WARNING run {run} fold {fold_num}: balanced accuracy "
                  f"rebuilt {bacc0:.4f}, experiment {ref_b:.4f}")

        Xte = X_test.to_numpy(float)
        yte = np.asarray(y_test)
        if args.max_test and len(Xte) > args.max_test:
            rs = np.random.RandomState(seed_for("sub", run, fold_num))
            sel = rs.choice(len(Xte), args.max_test, replace=False)
            Xte, yte = Xte[sel], yte[sel]
        mu = X_train.to_numpy(float).mean(axis=0)
        pred = model.predict(pd.DataFrame(Xte, columns=feature_names))
        pred_idx = np.searchsorted(model.classes_, pred)

        def run_orders(name, orders):
            if not args.deletion:
                return
            acc = {v: [np.zeros(F + 1), np.zeros(F + 1)]
                   for v in ("deletion", "insertion")}
            for o in orders:
                r = removal_curves(model, Xte, mu, o, pred_idx, yte, feature_names)
                for v in r:
                    acc[v][0] += r[v][0]
                    acc[v][1] += r[v][1]
            n = len(orders)
            arow = {"run": run, "fold": fold_num, "method": name, "n_orders": n}
            for v in acc:
                prob, bacc = acc[v][0] / n, acc[v][1] / n
                for k in range(F + 1):
                    curve_rows.append({"run": run, "fold": fold_num,
                                       "method": name, "variant": v, "k": k,
                                       "frac": k / F, "prob": prob[k],
                                       "bacc": bacc[k]})
                arow[f"{v}_auc_prob"] = auc(prob)
                arow[f"{v}_auc_bacc"] = auc(bacc)
            auc_rows.append(arow)

        method_orders = {}
        for m in methods:
            s = imps.get((run, fold_num, m))
            if s is None:
                skipped.setdefault(m, []).append(f"r{run}f{fold_num}: missing")
                continue
            v = s.reindex(feature_names).to_numpy(float)
            if np.all(np.isnan(v)):
                skipped.setdefault(m, []).append(f"r{run}f{fold_num}: all NaN")
                continue
            if n_distinct(v) == 1:
                skipped.setdefault(m, []).append(f"r{run}f{fold_num}: constant")
                continue
            rng = np.random.default_rng(seed_for(m, run, fold_num))
            n_draw = 1 if n_distinct(v) == F else args.n_ties
            method_orders[m] = [order_from_importance(v, rng) for _ in range(n_draw)]
            run_orders(m, method_orders[m])

        rng = np.random.default_rng(seed_for("Random", run, fold_num))
        rand_orders = [rng.permutation(F) for _ in range(args.n_random)]
        run_orders("Random", rand_orders)
        if gt is not None:
            rng = np.random.default_rng(seed_for("GT", run, fold_num))
            gt_orders = [order_from_importance(gt, rng) for _ in range(args.n_ties)]
            run_orders("GT", gt_orders)

        # ---------------- ROAR ----------------
        if args.roar and (args.roar_folds is None or n_done <= args.roar_folds):
            ks = args.roar_k or sorted(set(np.round(np.linspace(0, F, 9)).astype(int)))
            cache = RoarCache(runner, dataset, model_name, feature_names, cat,
                              X_train, y_train, X_test, y_test, mu)
            roar_sets = {m: [o[0]] for m, o in method_orders.items()}
            roar_sets["Random"] = rand_orders[:args.roar_random]
            if gt is not None:
                roar_sets["GT"] = [gt_orders[0]]
            for name, orders in roar_sets.items():
                curve = np.zeros(len(ks))
                for o in orders:
                    curve += np.array([cache.score(o[:k])[0] for k in ks])
                curve /= len(orders)
                for k, b in zip(ks, curve):
                    roar_rows.append({"run": run, "fold": fold_num, "method": name,
                                      "k": k, "F": F, "bacc": b})
                roar_auc_rows.append({"run": run, "fold": fold_num, "method": name,
                                      "roar_auc_bacc": float(_trapz(curve, np.array(ks) / F))})
            roar_note = f", ROAR {cache.n_fit} riaddestramenti"
        else:
            roar_note = ""

        el = time.time() - t_start
        print(f"  run {run} fold {fold_num}  bacc {bacc0:.3f}  "
              f"[{el:6.1f}s{roar_note}]")

    if not args.deletion:
        return _finish_roar_only(args, xlsx, out_dir, stem, config, dataset,
                                 model_name, methods, reference, gt, skipped,
                                 check_rows, roar_rows, roar_auc_rows)

    curves = pd.DataFrame(curve_rows)
    aucs = pd.DataFrame(auc_rows)
    auc_cols = [c for c in aucs.columns if c.endswith(("_prob", "_bacc"))]
    summary = summarise(aucs, auc_cols)
    rand_mean = summary.set_index("method").loc["Random"]
    summary["deletion_gain_prob"] = rand_mean["deletion_auc_prob_mean"] - summary["deletion_auc_prob_mean"]
    summary["insertion_gain_prob"] = summary["insertion_auc_prob_mean"] - rand_mean["insertion_auc_prob_mean"]
    summary = summary.sort_values("deletion_auc_prob_mean")

    tests = pd.concat([
        paired_tests(aucs, "deletion_auc_prob", reference, "lower"),
        paired_tests(aucs, "insertion_auc_prob", reference, "higher"),
        paired_tests(aucs, "deletion_auc_bacc", reference, "lower"),
        paired_tests(aucs, "insertion_auc_bacc", reference, "higher"),
    ], ignore_index=True)

    out_x = os.path.join(out_dir, f"removal_{stem}.xlsx")
    with pd.ExcelWriter(out_x) as w:
        summary.to_excel(w, sheet_name="Summary", index=False)
        tests.to_excel(w, sheet_name="Tests", index=False)
        aucs.to_excel(w, sheet_name="AUC", index=False)
        curves.to_excel(w, sheet_name="Curves", index=False)
        if roar_rows:
            rc_df = pd.DataFrame(roar_rows)
            ra = pd.DataFrame(roar_auc_rows)
            summarise(ra, ["roar_auc_bacc"]).sort_values(
                "roar_auc_bacc_mean").to_excel(w, sheet_name="ROAR Summary", index=False)
            paired_tests(ra, "roar_auc_bacc", reference, "lower").to_excel(
                w, sheet_name="ROAR Tests", index=False)
            ra.to_excel(w, sheet_name="ROAR AUC", index=False)
            rc_df.to_excel(w, sheet_name="ROAR Curves", index=False)
        pd.DataFrame(check_rows).to_excel(w, sheet_name="Model Check", index=False)
        pd.DataFrame([{"key": k, "value": json.dumps(v, default=str)} for k, v in {
            "source": xlsx, "config": config, "dataset": dataset,
            "model": model_name, "methods": methods, "reference": reference,
            "baseline": "training mean", "n_random": args.n_random,
            "n_ties": args.n_ties, "max_test": args.max_test,
            "roar": args.roar, "roar_k": args.roar_k, "roar_random": args.roar_random,
            "roar_folds": args.roar_folds, "skipped": skipped,
            "ground_truth": gt is not None}.items()]).to_excel(
            w, sheet_name="Config", index=False)

    title = f"{dataset} | {model_name} | {config}"
    plot_removal(curves, title, os.path.join(out_dir, f"removal_{stem}.png"), "prob")
    plot_removal(curves, title + " | balanced accuracy",
                 os.path.join(out_dir, f"removal_bacc_{stem}.png"), "bacc")
    if roar_rows:
        plot_roar(pd.DataFrame(roar_rows), title,
                  os.path.join(out_dir, f"roar_{stem}.png"))

    # ---------------- printing ----------------
    n_bad = sum(not r["match"] for r in check_rows)
    print(f"\nRebuilt model identical to the experiment in "
          f"{len(check_rows) - n_bad}/{len(check_rows)} fold")
    if skipped:
        print("Methods skipped in some folds:")
        for m, why in skipped.items():
            print(f"  {m}: {len(why)} fold ({why[0]}{', ...' if len(why) > 1 else ''})")
    show = summary[["method", "deletion_auc_prob_mean", "deletion_auc_prob_std",
                    "insertion_auc_prob_mean", "insertion_auc_prob_std",
                    "deletion_gain_prob", "insertion_gain_prob"]].copy()
    show.columns = ["method", "AUC del", "sd", "AUC ins", "sd", "gain del", "gain ins"]
    print("\nDeletion / insertion, probability of the predicted class "
          "(AUC del: lower is better; AUC ins: higher is better)")
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    t = tests[tests["metric"] == "deletion_auc_prob"]
    if len(t):
        print("\nWilcoxon + Holm, deletion AUC (prob)")
        print(t[["family", "A", "B", "median_A_minus_B", "A_better_in", "n_folds",
                 "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    if roar_rows:
        ra = pd.DataFrame(roar_auc_rows)
        print("\nROAR, area under the balanced accuracy curve (lower is better)")
        print(summarise(ra, ["roar_auc_bacc"]).sort_values("roar_auc_bacc_mean")
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nResults in {out_x}")

    out = {"summary": summary, "tests": tests, "auc": aucs, "curves": curves,
           "check": pd.DataFrame(check_rows), "skipped": skipped,
           "dataset": dataset, "model": model_name, "config": config,
           "reference": reference, "xlsx": out_x,
           "png": os.path.join(out_dir, f"removal_{stem}.png"),
           "png_bacc": os.path.join(out_dir, f"removal_bacc_{stem}.png")}
    if roar_rows:
        ra = pd.DataFrame(roar_auc_rows)
        out.update({"roar_curves": pd.DataFrame(roar_rows), "roar_auc": ra,
                    "roar_summary": summarise(ra, ["roar_auc_bacc"])
                    .sort_values("roar_auc_bacc_mean"),
                    "roar_tests": paired_tests(ra, "roar_auc_bacc", reference, "lower"),
                    "png_roar": os.path.join(out_dir, f"roar_{stem}.png")})
    return out


def _finish_roar_only(args, xlsx, out_dir, stem, config, dataset, model_name,
                      methods, reference, gt, skipped, check_rows, roar_rows,
                      roar_auc_rows):
    """Write and print the results when only ROAR is computed."""
    rc_df = pd.DataFrame(roar_rows)
    ra = pd.DataFrame(roar_auc_rows)
    summ = summarise(ra, ["roar_auc_bacc"])
    rand = summ.set_index("method")["roar_auc_bacc_mean"].get("Random", np.nan)
    summ["roar_gain"] = rand - summ["roar_auc_bacc_mean"]
    summ = summ.sort_values("roar_auc_bacc_mean")
    tests = paired_tests(ra, "roar_auc_bacc", reference, "lower")
    check = pd.DataFrame(check_rows)

    out_x = os.path.join(out_dir, f"roar_{stem}.xlsx")
    with pd.ExcelWriter(out_x) as w:
        summ.to_excel(w, sheet_name="ROAR Summary", index=False)
        tests.to_excel(w, sheet_name="ROAR Tests", index=False)
        ra.to_excel(w, sheet_name="ROAR AUC", index=False)
        rc_df.to_excel(w, sheet_name="ROAR Curves", index=False)
        check.to_excel(w, sheet_name="Model Check", index=False)
        pd.DataFrame([{"key": k, "value": json.dumps(v, default=str)} for k, v in {
            "source": xlsx, "config": config, "dataset": dataset,
            "model": model_name, "methods": methods, "reference": reference,
            "baseline": "training mean", "roar_k": args.roar_k,
            "roar_random": args.roar_random, "roar_folds": args.roar_folds,
            "skipped": skipped, "ground_truth": gt is not None}.items()]).to_excel(
            w, sheet_name="Config", index=False)
    png = os.path.join(out_dir, f"roar_{stem}.png")
    plot_roar(rc_df, f"{dataset} | {model_name} | {config}", png)

    n_bad = int((~check["match"]).sum())
    print(f"\nRebuilt model identical to the experiment in "
          f"{len(check) - n_bad}/{len(check)} fold")
    if skipped:
        print("Methods skipped in some folds:")
        for m, why in skipped.items():
            print(f"  {m}: {len(why)} fold ({why[0]}{', ...' if len(why) > 1 else ''})")
    print("\nROAR, area under the balanced accuracy curve (lower is better)")
    print(summ[["method", "roar_auc_bacc_mean", "roar_auc_bacc_std", "roar_gain"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nResults in {out_x}")
    return {"roar_summary": summ, "roar_tests": tests, "roar_auc": ra,
            "roar_curves": rc_df, "check": check, "skipped": skipped,
            "dataset": dataset, "model": model_name, "config": config,
            "reference": reference, "xlsx": out_x, "png_roar": png}


if __name__ == "__main__":
    main()
