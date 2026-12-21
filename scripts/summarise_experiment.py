"""
Summary of a main experiment, one dataset at a time, for the quantities reported
in the paper.

For every classifier folder in ``<root>`` (for example
``results/tuned_BCI_2``) the script reads the workbook
``fi_<config>_<dataset>_<model>.xlsx`` and, when present, the counterfactual
quality metrics ``cf_validity_<dataset>_<model>.xlsx`` and
``cf_validity_<dataset>_DiCE.xlsx``, and reports

* Concordance   Spearman correlation between the ranking of SHAP and that of
                every other method in every fold; median and interquartile
                range over the folds, and paired two-sided Wilcoxon tests of
                CoMSI against each other method, with Holm correction over
                the comparisons of each classifier.
* Times         execution time of every method: mean, standard deviation and
                95% confidence interval over the folds. The time of CoMSI
                excludes the recording of the counterfactuals.
* Performance   balanced accuracy on training and test data.
* Search        success rate of the recursive search of CoMSI (the share of
                evaluated subsets, excluding the root, that change the
                prediction), the success rate of single-feature substitutions
                and the number of subsets evaluated per pair.
* Counterfactuals  validity, plausibility (1/LOF), stability within a run and
                across seeds, proximity (normalised L2 distance) and sparsity
                (number of substituted features) of CoMSI and DiCE: mean and
                median over the folds, and number of folds in which CoMSI is
                better.
                ``validity_target`` is the fraction of prediction changes that
                reach the class of the donor.

Usage
    python scripts/summarise_experiment.py results/tuned_BCI_2
    python scripts/summarise_experiment.py results/default_SYNTH_COI --out summary.xlsx

The agreement with the expected importance, ROAR and the data randomisation
check of the synthetic dataset are summarised by ``fidelity_report.py``, and
the agreement with SHAP for different background sizes by
``shap_background_agreement.py``.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from removal_curves import holm, read_importances, read_run_config  # noqa: E402

REFERENCE = "SHAP"
PROPOSED = "CoMSI"
COMPARED = ["CoMSI", "BoCSoR", "BoCSoRr*", "SAGE", "DiCE"]
TIMED = ["CoMSI", "BoCSoR", "BoCSoRr*", "SHAP", "SAGE", "DiCE"]
MODELS = ["DecisionTree", "MLP", "RandomForest", "SVC"]

# counterfactual metrics: column of the cf_validity "Per Fold" sheet, and
# whether higher values are better
CF_METRICS = {
    "validity": ("validity_model_mean", True),
    "plausibility": ("plausibility_median", True),
    "stability_within_run": ("stability_within_median", True),
    "proximity_l2": ("l2_norm_mean", False),
    "sparsity": ("sparsity_mean", False),
    "validity_target": ("validity_target_mean", True),
}


def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    h = se * t_dist.ppf((1 + conf) / 2, n - 1)
    return m, m - h, m + h


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok]).statistic)


# ------------------------------------------------------------------ concordance
def concordance(xlsx, model):
    imps = read_importances(xlsx)
    folds = sorted({(r, f) for r, f, _ in imps})
    rows = []
    for run, fold in folds:
        ref = imps.get((run, fold, REFERENCE))
        if ref is None:
            continue
        for m in COMPARED:
            v = imps.get((run, fold, m))
            if v is None:
                continue
            rows.append({"model": model, "run": run, "fold": fold, "method": m,
                         "spearman_vs_shap": _spearman(v.reindex(ref.index), ref)})
    per_fold = pd.DataFrame(rows)
    if per_fold.empty:
        return per_fold, pd.DataFrame(), pd.DataFrame()

    summ = (per_fold.groupby(["model", "method"], sort=False)["spearman_vs_shap"]
            .agg(n_folds="count", median="median",
                 q1=lambda s: s.quantile(.25), q3=lambda s: s.quantile(.75),
                 mean="mean", sd="std").reset_index())

    piv = per_fold.pivot_table(index=["run", "fold"], columns="method",
                               values="spearman_vs_shap")
    tests = []
    if PROPOSED in piv:
        for m in [c for c in COMPARED if c != PROPOSED and c in piv]:
            d = (piv[PROPOSED] - piv[m]).dropna()
            p = (wilcoxon(d).pvalue if len(d) >= 6 and not np.allclose(d, 0)
                 else np.nan)
            tests.append({"model": model, "A": PROPOSED, "B": m, "n_folds": len(d),
                          "median_A_minus_B": d.median(),
                          "A_higher_in": int((d > 0).sum()), "p": p})
    tests = pd.DataFrame(tests)
    if not tests.empty:
        tests["p_holm"] = holm(tests["p"].values)
    return per_fold, summ, tests


# ------------------------------------------------------------------ times
def times(xlsx, model, dataset):
    t = pd.read_excel(xlsx, sheet_name="Computation Times", index_col=0)
    rows = []
    for m in TIMED:
        key = f"{m} {dataset}"
        if key not in t.index:
            continue
        v = pd.to_numeric(t.loc[key], errors="coerce").to_numpy(float)
        mu, lo, hi = mean_ci(v)
        rows.append({"model": model, "method": m, "n_folds": int(np.isfinite(v).sum()),
                     "mean_s": mu, "sd_s": np.nanstd(v, ddof=1), "ci_lo": lo, "ci_hi": hi,
                     "median_s": np.nanmedian(v)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ performance
def performance(xlsx, model):
    perf = pd.read_excel(xlsx, sheet_name="Model Performance")
    rows = []
    for col in ["balanced_accuracy_train", "balanced_accuracy_test",
                "accuracy_train", "accuracy_test"]:
        if col not in perf:
            continue
        mu, lo, hi = mean_ci(perf[col])
        rows.append({"model": model, "metric": col, "n_folds": len(perf),
                     "mean": mu, "ci_lo": lo, "ci_hi": hi,
                     "median": perf[col].median(), "min": perf[col].min(),
                     "max": perf[col].max()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ search of CoMSI
def search(xlsx, model):
    sheets = pd.ExcelFile(xlsx).sheet_names
    if "CoMSI Search" not in sheets:
        return pd.DataFrame()
    s = pd.read_excel(xlsx, sheet_name="CoMSI Search")
    cols = ["node_success_rate_excl_root", "single_feature_success_rate",
            "nodes_per_pair", "pair_success_rate", "minimal_cfs_per_pair"]
    out = {"model": model, "n_folds": len(s)}
    for c in cols:
        if c in s:
            out[f"{c}_mean"] = s[c].mean()
            out[f"{c}_median"] = s[c].median()
    return pd.DataFrame([out])


# ------------------------------------------------------------------ counterfactuals
def _cf_sheet(path, sheet):
    if not os.path.exists(path):
        return None
    if sheet not in pd.ExcelFile(path).sheet_names:
        return None
    return pd.read_excel(path, sheet_name=sheet)


def counterfactuals(mdir, dataset, model):
    ours = os.path.join(mdir, f"cf_validity_{dataset}_{model}.xlsx")
    dice = os.path.join(mdir, f"cf_validity_{dataset}_DiCE.xlsx")
    po, pdice = _cf_sheet(ours, "Per Fold"), _cf_sheet(dice, "Per Fold")
    if po is None:
        return pd.DataFrame()
    rows = []
    keys = ["run", "fold"] if {"run", "fold"} <= set(po.columns) else None
    for name, (col, higher) in CF_METRICS.items():
        if col not in po:
            continue
        row = {"model": model, "metric": name, "CoMSI_mean": po[col].mean(),
               "CoMSI_median": po[col].median()}
        if pdice is not None and col in pdice:
            row["DiCE_mean"] = pdice[col].mean()
            row["DiCE_median"] = pdice[col].median()
            if keys:
                m = po[keys + [col]].merge(pdice[keys + [col]], on=keys,
                                           suffixes=("_o", "_d")).dropna()
                diff = m[f"{col}_o"] - m[f"{col}_d"]
                row["n_folds_paired"] = len(m)
                row["CoMSI_better_in"] = int(((diff > 0) if higher else (diff < 0)).sum())
        rows.append(row)
    ao = _cf_sheet(ours, "Across Runs Summary")
    ad = _cf_sheet(dice, "Across Runs Summary")
    if ao is not None and "stability_across_median" in ao:
        row = {"model": model, "metric": "stability_across_seeds",
               "CoMSI_median": float(ao["stability_across_median"].iloc[0])}
        if ad is not None and "stability_across_median" in ad:
            row["DiCE_median"] = float(ad["stability_across_median"].iloc[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in ("n_folds_paired", "CoMSI_better_in"):
        if c in out:
            out[c] = out[c].astype("Int64")
    return out


# ------------------------------------------------------------------ main
def run(root, out=None):
    root = os.path.abspath(root)
    parts = {k: [] for k in ("conc_fold", "conc", "conc_tests", "times",
                             "perf", "search", "cf")}
    dataset = config = None
    for model in MODELS:
        mdir = os.path.join(root, model)
        files = [f for f in glob.glob(os.path.join(mdir, "fi_*.xlsx"))
                 if re.match(r"^fi_(tuned|default)_", os.path.basename(f))]
        if not files:
            continue
        xlsx = files[0]
        rc = read_run_config(xlsx)
        dataset = rc["datasets"][0]
        config = rc.get("model_config") or os.path.basename(xlsx).split("_")[1]
        a, b, c = concordance(xlsx, model)
        parts["conc_fold"].append(a); parts["conc"].append(b); parts["conc_tests"].append(c)
        parts["times"].append(times(xlsx, model, dataset))
        parts["perf"].append(performance(xlsx, model))
        parts["search"].append(search(xlsx, model))
        parts["cf"].append(counterfactuals(mdir, dataset, model))
    if dataset is None:
        raise SystemExit(f"no fi_*.xlsx workbook found in {root}/<model>/")
    res = {k: (pd.concat([x for x in v if x is not None and not x.empty],
                         ignore_index=True)
               if any(x is not None and not x.empty for x in v) else pd.DataFrame())
           for k, v in parts.items()}

    out = out or os.path.join(root, f"summary_{config}_{dataset}.xlsx")
    with pd.ExcelWriter(out) as w:
        for sheet, key in [("Concordance", "conc"), ("Concordance Tests", "conc_tests"),
                           ("Concordance Per Fold", "conc_fold"), ("Times", "times"),
                           ("Performance", "perf"), ("CoMSI Search", "search"),
                           ("Counterfactuals", "cf")]:
            if not res[key].empty:
                res[key].to_excel(w, sheet_name=sheet, index=False)

    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    print(f"{dataset} | {config} | {root}\n")
    if not res["conc"].empty:
        print("Concordance with SHAP (median Spearman over the folds)")
        print(res["conc"].pivot(index="method", columns="model", values="median")
              .reindex(COMPARED).to_string(float_format=fmt))
    if not res["conc_tests"].empty:
        print("\nCoMSI vs other methods (Wilcoxon, Holm)")
        print(res["conc_tests"][["model", "B", "median_A_minus_B", "p_holm"]]
              .to_string(index=False, float_format=fmt))
    if not res["times"].empty:
        print("\nExecution time (s), mean over the folds")
        print(res["times"].pivot(index="method", columns="model", values="mean_s")
              .reindex(TIMED).to_string(float_format=lambda x: f"{x:.1f}"))
    if not res["perf"].empty:
        print("\nBalanced accuracy, mean over the folds")
        print(res["perf"][res["perf"].metric.str.startswith("balanced")]
              .pivot(index="metric", columns="model", values="mean")
              .to_string(float_format=fmt))
    if not res["cf"].empty:
        print("\nCounterfactuals, over the folds")
        print(res["cf"].to_string(index=False, float_format=fmt))
    print(f"\nWritten {out}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="results/<config>_<dataset>")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.root, a.out)


if __name__ == "__main__":
    main()
