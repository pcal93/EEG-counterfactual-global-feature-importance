"""
Agreement between CoMSI and SHAP for different background sizes of SHAP.

For every experiment (dataset x classifier) and every fold, the script computes
the Spearman correlation between the importance of CoMSI and the SHAP
importance computed with backgrounds of 10, 20, 50 and 100 instances (columns
SHAP_bg10 ... SHAP_bg100 of the sheet Feature Importance).

The summary per dataset, classifier and background reports median, quartiles,
mean and standard deviation over the folds. A paired Wilcoxon test over the
folds compares the correlation obtained with each background with the one
obtained with 100 instances, with Holm correction over the comparisons of each
dataset x classifier.

Usage
    python scripts/shap_background_agreement.py \\
        --files "results/default_SYNTH_COI/*/fi_*.xlsx" "results/tuned_BCI_2/*/fi_*.xlsx" \\
                "results/tuned_BCI_SOFTPRO/*/fi_*.xlsx" \\
        --out results/analysis/shap_background_agreement.xlsx
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

COL_RE = re.compile(r"^(?:Run (\d+) )?Fold (\d+) (.+)$")
BG_RE = re.compile(r"^SHAP_bg(\d+)$")
FILE_RE = re.compile(r"^fi_(tuned|default)_(.+)_([^_]+)\.xlsx$")
OURS = "CoMSI"
REF_BG = 100
DS_NAME = {"SYNTH_COI": "Synthetic", "BCI_2": "Dataset A", "BCI_SOFTPRO": "Dataset B"}
DS_ORDER = ["SYNTH_COI", "BCI_2", "BCI_SOFTPRO"]
MODEL_ORDER = ["DecisionTree", "MLP", "RandomForest", "SVC"]


def read_importances(path):
    raw = pd.read_excel(path, sheet_name="Feature Importance", index_col=0)
    raw = raw.dropna(how="all")
    raw.index = raw.index.astype(str)
    out = {}
    for col in raw.columns:
        m = COL_RE.match(str(col).strip())
        if m:
            out[(int(m.group(1) or 1), int(m.group(2)), m.group(3).strip())] = raw[col]
    return out


def _rho(a, b):
    a = a.reindex(b.index).to_numpy(float)
    b = b.to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok]).statistic)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p[idx]))
    out[idx] = adj
    return out


def per_fold(path, dataset, model):
    imp = read_importances(path)
    folds = sorted({(r, f) for r, f, _ in imp})
    rows = []
    for run, fold in folds:
        bgs = sorted(int(BG_RE.match(m).group(1)) for (r, f, m) in imp
                     if r == run and f == fold and BG_RE.match(m))
        ours = imp.get((run, fold, OURS))
        ref = imp.get((run, fold, f"SHAP_bg{REF_BG}"))
        for bg in bgs:
            shap_bg = imp[(run, fold, f"SHAP_bg{bg}")]
            rows.append({"dataset": dataset, "model": model, "run": run, "fold": fold,
                         "background": bg,
                         "rho_ours_shap": _rho(ours, shap_bg) if ours is not None else np.nan,
                         "rho_shap_vs_bg100": _rho(shap_bg, ref) if ref is not None else np.nan})
        main = imp.get((run, fold, "SHAP"))
        if main is not None and ours is not None:
            rows.append({"dataset": dataset, "model": model, "run": run, "fold": fold,
                         "background": "main", "rho_ours_shap": _rho(ours, main),
                         "rho_shap_vs_bg100": _rho(main, ref) if ref is not None else np.nan})
    return pd.DataFrame(rows)


def summarise(pf):
    rows = []
    for (ds, mod, bg), d in pf.groupby(["dataset", "model", "background"], sort=False):
        x = d["rho_ours_shap"].dropna()
        s = d["rho_shap_vs_bg100"].dropna()
        rows.append({"dataset": ds, "model": mod, "background": bg, "folds": len(x),
                     "median": x.median(), "q1": x.quantile(.25), "q3": x.quantile(.75),
                     "mean": x.mean(), "sd": x.std(),
                     "shap_stability_median": s.median() if len(s) else np.nan,
                     "shap_stability_mean": s.mean() if len(s) else np.nan})
    return pd.DataFrame(rows)


def tests(pf):
    rows = []
    for (ds, mod), d in pf.groupby(["dataset", "model"], sort=False):
        piv = d[d.background != "main"].pivot_table(index=["run", "fold"], columns="background",
                                                    values="rho_ours_shap")
        if REF_BG not in piv:
            continue
        block = []
        for bg in [c for c in piv.columns if c != REF_BG]:
            diff = (piv[bg] - piv[REF_BG]).dropna()
            p = wilcoxon(diff).pvalue if len(diff) >= 6 and not np.allclose(diff, 0) else np.nan
            block.append({"dataset": ds, "model": mod, "background": bg,
                          "vs": REF_BG, "folds": len(diff),
                          "median_diff": diff.median(), "p": p})
        if block:
            ph = holm([b["p"] for b in block])
            for b, h in zip(block, ph):
                b["p_holm"] = h
            rows += block
    return pd.DataFrame(rows)


def paper_table(summ, fmt="median"):
    """Rows dataset x classifier, columns the backgrounds; 'median' or 'median_iqr'."""
    s = summ[summ.background != "main"].copy()
    if fmt == "median_iqr":
        s["cell"] = s.apply(lambda r: f"{r['median']:.2f} [{r.q1:.2f}, {r.q3:.2f}]", axis=1)
    else:
        s["cell"] = s["median"].map(lambda v: f"{v:.2f}")
    t = s.pivot_table(index=["dataset", "model"], columns="background", values="cell",
                      aggfunc="first")
    t.columns = [f"{c} instances" for c in t.columns]
    t = t.reset_index()
    t["_d"] = t.dataset.map({d: i for i, d in enumerate(DS_ORDER)}).fillna(99)
    t["_m"] = t.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    t = t.sort_values(["_d", "_m"]).drop(columns=["_d", "_m"])
    t["dataset"] = t.dataset.map(lambda d: DS_NAME.get(d, d))
    return t.reset_index(drop=True)


def run(files, out=None, fmt="median"):
    pfs = []
    for f in files:
        m = FILE_RE.match(os.path.basename(f))
        if not m:
            print("skipped (unrecognised file name):", f)
            continue
        _, ds, mod = m.groups()
        pf = per_fold(f, ds, mod)
        if pf.empty:
            print("no SHAP_bg column in", f)
            continue
        print(f"{ds:12s} {mod:13s} fold {pf[['run', 'fold']].drop_duplicates().shape[0]:3d}  "
              f"background {sorted(b for b in pf.background.unique() if b != 'main')}")
        pfs.append(pf)
    if not pfs:
        raise FileNotFoundError("no fi_*.xlsx workbook with SHAP_bg columns")
    pf = pd.concat(pfs, ignore_index=True)
    summ = summarise(pf)
    tst = tests(pf)
    table = paper_table(summ, fmt)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with pd.ExcelWriter(out) as w:
            table.to_excel(w, sheet_name="Table", index=False)
            paper_table(summ, "median_iqr").to_excel(w, sheet_name="Table IQR", index=False)
            summ.to_excel(w, sheet_name="Summary", index=False)
            tst.to_excel(w, sheet_name="Tests vs bg100", index=False)
            pf.to_excel(w, sheet_name="Per Fold", index=False)
        print("written", out)
    return table, summ, tst, pf


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True, help="fi_*.xlsx workbooks or glob patterns")
    ap.add_argument("--out", default="shap_background_agreement.xlsx")
    ap.add_argument("--fmt", choices=["median", "median_iqr"], default="median")
    a = ap.parse_args()
    files = sorted({f for g in a.files for f in (glob.glob(g) or [g])})
    table, _, tst, _ = run(files, a.out, a.fmt)
    print(table.to_string(index=False))
    if not tst.empty:
        print(tst.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
