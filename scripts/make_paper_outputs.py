#!/usr/bin/env python3
"""
Collect the tables and figures of the paper from the outputs of the analysis
scripts (run by ``run_all.sh``).

    python scripts/make_paper_outputs.py --results results --out results/paper

Tables (``tables.xlsx``, one sheet per table, also as ``tables.md``)
    Table 2   agreement with the expected importance, synthetic dataset
              (median Spearman over the folds)
    Table 3   concordance with SHAP on Datasets A and B (median Spearman)
    Table 4   agreement with SHAP for background sizes 10, 20, 50 and 100
    Table 5   area under the ROAR curve, synthetic dataset (mean +/- sd)
    Table 6   peak memory (MB) on Datasets A and B, mean over the folds
    Table 7   execution time (s) on Datasets A and B, mean over the folds
    Table 8   quality of the counterfactuals, synthetic dataset
    and the balanced accuracy of the classifiers on training and test data.

Figures (png and pdf)
    figure4_roar_curves       ROAR curves, synthetic dataset
    figure5_randomisation     data randomisation check, synthetic dataset
    figure6_memory_vs_N       peak memory against the number of training instances

Table 1 lists the hyperparameters, which are set in ``src/models.py``.

As in the paper, the SVC on Dataset A is left out of Tables 3 and 4, because its
training balanced accuracy is close to chance level. A table is skipped when its
inputs are missing (for example when the EEG datasets are not available).
"""

import argparse
import os
import shutil

import pandas as pd

LABEL = {"CoMSI": "Our Approach", "BoCSoR": "BoCSoR", "BoCSoRr*": "BoCSoRr*",
         "SHAP": "SHAP", "SAGE": "SAGE", "DiCE": "DiCE"}
ORDER = ["Our Approach", "BoCSoR", "BoCSoRr*", "SHAP", "SAGE", "DiCE"]
MODELS = ["DecisionTree", "MLP", "RandomForest", "SVC"]
MNAME = {"DecisionTree": "Decision Tree", "MLP": "MLP",
         "RandomForest": "Random Forest", "SVC": "SVC"}
SHORT = {"DecisionTree": "DT", "MLP": "MLP", "RandomForest": "RF", "SVC": "SVC"}
EEG = [("BCI_2", "A"), ("BCI_SOFTPRO", "B")]
EXCLUDED = {("BCI_2", "SVC"), ("Dataset A", "SVC")}


def _read(path, sheet):
    if not os.path.exists(path):
        return None
    xl = pd.ExcelFile(path)
    return pd.read_excel(xl, sheet) if sheet in xl.sheet_names else None


def _label(s):
    return s.map(lambda m: LABEL.get(m, m))


def _grid(rows, cols):
    return pd.DataFrame(index=rows, columns=cols, dtype=object)


# ---------------------------------------------------------------- synthetic
def table2(res):
    gs = _read(os.path.join(res, "default_SYNTH_COI", "fidelity", "fidelity_SYNTH_COI.xlsx"),
               "GT Summary")
    if gs is None:
        return None
    t = _grid(ORDER, [MNAME[m] for m in MODELS])
    for _, r in gs.iterrows():
        if r.method in ORDER and r.model in MNAME:
            t.loc[r.method, MNAME[r.model]] = f"{r['median']:.2f}"
    return t.rename_axis("Method").reset_index()


def table5(res):
    s = _read(os.path.join(res, "default_SYNTH_COI", "fidelity", "fidelity_SYNTH_COI.xlsx"),
              "ROAR Summary")
    if s is None:
        return None
    t = _grid(ORDER + ["Random"], [MNAME[m] for m in MODELS])
    for _, r in s.iterrows():
        if r.method in t.index and r.model in MNAME:
            t.loc[r.method, MNAME[r.model]] = f"{r.auc_mean:.3f} ± {r.auc_sd:.3f}"
    return t.rename_axis("Method").reset_index()


def table8(res):
    cf = _read(os.path.join(res, "default_SYNTH_COI", "summary_default_SYNTH_COI.xlsx"),
               "Counterfactuals")
    if cf is None:
        return None
    metrics = [("validity", "Validity", "mean"),
               ("plausibility", "Plausibility (1/LOF)", "mean"),
               ("stability_within_run", "Stability within a run", "mean"),
               ("stability_across_seeds", "Stability across seeds", "median"),
               ("proximity_l2", "Proximity (normalised distance)", "mean"),
               ("sparsity", "Sparsity (substituted features)", "mean")]
    cols = ["Decision Tree", "Random Forest", "MLP", "SVC"]      # order of the paper
    rows = []
    for key, name, stat in metrics:
        for meth, pref in (("Our Approach", "CoMSI"), ("DiCE", "DiCE")):
            row = {"Metric": name, "Method": meth}
            for m in MODELS:
                r = cf[(cf.model == m) & (cf.metric == key)]
                c = f"{pref}_{stat}"
                if len(r) and c in r and pd.notna(r[c].iloc[0]):
                    row[MNAME[m]] = f"{r[c].iloc[0]:.3f}"
            rows.append(row)
    return pd.DataFrame(rows, columns=["Metric", "Method"] + cols)


# ---------------------------------------------------------------- EEG
def _eeg_cols(skip_excluded):
    return [(ds, m, f"{a} · {SHORT[m]}") for ds, a in EEG for m in MODELS
            if not (skip_excluded and (ds, m) in EXCLUDED)]


def table3(res):
    cols = _eeg_cols(True)
    t = _grid(["Our Approach", "BoCSoR", "BoCSoRr*", "SAGE", "DiCE"], [c for *_, c in cols])
    found = False
    for ds, m, c in cols:
        s = _read(os.path.join(res, f"tuned_{ds}", f"summary_tuned_{ds}.xlsx"), "Concordance")
        if s is None:
            continue
        s = s[s.model == m]
        for _, r in s.iterrows():
            lab = LABEL.get(r.method, r.method)
            if lab in t.index:
                t.loc[lab, c] = f"{r['median']:.2f}"
                found = True
    return t.rename_axis("Method").reset_index() if found else None


def table4(res):
    t = _read(os.path.join(res, "shap_background_agreement.xlsx"), "Table")
    if t is None:
        return None
    keep = [not ((d, m) in EXCLUDED) for d, m in zip(t.dataset, t.model)]
    t = t[keep].copy()
    t["model"] = t.model.map(lambda m: MNAME.get(m, m))
    return t.rename(columns={"dataset": "Dataset", "model": "Classifier"}).reset_index(drop=True)


def table6(res):
    cols = _eeg_cols(False)
    t = _grid(ORDER, [c for *_, c in cols])
    found = False
    for ds, m, c in cols:
        s = _read(os.path.join(res, "memory", f"tuned_{ds}", f"memory_tuned_{ds}_{m}.xlsx"),
                  "Summary")
        if s is None:
            continue
        for _, r in s.iterrows():
            lab = LABEL.get(r.method, r.method)
            if lab not in t.index:
                continue
            found = True
            if r.folds_ok == r.folds:
                t.loc[lab, c] = f"{r.peak_python_mb_mean:.1f}"
            elif r.folds_ok == 0:
                t.loc[lab, c] = "> 1 h" if r.timeouts > 0 else "failed"
            else:
                t.loc[lab, c] = f"{r.peak_python_mb_mean:.1f} ({r.folds_ok}/{r.folds} folds)"
    return t.rename_axis("Method").reset_index() if found else None


def table7(res):
    cols = _eeg_cols(False)
    t = _grid(ORDER, [c for *_, c in cols])
    found = False
    for ds, m, c in cols:
        s = _read(os.path.join(res, f"tuned_{ds}", f"summary_tuned_{ds}.xlsx"), "Times")
        if s is None:
            continue
        for _, r in s[s.model == m].iterrows():
            lab = LABEL.get(r.method, r.method)
            if lab in t.index:
                t.loc[lab, c] = f"{r.mean_s:,.1f}"
                found = True
    return t.rename_axis("Method").reset_index() if found else None


def balanced_accuracy(res):
    rows = []
    for ds, name in [("default_SYNTH_COI", "Synthetic"), ("tuned_BCI_2", "Dataset A"),
                     ("tuned_BCI_SOFTPRO", "Dataset B")]:
        p = _read(os.path.join(res, ds, f"summary_{ds}.xlsx"), "Performance")
        if p is None:
            continue
        for m in MODELS:
            row = {"Dataset": name, "Classifier": MNAME[m]}
            for metric, col in (("balanced_accuracy_train", "Training"),
                                ("balanced_accuracy_test", "Test")):
                r = p[(p.model == m) & (p.metric == metric)]
                if len(r):
                    row[col] = f"{r['mean'].iloc[0]:.3f}"
            if len(row) > 2:
                rows.append(row)
    return pd.DataFrame(rows) if rows else None


# ---------------------------------------------------------------- output
def _md(df):
    df = df.fillna("")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


FIGURES = [
    (("default_SYNTH_COI", "fidelity", "paper_roar_curves_SYNTH_COI"), "figure4_roar_curves"),
    (("default_SYNTH_COI", "fidelity", "paper_randomisation_SYNTH_COI"), "figure5_randomisation"),
    (("memory", "memory_vs_N_MLP_logx"), "figure6_memory_vs_N"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = os.path.abspath(a.results)
    out = a.out or os.path.join(res, "paper")
    os.makedirs(out, exist_ok=True)

    tables = [
        ("Table 2", "Median Spearman correlation with the expected importance, synthetic dataset", table2),
        ("Table 3", "Median Spearman correlation with the ranking of SHAP, Datasets A and B", table3),
        ("Table 4", "Median Spearman correlation between Our Approach and SHAP for background sizes 10-100", table4),
        ("Table 5", "Area under the ROAR curve (balanced accuracy, mean ± sd), synthetic dataset; lower is better", table5),
        ("Table 6", "Peak allocated memory (MB), Datasets A and B, mean over the folds", table6),
        ("Table 7", "Execution time (s), Datasets A and B, mean over the folds", table7),
        ("Table 8", "Quality of the counterfactuals, synthetic dataset", table8),
        ("Balanced accuracy", "Balanced accuracy of the classifiers, mean over the folds", balanced_accuracy),
    ]
    md = ["# Tables of the paper\n"]
    with pd.ExcelWriter(os.path.join(out, "tables.xlsx")) as w:
        for name, caption, fn in tables:
            df = fn(res)
            if df is None or df.empty:
                print(f"{name}: inputs not found, skipped")
                continue
            # a value is undefined when every fold gave a non-finite result
            df = df.replace({"nan": "–", "nan ± nan": "–"})
            df.to_excel(w, sheet_name=name, index=False)
            md += [f"## {name}\n", caption + "\n", _md(df), ""]
            print(f"{name}: ok")
    with open(os.path.join(out, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    for parts, name in FIGURES:
        for ext in ("png", "pdf"):
            src = os.path.join(res, *parts) + "." + ext
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out, f"{name}.{ext}"))
        print(f"{name}: {'ok' if os.path.exists(os.path.join(out, name + '.png')) else 'not found'}")
    print(f"\nWritten {out}")


if __name__ == "__main__":
    main()
