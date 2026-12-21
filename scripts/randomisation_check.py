"""
Data randomisation check (Adebayo et al., 2018).

Compares, fold by fold, the importance computed on the original model with the
importance computed on a model trained on permuted training labels
(run_experiment.py --randomise labels). The two runs use the same splits (same
seeds), so the pairs (run, fold) are comparable. The check is passed when the
explanation changes: an explanation that stays similar once the relation
between features and class has been removed describes the data, not the model.

For every (method, run, fold) the script computes
  rho_orig_rand    Spearman between original and randomised importance
                   (near 0 = check passed)
  tau_orig_rand    Kendall tau-b, cleaner with ties
  top5_overlap     fraction of features shared by the top 5
  rho_gt_orig      Spearman with the expected importance, original model
  rho_gt_rand      Spearman with the expected importance, randomised model
                   (synthetic dataset only)

The summary per method reports median and quartiles, and a one-sided Wilcoxon
test, with Holm correction across the methods, that rho_gt_orig is greater
than rho_gt_rand. The sheet Model Check reports the accuracy of the randomised
models, which must be at chance level.

Usage
    python scripts/randomisation_check.py \\
        --orig results/default_SYNTH_COI/DecisionTree/fi_default_SYNTH_COI_DecisionTree.xlsx \\
        --rand results/default_SYNTH_COI_rand-labels/DecisionTree/fi_default_SYNTH_COI_DecisionTree.xlsx
"""

import _path  # noqa: F401

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, rankdata, wilcoxon

# with a single seed the runner writes "Fold k Method", without "Run r"
COL_RE = re.compile(r"^(?:Run (\d+) )?Fold (\d+) (.+)$")
DEFAULT_EXCLUDE_RE = re.compile(r"^SHAP_bg\d+$")


def read_run_config(path):
    # keep_default_na=False: otherwise pandas reads the JSON "null" as NaN
    rc = pd.read_excel(path, sheet_name="Run Config", keep_default_na=False)
    return {r["key"]: json.loads(r["value"]) if r["value"] != "" else None
            for _, r in rc.iterrows()}


def read_importances(path):
    raw = pd.read_excel(path, sheet_name="Feature Importance", index_col=0)
    raw.index = raw.index.astype(str)
    out = {}
    for col in raw.columns:
        m = COL_RE.match(str(col).strip())
        if m:
            run = int(m.group(1)) if m.group(1) else 1
            out[(run, int(m.group(2)), m.group(3).strip())] = raw[col]
    return out


def ranks(v):
    """Average ranks; +inf first, NaN last (as in removal_curves)."""
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = -np.inf
    finite = v[np.isfinite(v)]
    hi = finite.max() + 1 if finite.size else 1.0
    lo = finite.min() - 1 if finite.size else -1.0
    v[np.isposinf(v)] = hi
    v[np.isneginf(v)] = lo
    return rankdata(v)


def corr(a, b, fn):
    ra, rb = ranks(a), ranks(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(fn(ra, rb)[0])


def topk_overlap(a, b, k, rng, n_draw=20):
    """Expected overlap of the top k, with ties broken at random."""
    a, b = ranks(a), ranks(b)
    acc = 0.0
    for _ in range(n_draw):
        ta = set(np.lexsort((rng.random(len(a)), -a))[:k])
        tb = set(np.lexsort((rng.random(len(b)), -b))[:k])
        acc += len(ta & tb) / k
    return acc / n_draw


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    idx = np.argsort(p[ok])
    q = p[ok][idx]
    m = len(q)
    adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * q))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def compare(orig_path, rand_path, label, methods, exclude, k, gt, feature_names):
    io, ir = read_importances(orig_path), read_importances(rand_path)
    rng = np.random.default_rng(0)
    rows = []
    for key in sorted(set(io) & set(ir)):
        run, fold, m = key
        if methods and m not in methods:
            continue
        if not methods and DEFAULT_EXCLUDE_RE.match(m):
            continue
        if m in exclude:
            continue
        a = io[key].reindex(feature_names).to_numpy(float)
        b = ir[key].reindex(feature_names).to_numpy(float)
        r = {"randomisation": label, "method": m, "run": run, "fold": fold,
             "rho_orig_rand": corr(a, b, spearmanr),
             "tau_orig_rand": corr(a, b, kendalltau),
             f"top{k}_overlap": topk_overlap(a, b, k, rng)}
        if gt is not None:
            r["rho_gt_orig"] = corr(a, gt, spearmanr)
            r["rho_gt_rand"] = corr(b, gt, spearmanr)
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(df, k):
    out = []
    for (lab, m), d in df.groupby(["randomisation", "method"], sort=False):
        r = {"randomisation": lab, "method": m, "n_folds": len(d),
             "n_undefined": int(d["rho_orig_rand"].isna().sum())}
        x = d["rho_orig_rand"].dropna()
        r["rho_orig_rand_median"] = x.median() if len(x) else np.nan
        r["rho_orig_rand_q1"] = x.quantile(.25) if len(x) else np.nan
        r["rho_orig_rand_q3"] = x.quantile(.75) if len(x) else np.nan
        r["tau_orig_rand_median"] = d["tau_orig_rand"].median()
        r[f"top{k}_overlap_mean"] = d[f"top{k}_overlap"].mean()
        if "rho_gt_orig" in d:
            r["rho_gt_orig_median"] = d["rho_gt_orig"].median()
            r["rho_gt_rand_median"] = d["rho_gt_rand"].median()
            dd = (d["rho_gt_orig"] - d["rho_gt_rand"]).dropna()
            if len(dd) >= 6 and not np.allclose(dd, 0):
                r["wilcoxon_p"] = wilcoxon(dd, alternative="greater").pvalue
            else:
                r["wilcoxon_p"] = np.nan
        out.append(r)
    s = pd.DataFrame(out)
    if "wilcoxon_p" in s:
        s["p_holm"] = np.nan
        for lab, idx in s.groupby("randomisation").groups.items():
            s.loc[idx, "p_holm"] = holm(s.loc[idx, "wilcoxon_p"].values)
    return s


def model_check(orig_path, rand_paths, labels):
    rows = []
    for lab, p in [("original", orig_path)] + list(zip(labels, rand_paths)):
        perf = pd.read_excel(p, sheet_name="Model Performance")
        rows.append({"model": lab,
                     "balanced_accuracy_train": perf["balanced_accuracy_train"].mean(),
                     "balanced_accuracy_test": perf["balanced_accuracy_test"].mean(),
                     "balanced_accuracy_test_sd": perf["balanced_accuracy_test"].std(),
                     "n_folds": len(perf)})
    return pd.DataFrame(rows)


def plot(df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = list(dict.fromkeys(df["randomisation"]))
    methods = list(df.groupby("method")["rho_orig_rand"].median()
                   .sort_values().index)
    fig, axes = plt.subplots(1, len(labs), figsize=(4.8 * len(labs), 0.38 * len(methods) + 1.6),
                             sharey=True, squeeze=False)
    for ax, lab in zip(axes[0], labs):
        d = df[df["randomisation"] == lab]
        data = [d.loc[d["method"] == m, "rho_orig_rand"].dropna().values for m in methods]
        try:
            bp_kw = dict(orientation="horizontal")
            ax.boxplot([[0]], **bp_kw); ax.cla()
        except TypeError:                     # matplotlib < 3.10
            bp_kw = dict(vert=False)
        ax.boxplot(data, **bp_kw, widths=0.55, showfliers=False,
                   medianprops=dict(color="#257de0", lw=2),
                   boxprops=dict(color="#6b6b6b"), whiskerprops=dict(color="#6b6b6b"),
                   capprops=dict(color="#6b6b6b"))
        for i, x in enumerate(data, start=1):
            ax.scatter(x, np.full(len(x), i) + np.random.uniform(-.12, .12, len(x)),
                       s=9, color="#6b6b6b", alpha=.6, zorder=3)
        ax.axvline(0, color="#111111", lw=0.8, ls=":")
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(f"randomisation: {lab}", fontsize=10)
        ax.set_xlabel("Spearman, original vs randomised importance\n"
                      "(near 0 = explanation follows the model)")
        ax.grid(axis="x", alpha=.25, lw=.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_yticks(range(1, len(methods) + 1))
    axes[0][0].set_yticklabels(methods, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orig", required=True, help="fi_*.xlsx workbook of the original run")
    p.add_argument("--rand", required=True, nargs="+",
                   help="one or more fi_*.xlsx workbooks of randomised runs")
    p.add_argument("--labels", nargs="+", default=None,
                   help="labels of the randomised runs (default from Run Config)")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--exclude", nargs="+", default=[])
    p.add_argument("--k", type=int, default=5, help="k of the top-k overlap")
    p.add_argument("--base-path", default=_path.ROOT)
    p.add_argument("--out-dir", default=None)
    _run(p.parse_args())


def run_randomisation(orig, rand, labels=None, methods=None, exclude=(), k=5,
                      base_path=None, out_dir=None):
    """Interface for notebooks. Returns summary, per_fold, model_check."""
    from types import SimpleNamespace
    if isinstance(rand, str):
        rand = [rand]
    return _run(SimpleNamespace(orig=orig, rand=list(rand), labels=labels,
                                methods=methods, exclude=list(exclude), k=k,
                                base_path=base_path or _path.ROOT, out_dir=out_dir))


def _run(args):
    rc_o = read_run_config(args.orig)
    dataset, model = rc_o["datasets"][0], rc_o["model"]
    if rc_o.get("randomise"):
        raise SystemExit("--orig is a randomised run")

    labels = args.labels
    if labels is None:
        labels = []
        for r in args.rand:
            rc = read_run_config(r)
            labels.append(rc.get("randomise") or "?")
    if len(labels) != len(args.rand):
        raise SystemExit("--labels must have the same length as --rand")

    for r in args.rand:
        rc = read_run_config(r)
        if not rc.get("randomise"):
            print(f"WARNING: {r} is not randomised according to its Run Config")
        # run i uses seeds[i]: the pairs (run, fold) are comparable only if
        # the seeds coincide position by position on the common runs
        n = min(len(rc["seeds"]), len(rc_o["seeds"]))
        if rc["n_splits"] != rc_o["n_splits"] or rc["seeds"][:n] != rc_o["seeds"][:n]:
            raise SystemExit(f"{r}: seeds or number of folds differ from the original run, "
                             f"so the pairs of folds would not be comparable")
        if len(rc["seeds"]) != len(rc_o["seeds"]):
            print(f"NOTE: {os.path.basename(r)} has {len(rc['seeds'])} seeds, "
                  f"the original {len(rc_o['seeds'])}; using the {n} common runs")

    # feature order and expected importance
    feature_names = list(read_importances(args.orig).values())[0].index
    gt = None
    try:
        from ground_truth_eval import EXPECTED, expected_vector
        if dataset in EXPECTED:
            # the columns of the synthetic CSV are renamed f0..f(F-1) in order,
            # while the workbook lists them alphabetically (f0, f1, f10...)
            order = sorted(feature_names, key=lambda s: int(re.sub(r"\D", "", s) or 0))
            gt_vec = expected_vector(order, dataset)
            feature_names = order
            gt = np.asarray(gt_vec, float)
    except Exception as e:                                      # noqa: BLE001
        print(f"expected importance not available: {e}")

    df = pd.concat([compare(args.orig, r, lab, args.methods, args.exclude,
                            args.k, gt, list(feature_names))
                    for r, lab in zip(args.rand, labels)], ignore_index=True)
    summ = summarise(df, args.k)
    mc = model_check(args.orig, args.rand, labels)

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.orig)),
                                           "randomisation")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.orig))[0].replace("fi_", "", 1)
    out_x = os.path.join(out_dir, f"randomisation_{stem}.xlsx")
    with pd.ExcelWriter(out_x) as w:
        summ.to_excel(w, sheet_name="Summary", index=False)
        df.to_excel(w, sheet_name="Per Fold", index=False)
        mc.to_excel(w, sheet_name="Model Check", index=False)
        pd.DataFrame([{"key": "orig", "value": args.orig}] +
                     [{"key": f"rand[{lab}]", "value": r}
                      for lab, r in zip(labels, args.rand)]).to_excel(
            w, sheet_name="Config", index=False)
    plot(df, os.path.join(out_dir, f"randomisation_{stem}.png"),
         f"{dataset} | {model}")

    print(f"{dataset} | {model}")
    print("\nModels (the randomised run must be at chance level on the test data)")
    print(mc.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    cols = ["randomisation", "method", "n_folds", "rho_orig_rand_median",
            "rho_orig_rand_q1", "rho_orig_rand_q3", f"top{args.k}_overlap_mean"]
    if gt is not None:
        cols += ["rho_gt_orig_median", "rho_gt_rand_median", "p_holm"]
    print("\nSimilarity between original and randomised explanation "
          "(near 0 = check passed)")
    print(summ.sort_values(["randomisation", "rho_orig_rand_median"])[cols]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"\nResults in {out_x}")
    return {"summary": summ, "per_fold": df, "model_check": mc, "xlsx": out_x,
            "png": os.path.join(out_dir, f"randomisation_{stem}.png"),
            "dataset": dataset, "model": model}


if __name__ == "__main__":
    main()
