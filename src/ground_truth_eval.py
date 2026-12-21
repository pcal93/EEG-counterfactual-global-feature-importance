"""
Agreement of a feature importance with the importance expected by construction
on the synthetic dataset.

The synthetic dataset (``data/synthetic.csv``, 1,000 instances, 15 features in
[0, 1], two balanced classes) was generated with the procedure of Guyon (2003),
as implemented in ``sklearn.datasets.make_classification``: Gaussian clusters
placed on the vertices of a hypercube spanned by 5 informative features,
followed by 10 redundant features, each a linear combination of the
informative ones with Gaussian noise that increases linearly along the feature
order.

The expected importance is therefore an ordering rather than a split into
relevant and irrelevant features. The 5 informative features carry the same
importance and are tied, and the importance of the redundant features
decreases strictly along their order and is always lower than that of the
informative ones. The primary metric is the Spearman correlation between the
computed and the expected importance; only the order and the ties matter, so
the values of the expected vector are an arbitrary scale.

Note that the redundant features share part of the information of the
informative ones, so a method that spreads importance between an informative
feature and its redundant copies answers a slightly different question from
the one encoded in the expected ordering.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

EXPECTED = {
    "SYNTH_COI": {
        "n_informative": 5,
        # 5 tied informative features, then 10 redundant features with
        # decreasing importance. The R^2 of f5..f14 regressed on f0..f4 drops
        # from 0.998 to 0.13-0.26 along the order.
        "importance": [1.0] * 5 + [0.9 - 0.08 * i for i in range(10)],
        "note": "5 informative features with equal importance, "
                "10 redundant features with decreasing importance",
    },
}
EXPECTED["SYNTH"] = EXPECTED["SYNTH_COI"]


def expected_vector(feature_names, dataset="SYNTH", spec=None):
    """Expected importance aligned with ``feature_names``."""
    spec = spec or EXPECTED[dataset]
    n = len(feature_names)
    if spec.get("importance") is not None:
        exp = np.asarray(spec["importance"], float)
        if len(exp) != n:
            raise ValueError(f"expected importance of length {len(exp)} "
                             f"for {n} features")
        return exp
    return np.linspace(1.0, 0.0, n)


def expected_topk_hits(v, relevant_mask, k):
    """
    Expected number of relevant features among the top k, with ties broken at
    random.

    ``argsort`` breaks ties by index, and on the synthetic dataset the index
    order coincides with the expected one, so a degenerate method that gives the
    same value to every feature would get a perfect recall by artefact. Here the
    features strictly above the threshold count fully, and the remaining slots
    go to the tied block in proportion to the relevant features it contains.
    """
    v = np.asarray(v, float)
    rel = np.asarray(relevant_mask, bool)
    k = min(k, len(v))
    if k == 0:
        return 0.0
    order = np.sort(v)[::-1]
    thr = order[k - 1]
    above = v > thr
    tie = v == thr
    hits = rel[above].sum()
    slots = k - above.sum()
    if tie.sum() > 0 and slots > 0:
        hits += slots * rel[tie].sum() / tie.sum()
    return float(hits)


def evaluate_ranking(importance, feature_names, dataset="SYNTH", spec=None,
                     ks=(5, 10)):
    """Compare an importance vector with the expected one."""
    spec = spec or EXPECTED[dataset]
    v = np.abs(np.asarray(importance, float))
    names = list(feature_names)
    exp = expected_vector(names, dataset, spec)

    ok = ~np.isnan(v)
    if ok.sum() < 3:
        return {}

    out = {}
    warnings.filterwarnings("ignore", message="An input array is constant")
    sp = spearmanr(v[ok], exp[ok])
    kt = kendalltau(v[ok], exp[ok])
    out["spearman_gt"] = sp.statistic
    out["spearman_gt_p"] = sp.pvalue
    out["kendall_gt"] = kt.statistic
    out["kendall_gt_p"] = kt.pvalue

    # recovery of the informative features, which are the first ones; ties are
    # handled with expected counts and average ranks
    n_inf = int(spec.get("n_informative", 0))
    vv = np.where(ok, v, -np.inf)
    out["n_nonfinite"] = int(np.sum(~np.isfinite(v[ok])))
    out["n_distinct"] = int(len(np.unique(np.round(v[ok], 12))))
    if n_inf:
        rel = np.zeros(len(names), bool)
        rel[:n_inf] = True
        for k in ks:
            hit = expected_topk_hits(vv, rel, k)
            out[f"precision@{k}"] = hit / k
            out[f"recall_informative@{k}"] = hit / n_inf
        ranks = rankdata(-vv, method="average")
        out["mean_rank_informative"] = float(ranks[rel].mean())

    # descriptive only: how much the importance decreases along the index
    idx = np.arange(len(names))
    out["monotonicity"] = spearmanr(idx[ok], -v[ok]).statistic
    out["n_nonzero"] = int(np.sum(v[ok] > 0))

    ranks_all = rankdata(-np.where(ok, v, -np.inf), method="average")
    for i, nm in enumerate(names):
        out[f"rank_{nm}"] = float(ranks_all[i])
    return out


def evaluate_all_methods(fi_long, dataset="SYNTH", spec=None, ks=(5, 10)):
    """
    Apply ``evaluate_ranking`` to every (method, run, fold).

    ``fi_long`` is a long DataFrame with columns run, fold, method, feature and
    value. Features are sorted by their numeric index (not alphabetically, which
    would put f10 before f2).
    """
    rows = []
    for (run, fold, method), g in fi_long.groupby(["run", "fold", "method"]):
        g = g.copy()
        g["_ord"] = g["feature"].str.extract(r"(\d+)").astype(int)
        g = g.sort_values("_ord")
        res = evaluate_ranking(g["value"].to_numpy(), g["feature"].tolist(),
                               dataset=dataset, spec=spec, ks=ks)
        if res:
            rows.append({"run": run, "fold": fold, "method": method, **res})
    return pd.DataFrame(rows)


def report(per_fold, ks=(5, 10), dataset="SYNTH", spec=None):
    """Summary per method, sorted by agreement with the expected importance."""
    spec = spec or EXPECTED[dataset]
    cols = (["spearman_gt", "kendall_gt", "monotonicity", "n_nonzero"]
            + [f"precision@{k}" for k in ks]
            + [f"recall_informative@{k}" for k in ks]
            + ["mean_rank_informative"])
    cols = [c for c in cols if c in per_fold]
    s = per_fold.groupby("method")[cols].agg(["mean", "std"])
    s = s.sort_values(("spearman_gt", "mean"), ascending=False)

    if "n_nonfinite" in per_fold:
        bad = per_fold.groupby("method")["n_nonfinite"].mean()
        bad = bad[bad > 0]
        if len(bad):
            print("WARNING: methods with non-finite values (inf/NaN) in the")
            print("importance vector; their metrics should be read with care:")
            for m, n in bad.items():
                print(f"  {m}: {n:.1f} non-finite features on average")
            print()
    print(f"Expected importance: {spec.get('note', '')}")
    print()
    print("=== Agreement with the expected importance (sorted by Spearman) ===")
    print(s[[("spearman_gt", "mean"), ("spearman_gt", "std"),
             ("kendall_gt", "mean"), ("monotonicity", "mean")]].round(3).to_string())
    n_inf = spec.get("n_informative")
    cols_rec = []
    for k in ks:
        for pre in ("recall_informative@", "precision@"):
            if (f"{pre}{k}", "mean") in s.columns:
                cols_rec.append((f"{pre}{k}", "mean"))
    if cols_rec:
        print(f"\n=== Recovery of the {n_inf} informative features ===")
        cols_rec.append(("mean_rank_informative", "mean"))
        print(s[cols_rec].round(3).to_string())
    return s
