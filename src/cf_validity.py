"""
Quality metrics of the counterfactuals recorded by CoMSI and DiCE.

For an instance x with the set C(x) of its R counterfactuals mu^(r):

    Validity(C(x))     = (1/R) sum_r  1[ f(mu^(r)) != y(x) ]                (1)
    Plausibility(C(x)) = (1/R) sum_r  1 / LOF(mu^(r))                       (2)
    Stability(C(x))    = exp( -2 sum_{i<j} ||mu^(i) - mu^(j)||_2
                               / (R (R-1)) )                                (3)

The equations are applied to the raw counterfactuals, one by one, without any
aggregation: every substitution of CoMSI is already a complete explanation,
and a centroid would not correspond to any substitution actually made.

Stability is computed at two levels:
  - within-fold : Eq. (3) on the counterfactuals of x generated in the same fold;
  - across-run  : Eq. (3) restricted to the pairs of counterfactuals of x that
                  come from runs with different seeds.

Three versions of validity are reported:
  validity        Eq. (1): f(mu) != y(x), with y(x) the true label;
  validity_model  f(mu) != f(x), with f(x) the prediction on the instance, the
                  usual definition in the counterfactual literature and the
                  one used in the paper;
  validity_target f(mu) == f(donor): the counterfactual reaches the class of
                  the donor (or the requested class, for DiCE).
The first two coincide on correctly classified instances. A counterfactual of a
misclassified instance that moves the prediction to the true label changes the
decision of the model but is invalid for Eq. (1), so Eq. (1) only reflects the
training error of the classifier (column ``factual_misclassified``).

``Sample_ID`` in the records is a position in the training data of the fold;
the global index is recovered from the ``_trainidx.npy`` file of the fold.

Proximity is reported as sparsity (number of substituted features) and as the
L1 and L2 distances between counterfactual and instance.
"""

import os
import glob
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from sklearn.neighbors import LocalOutlierFactor

warnings.simplefilter("ignore")


# --------------------------------------------------------------------------- #
# loading and reconstruction
# --------------------------------------------------------------------------- #

def _parse_list(cell, cast=float):
    if pd.isna(cell) or str(cell).strip() == "":
        return []
    return [cast(tok.strip()) for tok in str(cell).split(",") if tok.strip() != ""]


def load_cf_records(path):
    """Load a record file and turn the list columns into lists."""
    df = pd.read_csv(path)
    df["idx_list"] = df["Feature_Indices"].apply(lambda c: _parse_list(c, int))
    df["mod_vals"] = df["Modified_Values"].apply(lambda c: _parse_list(c, float))
    df["sparsity"] = df["idx_list"].apply(len)
    return df


def reconstruct(records, X_train):
    """
    Rebuild the factual, donor and modified instances.
    Returns (factual, donor, modified), each of shape (n_records, F).
    """
    Xa = X_train.values if hasattr(X_train, "values") else np.asarray(X_train)
    n, F = len(records), Xa.shape[1]

    factual = np.empty((n, F))
    donor = np.empty((n, F))
    modified = np.empty((n, F))

    for i, (_, row) in enumerate(records.iterrows()):
        f = Xa[int(row["Sample_ID"])].copy()
        idx = row["idx_list"]
        cf_id = int(row["Counterfactual_ID"])

        if cf_id >= 0:
            # real donor: the counterfactual is a training row and the
            # modified instance is rebuilt by substituting its values
            d = Xa[cf_id].copy()
            m = f.copy()
            if idx:
                m[idx] = d[idx]
        else:
            # synthetic counterfactual (DiCE): there is no donor row, so the
            # modified instance is rebuilt from the values stored in the record
            m = f.copy()
            vals = row["mod_vals"]
            if idx and len(vals) == len(idx):
                m[idx] = vals
            d = np.full_like(f, np.nan)

        factual[i], donor[i], modified[i] = f, d, m

    return factual, donor, modified


# --------------------------------------------------------------------------- #
# the three equations
# --------------------------------------------------------------------------- #

class LOFReference:
    """
    Local Outlier Factor fitted on the training data in novelty mode.

    scikit-learn exposes the negated LOF through ``score_samples``, so
    LOF = -score_samples. Values around 1 indicate a density similar to that of
    the neighbours; LOF > 1 marks an outlier, so 1/LOF < 1.
    """

    def __init__(self, X_train, n_neighbors=20):
        self.X = X_train.values if hasattr(X_train, "values") else np.asarray(X_train)
        n_neighbors = min(n_neighbors, max(2, len(self.X) - 1))
        self.lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True).fit(self.X)

    def lof_values(self, A):
        return -self.lof.score_samples(np.atleast_2d(np.asarray(A, float)))

    def plausibility(self, A, clip_to_unit=False):
        """Eq. (2) per row: 1 / LOF."""
        lof = self.lof_values(A)
        lof = np.where(np.abs(lof) < 1e-12, 1e-12, lof)
        p = 1.0 / lof
        return np.clip(p, 0.0, 1.0) if clip_to_unit else p


def validity_eq1(pred_modified, ground_truth):
    """Eq. (1): fraction of counterfactuals whose prediction differs from y(x)."""
    pred_modified = np.asarray(pred_modified)
    if len(pred_modified) == 0:
        return np.nan
    return float(np.mean(pred_modified != ground_truth))


def _mean_pairwise_distance(P, mask_pairs=None):
    """
    Mean Euclidean distance between all distinct pairs of rows of P.

    mask_pairs: optional function (i, j) -> bool that selects the pairs
    (used to keep only the pairs across runs).
    Returns (mean, number of pairs).
    """
    R = len(P)
    if R < 2:
        return np.nan, 0
    if mask_pairs is None:
        total = 0.0
        for i in range(R - 1):
            total += np.linalg.norm(P[i + 1:] - P[i], axis=1).sum()
        n_pairs = R * (R - 1) / 2
        return total / n_pairs, int(n_pairs)

    total, n_pairs = 0.0, 0
    for i in range(R - 1):
        sel = np.array([mask_pairs(i, j) for j in range(i + 1, R)], dtype=bool)
        if not sel.any():
            continue
        d = np.linalg.norm(P[i + 1:][sel] - P[i], axis=1)
        total += d.sum()
        n_pairs += int(sel.sum())
    if n_pairs == 0:
        return np.nan, 0
    return total / n_pairs, n_pairs


def stability_eq3(pool, normalise_by=None, groups=None, cross_group_only=False):
    """
    Eq. (3): exp( -2 sum_{i<j} ||mu_i - mu_j||_2 / (R (R-1)) ), that is
    exp(-mean pairwise Euclidean distance), on the raw counterfactuals.

    groups + cross_group_only: keep only the pairs that belong to different
    groups (runs), to isolate the variability across runs.

    normalise_by: optional scale vector per feature.
    """
    P = np.atleast_2d(np.asarray(pool, float))
    if len(P) < 2:
        return np.nan, 0
    if normalise_by is not None:
        P = P / np.where(normalise_by > 0, normalise_by, 1.0)

    mask = None
    if cross_group_only:
        if groups is None:
            raise ValueError("cross_group_only requires groups")
        g = np.asarray(groups)
        mask = lambda i, j: g[i] != g[j]   # noqa: E731

    mean_d, n_pairs = _mean_pairwise_distance(P, mask)
    if np.isnan(mean_d):
        return np.nan, 0
    return float(np.exp(-mean_d)), n_pairs


# --------------------------------------------------------------------------- #
# metrics of one fold
# --------------------------------------------------------------------------- #

def compute_fold_metrics(records_path, X_train, train_index=None,
                         lof_neighbors=20, clip_plausibility=False,
                         normalise_stability=False, keep_vectors=True,
                         max_cf_per_instance=None, seed=0):
    """
    Metrics of one fold, without aggregation.

    Returns (per_instance_df, per_record_df, summary_dict, vectors), where
    ``vectors`` maps global_sample_id -> ndarray (n_cf, F) with the raw
    counterfactuals of the instance, used for the stability across runs
    (None if keep_vectors=False).
    """
    records = load_cf_records(records_path)
    if len(records) == 0:
        return pd.DataFrame(), pd.DataFrame(), {"n_records": 0}, {}

    Xa = X_train.values if hasattr(X_train, "values") else np.asarray(X_train)
    F = Xa.shape[1]
    factual, donor, modified = reconstruct(records, X_train)

    ref = LOFReference(X_train, n_neighbors=lof_neighbors)
    feat_range = Xa.max(axis=0) - Xa.min(axis=0)
    feat_range = np.where(feat_range > 0, feat_range, 1.0)
    norm = feat_range if normalise_stability else None

    gidx = np.asarray(train_index) if train_index is not None else None

    # ---------------- per record: one counterfactual per row ----------------
    diff = modified - factual
    per_record = pd.DataFrame({
        "sample_id": records["Sample_ID"].to_numpy(),
        "donor_id": records["Counterfactual_ID"].to_numpy(),
        "ground_truth": records["Ground_Truth_Class"].to_numpy(),
        "pred_factual": records["Original_Prediction"].to_numpy(),
        "pred_modified": records["Modified_Prediction"].to_numpy(),
        "pred_donor": records["Counterfactual_Prediction"].to_numpy(),
        # Eq. (1) for a single counterfactual: 1 if the class changes
        "valid": (records["Modified_Prediction"].to_numpy()
                  != records["Ground_Truth_Class"].to_numpy()),
        # validity with respect to the model: 1 if the decision changes
        "valid_model": (records["Modified_Prediction"].to_numpy()
                        != records["Original_Prediction"].to_numpy()),
        "factual_misclassified": (records["Original_Prediction"].to_numpy()
                                  != records["Ground_Truth_Class"].to_numpy()),
        "hit_donor_class": (records["Modified_Prediction"].to_numpy()
                            == records["Counterfactual_Prediction"].to_numpy()),
        # Eq. (2) for a single counterfactual
        "plausibility": ref.plausibility(modified, clip_plausibility),
        "lof": ref.lof_values(modified),
        # NaN for synthetic generators, which have no donor
        "donor_plausibility": np.where(
            np.isnan(donor).any(axis=1), np.nan,
            ref.plausibility(np.nan_to_num(donor), clip_plausibility)),
        # proximity
        "sparsity": records["sparsity"].to_numpy(),
        "l0_frac": records["sparsity"].to_numpy() / F,
        "l1": np.abs(diff).sum(axis=1),
        "l2": np.sqrt((diff ** 2).sum(axis=1)),
        "l2_norm": np.sqrt(((diff / feat_range) ** 2).sum(axis=1)),
    })
    if gidx is not None:
        per_record["global_sample_id"] = gidx[per_record["sample_id"].to_numpy()]

    # ---------------- per instance: the equations on the raw C(x) ----------
    rng = np.random.RandomState(seed)
    rows, vectors = [], {}

    for sid, idx in records.groupby("Sample_ID").groups.items():
        pos = records.index.get_indexer(idx)
        pool = modified[pos]
        sub = records.loc[idx]

        y_true = int(sub["Ground_Truth_Class"].iloc[0])
        pred_mod = sub["Modified_Prediction"].to_numpy()
        pred_don = sub["Counterfactual_Prediction"].to_numpy()
        pred_fact = int(sub["Original_Prediction"].iloc[0])

        stab, n_pairs = stability_eq3(pool, norm)

        gid = int(gidx[int(sid)]) if gidx is not None else int(sid)
        rows.append({
            "sample_id": int(sid),
            "global_sample_id": gid,
            "n_cf": len(pool),                     # R of the equations
            "ground_truth": y_true,
            "pred_factual": pred_fact,
            "factual_misclassified": bool(pred_fact != y_true),
            "validity": validity_eq1(pred_mod, y_true),          # Eq. (1), y(x) true label
            "validity_model": validity_eq1(pred_mod, pred_fact), # f(mu) != f(x)
            "validity_target": float(np.mean(pred_mod == pred_don)),
            "plausibility": float(np.mean(                        # Eq. (2)
                ref.plausibility(pool, clip_plausibility))),
            "stability_within": stab,                             # Eq. (3)
            "stability_within_pairs": n_pairs,
            "sparsity_mean": float(sub["sparsity"].mean()),
        })

        if keep_vectors:
            keep = pool
            if max_cf_per_instance and len(pool) > max_cf_per_instance:
                sel = rng.choice(len(pool), max_cf_per_instance, replace=False)
                keep = pool[sel]
            vectors[gid] = keep

    per_instance = pd.DataFrame(rows)

    summary = {
        "n_records": int(len(records)),
        "n_instances": int(len(per_instance)),
        "n_cf_mean": float(per_instance["n_cf"].mean()),
        # Eq. (1)
        "validity_median": float(per_instance["validity"].median()),
        "validity_mean": float(per_instance["validity"].mean()),
        "validity_model_median": float(per_instance["validity_model"].median()),
        "validity_model_mean": float(per_instance["validity_model"].mean()),
        "validity_target_median": float(per_instance["validity_target"].median()),
        "validity_target_mean": float(per_instance["validity_target"].mean()),
        "factual_misclassified_frac": float(per_instance["factual_misclassified"].mean()),
        # Eq. (2)
        "plausibility_median": float(per_instance["plausibility"].median()),
        "plausibility_mean": float(per_instance["plausibility"].mean()),
        "plausibility_p5": float(per_instance["plausibility"].quantile(0.05)),
        "plausibility_p95": float(per_instance["plausibility"].quantile(0.95)),
        # Eq. (3)
        "stability_within_median": float(per_instance["stability_within"].median()),
        "stability_within_p5": float(per_instance["stability_within"].quantile(0.05)),
        "stability_within_p95": float(per_instance["stability_within"].quantile(0.95)),
        # proximity
        "sparsity_median": float(per_record["sparsity"].median()),
        "sparsity_mean": float(per_record["sparsity"].mean()),
        "l0_frac_mean": float(per_record["l0_frac"].mean()),
        "l2_norm_mean": float(per_record["l2_norm"].mean()),
        # check on the real donors
        "donor_plausibility_median": float(per_record["donor_plausibility"].median())
            if per_record["donor_plausibility"].notna().any() else np.nan,
    }
    return per_instance, per_record, summary, vectors


# --------------------------------------------------------------------------- #
# stability across runs, counterfactual by counterfactual
# --------------------------------------------------------------------------- #

def stability_across_runs(vectors_by_run, normalise_by=None, min_runs=2,
                          max_cf_per_instance=None, seed=0):
    """
    Eq. (3) restricted to the pairs of counterfactuals that come from
    different runs.

    vectors_by_run: dict {run_id: {global_sample_id: ndarray (n_cf, F)}}

    For every instance present in at least ``min_runs`` runs, all its raw
    counterfactuals are stacked with their run and Eq. (3) is applied to the
    pairs from different runs only.
    """
    rng = np.random.RandomState(seed)
    pooled = defaultdict(list)          # gid -> [(run_id, matrix)]
    for run_id, per_gid in vectors_by_run.items():
        for gid, mat in per_gid.items():
            pooled[gid].append((run_id, np.asarray(mat, float)))

    rows = []
    for gid, items in pooled.items():
        runs = {r for r, _ in items}
        if len(runs) < min_runs:
            continue

        mats, grp = [], []
        for run_id, mat in items:
            if max_cf_per_instance and len(mat) > max_cf_per_instance:
                sel = rng.choice(len(mat), max_cf_per_instance, replace=False)
                mat = mat[sel]
            mats.append(mat)
            grp.extend([run_id] * len(mat))

        P = np.vstack(mats)
        stab, n_pairs = stability_eq3(P, normalise_by, groups=grp,
                                      cross_group_only=True)
        rows.append({
            "global_sample_id": int(gid),
            "n_runs": len(runs),
            "n_cf_total": len(P),
            "n_cross_run_pairs": n_pairs,
            "stability_across": stab,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out, {"n_instances_multi_run": 0, "stability_across_median": np.nan}
    return out, {
        "n_instances_multi_run": int(len(out)),
        "stability_across_median": float(out["stability_across"].median()),
        "stability_across_mean": float(out["stability_across"].mean()),
        "stability_across_p5": float(out["stability_across"].quantile(0.05)),
        "stability_across_p95": float(out["stability_across"].quantile(0.95)),
        "n_cf_per_instance_mean": float(out["n_cf_total"].mean()),
    }


# --------------------------------------------------------------------------- #
# analysis of a cf_records/ folder
# --------------------------------------------------------------------------- #

def analyse_folder(cf_dir, dataset_name, base_path="./", lof_neighbors=20,
                   clip_plausibility=False, normalise_stability=False,
                   max_cf_per_instance=50, method=None, verbose=True):
    """
    Analyse all the records of a ``cf_records/`` folder.

    Expected file names, as written by the runner:
        <dataset>_<generator>_run<R>_fold<F>.csv
        <dataset>_<generator>_run<R>_fold<F>_trainidx.npy

    ``method`` selects the generator: the model name for the records of
    CoMSI, ``DiCE`` for those of DiCE. Without it the generators found in
    the folder would be mixed.

    ``max_cf_per_instance`` caps the counterfactuals per instance used in the
    stability across runs, whose number of pairs grows quadratically.
    """
    from DataLoaderGrouped import DataLoaderGrouped

    DataLoaderGrouped.set_path(base_path)
    features, labels, groups, *_ = DataLoaderGrouped.load(dataset_name)
    Xall = features.values
    feat_range = Xall.max(axis=0) - Xall.min(axis=0)
    feat_range = np.where(feat_range > 0, feat_range, 1.0)

    summaries, per_record_all, per_inst_all = [], [], []
    vectors_by_run = defaultdict(dict)

    pattern = f"{dataset_name}_{method or '*'}_run*_fold*.csv"
    paths = sorted(glob.glob(os.path.join(cf_dir, pattern)))
    if verbose and method is None:
        found = {os.path.basename(p).split("_run")[0]
                 .replace(dataset_name + "_", "") for p in paths}
        if len(found) > 1:
            print(f"  WARNING: the folder contains records of several generators "
                  f"({', '.join(sorted(found))}).")
            print(f"  Without --method the metrics average different generators, "
                  f"which is meaningless.")

    for csv_path in paths:
        stem = os.path.basename(csv_path)[:-4]
        idx_path = os.path.join(cf_dir, stem + "_trainidx.npy")
        if not os.path.exists(idx_path):
            if verbose:
                print(f"  skipping {stem}: missing {os.path.basename(idx_path)}")
            continue

        train_idx = np.load(idx_path)
        X_train = features.iloc[train_idx]
        if verbose:
            print(f"  {stem}  ({len(train_idx)} training instances)")

        per_inst, per_rec, summary, vecs = compute_fold_metrics(
            csv_path, X_train, train_index=train_idx,
            lof_neighbors=lof_neighbors, clip_plausibility=clip_plausibility,
            normalise_stability=normalise_stability,
            max_cf_per_instance=max_cf_per_instance)
        if summary["n_records"] == 0:
            continue

        parts = stem.split("_")
        run = int(parts[-2].replace("run", ""))
        fold = int(parts[-1].replace("fold", ""))
        summary.update({"file": stem, "run": run, "fold": fold})
        summaries.append(summary)

        per_rec["file"] = stem
        per_inst["file"] = stem
        per_inst["run"] = run
        per_inst["fold"] = fold
        per_record_all.append(per_rec)
        per_inst_all.append(per_inst)

        # the global index makes the merge across folds correct
        vectors_by_run[run].update(vecs)

    summary_df = pd.DataFrame(summaries)
    per_df = pd.concat(per_record_all, ignore_index=True) if per_record_all else pd.DataFrame()
    inst_df = pd.concat(per_inst_all, ignore_index=True) if per_inst_all else pd.DataFrame()

    across_df, across_summary = stability_across_runs(
        vectors_by_run, feat_range if normalise_stability else None,
        max_cf_per_instance=max_cf_per_instance)

    return summary_df, per_df, across_df, across_summary, inst_df


def main():
    import argparse

    p = argparse.ArgumentParser(
        description="Quality metrics of the counterfactuals, computed counterfactual by "
                    "counterfactual without aggregation")
    p.add_argument("--cf-dir", required=True)
    # the valid datasets are those registered in DataLoaderGrouped.SPECS
    p.add_argument("--dataset", default="BCI_2",
                   help="dataset name as registered in DataLoaderGrouped.SPECS")
    p.add_argument("--base-path", default="./")
    p.add_argument("--lof-neighbors", type=int, default=20)
    p.add_argument("--clip-plausibility", action="store_true",
                   help="clip 1/LOF to [0, 1]")
    p.add_argument("--normalise-stability", action="store_true",
                   help="normalise the distances of Eq. (3) by the range of the features")
    p.add_argument("--method", default=None,
                   help="generator: the model name for the records of "
                        "CoMSI, or DiCE. Without it the whole folder "
                        "is read and the generators are mixed")
    p.add_argument("--max-cf", type=int, default=50,
                   help="cap on the counterfactuals per instance in the stability across runs")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    try:
        from DataLoaderGrouped import DataLoaderGrouped
        if args.dataset not in DataLoaderGrouped.SPECS:
            p.error(f"dataset '{args.dataset}' not registered. "
                    f"Available: {list(DataLoaderGrouped.SPECS)}")
    except ImportError:
        pass

    summary_df, per_df, across_df, across_summary, inst_df = analyse_folder(
        args.cf_dir, args.dataset, args.base_path,
        lof_neighbors=args.lof_neighbors,
        clip_plausibility=args.clip_plausibility,
        normalise_stability=args.normalise_stability,
        max_cf_per_instance=args.max_cf, method=args.method)

    if summary_df.empty:
        print("No records found.")
        return

    cols = ["run", "fold", "n_instances", "n_cf_mean",
            "validity_median", "validity_model_median", "validity_target_median",
            "factual_misclassified_frac",
            "plausibility_median", "stability_within_median",
            "sparsity_median", "donor_plausibility_median"]
    print("\n=== Per fold (no aggregation: C(x) = raw counterfactuals) ===")
    print(summary_df[[c for c in cols if c in summary_df]].round(3).to_string(index=False))

    print("\n=== The three equations, median over the folds ===")
    print(f"  mean R (counterfactuals per instance)  {summary_df['n_cf_mean'].mean():.1f}")
    print(f"  Validity     Eq.(1)  f(mu) != y(x)       "
          f"media {summary_df['validity_mean'].mean():.3f}")
    print(f"    with respect to the model  f(mu) != f(x)    "
          f"media {summary_df['validity_model_mean'].mean():.3f}")
    print(f"    on the target class        f(mu) == f(donor) "
          f"media {summary_df['validity_target_mean'].mean():.3f}")
    print(f"    instances misclassified by the model  "
          f"{summary_df['factual_misclassified_frac'].mean():.3f}"
          f"   (explains the difference between the first two)")
    print(f"  Plausibility Eq.(2)  {summary_df['plausibility_median'].median():.3f}"
          f"   [p5 {summary_df['plausibility_p5'].median():.3f}, "
          f"p95 {summary_df['plausibility_p95'].median():.3f}]")
    print(f"  Stability    Eq.(3)  within-fold  "
          f"{summary_df['stability_within_median'].median():.3f}")
    if not np.isnan(across_summary.get("stability_across_median", np.nan)):
        print(f"                       across-run   "
              f"{across_summary['stability_across_median']:.3f}"
              f"   ({across_summary['n_instances_multi_run']} instances, "
              f"pairs across runs only)")
    else:
        print("                       across-run   n/a (needs more than one seed)")

    print("\n=== Proximity ===")
    print(f"  |S| median             {summary_df['sparsity_median'].median():.1f}")
    print(f"  |S| mean               {summary_df['sparsity_mean'].median():.2f}")
    print(f"  feature fraction       {summary_df['l0_frac_mean'].median():.3f}")
    print(f"  normalised L2, mean    {summary_df['l2_norm_mean'].median():.3f}")

    print("\n=== Check ===")
    print(f"  Plausibility of the real donors  "
          f"{summary_df['donor_plausibility_median'].median():.3f}")

    suffix = f"_{args.method}" if args.method else ""
    out = args.out or os.path.join(
        args.cf_dir, f"cf_validity_{args.dataset}{suffix}.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summary_df.to_excel(w, sheet_name="Per Fold", index=False)
        if not inst_df.empty:
            inst_df.to_excel(w, sheet_name="Per Instance", index=False)
        if not per_df.empty:
            per_df.to_excel(w, sheet_name="Per Record", index=False)
        if not across_df.empty:
            across_df.to_excel(w, sheet_name="Stability Across Runs", index=False)
        pd.DataFrame([across_summary]).to_excel(
            w, sheet_name="Across Runs Summary", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
