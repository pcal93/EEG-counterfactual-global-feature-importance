"""
DiCE baseline (Mothilal, Sharma and Tan, FAT* 2020).

DiCE provides two outputs that are compared with CoMSI.

1. Feature importance. ``global_feature_importance`` of the package gives the
   fraction of the generated counterfactuals in which each feature is changed.
   It accepts a single ``desired_class`` per call, so it is computed with every
   class as target and the vectors are averaged, so that all class transitions
   are covered, as in CoMSI.

2. Counterfactual records, written in the format of
   ``CoMSI.record_feature_change``, so that ``cf_validity.py`` computes
   validity, plausibility, stability and proximity with the same code for both
   generators. DiCE generates synthetic instances that do not correspond to any
   training row, so its records have ``Counterfactual_ID = -1`` and the modified
   instance is rebuilt from the stored values.

The cost of DiCE depends almost entirely on the inference speed of the model,
so every query has a time limit and ``probe`` estimates the cost of a run
before it starts.
"""

import os
import signal
import time
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")


# --------------------------------------------------------------------------- #
# utilities
# --------------------------------------------------------------------------- #

@contextmanager
def time_limit(seconds):
    """
    Interrupt a call that exceeds ``seconds``. It uses SIGALRM, so it works only
    on Unix and in the main thread. With ``seconds <= 0`` it does nothing.
    """
    if not seconds or seconds <= 0:
        yield
        return

    def handler(signum, frame):
        raise TimeoutError(f"exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _proba_column(model, label):
    """
    Column of a class in ``predict_proba``. ``predict`` returns a label while
    ``predict_proba`` is indexed by position.
    """
    return int(np.where(model.classes_ == label)[0][0])


def build_explainer(X_train, y_train, model, method="random"):
    """Build the Dice object (dice_ml is imported only when needed)."""
    import dice_ml

    df = X_train.copy()
    df["target"] = np.asarray(y_train)
    d = dice_ml.Data(dataframe=df,
                     continuous_features=list(X_train.columns),
                     outcome_name="target")
    m = dice_ml.Model(model=model, backend="sklearn", model_type="classifier")
    return dice_ml.Dice(d, m, method=method)


# --------------------------------------------------------------------------- #
# 1. global feature importance
# --------------------------------------------------------------------------- #

def dice_feature_importance(X_train, y_train, model, feature_names,
                            method="random", total_cfs=10, n_query=20,
                            timeout=600, min_query=10, random_state=42,
                            verbose=True):
    """
    Global feature importance of DiCE, averaged over the target classes.

    For every target class only the instances not already predicted in that
    class are queried, since DiCE refuses a request towards the current class.
    The package also requires at least ``min_query`` instances and
    ``total_cfs >= 10``.

    Returns (importance vector normalised to unit l1 norm, info), where ``info``
    holds the vector of every class and the time spent.
    """
    exp = build_explainer(X_train, y_train, model, method=method)
    F = len(feature_names)
    pred = model.predict(X_train)
    rs = np.random.RandomState(random_state)

    per_class, skipped, elapsed = {}, [], {}
    for c in model.classes_:
        elig = np.where(pred != c)[0]
        if len(elig) < min_query:
            skipped.append((int(c), int(len(elig))))
            continue
        sel = rs.choice(elig, min(n_query, len(elig)), replace=False)
        q = X_train.iloc[sel]
        t0 = time.time()
        try:
            with time_limit(timeout):
                gi = exp.global_feature_importance(
                    q, total_CFs=max(10, total_cfs), desired_class=int(c),
                    posthoc_sparsity_param=None)
            v = pd.Series(gi.summary_importance).reindex(feature_names).fillna(0.0)
            per_class[int(c)] = v.to_numpy(float)
            elapsed[int(c)] = time.time() - t0
            if verbose:
                # the instances are already filtered: DiCE refuses a request
                # towards the class in which the instance is already predicted
                print(f"      target class {int(c)}: {len(q)} instances out of "
                      f"{len(elig)} not already predicted in this class, "
                      f"{elapsed[int(c)]:.1f}s")
        except Exception as e:
            elapsed[int(c)] = time.time() - t0
            if verbose:
                print(f"      target class {int(c)}: FAILED after "
                      f"{elapsed[int(c)]:.1f}s ({type(e).__name__})")

    info = {"per_class": per_class, "skipped": skipped, "elapsed": elapsed,
            "note": "every class is used as target only on the instances not "
                    "already predicted in it",
            "n_classes_used": len(per_class),
            "n_classes_total": len(model.classes_),
            "total_seconds": float(sum(elapsed.values()))}

    if not per_class:
        return np.full(F, np.nan), info

    v = np.vstack(list(per_class.values())).mean(axis=0)
    s = np.abs(v).sum()
    return (v / s if s > 0 else v), info


# --------------------------------------------------------------------------- #
# 2. counterfactual records, in the format of CoMSI
# --------------------------------------------------------------------------- #

RECORD_COLUMNS = [
    "Sample_ID", "Counterfactual_ID", "Feature_Indices", "Feature_Names",
    "Original_Values", "Modified_Values", "Ground_Truth_Class",
    "Original_Prediction", "Modified_Prediction", "Counterfactual_Prediction",
    "Factual_Pred_Proba", "Modified_Pred_Proba", "Counterfact_Pred_Proba",
]


def _record(model, X_train, feature_names, sample_id, ground_truth,
            factual, cf_row, desired_class, tol=1e-9):
    """One record in the format of CoMSI (Counterfactual_ID = -1: synthetic counterfactual)."""
    changed = np.where(np.abs(cf_row - factual) > tol)[0]
    if len(changed) == 0:
        return None

    f2 = factual.reshape(1, -1)
    m2 = cf_row.reshape(1, -1)
    fp = model.predict_proba(f2)[0]
    mp = model.predict_proba(m2)[0]

    return {
        "Sample_ID": int(sample_id),
        "Counterfactual_ID": -1,
        "Feature_Indices": ", ".join(map(str, changed.tolist())),
        "Feature_Names": ", ".join(feature_names[i] for i in changed),
        "Original_Values": ", ".join(map(str, factual[changed])),
        "Modified_Values": ", ".join(map(str, cf_row[changed])),
        "Ground_Truth_Class": int(ground_truth),
        "Original_Prediction": int(model.predict(f2)[0]),
        "Modified_Prediction": int(model.predict(m2)[0]),
        # for a synthetic counterfactual the "donor class" is the requested class
        "Counterfactual_Prediction": int(desired_class),
        "Factual_Pred_Proba": ", ".join(map(str, fp)),
        "Modified_Pred_Proba": ", ".join(map(str, mp)),
        "Counterfact_Pred_Proba": None,
    }


def generate_dice_records(X_train, y_train, model, feature_names, out_csv,
                          method="random", total_cfs=10, n_instances=20,
                          target_classes="all", timeout=120,
                          random_state=42, verbose=True):
    """
    Generate the counterfactuals and write them to a CSV in the format of the
    CoMSI records.

    target_classes: "all"    one query for each class other than the predicted
                             one, as in CoMSI;
                    "second" only the second most likely class, faster.

    Returns a dict with outcome and times.
    """
    exp = build_explainer(X_train, y_train, model, method=method)
    rs = np.random.RandomState(random_state)
    idx = rs.choice(len(X_train), min(n_instances, len(X_train)), replace=False)

    Xa = X_train.values.astype(float)
    ya = np.asarray(y_train)
    rows, stats = [], {"calls": 0, "ok": 0, "seconds": 0.0, "errors": {}}

    for k, i in enumerate(idx):
        q = X_train.iloc[[i]]
        p = model.predict_proba(q)[0]
        cur = model.classes_[int(np.argmax(p))]
        if target_classes == "second":
            targets = [model.classes_[int(np.argsort(-p)[1])]]
        else:
            targets = [c for c in model.classes_ if c != cur]

        for des in targets:
            t0 = time.time()
            stats["calls"] += 1
            try:
                with time_limit(timeout):
                    e = exp.generate_counterfactuals(
                        q, total_CFs=total_cfs, desired_class=int(des),
                        verbose=False)
                cf = e.cf_examples_list[0].final_cfs_df
            except Exception as ex:
                cf = None
                key = type(ex).__name__
                stats["errors"][key] = stats["errors"].get(key, 0) + 1
            stats["seconds"] += time.time() - t0

            if cf is None or len(cf) == 0:
                continue
            stats["ok"] += 1
            cfv = cf[list(X_train.columns)].to_numpy(float)
            for cf_row in cfv:
                r = _record(model, X_train, feature_names, i, ya[i],
                            Xa[i], cf_row, des)
                if r is not None:
                    rows.append(r)

        if verbose and (k + 1) % 5 == 0:
            print(f"      {k+1}/{len(idx)} instances, {stats['ok']}/{stats['calls']} "
                  f"queries with counterfactuals, {stats['seconds']/max(stats['calls'],1):.1f}s "
                  f"per query")

    df = pd.DataFrame(rows, columns=RECORD_COLUMNS)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)

    stats.update({"n_records": len(df), "csv": out_csv,
                  "success_rate": stats["ok"] / max(stats["calls"], 1),
                  "seconds_per_call": stats["seconds"] / max(stats["calls"], 1)})
    if verbose:
        print(f"      counterfactual records archived: {os.path.basename(out_csv)} "
              f"({len(df)} rows)")
    return stats


# --------------------------------------------------------------------------- #
# 3. cost probe
# --------------------------------------------------------------------------- #

def probe(X_train, y_train, model, method="random", total_cfs=10,
          n_probe=2, timeout=120, n_instances=20, n_classes=None):
    """
    Measure the cost of DiCE on a few instances and estimate the cost of the
    whole run.
    """
    exp = build_explainer(X_train, y_train, model, method=method)
    n_classes = n_classes or len(model.classes_)
    times = []
    for i in range(min(n_probe, len(X_train))):
        q = X_train.iloc[[i]]
        p = model.predict_proba(q)[0]
        des = model.classes_[int(np.argsort(-p)[1])]
        t0 = time.time()
        try:
            with time_limit(timeout):
                exp.generate_counterfactuals(q, total_CFs=total_cfs,
                                             desired_class=int(des), verbose=False)
        except Exception:
            pass
        times.append(time.time() - t0)

    mean_s = float(np.mean(times)) if times else np.nan
    calls = n_instances * (n_classes - 1)
    return {"seconds_per_call": mean_s,
            "calls_estimated": calls,
            "hours_estimated": mean_s * calls / 3600.0}
