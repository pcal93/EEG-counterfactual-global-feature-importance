"""
SHAP (Kernel explainer) for several sizes of the background set.

The global importance of a feature is the mean absolute SHAP value over the
explained instances and the classes. The analysis of the paper compares the
ranking of CoMSI with the SHAP rankings obtained with backgrounds of 10, 20,
50 and 100 training instances (``scripts/shap_background_agreement.py``).
"""

import time

import numpy as np
import shap


def shap_values_to_importance(shap_values, n_features):
    """
    Reduce the output of ``shap_values`` to a vector of length ``n_features``.

    Handles the formats of the different versions of shap:
      - ndarray (n_samples, n_features, n_classes)   shap >= 0.45, multiclass
      - ndarray (n_samples, n_features)              binary or single output
      - list of n_classes arrays (n_samples, n_features)   older versions
    """
    if isinstance(shap_values, list):
        arr = np.stack([np.abs(np.asarray(sv)) for sv in shap_values], axis=-1)
    else:
        arr = np.abs(np.asarray(shap_values))

    if arr.ndim == 3:          # (samples, features, classes)
        imp = arr.mean(axis=0).mean(axis=-1)
    elif arr.ndim == 2:        # (samples, features)
        imp = arr.mean(axis=0)
    else:
        raise ValueError(f"Unexpected shape of the SHAP values: {arr.shape}")

    imp = np.asarray(imp).ravel()
    if imp.shape[0] != n_features:
        raise ValueError(f"SHAP returned {imp.shape[0]} values for {n_features} features.")
    return imp


def compute_shap_single(model, X_train, background_size, n_explain=100,
                        seed=42, explainer="kernel"):
    """
    One SHAP computation. Returns (importance, elapsed_seconds, meta).

    ``explainer`` is ``"kernel"`` (model-agnostic, used in the paper) or ``"tree"``.
    """
    n_features = X_train.shape[1]
    background = shap.sample(X_train, background_size, random_state=seed)
    to_explain = shap.sample(X_train, n_explain, random_state=seed)

    start = time.time()
    if explainer == "tree":
        expl = shap.TreeExplainer(model=model)
        values = expl.shap_values(to_explain)
    elif explainer == "kernel":
        expl = shap.KernelExplainer(model.predict_proba, background)
        values = expl.shap_values(to_explain)
    else:
        raise ValueError(f"unknown explainer: {explainer}")
    elapsed = time.time() - start

    importance = shap_values_to_importance(values, n_features)
    meta = {
        "explainer": explainer,
        "background_size": int(background_size),
        "n_explained": int(n_explain),
        "seed": int(seed),
    }
    return importance, elapsed, meta


def compute_shap_sweep(model, X_train, feature_names,
                       background_sizes=(10, 20, 50, 100),
                       n_explain=100, seed=42, explainer="kernel", verbose=True):
    """
    Run SHAP for every background size.

    Returns
    -------
    dict ``{K: {"importance": {feature: value}, "importance_array": ndarray,
    "time": seconds, "meta": {...}}}``

    The cost of the Kernel explainer grows linearly with the background size, so
    the four default sizes cost about 1.8 times a single run with 100 instances.
    """
    results = {}
    for K in background_sizes:
        if verbose:
            print(f"    SHAP {explainer} | background = {K}")
        importance, elapsed, meta = compute_shap_single(
            model, X_train, background_size=K, n_explain=n_explain,
            seed=seed, explainer=explainer,
        )
        results[K] = {
            "importance": dict(zip(feature_names, importance)),
            "importance_array": importance,
            "time": elapsed,
            "meta": meta,
        }
        if verbose:
            print(f"      done in {elapsed:.1f}s")
    return results


def background_stability(sweep_results, reference_size=None):
    """
    Spearman correlation between the SHAP rankings obtained with different
    background sizes.
    """
    import pandas as pd
    from scipy.stats import spearmanr

    sizes = sorted(sweep_results)
    mat = pd.DataFrame(index=sizes, columns=sizes, dtype=float)
    for a in sizes:
        for b in sizes:
            rho, _ = spearmanr(sweep_results[a]["importance_array"],
                               sweep_results[b]["importance_array"])
            mat.loc[a, b] = rho

    out = {"spearman_matrix": mat}
    if reference_size is not None and reference_size in sweep_results:
        out["vs_reference"] = mat[reference_size].to_dict()
    return out
