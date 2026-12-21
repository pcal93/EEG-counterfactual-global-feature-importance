"""
SAGE baseline (Shapley Additive Global importancE).

Covert, Lundberg and Lee, "Understanding Global Feature Contributions With
Additive Importance Measures", NeurIPS 2020.
Package: https://github.com/iancovert/sage (``pip install sage-importance``).

SAGE attributes to each feature its contribution to the reduction of the loss
of the model, so it is a global measure by construction. Its values can be
negative; for the comparison of rankings the absolute value is used
(``use_abs=True``).
"""

import time
import warnings
import numpy as np

try:
    import sage
    _HAS_SAGE = True
except ImportError:  # pragma: no cover
    _HAS_SAGE = False


def _as_array(X):
    return X.values if hasattr(X, "values") else np.asarray(X)


def compute_sage(model, X_train, y_train, feature_names,
                 n_background=100, n_explain=100, seed=42,
                 loss="cross entropy", n_permutations=None,
                 detect_convergence=True, thresh=0.05,
                 use_abs=True, verbose=False):
    """
    SAGE importance with the permutation sampling estimator.

    Parameters
    ----------
    n_background : instances used by the marginal imputer to marginalise the
        absent features (the same background size as SHAP).
    n_explain : instances on which the loss is evaluated.
    n_permutations : cap on the number of permutations. With ``None`` and
        ``detect_convergence=True`` the estimator stops when ``thresh`` is met.
    thresh : convergence threshold, as a fraction of the range of the values.
    use_abs : return the absolute values.

    Returns
    -------
    (importance_dict, elapsed_seconds, meta)
    """
    if not _HAS_SAGE:
        raise ImportError(
            "Package 'sage' not installed: pip install sage-importance"
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            f"{type(model).__name__} has no predict_proba, required by the loss "
            f"'{loss}'. Use probability=True for the SVC."
        )

    rng = np.random.RandomState(seed)
    Xa = _as_array(X_train)
    ya = np.asarray(y_train).astype(int)
    n_features = Xa.shape[1]

    n_bg = min(n_background, len(Xa))
    n_ex = min(n_explain, len(Xa))
    bg_idx = rng.choice(len(Xa), n_bg, replace=False)
    ex_idx = rng.choice(len(Xa), n_ex, replace=False)

    background = Xa[bg_idx]
    X_eval, y_eval = Xa[ex_idx], ya[ex_idx]

    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imputer = sage.MarginalImputer(model.predict_proba, background)
        estimator = sage.PermutationEstimator(imputer, loss)
        explanation = estimator(
            X_eval, y_eval,
            n_permutations=n_permutations,
            detect_convergence=detect_convergence,
            thresh=thresh,
            verbose=verbose,
            bar=verbose,
        )
    elapsed = time.time() - start

    values = np.asarray(explanation.values).ravel()
    std = np.asarray(getattr(explanation, "std", np.zeros_like(values))).ravel()

    if values.shape[0] != n_features:
        raise ValueError(
            f"SAGE returned {values.shape[0]} values for {n_features} features."
        )

    reported = np.abs(values) if use_abs else values

    meta = {
        "loss": loss,
        "n_background": int(n_bg),
        "n_explained": int(n_ex),
        "n_permutations": n_permutations,
        "detect_convergence": bool(detect_convergence),
        "thresh": float(thresh),
        "use_abs": bool(use_abs),
        "seed": int(seed),
        "n_negative_values": int((values < 0).sum()),
        "mean_std": float(std.mean()) if std.size else float("nan"),
    }

    return dict(zip(feature_names, reported)), elapsed, meta


def sage_available():
    return _HAS_SAGE
