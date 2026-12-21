#!/usr/bin/env python3
"""
Peak memory and time of the feature importance methods.

Every measurement runs in a new Python process (``spawn``), because CPython
does not return all freed memory to the operating system and the allocators
keep reusable arenas: measuring several methods in the same process would make
the result depend on the order of execution.

The experiment uses a 5-fold cross-validation with a single seed (42), with the
same splits and classifiers as the main experiment: every method is measured on
the training data of each fold, one process per method and fold, and the
summary reports the mean and the standard deviation over the folds.

Two measures are recorded, both as the difference with respect to the state
reached after loading the data and training the model, so that the memory
common to all the methods is excluded:

    peak_python_mb  peak of the Python allocations, from tracemalloc. It isolates
                    the behaviour of the algorithm and is the measure reported
                    in the paper.
    peak_rss_mb     peak Resident Set Size of the process, from getrusage. It
                    includes interpreter, libraries and allocator buffers.

A run that does not complete within ``--timeout`` seconds (one hour by
default) is stopped.

Usage
    # all methods, one classifier, full training set of each of the 5 folds
    python scripts/measure_memory.py --dataset BCI_2 --model MLP --config tuned

    # scaling with the size of the training set
    python scripts/measure_memory.py --dataset BCI_SOFTPRO --model MLP \\
        --sweep-n 2000 4000 8000 13000
"""

import argparse
import multiprocessing as mp
import os
import resource
import shutil
import sys
import tempfile

import pandas as pd

METHODS = ["CoMSI", "BoCSoR", "BoCSoRr*", "SHAP", "SAGE", "DiCE"]


def _rss_mb():
    """Peak RSS of the process in MB (ru_maxrss is in KB on Linux, bytes on macOS)."""
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return maxrss / (1024.0 * 1024.0)
    return maxrss / 1024.0


# --------------------------------------------------------------------------- #
# work done in the child process
# --------------------------------------------------------------------------- #

def _child(q, cfg):
    """Load data and model, record the baseline, then run one method."""
    try:
        # a spawned interpreter does not inherit sys.path from the parent
        import contextlib
        import io
        import itertools
        import time
        import tracemalloc
        import warnings
        for d in (cfg["src_dir"], cfg["scripts_dir"]):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        import numpy as np
        warnings.simplefilter("ignore")

        from DataLoaderGrouped import DataLoaderGrouped
        from cv_grouped import iter_grouped_splits
        from models import build_model

        DataLoaderGrouped.set_path(cfg["base_path"])
        features, labels, groups, num_f, cat_f, col_names = \
            DataLoaderGrouped.load(cfg["dataset"])
        feature_names = col_names[:-1]

        splits = list(iter_grouped_splits(
            features, labels, groups, n_splits=cfg["n_folds"], seeds=(42,),
            verbose=False))
        _, _, tr, _, _ = splits[cfg["fold"] - 1]
        X_train, y_train = features.iloc[tr], labels[tr]

        # subsample for the sweep on the size of the training set
        if cfg.get("n_subsample"):
            n = min(cfg["n_subsample"], len(X_train))
            sel = np.random.RandomState(42).choice(len(X_train), n, replace=False)
            X_train, y_train = X_train.iloc[sel], y_train[sel]

        model, _ = build_model(cfg["model"], X_train, y_train,
                               dataset_name=cfg["dataset"], config=cfg["config"])
        classes = np.unique(labels)
        K = cfg["k"]

        # baseline: everything that is common to all the methods
        base_rss = _rss_mb()
        tracemalloc.start()
        t0 = time.time()

        quiet = cfg.get("quiet", True)
        sink = io.StringIO() if quiet else sys.stdout
        ctx = contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()

        m = cfg["method"]
        with ctx:
            if m == "CoMSI":
                from CoMSI import CoMSI
                CoMSI(X_train, y_train, model, classes, K, cat_f, feature_names,
                         method="BinarySearch", rules=cfg["rules"],
                         random_seed=42).compute_feature_importance(
                             base_path=cfg["work_dir"])
            elif m == "BoCSoRr*":
                # random pairs, importance weighted by the change of probability
                from BoCSoR import BoCSoR
                BoCSoR(X_train, y_train, model, classes, K, "random", cat_f,
                       feature_names, "weighted").compute_feature_importance(
                           cfg["work_dir"])
            elif m == "BoCSoR":
                # counterfactuals by proximity
                from CounterfactualExplainerByProximity import \
                    CounterfactualExplainerByProximity as CEbP
                for pair in itertools.permutations(classes, 2):
                    CEbP(x=X_train, y=y_train, model=model,
                         original_class=pair[0], counterfactual_class=pair[1]
                         ).explain_decision_boundary(
                             perc_threshold=5, k_neighbors=10, n_steps=5,
                             save_on_file=False, base_path="")
            elif m == "SHAP":
                import shap
                bg = shap.sample(X_train, cfg["shap_bg"], random_state=42)
                ex = shap.KernelExplainer(model.predict_proba, bg)
                ex.shap_values(shap.sample(X_train, cfg["shap_explain"],
                                           random_state=42))
            elif m == "SAGE":
                from sage_baseline import compute_sage
                compute_sage(model, X_train.values, np.asarray(y_train),
                             feature_names, n_background=cfg["shap_bg"],
                             n_explain=cfg["shap_explain"],
                             n_permutations=cfg["sage_perm"],
                             detect_convergence=cfg["sage_perm"] is None)
            elif m == "DiCE":
                from dice_baseline import dice_feature_importance
                dice_feature_importance(X_train, y_train, model, feature_names,
                                        total_cfs=10, n_query=cfg["dice_query"],
                                        timeout=cfg["dice_timeout"], verbose=False)
            else:
                raise ValueError(f"unknown method: {m}")

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        q.put({
            "method": m, "ok": True, "fold": cfg["fold"],
            "n_requested": cfg.get("n_subsample"),
            "peak_rss_mb": _rss_mb() - base_rss,
            "peak_python_mb": peak / 1024 / 1024,
            "base_rss_mb": base_rss,
            "seconds": time.time() - t0,
            "n_train": int(len(X_train)),
            "n_features": int(len(feature_names)),
            "k": K,
        })
    except Exception as e:
        q.put({"method": cfg["method"], "ok": False, "fold": cfg["fold"],
               "n_requested": cfg.get("n_subsample"),
               "error": f"{type(e).__name__}: {str(e)[:160]}"})


def measure(cfg, timeout=3600):
    """Run one measurement in a clean process."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(q, cfg))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"method": cfg["method"], "ok": False, "fold": cfg["fold"],
                "n_requested": cfg.get("n_subsample"), "timeout": True,
                "error": f"timeout after {timeout}s"}
    try:
        return q.get_nowait()
    except Exception:
        return {"method": cfg["method"], "ok": False, "fold": cfg["fold"],
                "n_requested": cfg.get("n_subsample"),
                "error": "process ended without a result (probably out of memory)"}


# --------------------------------------------------------------------------- #

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="BCI_2")
    p.add_argument("--model", default="DecisionTree")
    p.add_argument("--config", choices=["tuned", "default"], default="tuned",
                   help="hyperparameters, as in run_experiment.py")
    p.add_argument("--base-path", default=root, help="folder that contains data/")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--k", type=int, default=10,
                   help="K of the counterfactual-based methods")
    p.add_argument("--folds", type=int, default=5,
                   help="folds of the cross-validation (seed 42); every fold is measured")
    p.add_argument("--sweep-n", type=int, nargs="+", default=None,
                   help="repeat the measurement for these training set sizes")
    p.add_argument("--shap-bg", type=int, default=100)
    p.add_argument("--shap-explain", type=int, default=100)
    p.add_argument("--sage-perm", type=int, default=None)
    p.add_argument("--dice-query", type=int, default=20)
    p.add_argument("--dice-timeout", type=int, default=120)
    p.add_argument("--no-rules", action="store_true",
                   help="do not record the counterfactuals of CoMSI")
    p.add_argument("--verbose-methods", action="store_true",
                   help="show the output of the methods")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out = args.out or os.path.join(
        root, "results", "memory", f"{args.config}_{args.dataset}",
        f"memory_{'sweepN_' if args.sweep_n else ''}{args.config}_{args.dataset}_{args.model}.xlsx")
    out_dir = os.path.dirname(os.path.abspath(out))
    os.makedirs(out_dir, exist_ok=True)
    # scratch folder for the files that BoCSoRr* and CoMSI write while they
    # run (their cost is part of the measurement); removed at the end
    work_dir = tempfile.mkdtemp(prefix="memory_")

    base = dict(dataset=args.dataset, model=args.model, config=args.config,
                base_path=os.path.abspath(args.base_path),
                src_dir=os.path.join(root, "src"), scripts_dir=here,
                work_dir=work_dir, k=args.k,
                shap_bg=args.shap_bg, shap_explain=args.shap_explain,
                sage_perm=args.sage_perm,
                dice_query=args.dice_query, dice_timeout=args.dice_timeout,
                rules=not args.no_rules, n_subsample=None, n_folds=args.folds,
                quiet=not args.verbose_methods)

    folds = range(1, args.folds + 1)
    if args.sweep_n:
        jobs = [{**base, "method": m, "n_subsample": n, "sweep": "N", "fold": k}
                for n in args.sweep_n for m in args.methods for k in folds]
    else:
        jobs = [{**base, "method": m, "sweep": None, "fold": k}
                for m in args.methods for k in folds]

    print(f"\n {args.dataset} | {args.model} | {args.config} | {len(jobs)} "
          f"measurements, one per process")
    print(f" {'method':<14}{'fold':>5}{'K':>5}{'N train':>9}"
          f"{'peak RSS MB':>13}{'peak Py MB':>12}{'s':>8}")

    rows = []
    for cfg in jobs:
        r = measure(cfg, timeout=args.timeout)
        r["sweep"] = cfg.get("sweep")
        r.setdefault("k", cfg["k"])
        rows.append(r)
        if r.get("ok"):
            print(f" {r['method']:<14}{r['fold']:>5}{r['k']:>5}{r['n_train']:>9}"
                  f"{r['peak_rss_mb']:>13.1f}{r['peak_python_mb']:>12.1f}"
                  f"{r['seconds']:>8.1f}")
        else:
            print(f" {r['method']:<14}{cfg['fold']:>5}{cfg['k']:>5}{'':>9}"
                  f"{'FAILED':>13}   {r.get('error', '')[:45]}")

    shutil.rmtree(work_dir, ignore_errors=True)
    df = pd.DataFrame(rows)
    summary = summarise(df, by_n=bool(args.sweep_n))
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Measurements", index=False)
        summary.to_excel(w, sheet_name="Summary", index=False)
        pd.DataFrame([vars(args)]).to_excel(w, sheet_name="Config", index=False)
    print(f"\n Saved to {out}")
    print("\n Peak Python allocation (MB), mean over the folds:")
    print(summary.round(2).to_string(index=False))


def summarise(df, by_n=False):
    """Mean and standard deviation over the folds of every method (and N)."""
    keys = ["method"] + (["n_requested"] if by_n else [])
    out = []
    for key, g in df.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        ok = g[g["ok"] == True]  # noqa: E712
        row = dict(zip(keys, key))
        row.update({
            "folds_ok": len(ok), "folds": len(g),
            "timeouts": int(g.get("timeout", pd.Series(dtype=bool)).fillna(False).sum()),
            "n_train_mean": ok["n_train"].mean() if len(ok) else None,
            "peak_python_mb_mean": ok["peak_python_mb"].mean() if len(ok) else None,
            "peak_python_mb_std": ok["peak_python_mb"].std() if len(ok) > 1 else None,
            "peak_rss_mb_mean": ok["peak_rss_mb"].mean() if len(ok) else None,
            "seconds_mean": ok["seconds"].mean() if len(ok) else None,
        })
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    main()
