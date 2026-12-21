"""
Run the main experiment of the paper on one dataset.

    python scripts/run_experiment.py --dataset SYNTH_COI --config default --dice
    python scripts/run_experiment.py --dataset BCI_2 --config tuned --dice
    python scripts/run_experiment.py --dataset BCI_SOFTPRO --models DecisionTree --seeds 42

For every classifier the script runs the repeated cross-validation (5 folds x
5 seeds by default) and, in every fold, computes the global feature importance
of CoMSI, BoCSoR, BoCSoRr*, SHAP (for several background sizes), SAGE and,
with ``--dice``, DiCE. The counterfactual records of CoMSI and DiCE are then
analysed with ``src/cf_validity.py``.

Hyperparameters
---------------
``tuned``    Table 1 of the paper, used for the EEG datasets.
``default``  library defaults, used for the synthetic dataset.

Output
------
One folder per classifier inside ``results/<config>_<dataset>/`` (or
``--out-dir``), with the workbook ``fi_<config>_<dataset>_<model>.xlsx``, the
counterfactual records and the counterfactual quality metrics. A run that
stops is resumed from the last completed fold unless ``--no-resume`` is given,
and a classifier whose workbook already exists is skipped unless ``--force``
is given.

With ``--randomise labels`` the training labels are permuted before fitting
(data randomisation check) and the output goes to a separate folder with the
suffix ``_rand-labels``.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime

import _path  # noqa: F401  adds src/ to sys.path
from _path import ROOT, SRC

from models import MODELS, print_default_table
from runner import FeatureImportanceGrouped

DATASETS = {
    "BCI_2":       dict(label="Dataset A - BCI Competition IV 2a",
                        n_samples=10296, n_features=132, n_subjects=9),
    "BCI_SOFTPRO": dict(label="Dataset B - U-Limb group A",
                        n_samples=16548, n_features=198, n_subjects=34),
    "SYNTH_COI":   dict(label="Synthetic dataset",
                        n_samples=1000, n_features=15, n_subjects=None),
}

# Budget of DiCE per classifier. Its cost depends on the inference speed of the
# model rather than on the number of features.
DICE_PROFILES = {
    "DecisionTree": dict(n_instances=20, total_cfs=10, n_query=20),
    "MLP":          dict(n_instances=20, total_cfs=10, n_query=20),
    "RandomForest": dict(n_instances=10, total_cfs=10, n_query=10),
    "SVC":          dict(n_instances=10, total_cfs=10, n_query=10),
}

# Budget of SHAP and SAGE per (dataset, classifier).
#   shap_explain       training instances explained by SHAP and SAGE
#   sage_permutations  cap on the permutations of SAGE (None = stop at convergence)
PROFILES = {
    "SYNTH_COI": {
        "DecisionTree": dict(shap_explain=100, sage_permutations=None),
        "MLP":          dict(shap_explain=100, sage_permutations=None),
        "RandomForest": dict(shap_explain=100, sage_permutations=None),
        "SVC":          dict(shap_explain=100, sage_permutations=None),
    },
    "BCI_2": {
        "DecisionTree": dict(shap_explain=100, sage_permutations=None),
        "MLP":          dict(shap_explain=100, sage_permutations=None),
        "RandomForest": dict(shap_explain=50,  sage_permutations=64),
        "SVC":          dict(shap_explain=50,  sage_permutations=32),
    },
    "BCI_SOFTPRO": {
        "DecisionTree": dict(shap_explain=75,  sage_permutations=None),
        "MLP":          dict(shap_explain=75,  sage_permutations=96),
        "RandomForest": dict(shap_explain=30,  sage_permutations=48),
        "SVC":          dict(shap_explain=30,  sage_permutations=24),
    },
}

# Rough minutes per fold, only to give an order of magnitude before a run.
ROUGH_MIN_PER_FOLD = {
    "BCI_2":       {"DecisionTree": 3, "MLP": 6, "RandomForest": 45, "SVC": 90},
    "BCI_SOFTPRO": {"DecisionTree": 6, "MLP": 12, "RandomForest": 95, "SVC": 150},
    "SYNTH_COI":   {"DecisionTree": 1, "MLP": 1, "RandomForest": 2, "SVC": 2},
}


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--config", default="tuned", choices=["tuned", "default"],
                   help="tuned = Table 1 of the paper; default = library defaults")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--base-path", default=ROOT,
                   help="folder that contains data/ (default: repository root)")
    p.add_argument("--out-dir", default=None,
                   help="default: <root>/results/<config>_<dataset>")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--shap-bg", type=int, nargs="+", default=[10, 20, 50, 100],
                   help="background sizes of SHAP; the largest is the reference")
    p.add_argument("--shap-explain", type=int, default=None,
                   help="overrides the profile for every classifier")
    p.add_argument("--no-resume", action="store_true",
                   help="ignore the checkpoints and recompute every fold")
    p.add_argument("--dice", action="store_true",
                   help="run the DiCE baseline (estimate its cost first with --dice-probe)")
    p.add_argument("--dice-probe", action="store_true",
                   help="measure the cost of DiCE on two instances, estimate the "
                        "cost of the whole run and exit")
    p.add_argument("--dice-instances", type=int, default=None,
                   help="instances for which DiCE counterfactuals are recorded "
                        "(default: from the profile of the classifier)")
    p.add_argument("--dice-timeout", type=int, default=120,
                   help="time limit of a DiCE query, in seconds")
    p.add_argument("--randomise", choices=["labels"], default=None,
                   help="data randomisation check: train on permuted labels")
    p.add_argument("--no-sage", action="store_true")
    p.add_argument("--no-cf-records", action="store_true",
                   help="do not record the counterfactuals of CoMSI")
    p.add_argument("--skip-competitors", action="store_true",
                   help="skip BoCSoR and BoCSoRr*")
    p.add_argument("--no-cf-validity", action="store_true",
                   help="do not compute the counterfactual quality metrics")
    p.add_argument("--force", action="store_true",
                   help="rerun classifiers whose workbook already exists")
    p.add_argument("--flat", action="store_true",
                   help="write everything to one folder instead of one per classifier")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and the time estimate, then exit")
    return p.parse_args()


def model_dir(out_dir, model_name, flat=False):
    return out_dir if flat else os.path.join(out_dir, model_name)


def print_plan(args, out_dir):
    info = DATASETS[args.dataset]
    n_folds = args.folds * len(args.seeds)
    grouped = info["n_subjects"] is not None

    print("=" * 78)
    print(f" {info['label']}  |  hyperparameters: {args.config}")
    print("=" * 78)
    print(f" samples {info['n_samples']} | features {info['n_features']} | "
          f"subjects {info['n_subjects'] if grouped else 'n/a'}")
    print(f" CV      {'StratifiedGroupKFold by subject' if grouped else 'StratifiedKFold'}")
    print(f" folds   {args.folds} x {len(args.seeds)} seeds = {n_folds} per classifier")
    print(f" SHAP    backgrounds {args.shap_bg}")
    print(f" DiCE    {'yes' if args.dice else 'no'}"
          + (f" | instances {args.dice_instances}" if args.dice_instances else "")
          + (f" | time limit {args.dice_timeout}s" if args.dice else ""))
    print(f" SAGE    {'no' if args.no_sage else 'yes'} | "
          f"BoCSoR and BoCSoRr* {'no' if args.skip_competitors else 'yes'} | "
          f"counterfactual records {'no' if args.no_cf_records else 'yes'}")
    print(f" output  {out_dir}")
    print()

    rough = ROUGH_MIN_PER_FOLD.get(args.dataset, {})
    sweep_factor = sum(args.shap_bg) / 100.0 if args.shap_bg else 1.0
    print(f" {'Classifier':<16}{'shap_expl':>10}{'sage_perm':>11}{'rough h':>10}")
    total_h = 0.0
    for m in args.models:
        prof = PROFILES[args.dataset][m]
        se = args.shap_explain or prof["shap_explain"]
        est_h = rough.get(m, 20) * sweep_factor * (se / 100.0) * n_folds / 60.0
        total_h += est_h
        print(f" {m:<16}{se:>10}{str(prof['sage_permutations']):>11}{est_h:>10.1f}")
    print(f" {'TOTAL':<16}{'':>10}{'':>11}{total_h:>10.1f}")
    print("\n The times are rough orders of magnitude, not measurements.\n")


def _dice_kwargs(model_name, args):
    """Options of DiCE for this classifier, with the command-line overrides."""
    prof = dict(DICE_PROFILES[model_name])
    if args.dice_instances is not None:
        prof["n_instances"] = args.dice_instances
    prof["timeout"] = args.dice_timeout
    prof["method"] = "random"
    prof["target_classes"] = "all"
    return prof


def run_one(model_name, args, out_dir):
    prof = PROFILES[args.dataset][model_name]
    shap_explain = args.shap_explain or prof["shap_explain"]

    mdir = model_dir(out_dir, model_name, args.flat)
    os.makedirs(mdir, exist_ok=True)
    output_file = os.path.join(mdir, f"fi_{args.config}_{args.dataset}_{model_name}.xlsx")

    if os.path.exists(output_file) and not args.force:
        print(f"[skip] {model_name}: {os.path.basename(output_file)} already exists")
        return {"model": model_name, "status": "skipped",
                "output": output_file, "dir": mdir}

    print("\n" + "=" * 78)
    print(f"  {model_name}  |  {args.dataset}  |  config={args.config}")
    print(f"  shap_explain={shap_explain}  sage_permutations={prof['sage_permutations']}")
    print("=" * 78)

    started = time.time()
    try:
        runner = FeatureImportanceGrouped(
            datasets=[args.dataset],
            base_path=args.base_path,
            output_file=output_file,
            model_config=args.config,
            n_splits=args.folds,
            seeds=tuple(args.seeds),
            shap_background_sizes=tuple(args.shap_bg),
            shap_n_explain=shap_explain,
            shap_explainer="kernel",
            resume=not args.no_resume,
            run_dice=args.dice,
            dice_kwargs=_dice_kwargs(model_name, args),
            randomise=args.randomise,
            run_sage=not args.no_sage,
            sage_kwargs={
                "n_permutations": prof["sage_permutations"],
                "detect_convergence": prof["sage_permutations"] is None,
                "thresh": 0.05 if prof["sage_permutations"] is None else 0.10,
            },
            run_bocsor=not args.skip_competitors,
            run_bocsorr=not args.skip_competitors,
            run_comsi=True,
            comsi_rules=not args.no_cf_records,
            cf_records_dir=os.path.join(mdir, "cf_records"),
        )
        runner.calculate_importances(model_name)
        elapsed = time.time() - started

        perf = runner.performance_rows
        acc = sum(r["balanced_accuracy_test"] for r in perf) / len(perf) if perf else None
        gap = sum(r["gap_accuracy"] for r in perf) / len(perf) if perf else None

        result = {
            "model": model_name, "status": "ok",
            "elapsed_s": round(elapsed, 1),
            "output": output_file, "dir": mdir,
            "mean_balanced_accuracy_test": acc,
            "mean_train_test_gap": gap,
            "shap_explain": shap_explain,
            "sage_permutations": prof["sage_permutations"],
            "convergence_warnings": len(runner.convergence_warnings),
        }
        print(f"\n[ok] {model_name} in {elapsed / 60:.1f} min")

        if not args.no_cf_validity and not args.no_cf_records:
            cf_dir = os.path.join(mdir, "cf_records")
            if os.path.isdir(cf_dir):
                # one file per generator: the record names carry the generator
                gens = [model_name] + (["DiCE"] if args.dice else [])
                outcomes = []
                for gen in gens:
                    if not glob.glob(os.path.join(cf_dir, f"{args.dataset}_{gen}_run*_fold*.csv")):
                        continue
                    print(f"  cf_validity [{gen}]...")
                    rc = subprocess.run(
                        [sys.executable, os.path.join(SRC, "cf_validity.py"),
                         "--cf-dir", cf_dir, "--dataset", args.dataset,
                         "--base-path", args.base_path, "--method", gen,
                         "--out", os.path.join(mdir, f"cf_validity_{args.dataset}_{gen}.xlsx")],
                        capture_output=True, text=True)
                    ok = rc.returncode == 0
                    outcomes.append(ok)
                    print(f"  cf_validity [{gen}]: {'ok' if ok else 'failed'}")
                    if not ok and rc.stderr:
                        print("   ", rc.stderr.strip().splitlines()[-1])
                result["cf_validity"] = ("ok" if outcomes and all(outcomes)
                                         else "failed" if outcomes else "no records")
        return result

    except Exception as exc:
        elapsed = time.time() - started
        print(f"\n[FAILED] {model_name} after {elapsed / 60:.1f} min: {exc}")
        traceback.print_exc()
        return {"model": model_name, "status": "failed",
                "elapsed_s": round(elapsed, 1),
                "error": f"{type(exc).__name__}: {exc}", "dir": mdir}


def _run_dice_probe(args):
    """
    Measure the cost of DiCE on the first fold and estimate the cost of the
    whole run, without running it.
    """
    import numpy as np
    from DataLoaderGrouped import DataLoaderGrouped
    from cv_grouped import iter_grouped_splits
    from dice_baseline import probe
    from models import build_model

    DataLoaderGrouped.set_path(args.base_path)
    features, labels, groups, _, _, col_names = DataLoaderGrouped.load(args.dataset)
    n_classes = len(np.unique(labels))

    _, _, tr, _, _ = next(iter_grouped_splits(
        features, labels, groups, n_splits=args.folds,
        seeds=(args.seeds[0],), verbose=False))
    X_train, y_train = features.iloc[tr], labels[tr]

    print(f"\n DiCE probe | {args.dataset} | fold 1 | "
          f"{len(tr)} training instances | {n_classes} classes")
    print(f" {'Classifier':<16}{'s/query':>12}{'queries':>11}{'hours':>14}")
    total = 0.0
    for model_name in args.models:
        prof = _dice_kwargs(model_name, args)
        try:
            model, _ = build_model(model_name, X_train, y_train,
                                   dataset_name=args.dataset, config=args.config)
            r = probe(X_train, y_train, model,
                      total_cfs=prof["total_cfs"], timeout=prof["timeout"],
                      n_instances=prof["n_instances"], n_classes=n_classes)
            total += r["hours_estimated"]
            print(f" {model_name:<16}{r['seconds_per_call']:>12.2f}"
                  f"{r['calls_estimated']:>11}{r['hours_estimated']:>14.2f}")
        except Exception as e:
            print(f" {model_name:<16}{'FAILED':>12}   {type(e).__name__}: {str(e)[:40]}")

    n_folds = args.folds * len(args.seeds)
    print(f" {'per fold':<16}{'':>12}{'':>11}{total:>14.2f}")
    print(f" {'per experiment':<16}{'':>12}{'':>11}{total * n_folds:>14.2f}")
    print(f"\n Estimate for DiCE alone over {n_folds} folds.")


def main():
    args = parse_args()

    suffix = f"_rand-{args.randomise}" if args.randomise else ""
    out_dir = args.out_dir or os.path.join(
        ROOT, "results", f"{args.config}_{args.dataset}{suffix}")
    out_dir = os.path.abspath(out_dir)

    from DataLoaderGrouped import DataLoaderGrouped
    csv_path = os.path.join(args.base_path, DataLoaderGrouped.SPECS[args.dataset]["file"])
    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found. See data/README.md, or set --base-path "
              f"to the folder that contains data/.")
        sys.exit(1)

    print_plan(args, out_dir)
    if args.config == "default":
        print_default_table()

    if args.dice_probe:
        _run_dice_probe(args)
        return
    if args.dry_run:
        print("--dry-run: nothing executed.")
        return

    n_folds = args.folds * len(args.seeds)
    if n_folds < 25:
        print(f"NOTE: {n_folds} folds per classifier. The paper uses 25 "
              f"(5 folds x 5 seeds); with fewer folds the statistical tests have "
              f"little power.\n")

    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    manifest = {"runs": []}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    manifest.setdefault("runs", [])
    manifest["config"] = {
        "dataset": args.dataset,
        "hyperparameters": args.config,
        "n_splits": args.folds,
        "seeds": args.seeds,
        "n_folds_total": n_folds,
        "shap_background_sizes": args.shap_bg,
        "sage": not args.no_sage,
        "dice": args.dice,
        "competitors": not args.skip_competitors,
        "cf_records": not args.no_cf_records,
        "randomise": args.randomise,
        "last_update": datetime.now().isoformat(timespec="seconds"),
    }

    t0 = time.time()
    for m in args.models:
        r = run_one(m, args, out_dir)
        r["timestamp"] = datetime.now().isoformat(timespec="seconds")
        manifest["runs"] = [x for x in manifest["runs"] if x["model"] != m] + [r]
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    lines = ["=" * 78,
             f" SUMMARY  {args.dataset} / {args.config}   "
             f"(total {(time.time() - t0) / 60:.1f} min)",
             "=" * 78,
             f" {'Classifier':<16}{'Status':<10}{'Minutes':>9}{'Bal.Acc':>10}"
             f"{'Gap':>9}  Folder"]
    for r in manifest["runs"]:
        if r["model"] not in args.models:
            continue
        mins = f"{r.get('elapsed_s', 0) / 60:.1f}" if "elapsed_s" in r else "-"
        acc = r.get("mean_balanced_accuracy_test")
        acc = f"{acc:.3f}" if isinstance(acc, float) else "-"
        gap = r.get("mean_train_test_gap")
        gap = f"{gap:+.3f}" if isinstance(gap, float) else "-"
        lines.append(f" {r['model']:<16}{r['status']:<10}{mins:>9}{acc:>10}"
                     f"{gap:>9}  {os.path.basename(r.get('dir', ''))}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(out_dir, "SUMMARY.txt"), "w") as f:
        f.write(summary + "\n")
    print(f"\nManifest: {manifest_path}")

    failed = [r for r in manifest["runs"]
              if r["model"] in args.models and r["status"] == "failed"]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
