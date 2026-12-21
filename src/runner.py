"""
Experiment runner.

For one classifier and one or more datasets, ``FeatureImportanceGrouped`` runs
the repeated cross-validation of the paper and, in every fold, fits the model
on the training data and computes the global feature importance of each method
on the same training data:

* CoMSI, the proposed approach;
* BoCSoR (counterfactuals by proximity);
* BoCSoRr* (random pairs, importance weighted by the change of probability);
* SHAP (Kernel explainer), for several background sizes;
* SAGE;
* DiCE (optional).

The folds are built by ``cv_grouped.iter_grouped_splits``: a
``StratifiedGroupKFold`` on the subject column for the EEG datasets and a
``StratifiedKFold`` for the synthetic dataset, repeated for every seed.

Everything is written to a single Excel workbook with the sheets

* ``Feature Importance``: one column per fold and method;
* ``Computation Times``: execution time of every method in every fold;
* ``Model Performance``: accuracy, balanced accuracy, macro-F1 and Brier score
  on training and test data;
* ``CV Splits``: size and composition of every fold;
* ``CoMSI Search``: statistics of the recursive search;
* ``SHAP Background Stability``, ``Failures`` and ``Run Config``.

The counterfactual records of CoMSI and DiCE are archived per fold in
``cf_records/`` and analysed by ``cf_validity.py``. Each fold is checkpointed
in ``_partial/``, so that an interrupted run resumes where it stopped.
"""

import gc
import itertools
import json
import os
import pickle
import shutil
import time
import traceback
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from BoCSoR import BoCSoR
from CounterfactualExplainerByProximity import CounterfactualExplainerByProximity
from DataLoaderGrouped import DataLoaderGrouped
from CoMSI import CoMSI
from cv_grouped import fold_label, iter_grouped_splits
from models import build_model
from sage_baseline import compute_sage, sage_available
from shap_background_sweep import background_stability, compute_shap_sweep

try:
    from dice_baseline import dice_feature_importance, generate_dice_records
    _DICE_AVAILABLE = True
except ImportError:
    _DICE_AVAILABLE = False

warnings.simplefilter("ignore")

# Labels of the methods in the output files
COMSI = "CoMSI"
BOCSOR = "BoCSoR"
BOCSORR = "BoCSoRr*"


@contextmanager
def timed_recording(enabled=True):
    """
    Measure the time spent inside ``CoMSI.record_feature_change``.

    Recording the counterfactuals costs three ``predict`` and three
    ``predict_proba`` calls per record, which are not part of the computation of
    the feature importance. Their time is measured here and subtracted from the
    execution time of CoMSI. The result is a mutable dict
    ``{"seconds": float, "calls": int}``.
    """
    stats = {"seconds": 0.0, "calls": 0}
    if not enabled:
        yield stats
        return

    original = CoMSI.record_feature_change

    def wrapped(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            stats["seconds"] += time.perf_counter() - t0
            stats["calls"] += 1

    CoMSI.record_feature_change = wrapped
    try:
        yield stats
    finally:
        CoMSI.record_feature_change = original


def fold_seed(run_id, fold_num):
    """Seed of NumPy's global generator at the start of a fold."""
    return 10_000 * (run_id + 1) + fold_num


def comsi_seed(run_id, fold_num):
    """
    Seed of NumPy's global generator just before CoMSI. The recursive search
    shuffles the features with the global generator, so the seed is set again
    here and the result does not depend on the methods that run before it.
    """
    return 20_000 * (run_id + 1) + fold_num


def bocsorr_seed(run_id, fold_num):
    """Seed of NumPy's global generator just before BoCSoRr*, which draws its
    pairs from the global generator."""
    return 30_000 * (run_id + 1) + fold_num


def _brier_multiclass(y_true, proba, classes):
    """Multiclass Brier score: mean squared error on the one-hot vector."""
    y_true = np.asarray(y_true)
    onehot = np.zeros_like(proba, dtype=float)
    class_to_col = {c: i for i, c in enumerate(classes)}
    for row, y in enumerate(y_true):
        if y in class_to_col:
            onehot[row, class_to_col[y]] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


class FeatureImportanceGrouped:
    """
    Parameters
    ----------
    datasets : list of dataset names understood by ``DataLoaderGrouped``.
    base_path : folder that contains ``data/``.
    output_file : path of the output workbook.
    model_config : ``"tuned"`` or ``"default"`` hyperparameters (see ``models``).
    n_splits, seeds : folds per repetition and one seed per repetition.
    shap_background_sizes : background sizes of SHAP. The largest one is also
        stored under the label ``SHAP`` and used as reference.
    shap_n_explain : number of training instances explained by SHAP and SAGE.
    shap_explainer : ``"kernel"`` (as in the paper) or another SHAP explainer.
    resume : reuse the checkpoints of the folds already computed.
    run_sage, sage_kwargs : SAGE baseline and its options.
    run_bocsor, run_bocsorr, run_comsi : enable the counterfactual methods.
    comsi_rules : record the counterfactuals generated by CoMSI.
    comsi_samples : K, the number of instances drawn per class.
    run_dice, dice_kwargs : DiCE baseline and its options.
    randomise : ``None`` or ``"labels"``. With ``"labels"`` the training labels
        are permuted before fitting (data randomisation check).
    cf_records_dir : folder of the counterfactual records.
    """

    def __init__(self, datasets, base_path="./", output_file=None,
                 model_config="tuned", n_splits=5, seeds=(42,),
                 shap_background_sizes=(10, 20, 50, 100),
                 shap_n_explain=100, shap_explainer="kernel",
                 resume=True,
                 run_sage=True, sage_kwargs=None,
                 run_bocsor=True, run_bocsorr=True, run_comsi=True,
                 comsi_rules=True, comsi_samples=10,
                 run_dice=False, dice_kwargs=None,
                 randomise=None, cf_records_dir=None):

        self.datasets = list(datasets)
        self.output_file = output_file or "feature_importance.xlsx"
        self.base_path = base_path
        self.model_config = model_config
        self.n_splits = n_splits
        self.seeds = tuple(seeds)

        self.shap_background_sizes = tuple(shap_background_sizes)
        self.shap_n_explain = shap_n_explain
        self.shap_explainer = shap_explainer

        self.run_sage = run_sage and sage_available()
        if run_sage and not sage_available():
            warnings.warn("Package 'sage-importance' not installed: SAGE skipped.")
        self.sage_kwargs = sage_kwargs or {}

        # DiCE is off by default: its cost depends on the inference speed of the
        # model and differs by two orders of magnitude between a single tree and
        # an ensemble (see run_experiment.py --dice-probe).
        self.run_dice = run_dice and _DICE_AVAILABLE
        if run_dice and not _DICE_AVAILABLE:
            warnings.warn("Package 'dice-ml' not installed: DiCE skipped.")
        self.dice_kwargs = dice_kwargs or {}

        if randomise not in (None, "labels"):
            raise ValueError(f"invalid randomise option: {randomise}")
        self.randomise = randomise

        self.run_bocsor = run_bocsor
        self.run_bocsorr = run_bocsorr
        self.run_comsi = run_comsi
        self.rules = comsi_rules
        self.comsi_samples = comsi_samples

        # Scratch folder of BoCSoRr* and CoMSI, one per output file so that runs
        # in parallel do not share files. It is emptied after every fold;
        # CoMSI overwrites feature_changes_stream.csv at every call, so the
        # records are moved to cf_records/ with a name per fold.
        self.work_dir = os.path.join(
            os.path.dirname(os.path.abspath(self.output_file)),
            "_work_" + os.path.splitext(os.path.basename(self.output_file))[0])
        self.cf_records_dir = cf_records_dir or os.path.join(
            os.path.dirname(self.output_file) or ".", "cf_records")
        if self.rules:
            os.makedirs(self.cf_records_dir, exist_ok=True)

        DataLoaderGrouped.set_path(base_path)

        self.resume = resume
        self.partial_dir = os.path.join(
            os.path.dirname(self.output_file) or ".", "_partial")
        os.makedirs(self.partial_dir, exist_ok=True)

        self.failures = []
        self.performance_rows = []
        self.split_log = []
        self.shap_stability_rows = []
        self.comsi_search_rows = []
        self.convergence_warnings = []
        self.method_meta = {}

    # ------------------------------------------------------------------ #

    def model_setup(self, dataset_name, model_name, X_train, y_train):
        model, conv = build_model(model_name, X_train, y_train,
                                  dataset_name=dataset_name,
                                  config=self.model_config)
        if conv:
            print(f"    [convergence] {model_name}: {conv[0][:120]}")
            self.convergence_warnings.append(
                {"dataset": dataset_name, "model": model_name, "message": conv[0]})
        return model

    def _safe(self, label, fn, feature_names, context):
        """
        Run one feature importance computation and catch any exception.

        A method that fails yields NaN for that fold, the error is written to
        the ``Failures`` sheet and the other methods go on.
        """
        t0 = time.time()
        try:
            values = fn()
            return values, time.time() - t0
        except Exception as exc:
            elapsed = time.time() - t0
            msg = f"{type(exc).__name__}: {exc}"
            print(f"    [FAILED] {label}: {msg.splitlines()[0][:160]}")
            self.failures.append({
                **context, "method": label, "elapsed_s": round(elapsed, 1),
                "error": msg.splitlines()[0][:500],
                "traceback": traceback.format_exc()[-1500:],
            })
            return dict.fromkeys(feature_names, np.nan), elapsed

    # ------------------------------------------------------------------ #
    # checkpoints
    # ------------------------------------------------------------------ #

    def _partial_path(self, dataset_name, model_name, run_id, fold_num):
        return os.path.join(
            self.partial_dir,
            f"{dataset_name}_{model_name}_run{run_id + 1}_fold{fold_num}.pkl")

    def _load_partial(self, path):
        if not (self.resume and os.path.exists(path)):
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as exc:
            print(f"    unreadable checkpoint, recomputing: {exc}")
            return None

    def _save_partial(self, path, payload):
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(payload, f)
            os.replace(tmp, path)
        except Exception as exc:
            warnings.warn(f"Checkpoint not saved ({path}): {exc}")

    # ------------------------------------------------------------------ #

    def calculate_importances(self, model_name):
        feature_importance_df = pd.DataFrame()
        time_df = pd.DataFrame()
        n_runs = len(self.seeds)

        for dataset_name in self.datasets:
            (features, labels, groups, numerical_features,
             categorical_features, column_names) = DataLoaderGrouped.load(dataset_name)

            feature_names = column_names[:-1]
            classes = np.unique(labels)

            print(f"\n=== {dataset_name} | {model_name} | "
                  f"{len(labels)} samples, {len(feature_names)} features, "
                  f"{len(np.unique(groups))} subjects, {len(classes)} classes ===")

            all_importance_data = []
            all_time_data = []

            for run_id, fold_num, tr, te, split_info in iter_grouped_splits(
                    features, labels, groups,
                    n_splits=self.n_splits, seeds=self.seeds, stratified=True):

                split_info["dataset"] = dataset_name
                split_info["model"] = model_name
                tag = fold_label(run_id, fold_num, n_runs)
                ctx = {"dataset": dataset_name, "model": model_name,
                       "run": run_id + 1, "fold": fold_num}

                ckpt = self._partial_path(dataset_name, model_name, run_id, fold_num)
                cached = self._load_partial(ckpt)
                if cached is not None:
                    print(f"  [resumed from checkpoint] {os.path.basename(ckpt)}")
                    all_importance_data.append(pd.DataFrame(cached["importances"]))
                    all_time_data.append(cached["times_df"])
                    self.performance_rows.append(cached["performance"])
                    self.split_log.append(cached["split_info"])
                    self.failures.extend(cached.get("failures", []))
                    self.shap_stability_rows.extend(cached.get("shap_stability", []))
                    self.comsi_search_rows.extend(cached.get("comsi_search", []))
                    continue

                self.split_log.append(split_info)

                # SHAP, DiCE and BoCSoRr* draw from NumPy's global generator:
                # seeding it per fold makes every fold reproducible
                np.random.seed(fold_seed(run_id, fold_num))

                X_train, X_test = features.iloc[tr], features.iloc[te]
                y_train, y_test = labels[tr], labels[te]

                if self.randomise == "labels":
                    # deterministic seed per fold: the same permutation at every
                    # rerun and different permutations across folds. The model
                    # and all the methods see the permuted labels, while the
                    # test data keep the true ones.
                    rng_lab = np.random.RandomState(1000 + 100 * run_id + fold_num)
                    y_train = rng_lab.permutation(y_train)

                fold_failures = len(self.failures)
                fold_stab = len(self.shap_stability_rows)

                model = self.model_setup(dataset_name, model_name, X_train, y_train)
                self._record_performance(model, X_train, y_train, X_test, y_test,
                                         dataset_name, model_name, run_id, fold_num)

                feature_importances = {}
                times = {}

                # ---------- SHAP, for every background size ----------
                print(f"  SHAP backgrounds {list(self.shap_background_sizes)} "
                      f"({self.shap_explainer} explainer)")
                try:
                    sweep = compute_shap_sweep(
                        model, X_train, feature_names,
                        background_sizes=self.shap_background_sizes,
                        n_explain=self.shap_n_explain,
                        seed=42 + run_id,
                        explainer=self.shap_explainer,
                    )
                except Exception as exc:
                    print(f"    [FAILED] SHAP: {type(exc).__name__}: {exc}")
                    self.failures.append({**ctx, "method": "SHAP",
                                          "error": f"{type(exc).__name__}: {exc}"[:500],
                                          "traceback": traceback.format_exc()[-1500:]})
                    sweep = {K: {"importance": dict.fromkeys(feature_names, np.nan),
                                 "importance_array": np.full(len(feature_names), np.nan),
                                 "time": np.nan, "meta": {}}
                             for K in self.shap_background_sizes}
                for K, res in sweep.items():
                    feature_importances[f"SHAP_bg{K}"] = res["importance"]
                    times[f"SHAP_bg{K}"] = res["time"]

                ref_K = max(self.shap_background_sizes)
                feature_importances["SHAP"] = sweep[ref_K]["importance"]
                times["SHAP"] = sweep[ref_K]["time"]
                self.method_meta["SHAP"] = sweep[ref_K]["meta"]

                if len(self.shap_background_sizes) > 1 and not np.all(
                        np.isnan(sweep[ref_K]["importance_array"])):
                    stab = background_stability(sweep, reference_size=ref_K)
                    row = {"dataset": dataset_name, "model": model_name,
                           "run": run_id + 1, "fold": fold_num}
                    row.update({f"rho_bg{k}_vs_bg{ref_K}": v
                                for k, v in stab["vs_reference"].items() if k != ref_K})
                    self.shap_stability_rows.append(row)

                # ---------- SAGE ----------
                if self.run_sage:
                    print("  SAGE")

                    def _sage():
                        imp, _t, meta = compute_sage(
                            model, X_train, y_train, feature_names,
                            n_background=max(self.shap_background_sizes),
                            n_explain=self.shap_n_explain,
                            seed=42 + run_id,
                            **self.sage_kwargs,
                        )
                        self.method_meta["SAGE"] = meta
                        print(f"    {meta['n_negative_values']} negative values")
                        return imp

                    feature_importances["SAGE"], times["SAGE"] = self._safe(
                        "SAGE", _sage, feature_names, ctx)

                # ---------- DiCE ----------
                # Two outputs: the global importance of the package, compared
                # with the other methods, and the counterfactual records, written
                # in the same format as those of CoMSI so that cf_validity.py
                # analyses both generators in the same way.
                if self.run_dice:
                    print("  DiCE")
                    dk = dict(self.dice_kwargs)
                    cf_kwargs = {k: dk.pop(k) for k in
                                 ("n_instances", "target_classes") if k in dk}

                    def _dice():
                        imp, meta = dice_feature_importance(
                            X_train, y_train, model, feature_names,
                            random_state=42 + run_id, **dk)
                        self.method_meta["DiCE"] = meta
                        imp = dict(zip(feature_names, imp))
                        if meta["n_classes_used"] < meta["n_classes_total"]:
                            print(f"    {meta['n_classes_used']}/"
                                  f"{meta['n_classes_total']} target classes used")
                        return imp

                    feature_importances["DiCE"], times["DiCE"] = self._safe(
                        "DiCE", _dice, feature_names, ctx)

                    if self.cf_records_dir:
                        stem = f"{dataset_name}_DiCE_run{run_id + 1}_fold{fold_num}"
                        dst = os.path.join(self.cf_records_dir, stem + ".csv")

                        def _dice_records():
                            st = generate_dice_records(
                                X_train, y_train, model, feature_names, dst,
                                method=dk.get("method", "random"),
                                total_cfs=dk.get("total_cfs", 10),
                                timeout=dk.get("timeout", 120),
                                random_state=42 + run_id, **cf_kwargs)
                            np.save(os.path.join(self.cf_records_dir,
                                                 stem + "_trainidx.npy"),
                                    np.asarray(tr))
                            self.method_meta["DiCE CF"] = st
                            return np.zeros(len(feature_names))

                        _, times["DiCE CF Records"] = self._safe(
                            "DiCE CF Records", _dice_records, feature_names, ctx)

                # ---------- BoCSoRr* (random pairs, probability-weighted) ----------
                if self.run_bocsorr:
                    print(f"  {BOCSORR}")

                    def _bocr():
                        np.random.seed(bocsorr_seed(run_id, fold_num))
                        boc = BoCSoR(X_train, y_train, model, classes, 10, "random",
                                     categorical_features, numerical_features,
                                     "weighted")
                        _, imp, _ = boc.compute_feature_importance(self.work_dir)
                        return dict(zip(feature_names, imp))

                    feature_importances[BOCSORR], times[BOCSORR] = self._safe(
                        BOCSORR, _bocr, feature_names, ctx)

                # ---------- BoCSoR (counterfactuals by proximity) ----------
                if self.run_bocsor:
                    print(f"  {BOCSOR}")
                    feature_importances[BOCSOR], times[BOCSOR] = self._safe(
                        BOCSOR,
                        lambda: self._compute_bocsor(
                            X_train, y_train, model, classes, feature_names),
                        feature_names, ctx)

                # ---------- CoMSI ----------
                if self.run_comsi:
                    print(f"  {COMSI} (records={self.rules})")
                    ok_comsi = True
                    with timed_recording(enabled=self.rules) as rec_stats:
                        t0 = time.time()
                        try:
                            np.random.seed(comsi_seed(run_id, fold_num))
                            comsi = CoMSI(
                                X_train, y_train, model, classes, self.comsi_samples,
                                categorical_features, numerical_features,
                                method="BinarySearch", rules=self.rules,
                                random_seed=42 + run_id,
                            )
                            _, imp, _ = comsi.compute_feature_importance(
                                base_path=self.work_dir)
                        except Exception as exc:
                            ok_comsi = False
                            imp = np.full(len(feature_names), np.nan)
                            print(f"    [FAILED] {COMSI}: {type(exc).__name__}: {exc}")
                            self.failures.append({
                                **ctx, "method": COMSI,
                                "error": f"{type(exc).__name__}: {exc}"[:500],
                                "traceback": traceback.format_exc()[-1500:]})
                        elapsed_total = time.time() - t0

                    overhead = rec_stats["seconds"]
                    times[COMSI] = elapsed_total - overhead
                    times["CoMSI Recording Overhead"] = overhead
                    times["CoMSI Total (with logging)"] = elapsed_total
                    feature_importances[COMSI] = dict(zip(feature_names, imp))
                    if ok_comsi:
                        summ = comsi.search_summary()
                        if summ:
                            row = {**ctx, **summ}
                            row["node_by_size"] = json.dumps(row["node_by_size"])
                            self.comsi_search_rows.append(row)
                            print(f"    search: {summ['node_checks']} nodes, success rate "
                                  f"{summ['node_success_rate_excl_root']:.3f} excluding the root, "
                                  f"{summ['candidate_success_rate']:.3f} over all candidates")
                    print(f"    importance {elapsed_total - overhead:.1f}s "
                          f"+ recording {overhead:.1f}s for {rec_stats['calls']} records")

                    if self.rules and ok_comsi:
                        self._archive_cf_records(dataset_name, model_name,
                                                 run_id, fold_num, tr)

                shutil.rmtree(self.work_dir, ignore_errors=True)

                # ---------- fold assembly ----------
                imp_dict = {f"{tag} {name}": pd.Series(values)
                            for name, values in feature_importances.items()}
                times_df = pd.DataFrame({
                    "Method": [f"{name} {dataset_name}" for name in times],
                    tag: list(times.values()),
                }).set_index("Method")

                all_importance_data.append(pd.DataFrame(imp_dict))
                all_time_data.append(times_df)

                self._save_partial(ckpt, {
                    "importances": imp_dict,
                    "times_df": times_df,
                    "performance": self.performance_rows[-1],
                    "split_info": split_info,
                    "failures": self.failures[fold_failures:],
                    "shap_stability": self.shap_stability_rows[fold_stab:],
                    "comsi_search": [r for r in self.comsi_search_rows
                                        if r.get("run") == ctx["run"]
                                        and r.get("fold") == ctx["fold"]],
                })

                # explicit release: on long runs the memory of the process grows
                # fold after fold with explainers, models and SHAP arrays
                del model, X_train, X_test, y_train, y_test
                del feature_importances, times, sweep
                gc.collect()

            feature_importance_df = pd.concat(
                [feature_importance_df, pd.concat(all_importance_data, axis=1)], axis=0)
            time_df = pd.concat(
                [time_df, pd.concat(all_time_data, axis=1)], axis=0)

        self.save_results(feature_importance_df, time_df, model_name)

    # ------------------------------------------------------------------ #

    def _archive_cf_records(self, dataset_name, model_name, run_id, fold_num, train_index):
        """
        Move ``feature_changes_stream.csv`` to ``cf_records/`` with a name per
        fold, and save the training indices of the fold.

        ``Sample_ID`` and ``Counterfactual_ID`` in the records are positions in
        the training data of that fold, so the indices are needed to rebuild the
        counterfactuals.
        """
        src = os.path.join(self.work_dir, "CoMSI_rules", "feature_changes_stream.csv")
        stem = f"{dataset_name}_{model_name}_run{run_id + 1}_fold{fold_num}"
        dst = os.path.join(self.cf_records_dir, stem + ".csv")

        if os.path.exists(src):
            shutil.move(src, dst)
            np.save(os.path.join(self.cf_records_dir, stem + "_trainidx.npy"),
                    np.asarray(train_index))
            n = sum(1 for _ in open(dst)) - 1
            print(f"    counterfactual records archived: {os.path.basename(dst)} ({n} rows)")
        else:
            warnings.warn(f"No feature_changes_stream.csv found in {src}.")

    def _compute_bocsor(self, X_train, y_train, model, classes, feature_names):
        """
        BoCSoR: for every ordered pair of classes, counterfactuals are found by
        proximity and the importance of a feature is the percentage of
        counterfactuals that change it, averaged over the pairs of classes.

        As in the original implementation, the vector of percentages has length
        F + 1 and is paired with the F feature names by ``zip``.
        """
        collected = []
        N = X_train.shape[1]

        for pair in itertools.permutations(classes, 2):
            expl = CounterfactualExplainerByProximity(
                x=X_train, y=y_train, model=model,
                original_class=pair[0], counterfactual_class=pair[1],
            )
            single_feature_change_df, _, _ = expl.explain_decision_boundary(
                perc_threshold=5, k_neighbors=10, n_steps=5,
                save_on_file=False, base_path="",
            )
            if single_feature_change_df is not None:
                value_counts = (single_feature_change_df.iloc[:, 3]
                                .copy().value_counts(normalize=True).sort_index())
                collected.append([value_counts.get(i, 0) * 100 for i in range(N + 1)])

        if not collected:
            return {feature: 0.0 for feature in feature_names}

        importance = np.mean(np.array(collected), axis=0)
        return dict(zip(feature_names, importance))

    def _metrics(self, model, X, y, suffix):
        """Accuracy, balanced accuracy, macro-F1 and Brier score."""
        y_pred = model.predict(X)
        out = {
            f"accuracy_{suffix}": accuracy_score(y, y_pred),
            f"balanced_accuracy_{suffix}": balanced_accuracy_score(y, y_pred),
            f"macro_f1_{suffix}": f1_score(y, y_pred, average="macro"),
        }
        out[f"brier_{suffix}"] = np.nan
        if hasattr(model, "predict_proba"):
            try:
                out[f"brier_{suffix}"] = _brier_multiclass(
                    y, model.predict_proba(X), list(model.classes_))
            except Exception:
                pass
        return out

    def _record_performance(self, model, X_train, y_train, X_test, y_test,
                            dataset_name, model_name, run_id, fold_num):
        """Performance on training and test data of the fold."""
        row = {
            "dataset": dataset_name,
            "model": model_name,
            "run": run_id + 1,
            "fold": fold_num,
            "n_train": len(y_train),
            "n_test": len(y_test),
        }
        row.update(self._metrics(model, X_train, y_train, "train"))
        row.update(self._metrics(model, X_test, y_test, "test"))
        row["gap_accuracy"] = row["accuracy_train"] - row["accuracy_test"]
        row["gap_balanced_accuracy"] = (row["balanced_accuracy_train"]
                                        - row["balanced_accuracy_test"])

        self.performance_rows.append(row)
        print(f"    train: acc {row['accuracy_train']:.3f} "
              f"bal.acc {row['balanced_accuracy_train']:.3f} "
              f"F1 {row['macro_f1_train']:.3f} Brier {row['brier_train']:.3f}")
        print(f"    test : acc {row['accuracy_test']:.3f} "
              f"bal.acc {row['balanced_accuracy_test']:.3f} "
              f"F1 {row['macro_f1_test']:.3f} Brier {row['brier_test']:.3f}")

    # ------------------------------------------------------------------ #

    def save_results(self, feature_importance_df, time_df, model_name):
        out_dir = os.path.dirname(self.output_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with pd.ExcelWriter(self.output_file, engine="openpyxl") as writer:
            feature_importance_df.to_excel(writer, sheet_name="Feature Importance")
            time_df.to_excel(writer, sheet_name="Computation Times")

            pd.DataFrame(self.performance_rows).to_excel(
                writer, sheet_name="Model Performance", index=False)
            pd.DataFrame(self.split_log).to_excel(
                writer, sheet_name="CV Splits", index=False)
            if self.shap_stability_rows:
                pd.DataFrame(self.shap_stability_rows).to_excel(
                    writer, sheet_name="SHAP Background Stability", index=False)
            if self.comsi_search_rows:
                pd.DataFrame(self.comsi_search_rows).to_excel(
                    writer, sheet_name="CoMSI Search", index=False)
            if self.failures:
                pd.DataFrame(self.failures).to_excel(
                    writer, sheet_name="Failures", index=False)

            config = {
                "model": model_name,
                "model_config": self.model_config,
                "datasets": list(self.datasets),
                "cv": ("StratifiedGroupKFold by SUBJECT"
                       if all(si.get("grouped", True) for si in self.split_log)
                       else "StratifiedKFold (no groups)"),
                "randomise": self.randomise,
                "n_splits": self.n_splits,
                "seeds": list(self.seeds),
                "shap_background_sizes": list(self.shap_background_sizes),
                "shap_n_explain": self.shap_n_explain,
                "shap_explainer": self.shap_explainer,
                "sage_enabled": self.run_sage,
                "comsi_rules": self.rules,
                "comsi_s_samples": self.comsi_samples,
                "cf_records_dir": self.cf_records_dir if self.rules else None,
                "convergence_warnings": len(self.convergence_warnings),
                "method_meta": self.method_meta,
            }
            pd.DataFrame([{"key": k, "value": json.dumps(v, default=str)}
                          for k, v in config.items()]).to_excel(
                writer, sheet_name="Run Config", index=False)

        print(f"\nResults saved to {self.output_file}")
        if self.failures:
            per_method = pd.DataFrame(self.failures)["method"].value_counts()
            print(f"\n{len(self.failures)} computations failed; they are listed in "
                  f"the 'Failures' sheet and replaced by NaN:")
            for m, n in per_method.items():
                print(f"    {m}: {n}")
        if self.convergence_warnings:
            print(f"\n{len(self.convergence_warnings)} convergence warnings "
                  f"during training.")
        if self.performance_rows:
            perf = pd.DataFrame(self.performance_rows)
            print("\nMean performance over the folds:")
            cols = ["accuracy_train", "accuracy_test",
                    "balanced_accuracy_train", "balanced_accuracy_test",
                    "macro_f1_test", "brier_test", "gap_accuracy"]
            print(perf.groupby(["dataset", "model"])[cols]
                  .agg(["mean", "std"]).round(3).to_string())


def make_model_runner(config="tuned"):
    """Minimal runner that only fits models (used by the analysis scripts)."""
    r = FeatureImportanceGrouped.__new__(FeatureImportanceGrouped)
    r.model_config = config
    r.convergence_warnings = []
    return r
