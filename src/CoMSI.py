"""
CoMSI: global feature importance from counterfactual feature substitutions.

For every class, K training instances of that class are paired with K donors
of the other classes. For every pair, the values of the donor are substituted
into the instance on feature subsets found by a recursive binary search, which
splits a subset that changes the prediction into two halves and stops on the
halves that do not. The minimal subsets whose substitution changes the
prediction receive the importance of that change, split among their features
in proportion to their individual contribution, and the per-pair importances
are accumulated and normalised into a global ranking.

With ``rules=True`` every substitution that changes the prediction is written
to ``CoMSI_rules/feature_changes_stream.csv``.
"""

import os
import time
import gc
import numpy as np
import pandas as pd

from itertools import product
import warnings
warnings.filterwarnings('ignore')
np.seterr(all='ignore')

class CoMSI:
    def __init__(
        self,
        x,
        y,
        model,
        classes,
        s_samples,
        categorical_features,
        numerical_features,
        method='BinarySearch',
        rules=True,
        random_seed=None,
        track_pairs=False,
        feature_changes_flush_interval=1,
        record_probabilities=True,
    ):
        """
        Initialize the CoMSI class.

        Parameters:
        - x: pandas DataFrame of unlabeled data.
        - y: labels corresponding to the features.
        - model: trained machine learning model.
        - classes: list or array of class labels.
        - s_samples: number of samples per class/non-class.
        - categorical_features: list of categorical feature names.
        - numerical_features: list of numerical feature names.
        - method: 'BinarySearch' or 'FullPruning' to select the method.
        - rules: boolean flag to control tracking of feature changes.
        - random_seed: seed for reproducibility.
        - track_pairs: whether to retain sample-counterfactual pair mappings in memory.
        - feature_changes_flush_interval: number of recorded changes to buffer before streaming to disk (default 1).
        - record_probabilities: whether to include probability vectors in feature change logs.
        """
        self.x = x
        self.y = y
        self.model = model
        self.classes = classes
        self.s_samples = s_samples
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.method = method  # 'BinarySearch'
        self.rules = rules
        self.random_seed = random_seed
        self.rules_dir = "CoMSI_rules"
        self.track_pairs = track_pairs
        self.feature_changes_flush_interval = max(1, feature_changes_flush_interval)
        self.record_probabilities = record_probabilities


    def compute_feature_importance(self, base_path, save_to_file=True):
        """
        Compute feature importance using the selected method ('BinarySearch').

        Parameters:
        - base_path: path to save results.
        - save_to_file: whether to save results to files.

        Returns:
        - importance_df: DataFrame recording feature importances.
        - feature_importance_normalized: numpy array of normalized feature importances.
        - num_changes: total number of prediction changes detected.
        """

        start_time = time.time()
        print("\n[INFO] Starting feature importance computation")
        print(f"[CONFIG] Method: {self.method}")

        num_features = len(self.x.columns)
        feature_importance = np.zeros(num_features)
        num_changes = 0
        feature_changes_list = []
        feature_changes_written = False
        feature_changes_path = None
        feature_changes_filename = "feature_changes_stream.csv"

        if save_to_file:
            os.makedirs(base_path, exist_ok=True)
            if self.rules:
                rules_dir = os.path.join(base_path, self.rules_dir)
                os.makedirs(rules_dir, exist_ok=True)
                feature_changes_path = os.path.join(rules_dir, feature_changes_filename)
                if os.path.exists(feature_changes_path):
                    os.remove(feature_changes_path)

        self.sample_counterfactual_pairs = {}
        self._reset_search_stats()
        self._feature_changes_list = feature_changes_list
        self._feature_changes_path = feature_changes_path
        self._feature_changes_written = feature_changes_written
        self._feature_changes_save_to_file = save_to_file
        self._feature_changes_rules_enabled = self.rules
        self._feature_changes_flush_interval = self.feature_changes_flush_interval

        predicted_classes = self.model.predict(self.x)
        total_pairs_to_process = 0
        for C in self.classes:
            class_mask = predicted_classes == C
            class_count = np.count_nonzero(class_mask)
            other_count = predicted_classes.size - class_count
            total_pairs_to_process += min(self.s_samples, class_count) * min(self.s_samples, other_count)

        processed_pairs = 0
        print(f"\n[INFO] Total pairs to process: {total_pairs_to_process}")

        for C in self.classes:
            class_start_time = time.time()
            print(f"\n[CLASS] Processing class {C}")

            class_indices = np.where(predicted_classes == C)[0]
            other_indices = np.where(predicted_classes != C)[0]

            if class_indices.size == 0 or other_indices.size == 0:
                print(f"[WARNING] Skipping class {C}: insufficient samples for pairing")
                self._flush_feature_changes()
                continue

            sampled_class_size = min(self.s_samples, class_indices.size)
            sampled_other_size = min(self.s_samples, other_indices.size)

            if self.random_seed:
                rng = np.random.RandomState(self.random_seed)
                random_class_indexes = rng.choice(class_indices, size=sampled_class_size, replace=False)
                random_other_indexes = rng.choice(other_indices, size=sampled_other_size, replace=False)
            else:
                random_class_indexes = np.random.choice(class_indices, size=sampled_class_size, replace=False)
                random_other_indexes = np.random.choice(other_indices, size=sampled_other_size, replace=False)

            class_pairs_total = len(random_class_indexes) * len(random_other_indexes)
            if class_pairs_total == 0:
                print(f"[WARNING] Skipping class {C}: zero candidate pairs")
                self._flush_feature_changes()
                continue

            class_changes = 0

            for pair_idx, (sample_id, counterfactual_id) in enumerate(product(random_class_indexes, random_other_indexes), 1):
                processed_pairs += 1

                progress = (processed_pairs / total_pairs_to_process) * 100 if total_pairs_to_process else 100.0
                bar_length = 30
                filled_length = int(bar_length * processed_pairs // total_pairs_to_process) if total_pairs_to_process else bar_length
                bar = '=' * filled_length + '-' * (bar_length - filled_length)
                print(
                    f"\r[PROGRESS] [{bar}] {progress:.1f}% | Pair {pair_idx}/{class_pairs_total}",
                    end='',
                    flush=True,
                )

                sample_class = self.model.predict(self.x.iloc[sample_id, :].values.reshape(1, -1))[0]
                counterfactual_class = self.model.predict(self.x.iloc[counterfactual_id, :].values.reshape(1, -1))[0]
                class_transition = f"{sample_class}->{counterfactual_class}"

                if self.track_pairs:
                    self.sample_counterfactual_pairs.setdefault(class_transition, []).append((sample_id, counterfactual_id))

                sample = self.x.iloc[sample_id, :].copy()
                counterfactual = self.x.iloc[counterfactual_id, :].copy()
                ground_truth_class = self.y[sample_id]

                features = list(range(num_features))
                self.search_stats["pairs"] += 1
                self._root_next = True
                try:
                    method_start = time.time()
                    if self.method == 'BinarySearch':
                        changed = self.recursive_binary_search(
                            sample,
                            counterfactual,
                            features,
                            feature_importance,
                            feature_changes_list,
                            sample_id,
                            counterfactual_id,
                            ground_truth_class,
                        )
                    else:
                        raise ValueError("Invalid method. Only 'BinarySearch' is supported in the optimized code.")

                    method_time = time.time() - method_start

                    if changed:
                        self.search_stats["pairs_with_cf"] += 1
                        num_changes += 1
                        class_changes += 1
                        print(
                            f"\n[FOUND] Change in pair {sample_id}->{counterfactual_id} ({method_time:.2f}s)"
                        )

                except Exception as e:
                    print(f"\n[ERROR] Failed on pair {sample_id}-{counterfactual_id}: {str(e)}")
                    continue

                if pair_idx % 5 == 0:
                    gc.collect()

            class_time = time.time() - class_start_time
            success_rate = (class_changes / class_pairs_total) * 100 if class_pairs_total else 0.0
            print(
                f"\n[SUMMARY] Class {C} completed: {class_changes}/{class_pairs_total} changes ({success_rate:.1f}%) in {class_time:.1f}s"
            )

            gc.collect()
            self._flush_feature_changes()

        total_importance = np.sum(feature_importance)
        if total_importance > 0:
            feature_importance_normalized = feature_importance / total_importance
        else:
            feature_importance_normalized = feature_importance

        importance_df = pd.DataFrame(
            {
                'Feature': self.x.columns,
                'Importance': feature_importance,
                'Normalized_Importance': feature_importance_normalized,
            }
        ).sort_values('Importance', ascending=False)

        total_time = time.time() - start_time
        print(f"\n[COMPLETE] Processing finished in {total_time:.2f}s")
        print(f"[RESULTS] Total changes found: {num_changes}")

        if save_to_file:
            importance_df.to_csv(os.path.join(base_path, 'feature_importance.csv'), index=False)
            if self.rules:
                self._flush_feature_changes(force=True)

        if hasattr(self, '_feature_changes_list'):
            del self._feature_changes_list
        if hasattr(self, '_feature_changes_path'):
            del self._feature_changes_path
        if hasattr(self, '_feature_changes_written'):
            del self._feature_changes_written
        if hasattr(self, '_feature_changes_save_to_file'):
            del self._feature_changes_save_to_file
        if hasattr(self, '_feature_changes_rules_enabled'):
            del self._feature_changes_rules_enabled
        if hasattr(self, '_feature_changes_flush_interval'):
            del self._feature_changes_flush_interval

        return importance_df, feature_importance_normalized, num_changes

    # ------------------------------------------------------------------ #
    # Search counters. The counterfactual records contain only the
    # substitutions that change the prediction; these counters also record
    # the failed attempts, so that the success rate of the search (subsets
    # that change the prediction / subsets evaluated) comes directly from the
    # experiment. Their cost is negligible.
    # ------------------------------------------------------------------ #
    def _reset_search_stats(self):
        self._ctx = "node"
        self._root_next = False
        self.search_stats = {
            "pairs": 0, "pairs_with_cf": 0,
            "root_checks": 0, "root_success": 0,
            "node_checks": 0, "node_success": 0,     # root included
            "prune_checks": 0, "prune_success": 0,
            "single_checks": 0, "single_success": 0,  # nodes with |S| = 1
            "minimal_cfs": 0,
            "node_by_size": {},                       # |S| -> [checks, successes]
        }

    def _count_check(self, size, success):
        st = getattr(self, "search_stats", None)
        if st is None:
            self._reset_search_stats()
            st = self.search_stats
        if getattr(self, "_ctx", "node") == "prune":
            st["prune_checks"] += 1
            st["prune_success"] += success
            return
        st["node_checks"] += 1
        st["node_success"] += success
        if self._root_next:
            st["root_checks"] += 1
            st["root_success"] += success
            self._root_next = False
        if size == 1:
            st["single_checks"] += 1
            st["single_success"] += success
        c = st["node_by_size"].setdefault(int(size), [0, 0])
        c[0] += 1
        c[1] += success

    def search_summary(self):
        """Counts and success rates of the search, for the last call to
        compute_feature_importance."""
        st = getattr(self, "search_stats", None) or {}
        if not st:
            return {}
        rate = lambda a, b: (a / b) if b else float("nan")
        nr_checks = st["node_checks"] - st["root_checks"]
        nr_success = st["node_success"] - st["root_success"]
        return {
            "pairs": st["pairs"],
            "pairs_with_cf": st["pairs_with_cf"],
            "pair_success_rate": rate(st["pairs_with_cf"], st["pairs"]),
            "node_checks": st["node_checks"],
            "node_success": st["node_success"],
            "node_success_rate": rate(st["node_success"], st["node_checks"]),
            "node_success_rate_excl_root": rate(nr_success, nr_checks),
            "prune_checks": st["prune_checks"],
            "prune_success": st["prune_success"],
            "prune_success_rate": rate(st["prune_success"], st["prune_checks"]),
            "candidate_checks": st["node_checks"] + st["prune_checks"],
            "candidate_success_rate": rate(st["node_success"] + st["prune_success"],
                                           st["node_checks"] + st["prune_checks"]),
            "single_feature_checks": st["single_checks"],
            "single_feature_success_rate": rate(st["single_success"], st["single_checks"]),
            "nodes_per_pair": rate(st["node_checks"], st["pairs"]),
            "minimal_cfs": st["minimal_cfs"],
            "minimal_cfs_per_pair": rate(st["minimal_cfs"], st["pairs"]),
            "node_by_size": {k: list(v) for k, v in sorted(st["node_by_size"].items())},
        }

    def is_prediction_changed(self, sample, counterfactual, feature_subset):
        """
        Check if changing a subset of features in the sample changes the prediction.

        Parameters:
        - sample: original sample as a pandas Series.
        - counterfactual: counterfactual sample as a pandas Series.
        - feature_subset: list of feature indices to change.

        Returns:
        - Boolean indicating whether the prediction changes.
        """
        modified_sample = sample.copy()
        modified_sample.iloc[feature_subset] = counterfactual.iloc[feature_subset]

        result = self.model.predict(modified_sample.values.reshape(1, -1))[0] != self.model.predict(
            sample.values.reshape(1, -1))[0]
        self._count_check(len(feature_subset), bool(result))
        return result

    def prune_minimal_subset(self, sample, counterfactual, minimal_subset):
        """
        Further prune the minimal subset by removing unnecessary features.

        Parameters:
        - sample: original sample as a pandas Series.
        - counterfactual: counterfactual sample as a pandas Series.
        - minimal_subset: list of feature indices in the minimal subset.

        Returns:
        - pruned_subset: list of feature indices after pruning.
        - modified_sample: modified sample after pruning.
        """
        pruned_subset = minimal_subset.copy()
        modified_sample = sample.copy()
        modified_sample.iloc[pruned_subset] = counterfactual.iloc[pruned_subset]

        self._ctx = "prune"
        try:
            pruned_subset, modified_sample = self._prune_loop(
                sample, counterfactual, pruned_subset, modified_sample)
        finally:
            self._ctx = "node"
        return pruned_subset, modified_sample

    def _prune_loop(self, sample, counterfactual, pruned_subset, modified_sample):
        changed = True
        while changed:
            changed = False
            features_to_try = pruned_subset.copy()
            np.random.shuffle(features_to_try)
            for feature in features_to_try:
                temp_subset = [f for f in pruned_subset if f != feature]
                if self.is_prediction_changed(sample, counterfactual, temp_subset):
                    # Removing the feature keeps the prediction changed
                    pruned_subset = temp_subset
                    modified_sample = sample.copy()
                    modified_sample.iloc[pruned_subset] = counterfactual.iloc[pruned_subset]
                    changed = True
                    break  # Restart the loop

        return pruned_subset, modified_sample

    def measure_feature_impacts(self, sample, pruned_subset, modified_sample):
        """
        Measure the impact of each feature in the pruned subset.

        Parameters:
        - sample: original sample as a pandas Series.
        - pruned_subset: list of feature indices in the pruned subset.
        - modified_sample: modified sample after applying pruned subset.

        Returns:
        - normalized_impacts: list of tuples (feature_index, normalized_impact).
        """
        impacts = []
        cf_class = self.model.predict(modified_sample.values.reshape(1, -1))[0]
        cf_class_index = list(self.model.classes_).index(cf_class)
        full_probs = self.model.predict_proba(modified_sample.values.reshape(1, -1))[0]
        full_prob_cf_class = full_probs[cf_class_index]

        for feature in pruned_subset:
            temp_sample = modified_sample.copy()
            # Revert the feature back to the original value
            temp_sample.iloc[feature] = sample.iloc[feature]
            temp_probs = self.model.predict_proba(temp_sample.values.reshape(1, -1))[0]
            temp_prob_cf_class = temp_probs[cf_class_index]
            # Impact is the decrease in probability of the counterfactual class
            impact = full_prob_cf_class - temp_prob_cf_class
            impacts.append((feature, max(impact, 0)))  # Ensure non-negative impact

        # Normalize impacts to sum to 1
        total_impact = sum(impact for _, impact in impacts)
        if total_impact > 0:
            normalized_impacts = [(feature, impact / total_impact) for feature, impact in impacts]
        else:
            # If total impact is zero, distribute importance equally
            normalized_impacts = [(feature, 1 / len(impacts)) for feature, _ in impacts]

        return normalized_impacts

    def recursive_binary_search(self, sample, counterfactual, features, feature_importance, feature_changes_list, sample_id, counterfactual_id, ground_truth_class):
        """
        Recursive function to search for minimal subsets of features that change the prediction.

        Parameters:
        - sample: original sample as a pandas Series.
        - counterfactual: counterfactual sample as a pandas Series.
        - features: list of feature indices to consider.
        - feature_importance: numpy array to accumulate feature importance.
        - feature_changes_list: list to record feature changes for tracking.
        - sample_id: index of the original sample.
        - counterfactual_id: index of the counterfactual sample.
        - ground_truth_class: the actual class label of the original sample.

        Returns:
        - Boolean indicating whether the current subset or any of its subsets cause a prediction change.
        """
        if self.is_prediction_changed(sample, counterfactual, features):
            if len(features) > 1:
                # Shuffle features to randomize splitting
                np.random.shuffle(features)
                # Split features into two subsets
                mid_point = len(features) // 2
                subset1 = features[:mid_point]
                subset2 = features[mid_point:]

                # Recurse on both subsets
                subset1_changes = self.recursive_binary_search(sample, counterfactual, subset1, feature_importance, feature_changes_list, sample_id, counterfactual_id, ground_truth_class)
                subset2_changes = self.recursive_binary_search(sample, counterfactual, subset2, feature_importance, feature_changes_list, sample_id, counterfactual_id, ground_truth_class)

                # If neither subset causes a prediction change, current subset is minimal
                if not subset1_changes and not subset2_changes:
                    # Prune the minimal subset
                    pruned_subset, modified_sample = self.prune_minimal_subset(sample, counterfactual, features)
                    # Measure impacts
                    self.search_stats["minimal_cfs"] += 1
                    normalized_impacts = self.measure_feature_impacts(sample, pruned_subset, modified_sample)
                    # Assign importance proportionally to impacts
                    for feature, normalized_impact in normalized_impacts:
                        feature_importance[feature] += normalized_impact

                    if self.rules:
                        # Record the feature change event
                        self.record_feature_change(sample_id, counterfactual_id, sample, counterfactual, pruned_subset, modified_sample, ground_truth_class, feature_changes_list)
                return True
            else:
                # Single feature causes prediction change
                pruned_subset = features
                modified_sample = sample.copy()
                modified_sample.iloc[features] = counterfactual.iloc[features]
                self.search_stats["minimal_cfs"] += 1
                normalized_impacts = self.measure_feature_impacts(sample, pruned_subset, modified_sample)
                # Assign importance proportionally to impacts (only one feature)
                for feature, normalized_impact in normalized_impacts:
                    feature_importance[feature] += normalized_impact

                if self.rules:
                    # Record the feature change event
                    self.record_feature_change(sample_id, counterfactual_id, sample, counterfactual, pruned_subset, modified_sample, ground_truth_class, feature_changes_list)
                return True
        else:
            return False

    def record_feature_change(self, sample_id, counterfactual_id, sample, counterfactual, pruned_subset, modified_sample, ground_truth_class, feature_changes_list):
        """
        Record the feature change event where a subset of features causes a prediction change.

        Parameters:
        - sample_id: index of the original sample.
        - counterfactual_id: index of the counterfactual sample.
        - sample: original sample as a pandas Series.
        - counterfactual: counterfactual sample as a pandas Series.
        - pruned_subset: list of feature indices that cause the prediction change.
        - modified_sample: modified sample after applying pruned subset changes.
        - ground_truth_class: the actual class label of the original sample.
        - feature_changes_list: list to record feature changes for tracking.
        """
        original_prediction = self.model.predict(sample.values.reshape(1, -1))[0]
        modified_prediction = self.model.predict(modified_sample.values.reshape(1, -1))[0]

        if self.record_probabilities:
            factual_pred_proba = self.model.predict_proba(sample.values.reshape(1, -1))[0]
            modified_pred_proba = self.model.predict_proba(modified_sample.values.reshape(1, -1))[0]
            counterfact_pred_proba = self.model.predict_proba(counterfactual.values.reshape(1, -1))[0]

            factual_pred_proba_str = ', '.join(map(str, factual_pred_proba))
            modified_pred_proba_str = ', '.join(map(str, modified_pred_proba))
            counterfact_pred_proba_str = ', '.join(map(str, counterfact_pred_proba))
        else:
            factual_pred_proba_str = None
            modified_pred_proba_str = None
            counterfact_pred_proba_str = None

        # Get feature names corresponding to the indices in pruned_subset 
        feature_names = [self.x.columns[idx] for idx in pruned_subset]
        feature_names_str = ', '.join(map(str, feature_names))

        # Prepare the record
        record = {
            'Sample_ID': sample_id,
            'Counterfactual_ID': counterfactual_id,
            'Feature_Indices': ', '.join(map(str, pruned_subset)),
            'Feature_Names': feature_names_str,
            'Original_Values': ', '.join(map(str, sample.iloc[pruned_subset].values)),
            'Modified_Values': ', '.join(map(str, counterfactual.iloc[pruned_subset].values)),
            'Ground_Truth_Class': ground_truth_class,
            'Original_Prediction': original_prediction,
            'Modified_Prediction': modified_prediction,
            'Counterfactual_Prediction': self.model.predict(counterfactual.values.reshape(1, -1))[0],
            'Factual_Pred_Proba': factual_pred_proba_str,
            'Modified_Pred_Proba': modified_pred_proba_str,
            'Counterfact_Pred_Proba': counterfact_pred_proba_str
        }

        # Check if the record already exists to avoid duplicates
        if record not in feature_changes_list:
            feature_changes_list.append(record)
            if (
                hasattr(self, '_feature_changes_flush_interval')
                and hasattr(self, '_flush_feature_changes_callback')
                and len(feature_changes_list) >= self._feature_changes_flush_interval
            ):
                self._flush_feature_changes()

    def _flush_feature_changes(self, force: bool = False) -> None:
        if not (
            getattr(self, '_feature_changes_save_to_file', False)
            and getattr(self, '_feature_changes_rules_enabled', False)
            and getattr(self, '_feature_changes_path', None)
        ):
            return
        feature_changes_list = self._feature_changes_list
        feature_changes_path = self._feature_changes_path
        feature_changes_written = self._feature_changes_written
        if feature_changes_list:
            changes_df = pd.DataFrame(feature_changes_list)
            write_header = not feature_changes_written
            changes_df.to_csv(feature_changes_path, mode='a', header=write_header, index=False)
            self._feature_changes_written = True
            feature_changes_list.clear()
        elif force and not feature_changes_written:
            pd.DataFrame(columns=[
                'Sample_ID', 'Counterfactual_ID', 'Feature_Indices', 'Feature_Names',
                'Original_Values', 'Modified_Values', 'Ground_Truth_Class',
                'Original_Prediction', 'Modified_Prediction', 'Counterfactual_Prediction',
                'Factual_Pred_Proba', 'Modified_Pred_Proba', 'Counterfact_Pred_Proba'
            ]).to_csv(feature_changes_path, index=False)
            self._feature_changes_written = True
        if feature_changes_list or force:
            gc.collect()
