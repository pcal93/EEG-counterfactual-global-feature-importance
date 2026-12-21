"""
Counterfactual-based importance from pairs of instances of different classes.

The pairs are picked by distance, by predicted probability or at random, and
the importance of a feature is computed from the single-feature substitutions
that change the prediction. In the paper this class, with ``picking="random"``
and ``calculation_method="weighted"`` (importance weighted by the change of the
predicted probability), is the method called BoCSoRr*.
"""

import time
import numpy as np
import pandas as pd
from io import StringIO
from scipy.spatial.distance import cdist
from sklearn.neighbors._ball_tree import BallTree
from gower import gower_matrix
import os


def gower_distance(sample1, sample2):
    # Function to calculate the Gower distance between two samples
    # Define the weight for numerical features (adjust as needed)
    numerical_weight = 1.0

    distance = 0.0

    for i in range(len(sample1)):
        if isinstance(sample1[i], (int, float)) and isinstance(sample2[i], (int, float)):
            # Numerical feature: Use absolute difference normalized by range
            range_i = max(sample1[i], sample2[i]) - min(sample1[i], sample2[i])
            distance += np.abs(sample1[i] - sample2[i]) / range_i
        elif sample1[i] != sample2[i]:
            # Categorical feature: Add 1 if different, 0 otherwise
            distance += 1

    # Normalize the distance by the number of features
    distance /= len(sample1)

    return distance


class BoCSoR:
    def __init__(self, x, y, model, classes, s_samples, picking, categorical_features, numerical_features, calculation_method):
        self.x = x  # data
        self.y = y  # labels
        self.model = model  # trained model
        self.classes = classes  # class labels
        self.s_samples = s_samples  # number of instances drawn per class and per other class
        self.categorical_features = categorical_features  # names of the categorical features
        self.numerical_features = numerical_features  # names of the numerical features
        self.picking = picking  # "distance", "predProba" or "random"
        self.calculation_method = calculation_method
        if picking == "distance" and len(categorical_features) > 0:
            # Gower distance matrix, which handles mixed categorical and numerical data
            self.dist_matrix = gower_matrix(x)  # cdist(x, x, metric='cosine')  # gower_distance)  # gower_matrix(x)
        else:
            self.dist_matrix = None

    def ensure_2d_array(self, input_data):
        if isinstance(input_data, pd.Series):
            input_data = input_data.values
        if isinstance(input_data, np.ndarray):
            if input_data.ndim == 1:
                input_data = input_data.reshape(1, -1)
        return input_data

    def counterfactuals_by_class_distance(self, original_class):
        indexes_couples_bd_cf = []
        k_neighbors = self.s_samples

        class_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value == original_class])
        other_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value != original_class])

        if any(class_indexes) and any(other_indexes):
            class_wise_dist = self.dist_matrix[class_indexes[:, np.newaxis], other_indexes].copy()
            min_dist = np.nanmin(class_wise_dist, axis=1)
            idx_border = np.argpartition(min_dist, self.s_samples)[:self.s_samples]
            for b in idx_border:
                tmp_dist = class_wise_dist[b, :]
                idx_counterfactuals = np.argpartition(tmp_dist, k_neighbors)[:k_neighbors]
                for c in idx_counterfactuals:
                    indexes_couples_bd_cf.append([class_indexes[b], other_indexes[c]])

        return indexes_couples_bd_cf
    
    def counterfactuals_by_class_distance_new(self, original_class):

        indexes_couples_bd_cf = []
        k_neighbors = self.s_samples

        class_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value == original_class])
        other_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value != original_class])

        if any(class_indexes) and any(other_indexes):

            if self.dist_matrix is None:
                starting_samples = self.x.iloc[class_indexes, :].copy()
                search_samples = self.x.iloc[other_indexes, :].copy()

                search_tree = BallTree(search_samples.values, metric='euclidean')
                dists, NN_other_indexes_rel = search_tree.query(starting_samples.values, k=k_neighbors, return_distance=True)

                min_dists = dists[:, 0]
                size_border = min(self.s_samples, len(min_dists))
                idx_border_rel = np.argpartition(min_dists, size_border)[:size_border]

                border_class_indexes = class_indexes[idx_border_rel]
                NN_other_indexes_rel_border = NN_other_indexes_rel[idx_border_rel, :]
                other_indexes_couples = other_indexes[NN_other_indexes_rel_border.ravel()]

                border_class_indexes_couples = np.repeat(border_class_indexes, k_neighbors)
                indexes_couples_bd_cf = np.stack([border_class_indexes_couples, other_indexes_couples], axis=1)


            else:
                class_wise_dist = self.dist_matrix[class_indexes[:, np.newaxis], other_indexes].copy()
                min_dist = np.nanmin(class_wise_dist, axis=1)
                idx_border = np.argpartition(min_dist, self.s_samples)[:self.s_samples]
                for b in idx_border:
                    tmp_dist = class_wise_dist[b, :]
                    idx_counterfactuals = np.argpartition(tmp_dist, k_neighbors)[:k_neighbors]
                    for c in idx_counterfactuals:
                        indexes_couples_bd_cf.append([class_indexes[b], other_indexes[c]])

        return indexes_couples_bd_cf

    def counterfactuals_by_class_predProba(self, original_class):
        indexes_couples_bd_cf = []

        class_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value == original_class])
        other_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value != original_class])

        if any(class_indexes) and any(other_indexes):
            class_pred_proba = self.model.predict_proba(self.x.iloc[class_indexes, :])[:, original_class]
            other_pred_proba = self.model.predict_proba(self.x.iloc[other_indexes, :])[:, original_class]

            class_border = np.argpartition(class_pred_proba, self.s_samples)[:self.s_samples]
            other_border = np.argpartition(other_pred_proba, -self.s_samples)[-self.s_samples:]

            for b in class_border:
                for c in other_border:
                    indexes_couples_bd_cf.append([class_indexes[b], other_indexes[c]])

        return indexes_couples_bd_cf

    def counterfactuals_by_class_random(self, original_class):
        indexes_couples_bd_cf = []


        # class_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value == original_class])
        # other_indexes = np.array([index for index, value in enumerate(self.model.predict(self.x)) if value != original_class])

        class_indexes, other_indexes = (lambda predictions: (np.where(predictions == original_class)[0], 
                                                             np.where(predictions != original_class)[0]))(self.model.predict(self.x))

        if any(class_indexes) and any(other_indexes):
            random_class_indexes = np.random.choice(class_indexes, size=self.s_samples, replace=False)
            random_other_indexes = np.random.choice(other_indexes, size=self.s_samples, replace=False)

            for b in random_class_indexes:
                for c in random_other_indexes:
                    indexes_couples_bd_cf.append([b, c])
            

        return indexes_couples_bd_cf

    def report_single_feature_switches(self, sample_id, counterfactual_id, original_class, base_path,
                                       save_on_file=True, counter_num_changes=0):
        sample = self.x.iloc[sample_id, :].copy()
        counterfactual = self.x.iloc[counterfactual_id, :].copy()

        single_feature_change = []
        cf_found = False

        for f in range(0, len(self.x.columns)):

            tmp_sample_values = sample.values.copy()
            tmp_sample_values[f] = counterfactual.values[f]
            if self.model.predict(self.ensure_2d_array(tmp_sample_values)) != self.model.predict(self.ensure_2d_array(sample)):
                counter_num_changes += 1
                cf_found = True
                factual_pred_proba = np.squeeze(self.model.predict_proba(self.ensure_2d_array(sample)))[original_class]
                minimal_counterfact_pred_proba = np.squeeze(self.model.predict_proba(self.ensure_2d_array(tmp_sample_values)))[original_class]
                counterfact_pred_proba = np.squeeze(self.model.predict_proba(self.ensure_2d_array(counterfactual)))[original_class]

                explanation = "Sample #;" + str(sample_id) + ";Feature #;" + str(f) + \
                              "; alone changes the prediction from;" + \
                              str(np.squeeze(self.model.predict(self.ensure_2d_array(sample)))) + ";to;" + \
                              str(np.squeeze(self.model.predict(self.ensure_2d_array(tmp_sample_values)))) + ";with a ground truth class;" + \
                              str(original_class) + ";by changing its value from;" + \
                              str(sample.iloc[f]) + ";to;" + str(tmp_sample_values[f]) \
                              + ";factual_pred_proba;" + str(factual_pred_proba) + ";minimal_counterfact_pred_proba;" \
                              + str(minimal_counterfact_pred_proba) + ";counterfact_pred_proba;" \
                              + str(counterfact_pred_proba) + "\n"

                single_feature_change.append(explanation)

                if save_on_file:
                    # Ensure directory exists
                    results_dir = os.path.join(base_path, "results")
                    if not os.path.exists(results_dir):
                        os.makedirs(results_dir)

                    with open(os.path.join(results_dir, self.picking + "_" + self.calculation_method +
                                                        "_boundary_crossing_events_%s.txt" % (time.strftime("%Y%m%d"))),
                              "a", encoding="utf-8") as file_object:
                        file_object.write(explanation)
                        file_object.close()

        return {'found': cf_found,
                'original_sample': sample.values,
                'counterfactual': counterfactual.values,
                'original_class': original_class,
                'counterfactual_class': self.model.predict(self.ensure_2d_array(tmp_sample_values)),
                'single_feature_switch': single_feature_change,
                'num_changes': counter_num_changes}
    
    def report_single_feature_switches_new(self, sample_id, counterfactual_id, original_class, base_path,
                                    save_on_file=True, counter_num_changes=0):
    
        sample = self.x.iloc[sample_id, :].copy()
        counterfactual = self.x.iloc[counterfactual_id, :].copy()

        sample_arr = self.ensure_2d_array(sample)
        counterfactual_arr = self.ensure_2d_array(counterfactual)
        
        factual_pred = np.squeeze(self.model.predict(sample_arr))
        
        factual_pred_proba = np.squeeze(self.model.predict_proba(sample_arr))[original_class]
        counterfact_pred_proba = np.squeeze(self.model.predict_proba(counterfactual_arr))[original_class]
        
        
        single_feature_change = []
        cf_found = False

        for f in range(0, len(self.x.columns)):

            tmp_sample_values = sample.values.copy()

            tmp_sample_values[f] = counterfactual.values[f]
            tmp_arr = self.ensure_2d_array(tmp_sample_values)

            minimal_counterfact_pred = np.squeeze(self.model.predict(tmp_arr)) 

            if minimal_counterfact_pred != factual_pred:

                counter_num_changes += 1
                cf_found = True
                
                minimal_counterfact_pred_proba = np.squeeze(self.model.predict_proba(tmp_arr))[original_class]
            
                explanation = "Sample #;" + str(sample_id) + ";Feature #;" + str(f) + \
                                "; alone changes the prediction from;" + \
                                str(factual_pred) + ";to;" + \
                                str(minimal_counterfact_pred) + ";with a ground truth class;" + \
                                str(original_class) + ";by changing its value from;" + \
                                str(sample.iloc[f]) + ";to;" + str(tmp_sample_values[f]) \
                                + ";factual_pred_proba;" + str(factual_pred_proba) + ";minimal_counterfact_pred_proba;" \
                                + str(minimal_counterfact_pred_proba) + ";counterfact_pred_proba;" \
                                + str(counterfact_pred_proba) + "\n"

                single_feature_change.append(explanation)

                if save_on_file:

                    results_dir = os.path.join(base_path, "results")
                    if not os.path.exists(results_dir):
                        os.makedirs(results_dir)

                    with open(os.path.join(results_dir, self.picking + "_" + self.calculation_method +
                                                        "_boundary_crossing_events_%s.txt" % (time.strftime("%Y%m%d"))),
                                "a", encoding="utf-8") as file_object:
                        file_object.write(explanation)
                        file_object.close()

        return {'found': cf_found,
                'original_sample': sample.values,
                'counterfactual': counterfactual.values,
                'original_class': original_class,
                'counterfactual_class': minimal_counterfact_pred if 'minimal_counterfact_pred' in locals() else None,
                'single_feature_switch': single_feature_change,
                'num_changes': counter_num_changes}

    def compute_feature_importance(self, base_path, save_to_file=False):
        single_features_changes = []

        num_changes = 0

        for C in self.classes:
            if self.picking == "distance":
                indexes_couples_bd_cf = self.counterfactuals_by_class_distance_new(C)
            elif self.picking == "predProba":
                indexes_couples_bd_cf = self.counterfactuals_by_class_predProba(C)
            else:
                indexes_couples_bd_cf = self.counterfactuals_by_class_random(C)

            for i in indexes_couples_bd_cf:
                res = self.report_single_feature_switches_new(i[0], i[1], C, base_path, save_on_file=True,
                                                          counter_num_changes=num_changes)
                num_changes = res['num_changes']
                if res['found']:
                    single_features_changes.append(res['single_feature_switch'])
                # else:
                    # print("Class:", C, ".No counterfactual found for sample #", i[0],
                    #      "with counterfactual sample #", i[1])

        single_features_changes_pd = StringIO('\n'.join(sum(single_features_changes, [])))
        column_names = ["SAMPLE", "NUMSAMPLE", "FEATURE", "NUMFEATURE", "CHANGEFROM", "C1", "TO", "C2", "BEING", "CT",
                        "SWITCHINGFROM", "ACTUALVALUE", "INTO", "CFVALUE", "FACTUAL_PRED_PROBA",
                        "FACTUAL_PRED_PROBA_VALUE", "MINIMAL_COUNTERFACT_PRED_PROBA",
                        "MINIMAL_COUNTERFACT_PRED_PROBA_VALUE", "COUNTERFACT_PRED_PROBA", "COUNTERFACT_PRED_PROBA_VALUE"]
        single_feature_changes_dataframe = pd.read_csv(single_features_changes_pd, header=None,
                                                           sep=";", names=column_names)

        if save_to_file:
            single_feature_changes_dataframe.to_csv(base_path + "results/" + self.picking + "_" +
                                                    self.calculation_method + "_single_features_switch.csv")

        feature_importance = []
        for f in range(0, len(self.x.columns)):

            if self.calculation_method == "original":
                if len(single_feature_changes_dataframe) == 0:
                    tmp_imp = 0
                else:
                    tmp_imp = (single_feature_changes_dataframe.iloc[:, 3].values == f).sum() / len(single_feature_changes_dataframe)

            #
            elif self.calculation_method == "weighted":

                filtered_single_feature_changes_dataframe = single_feature_changes_dataframe[single_feature_changes_dataframe.iloc[:, 3] == f]
                filtered_single_feature_changes_dataframe = filtered_single_feature_changes_dataframe[["FACTUAL_PRED_PROBA_VALUE", "MINIMAL_COUNTERFACT_PRED_PROBA_VALUE", "COUNTERFACT_PRED_PROBA_VALUE"]]
                difference_a_a_first = filtered_single_feature_changes_dataframe["FACTUAL_PRED_PROBA_VALUE"].astype(float) - filtered_single_feature_changes_dataframe["MINIMAL_COUNTERFACT_PRED_PROBA_VALUE"].astype(float)
                difference_a_b = filtered_single_feature_changes_dataframe["FACTUAL_PRED_PROBA_VALUE"] - filtered_single_feature_changes_dataframe["COUNTERFACT_PRED_PROBA_VALUE"]
                prop_vector = difference_a_a_first / (1 - difference_a_b)
                summation = np.sum(prop_vector.to_numpy())

                if len(single_feature_changes_dataframe) == 0:
                    tmp_imp = 0
                else:
                    tmp_imp = summation / len(single_feature_changes_dataframe)

            feature_importance.append(tmp_imp)

        return single_feature_changes_dataframe, feature_importance, num_changes
    

    def summarize_class_transitions(self, base_path, th_f=0.1, save_to_file=True):
        summation_rules = []
        [sfc_dataframe, importance_values, num_changes, num_max_changes] = self.compute_feature_importance(base_path=base_path,
                                                                             save_to_file=save_to_file)
        for c1 in self.classes:
            for c2 in self.classes:
                if c1 != c2:
                    current_data = sfc_dataframe[(sfc_dataframe['C1'] == c1) & (sfc_dataframe['C2'] == c2)].copy()
                    transitions_occurrence = len(current_data) / len(sfc_dataframe)

                    for f in range(0, len(self.x.columns)):
                        if (current_data.iloc[:, 3].values == f).sum() > (th_f * len(current_data)):

                            single_feature_data = current_data[(current_data['NUMFEATURE'] == f)].copy()
                            f_occurrence = len(single_feature_data) / len(current_data)

                            if f > len(self.categorical_features):
                                XPLAIN = np.mean(np.subtract(single_feature_data['CFVALUE'].values.astype(float),
                                                             single_feature_data['ACTUALVALUE'].values.astype(float)))
                            else:
                                XPLAIN = single_feature_data['CFVALUE'].mode().values[0]

                            rule = "Class #;" + str(c1) + " ; transitioned to class #;" + str(c2) + ";" + \
                                   str(transitions_occurrence) + ";% of the trials and ; " + \
                                   str(f_occurrence) + ";% of these class transition occurred via feature #; " + \
                                   str(self.x.columns[f]) + " ; with an average change of/to; " + str(XPLAIN) + ";\n"

                            summation_rules.append(rule)

                            if save_to_file:
                                with open(base_path + "results/" + self.picking + "_" + self.calculation_method +
                                          "_summary_rules_%s.txt" % (time.strftime("%Y%m%d")), "a",
                                          encoding="utf-8") as file_object:
                                    file_object.write(rule)
                                    file_object.close()

        split_strings = [string.split(";") for string in summation_rules]
        summation_rules_frame = pd.DataFrame(split_strings)
        return summation_rules_frame


