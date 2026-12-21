"""
Counterfactuals by proximity. For a pair of classes, every instance of the
first class is paired with its nearest instances of the second class (ball
tree) and the counterfactuals are searched along the segment that joins them.
In the paper this is the method called BoCSoR; its importance is computed in
``src/runner.py`` (``FeatureImportanceGrouped._compute_bocsor``).
"""

import copy
import time
import numpy as np
import pandas
import shap
from io import StringIO
from scipy.spatial.distance import cdist
from sklearn.inspection import permutation_importance
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors._ball_tree import BallTree


class CounterfactualExplainerByProximity:

    def __init__(self, x, y, model, original_class, counterfactual_class, dist_metric='euclidean'):
        self.x = x
        self.y = y
        self.model = model
        self.original_class = original_class
        self.counterfactual_class = counterfactual_class
        self.dist_metric = dist_metric

    def protected_read_csv(self, file_path):
        try:
            df = pandas.read_csv(file_path, sep=";")
            return df
        except pandas.errors.EmptyDataError:
            return None

    def find_counterfactuals(self, sample, k_neighbors):
        conterfactual_set = self.x.loc[self.y == self.counterfactual_class].copy()
        search_tree = BallTree(conterfactual_set, metric=self.dist_metric)
        dist, NN_index = search_tree.query(sample.to_numpy().reshape(1, -1), k=k_neighbors, return_distance=True)
        counterfactuals = conterfactual_set.iloc[NN_index.ravel(), :].copy()
        return counterfactuals

    def explain_sample(self, sample_id, samples_to_explain, save_on_file, base_path, k_neighbors=5, n_steps=5):
        sample = samples_to_explain.copy()
        synthetic_counterfactual_values = []
        features_changes = []
        changes_info = []
        single_feature_change = []
        cf_found = False

        counterfactuals = self.find_counterfactuals(sample, k_neighbors)
        for c in range(0, k_neighbors):
            current_cf = counterfactuals.iloc[[c], :].copy()
            points = np.linspace(start=sample.values, stop=current_cf.values, num=n_steps + 1, endpoint=True)

            for i, values in enumerate(points):
                if self.model.predict(np.array(values)) == self.counterfactual_class:
                    cf_found = True
                    explanation = "Prediction of sample #;" + str(sample_id) + "; change from ;" + \
                                  str(self.model.predict(np.array(sample))) + "; to ;" + \
                                  str(self.model.predict(np.array(values))) + "; with its NN # ; " + str(c) + \
                                  "; by changing at step ;" + str(i) + "\n"
                    # print(explanation)

                    if save_on_file:
                        with open(base_path + "explanation_by_proximity_%s.txt" % (time.strftime("%Y%m%d")), "a",
                                  encoding="utf-8") as file_object:
                            file_object.write(explanation)
                            file_object.close()

                    synthetic_counterfactual_values.append(np.array(values))
                    features_changes.append(np.array(values) - sample.values)
                    changes_info.append(explanation)
                    break

        if not cf_found:
            print("Prediction of;" + str(sample_id) + "; CANNOT change from ;" + str(self.original_class) + \
                  "; to ;" + str(self.counterfactual_class) + ";\n")
            return {'found': cf_found,
                    'original_values': None,
                    'switch_class_diff': None,
                    'switch_class_values': None,
                    'changes_info': None,
                    'single_feature_switch': None}


        all_switch_values = pandas.DataFrame(np.squeeze(synthetic_counterfactual_values, axis=1), columns=sample.columns.values)
        dist = cdist(sample.values, np.squeeze(synthetic_counterfactual_values, axis=1), 'euclidean')
        all_switch_values['Distance_from_S'] = np.squeeze(dist)
        all_switch_values = all_switch_values.sort_values(by='Distance_from_S', ascending=True).copy()
        all_switch_values = all_switch_values.drop(columns=['Distance_from_S']).copy()
        closest_switch_values = all_switch_values.iloc[:1].values

        for k in range(0, len(all_switch_values.columns)):
            tmp_sample_values = copy.copy(closest_switch_values)
            tmp_sample_values[0, k] = sample.values[0, k]
            if self.model.predict(tmp_sample_values) == self.original_class:
                explanation = "Sample #;" + str(sample_id) + ";Feature #;" + str(k) + \
                              ";by itself changes the prediction from;" + \
                              str(self.model.predict(closest_switch_values)) + ";to;" + \
                              str(self.model.predict(tmp_sample_values)) + ";by changing from;" + \
                              str(closest_switch_values[0, k]) + ";to;" + str(tmp_sample_values[0, k]) + "\n"
                # print(explanation)
                single_feature_change.append(explanation)
                if save_on_file:
                    with open(base_path + "explanations_by_proximity_%s.txt" % (time.strftime("%Y%m%d")), "a",
                              encoding="utf-8") as file_object:
                        file_object.write(explanation)
                        file_object.close()

        return {'found': cf_found,
                'original_values': sample.values,
                'switch_class_diff': features_changes,
                'switch_class_values': synthetic_counterfactual_values,
                'changes_info': changes_info,
                'single_feature_switch': single_feature_change}

    def explain_decision_boundary(self, perc_threshold, k_neighbors, n_steps, base_path, save_on_file=True):
        single_features_changes = []
        switch_diff = []
        changes_info = []

        set_1 = self.x.loc[self.y == self.original_class].copy()
        set_2 = self.x.loc[self.y == self.counterfactual_class].copy()
        all_dist = cdist(set_1, set_2, self.dist_metric)
        all_min_dist = all_dist.min(axis=1)
        dist_threshold = np.percentile(all_min_dist, perc_threshold)
        samples_to_explain = set_1.loc[all_min_dist <= dist_threshold, :].copy()

        for s in range(0, len(samples_to_explain.index)):
            sample = samples_to_explain.iloc[[s], :].copy()
            if self.model.predict(sample.values) == self.original_class:
                res = self.explain_sample(sample_id=s, samples_to_explain=sample, k_neighbors=k_neighbors,
                                          n_steps=n_steps, save_on_file=False, base_path=base_path)
                if res['found']:
                    single_features_changes.append(res['single_feature_switch'])
                    changes_info.append(res['changes_info'])
                    switch_diff.append(res['switch_class_diff'])
            else:
                print("No counterfactual found for sample #", s)

        single_features_changes_pd = StringIO('\n'.join(sum(single_features_changes, [])))
        changes_info_pd = StringIO('\n'.join(sum(changes_info, [])))


        single_feature_change_dataframe = self.protected_read_csv(single_features_changes_pd)
        changes_info_dataframe = self.protected_read_csv(changes_info_pd)
        switch_diff_dataframe = pandas.DataFrame()

        if save_on_file:
            single_feature_change_dataframe.to_csv(base_path + "_single_features_switch.csv")
            switch_diff_dataframe.to_csv(base_path + "_boundary_value_change.csv")

        return single_feature_change_dataframe, changes_info_dataframe, switch_diff_dataframe