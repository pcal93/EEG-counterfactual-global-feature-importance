"""
Loader of the three datasets of the paper.

Besides features and labels it returns the subject of every sample, which the
cross-validation uses to keep the samples of a subject in the same fold.

=============  ======================  =====================================
name           file                    content
=============  ======================  =====================================
BCI_2          data/BCI_2.csv          Dataset A, BCI Competition IV 2a
BCI_SOFTPRO    data/BCI_SOFTPRO.csv    Dataset B, U-Limb group A
SYNTH_COI      data/synthetic.csv      synthetic dataset with known importance
=============  ======================  =====================================

The EEG files have the label in ``ACTIVITY`` (values 1 to 4), the subject in
``SUBJECT`` and the features in the remaining columns. The synthetic file has
the label in ``class`` (values 1 and 2) and no subject.
"""

import os

import numpy as np
import pandas as pd


class DataLoaderGrouped:

    # For every dataset: file, label column, group column, offset subtracted
    # from the labels, index column and whether the features are renamed.
    SPECS = {
        "BCI_2": dict(
            file="data/BCI_2.csv", label="ACTIVITY", group="SUBJECT",
            label_offset=1, index_col=None, rename_features=False),
        "BCI_SOFTPRO": dict(
            file="data/BCI_SOFTPRO.csv", label="ACTIVITY", group="SUBJECT",
            label_offset=1, index_col=None, rename_features=False),
        "SYNTH_COI": dict(
            file="data/synthetic.csv", label="class", group=None,
            label_offset=1, index_col=0, rename_features=True),
    }

    current_path = "./"

    def __init__(self, current_path):
        DataLoaderGrouped.current_path = current_path

    @classmethod
    def set_path(cls, current_path):
        cls.current_path = current_path

    @classmethod
    def load(cls, dataset_name):
        """
        Returns
        -------
        features : DataFrame (n_samples, n_features), without label and subject.
        labels : ndarray (n_samples,), integers starting from 0.
        groups : ndarray (n_samples,) with the subject of every sample, or None.
        numerical_features : list of the feature names.
        categorical_features : empty list (all features are numerical).
        column_names : feature names followed by ``"target"``.
        """
        if dataset_name not in cls.SPECS:
            raise ValueError(f"Unknown dataset '{dataset_name}'. "
                             f"Available: {list(cls.SPECS)}")
        spec = cls.SPECS[dataset_name]

        path = os.path.join(cls.current_path, spec["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"File not found: {path}. See data/README.md, or set the base "
                f"path to the folder that contains data/.")

        data = pd.read_csv(path, index_col=spec["index_col"])

        if spec["label"] not in data.columns:
            raise ValueError(f"Label column '{spec['label']}' missing in {path}. "
                             f"Columns found: {list(data.columns[:5])}...")
        if spec["group"] and spec["group"] not in data.columns:
            raise ValueError(f"Group column '{spec['group']}' missing in {path}.")

        labels = data[spec["label"]].to_numpy() - spec["label_offset"]

        if spec["group"]:
            groups = data[spec["group"]].to_numpy()
            drop = [spec["label"], spec["group"]]
        else:
            # no subjects: cv_grouped falls back to StratifiedKFold
            groups = None
            drop = [spec["label"]]

        features = data.drop(columns=drop).copy().reset_index(drop=True)

        if spec["rename_features"]:
            # numeric column names ("0", "1", ...) are renamed to "f0", "f1", ...
            # because BoCSoR indexes Series by integer position
            features.columns = [f"f{c}" for c in features.columns]

        numerical_features = features.columns.tolist()
        categorical_features = []
        column_names = numerical_features + ["target"]

        return features, labels, groups, numerical_features, categorical_features, column_names

    @classmethod
    def describe(cls, dataset_name):
        """Number of samples, features, subjects and classes of a dataset."""
        features, labels, groups, num_f, _, _ = cls.load(dataset_name)
        info = {
            "dataset": dataset_name,
            "n_samples": len(labels),
            "n_features": len(num_f),
            "n_classes": int(len(np.unique(labels))),
            "class_counts": pd.Series(labels).value_counts().sort_index().to_dict(),
        }
        if groups is None:
            info["n_subjects"] = None
            return info
        df = pd.DataFrame({"y": labels, "g": groups})
        per_subject = df.groupby("g").size()
        info.update({
            "n_subjects": int(df["g"].nunique()),
            "samples_per_subject_min": int(per_subject.min()),
            "samples_per_subject_max": int(per_subject.max()),
            "all_subjects_have_all_classes": bool(
                (pd.crosstab(df["g"], df["y"]) > 0).all().all()),
        })
        return info


if __name__ == "__main__":
    import sys

    DataLoaderGrouped.set_path(sys.argv[1] if len(sys.argv) > 1 else "./")
    for ds in DataLoaderGrouped.SPECS:
        try:
            print(ds)
            for k, v in DataLoaderGrouped.describe(ds).items():
                print(f"  {k}: {v}")
            print()
        except FileNotFoundError as e:
            print(f"  {e}\n")
