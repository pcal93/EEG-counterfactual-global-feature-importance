"""
Classifiers used in the experiments.

Two configurations are available.

* ``tuned``: the hyperparameters reported in Table 1 of the paper for the EEG
  datasets (Dataset A = ``BCI_2``, Dataset B = ``BCI_SOFTPRO``).
* ``default``: the library defaults of scikit-learn, used for the synthetic
  dataset. Only the random seeds are fixed, together with the two settings that
  the method requires (``probability=True`` and a linear kernel for the SVC).

``build_model`` fits the classifier on the given training data and returns it,
together with the list of convergence warnings raised during training.
"""

import warnings

import numpy as np
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

MODELS = ("DecisionTree", "MLP", "RandomForest", "SVC")

# Tuned hyperparameters of the tree-based models (Table 1 of the paper).
# The MLP and the SVC use the same settings on both datasets.
TUNED = {
    "BCI_2": {
        "DecisionTree": {"max_depth": 30},
        "RandomForest": {"max_depth": 16, "n_estimators": 150},
    },
    "BCI_SOFTPRO": {
        "DecisionTree": {"max_depth": 20},
        "RandomForest": {"max_depth": 12, "n_estimators": 200},
    },
}

RANDOM_STATES = {"DecisionTree": 7, "RandomForest": 4, "MLP": 42, "SVC": 3}

DEFAULT_SUMMARY = {
    "DecisionTree": "criterion=gini, max_depth=None, min_samples_split=2",
    "RandomForest": "n_estimators=100, max_depth=None, max_features='sqrt'",
    "MLP": "hidden_layer_sizes=(100,), activation=relu, solver=adam, max_iter=200",
    "SVC": "C=1.0, kernel=linear, probability=True",
}


def _tuned(model_name, dataset_name):
    cfg = TUNED.get(dataset_name, {}).get(model_name, {})
    seed = RANDOM_STATES[model_name]
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(criterion="gini",
                                      max_depth=cfg.get("max_depth"),
                                      random_state=seed)
    if model_name == "RandomForest":
        return RandomForestClassifier(n_estimators=cfg.get("n_estimators", 20),
                                      max_depth=cfg.get("max_depth", 6),
                                      random_state=seed)
    if model_name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128, 128), random_state=seed)
    if model_name == "SVC":
        return svm.SVC(kernel="linear", probability=True, random_state=seed)
    raise ValueError(f"unknown model: {model_name}")


def _default(model_name):
    seed = RANDOM_STATES[model_name]
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed)
    if model_name == "RandomForest":
        return RandomForestClassifier(random_state=seed)
    if model_name == "MLP":
        return MLPClassifier(random_state=seed)
    if model_name == "SVC":
        # probability=True is required by the explainers, and the linear kernel
        # keeps the cost of Kernel SHAP affordable
        return svm.SVC(kernel="linear", probability=True, random_state=seed)
    raise ValueError(f"unknown model: {model_name}")


def build_model(model_name, X_train, y_train, dataset_name=None, config="tuned"):
    """
    Fit a classifier.

    Parameters
    ----------
    model_name : one of ``MODELS``.
    X_train, y_train : training data.
    dataset_name : used to look up the tuned hyperparameters.
    config : ``"tuned"`` or ``"default"``.

    Returns
    -------
    model : the fitted classifier.
    convergence : list of the convergence warnings raised during training.
    """
    if config not in ("tuned", "default"):
        raise ValueError(f"unknown config: {config}")
    est = _tuned(model_name, dataset_name) if config == "tuned" else _default(model_name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = est.fit(X_train, np.asarray(y_train))
    convergence = [str(w.message) for w in caught
                   if issubclass(w.category, ConvergenceWarning)]
    return model, convergence


def print_default_table():
    print("Library defaults used with --config default")
    print("-" * 78)
    for name, desc in DEFAULT_SUMMARY.items():
        print(f"  {name:<14} {desc}")
    print()
