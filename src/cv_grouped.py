"""
Cross-validation grouped by subject, repeated over several seeds.

Both EEG datasets are segmented into overlapping windows, so samples of the
same trial and of the same subject are almost identical. Keeping every subject
in a single fold prevents both trial and subject leakage, since the subject is
the outermost level. Datasets without subjects (the synthetic one) use a
stratified split.
"""

import warnings

import numpy as np

try:
    from sklearn.model_selection import StratifiedGroupKFold
    _HAS_SGKF = True
except ImportError:  # scikit-learn < 1.0
    _HAS_SGKF = False
from sklearn.model_selection import GroupKFold, StratifiedKFold


def make_splitter(n_splits=5, seed=42, stratified=True):
    """
    Return the splitter. ``StratifiedGroupKFold`` keeps the groups whole and
    balances the classes across folds; ``GroupKFold`` is the fallback for old
    versions of scikit-learn and does not stratify.
    """
    if stratified and _HAS_SGKF:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if stratified and not _HAS_SGKF:
        warnings.warn("StratifiedGroupKFold not available (scikit-learn < 1.0): "
                      "using GroupKFold, which does not stratify and ignores the seed.")
    return GroupKFold(n_splits=n_splits)


def check_no_leakage(groups, train_index, test_index, fold_num=None):
    """Raise ``AssertionError`` if a group appears in both training and test data."""
    g_train = set(np.asarray(groups)[train_index].tolist())
    g_test = set(np.asarray(groups)[test_index].tolist())
    overlap = g_train & g_test
    assert not overlap, (
        f"Leakage{'' if fold_num is None else f' in fold {fold_num}'}: "
        f"groups {sorted(overlap)} appear in both training and test data.")
    return {
        "n_train_groups": len(g_train),
        "n_test_groups": len(g_test),
        "test_groups": sorted(g_test),
    }


def iter_grouped_splits(features, labels, groups, n_splits=5, seeds=(42,),
                        stratified=True, verbose=True):
    """
    Generate the folds, repeated once per seed.

    Yields
    ------
    (run_id, fold_num, train_index, test_index, split_info)
        run_id    index of the repetition (0-based), one per seed
        fold_num  fold within the repetition (1-based)
    """
    labels = np.asarray(labels)

    if groups is None:
        if verbose:
            print("  No group column: using StratifiedKFold")
        for run_id, seed in enumerate(seeds):
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for fold_num, (tr, te) in enumerate(skf.split(features, labels), start=1):
                info = {"run_id": run_id, "seed": seed, "fold": fold_num,
                        "n_train": len(tr), "n_test": len(te),
                        "n_train_groups": None, "n_test_groups": None,
                        "test_groups": None, "grouped": False}
                if verbose:
                    print(f"  [run {run_id} seed {seed}] fold {fold_num}: "
                          f"train {len(tr)} | test {len(te)}")
                yield run_id, fold_num, tr, te, info
        return

    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))

    if n_groups < n_splits:
        raise ValueError(f"Not enough groups: {n_groups} subjects for {n_splits} folds.")
    if n_groups < 2 * n_splits and verbose:
        warnings.warn(f"Only {n_groups} subjects for {n_splits} folds "
                      f"(about {n_groups / n_splits:.1f} subjects per test fold).")

    for run_id, seed in enumerate(seeds):
        splitter = make_splitter(n_splits=n_splits, seed=seed, stratified=stratified)
        for fold_num, (tr, te) in enumerate(splitter.split(features, labels, groups), start=1):
            info = check_no_leakage(groups, tr, te, fold_num=fold_num)
            info["grouped"] = True
            info["run_id"] = run_id
            info["seed"] = seed
            info["fold"] = fold_num
            info["n_train"] = len(tr)
            info["n_test"] = len(te)
            if verbose:
                print(f"  [run {run_id} seed {seed}] fold {fold_num}: "
                      f"train {len(tr)} ({info['n_train_groups']} subjects) | "
                      f"test {len(te)} ({info['n_test_groups']} subjects: {info['test_groups']})")
            yield run_id, fold_num, tr, te, info


def fold_label(run_id, fold_num, n_runs):
    """Column label of a fold: 'Fold i' with a single repetition, else 'Run r Fold i'."""
    return f"Fold {fold_num}" if n_runs == 1 else f"Run {run_id + 1} Fold {fold_num}"
