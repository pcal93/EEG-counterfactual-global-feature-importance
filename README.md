# EEG counterfactual global feature importance

Code to reproduce the experiments, tables and figures of the paper

> A. L. Alfeo, V. Catrambone, P. Calabrese, M. G. C. A. Cimino, G. Valenza, L. Citi.
> *A Model-agnostic Counterfactual-Based Global Feature Importance Measure for
> EEG-Based Explainable AI Models.* Biomedical Signal Processing and Control.

The proposed approach ("Our Approach" in the tables and figures of the paper)
derives a global feature importance from counterfactual substitutions: for a
random sample of pairs made of an instance and an instance of another class, it
searches recursively for the minimal subsets of features that, copied from the
second instance, change the prediction of the model. It needs only the
`predict` function of the model. In the code it is implemented in
`src/CoMSI.py` and labelled `CoMSI` in the result files.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh -q      # quick check of the installation, a few minutes
./run_all.sh         # all experiments, tables and figures
```

Tested with Python 3.13 on Linux and macOS.

`run_all.sh` runs every step on the datasets found in `data/`. The synthetic
dataset is included; the EEG datasets must be added as described in
[`data/README.md`](data/README.md). The tables and figures of the paper are
written to `results/paper/`.

```
./run_all.sh                   everything, on the datasets found in data/
./run_all.sh -d SYNTH_COI      only the synthetic dataset
./run_all.sh -m "DecisionTree MLP"   only some classifiers
./run_all.sh -s                without the memory measurements
./run_all.sh -q                1 seed, 2 folds and small budgets, in results_quick/
```

The quick run only checks that the whole pipeline works; its numbers are not
those of the paper. A complete run on the EEG datasets takes several days, mostly
because of SHAP and SAGE on the SVC and of DiCE on the random forest
(`python scripts/run_experiment.py --dataset BCI_2 --dry-run` prints an
estimate). The script can be stopped and started again: completed classifiers
are skipped and an interrupted classifier resumes from its last completed fold.

## What `run_all.sh` does

| step | script | output | paper |
|---|---|---|---|
| main experiment: 5 folds x 5 seeds (42 to 46), every method and classifier | `run_experiment.py` | `results/<config>_<dataset>/<model>/` | all tables |
| same experiment on the synthetic dataset with permuted training labels | `run_experiment.py --randomise labels` | `results/default_SYNTH_COI_rand-labels/` | Figure 5 |
| remove-and-retrain test | `removal_curves.py --roar-only` | `<model>/removal/` | Table 5, Figure 4 |
| data randomisation check | `randomisation_check.py` | `<model>/randomisation/` | Table 2, Figure 5 |
| fidelity on the synthetic dataset, with the labels of the paper | `fidelity_report.py` | `default_SYNTH_COI/fidelity/` | Tables 2 and 5, Figures 4 and 5 |
| concordance with SHAP, times, balanced accuracy, counterfactual quality | `summarise_experiment.py` | `summary_<config>_<dataset>.xlsx` | Tables 3, 7 and 8 |
| agreement with SHAP for background sizes 10, 20, 50, 100 | `shap_background_agreement.py` | `shap_background_agreement.xlsx` | Table 4 |
| statistics of the recursive search | `comsi_search_stats.py` | `<model>/search/` | Discussion |
| peak memory: 5-fold cross-validation with seed 42, one process per method and fold | `measure_memory.py` | `results/memory/` | Table 6 |
| peak memory against the size of the training set (MLP) | `measure_memory.py --sweep-n`, `plot_memory_sweep.py` | `results/memory/` | Figure 6 |
| tables and figures | `make_paper_outputs.py` | `results/paper/` | Tables 2-8, Figures 4-6 |

`results/paper/` contains `tables.xlsx` and `tables.md` (one table per sheet or
section) and `figure4_roar_curves`, `figure5_randomisation` and
`figure6_memory_vs_N` as png and pdf. The hyperparameters of Table 1 are set in
`src/models.py`. As in the paper, the SVC on Dataset A is left out of Tables 3
and 4, since its training balanced accuracy is close to chance level.

Every log is in `results/logs/`. Every script prints its options with `--help`
and can be run on its own.

## Data

| name in the code | paper | file | included |
|---|---|---|---|
| `SYNTH_COI` | synthetic dataset | `data/synthetic.csv` | yes |
| `BCI_2` | Dataset A, BCI Competition IV 2a | `data/BCI_2.csv` | no |
| `BCI_SOFTPRO` | Dataset B, U-Limb group A | `data/BCI_SOFTPRO.csv` | no |

The EEG datasets are public but are not redistributed here. See
[`data/README.md`](data/README.md) for their sources, the feature extraction
and the format the code expects.

## Methods

| paper | label in the result files | code |
|---|---|---|
| Our Approach | `CoMSI` | `src/CoMSI.py` |
| BoCSoR | `BoCSoR` | `src/CounterfactualExplainerByProximity.py` (counterfactuals by proximity) |
| BoCSoRr* | `BoCSoRr*` | `src/BoCSoR.py` (random pairs, importance weighted by the change of probability) |
| SHAP | `SHAP` (and `SHAP_bg<N>`) | `src/shap_background_sweep.py` (kernel explainer) |
| SAGE | `SAGE` | `src/sage_baseline.py` |
| DiCE | `DiCE` | `src/dice_baseline.py` |

`Random` appears in the remove-and-retrain test only as a reference.

The classifiers are a decision tree, a random forest, a multilayer perceptron
and a linear support vector classifier (`src/models.py`). The EEG datasets use
the hyperparameters of Table 1 of the paper (`--config tuned`), the synthetic
dataset the scikit-learn defaults (`--config default`, with a linear kernel and
`probability=True` for the SVC).

## Protocol and statistics

- Repeated cross-validation, 5 folds x 5 seeds (42 to 46). On the EEG datasets
  the folds are grouped by subject (`StratifiedGroupKFold`), on the synthetic
  dataset they are stratified (`StratifiedKFold`). In every fold the model is
  trained on the training data and every method explains the same model on the
  same training data.
- Agreement measures are Spearman correlations computed fold by fold and
  summarised by the median over the folds. Methods are compared with paired
  two-sided Wilcoxon signed-rank tests over the folds, with Holm correction;
  the data randomisation check uses one-sided tests.
- Times are means over the folds. Memory is the peak of the Python allocations
  (`tracemalloc`), measured in a separate process for every method and fold,
  with a time limit of one hour.

## Reproducibility

The splits, the models, the permutation of the labels and the samples drawn by
every method are seeded, and NumPy's global generator is seeded again at the
start of every fold and before each counterfactual-based method
(`src/runner.py`), so that every fold can be recomputed on its own.

BoCSoRr* returns infinite values on the folds of the decision tree in which the
predicted probabilities are exactly 0 or 1; these folds are excluded from its
statistics. BoCSoR follows its original implementation.

## Repository layout

```
run_all.sh  the whole pipeline
src/        methods, cross-validation, models, data loader, metrics
scripts/    experiments, analysis, tables and figures
data/       synthetic dataset and instructions for the EEG datasets
results/    created by run_all.sh
```

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT, see [`LICENSE`](LICENSE).
