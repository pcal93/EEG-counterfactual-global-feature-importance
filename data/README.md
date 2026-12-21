# Data

## Synthetic dataset (`synthetic.csv`, included)

1,000 instances in two balanced classes and 15 features rescaled to [0, 1],
generated with the procedure of Guyon (2003) as implemented in
`sklearn.datasets.make_classification`: features 0 to 4 are informative,
features 5 to 14 are redundant, each a linear combination of the informative
ones with Gaussian noise that grows along the feature order. The expected
importance used in the paper is defined in `src/ground_truth_eval.py`.

Format: column `id` the index, column `class` the label (1 or 2), columns
`0` to `14` the features (renamed `f0` to `f14` by the loader).

## EEG datasets (not included)

Both datasets are public; download them from their sources, preprocess them and
extract the features as described in Section 2 of the paper.

| file | paper | source |
|---|---|---|
| `BCI_2.csv` | Dataset A | BCI Competition IV, dataset 2a, https://www.bbci.de/competition/iv/ (Tangermann et al., Front. Neurosci. 6:55, 2012) |
| `BCI_SOFTPRO.csv` | Dataset B | U-Limb, group A, https://doi.org/10.7910/DVN/FU3QZ9 (Averta et al., GigaScience 10(6):giab043, 2021) |

In short, every trial is split into windows (4 s for A, 1.5 s for B, step
0.5 s) and for every channel and window the power spectral density (Welch) is
integrated in six bands: theta (4-8 Hz), alpha (8-12 Hz), mu (12-16 Hz),
alpha + mu (8-16 Hz), beta (16-30 Hz) and gamma (30-45 Hz). This gives 132
features for A (22 channels) and 198 for B (33 channels).

Format expected by `src/DataLoaderGrouped.py`, one row per window:

- `ACTIVITY` the class, integers from 1 (four classes);
- `SUBJECT` the subject, used to keep all the windows of a subject in the same
  fold;
- every other column is a feature.

To use other data, add an entry to `DataLoaderGrouped.SPECS` and to `DATASETS`
in `scripts/run_experiment.py`.
